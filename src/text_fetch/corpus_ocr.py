"""Local PDF page rasterization (pypdfium2) and pluggable OCR backends.

Supports:
- ``vision``: Apple's on-device Vision.framework (``VNRecognizeTextRequest``)
  via ``pyobjc-framework-Vision`` on macOS 14+.
- ``tesseract``: Suite-managed or system ``tesseract`` binary with
  ``eng.traineddata`` (cross-platform: Linux, macOS, Windows).
"""

from __future__ import annotations

import importlib.util
import io
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

OcrMode = Literal["auto", "force", "off"]
OcrEngineChoice = Literal["auto", "vision", "tesseract", "off"]

VALID_OCR_MODES: tuple[OcrMode, ...] = ("auto", "force", "off")
VALID_OCR_ENGINES: tuple[OcrEngineChoice, ...] = ("auto", "vision", "tesseract", "off")

DEFAULT_OCR_DPI = 200
_MAX_RENDER_DIMENSION = 4096
_TESSERACT_TIMEOUT_SECONDS = 120

# Unmapped characters or control bytes that are forbidden in XML 1.0.
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

# Tesseract stderr markers indicating a broken installation/traineddata setup
# rather than a single bad page.
_TESSERACT_SETUP_MARKERS = (
    "error opening data file",
    "tessdata_prefix",
    "failed loading language",
    "could not initialize tesseract",
    "tesseract couldn't load any languages",
    "library not loaded",
    "error while loading shared libraries",
    "cannot open shared object file",
)

# Map common ISO 639-2/T Tesseract language codes to BCP-47 tags for Apple Vision.
_VISION_LANG_MAP: dict[str, str] = {
    "eng": "en-US",
    "fra": "fr-FR",
    "fre": "fr-FR",
    "deu": "de-DE",
    "ger": "de-DE",
    "spa": "es-ES",
    "ita": "it-IT",
    "por": "pt-BR",
    "nld": "nl-NL",
    "dut": "nl-NL",
    "rus": "ru-RU",
    "jpn": "ja-JP",
    "kor": "ko-KR",
    "ukr": "uk-UA",
    "pol": "pl-PL",
    "swe": "sv-SE",
}


class CorpusOCRError(RuntimeError):
    """Base error for local corpus PDF OCR."""


class CorpusOCRUnavailableError(CorpusOCRError):
    """Requested OCR engine or rasterizer is unavailable on this machine."""


class CorpusOCRPageError(CorpusOCRError):
    """Rasterizing or running OCR on a specific PDF page failed."""


class OCREngine(Protocol):
    """Protocol implemented by pluggable local OCR backends."""

    name: str

    def ocr_image(self, png_bytes: bytes) -> list[str]:
        """Recognize text from a PNG-encoded page image and return paragraphs."""


@dataclass(frozen=True)
class TesseractInstallation:
    """Discovered Tesseract binary and optional tessdata directory."""

    executable: Path
    tessdata_dir: Path | None = None


@dataclass(frozen=True)
class VisionTextBox:
    """Normalized text box in bottom-left origin ``[0, 1]`` coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str


def macos_version() -> tuple[int, ...] | None:
    """Return the macOS version tuple (e.g. ``(14, 5)``), or ``None`` off macOS."""
    if sys.platform != "darwin":
        return None
    raw = platform.mac_ver()[0].strip()
    if not raw:
        return None
    parts: list[int] = []
    for token in raw.split("."):
        try:
            parts.append(int(token))
        except ValueError:
            return None
    return tuple(parts) if parts else None


def is_macos_14_or_newer() -> bool:
    """Return True on macOS 14 (Sonoma) or newer."""
    version = macos_version()
    return version is not None and version[0] >= 14


def is_rasterizer_available() -> bool:
    """Return True if ``pypdfium2`` and ``pillow`` are importable."""
    return (
        importlib.util.find_spec("pypdfium2") is not None
        and importlib.util.find_spec("PIL") is not None
    )


def rasterizer_install_hint() -> str:
    """Return a concise, platform-appropriate install hint for OCR extras."""
    if is_macos_14_or_newer():
        return (
            "Install OCR support with `pip install 'chatty-text-fetch[ocr-macos]'` "
            "(or `pip install 'chatty-text-fetch[ocr]'` for Tesseract)."
        )
    return (
        "Install OCR support with `pip install 'chatty-text-fetch[ocr]'` "
        "and ensure `tesseract` is available."
    )


def require_rasterizer() -> tuple[Any, Any]:
    """Lazily import ``(pypdfium2, PIL.Image)`` or raise ``CorpusOCRUnavailableError``."""
    try:
        import pypdfium2 as pdfium
        from PIL import Image
    except ImportError as exc:
        raise CorpusOCRUnavailableError(
            f"PDF page rasterization requires pypdfium2 and pillow. {rasterizer_install_hint()}"
        ) from exc
    return pdfium, Image


def is_vision_available() -> bool:
    """Return True when Apple Vision OCR is available on macOS 14+."""
    if not is_macos_14_or_newer():
        return False
    return (
        importlib.util.find_spec("Vision") is not None
        and importlib.util.find_spec("Foundation") is not None
        and importlib.util.find_spec("objc") is not None
    )


def _suite_home(env: Mapping[str, str]) -> Path:
    explicit = env.get("CHATTY_SUITE_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if os.name == "nt":
        local_app_data = env.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / "ChattySuite"
        return Path.home() / "AppData" / "Local" / "ChattySuite"
    xdg_data = env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "chatty-suite"


def _candidate_suite_tesseract_paths(env: Mapping[str, str]) -> list[Path]:
    exe_name = "tesseract.exe" if os.name == "nt" else "tesseract"
    tools_dir = _suite_home(env) / "tools"
    return [
        tools_dir / "tesseract" / "bin" / exe_name,
        tools_dir / "tesseract" / exe_name,
        tools_dir / "bin" / exe_name,
    ]


def _resolve_tessdata_dir(
    executable: Path,
    explicit_tessdata: str | Path | None,
    env: Mapping[str, str],
    *,
    probe_adjacent: bool = True,
) -> Path | None:
    if explicit_tessdata is not None:
        raw = str(explicit_tessdata).strip()
        if raw:
            return Path(raw).expanduser()
    env_tessdata = env.get("TESSDATA_PREFIX", "").strip()
    if env_tessdata:
        return Path(env_tessdata).expanduser()

    if not probe_adjacent:
        return None

    # Check unresolved parent layouts first (preserving prefix symlinks such as
    # Homebrew /opt/homebrew/share/tessdata), then resolved relocatable layouts.
    candidate_bases: list[Path] = [executable.parent]
    resolved_parent = executable.resolve().parent
    if resolved_parent != executable.parent:
        candidate_bases.append(resolved_parent)

    for exe_dir in candidate_bases:
        for candidate in (
            exe_dir / "tessdata",
            exe_dir.parent / "share" / "tessdata",
            exe_dir.parent / "tessdata",
        ):
            if candidate.is_dir() and any(candidate.glob("*.traineddata")):
                return candidate
    return None


def find_tesseract(
    *,
    tesseract_cmd: str | Path | None = None,
    tessdata_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> TesseractInstallation | None:
    """Locate a suite-managed or system ``tesseract`` executable and tessdata dir."""
    source_env = os.environ if env is None else env
    search_path = source_env.get("PATH") if env is not None else None

    def _which(cmd: str) -> str | None:
        if env is None:
            return shutil.which(cmd)
        if not search_path:
            return None
        return shutil.which(cmd, path=search_path)

    explicit_cmd = (
        str(tesseract_cmd).strip()
        if tesseract_cmd is not None
        else source_env.get("TEXT_FETCH_TESSERACT_CMD", "").strip()
    )
    if explicit_cmd:
        explicit_path = Path(explicit_cmd).expanduser()
        if explicit_path.is_file():
            return TesseractInstallation(
                executable=explicit_path,
                tessdata_dir=_resolve_tessdata_dir(
                    explicit_path, tessdata_dir, source_env, probe_adjacent=True
                ),
            )
        which_explicit = _which(explicit_cmd)
        if which_explicit:
            exe = Path(which_explicit)
            return TesseractInstallation(
                executable=exe,
                tessdata_dir=_resolve_tessdata_dir(
                    exe, tessdata_dir, source_env, probe_adjacent=False
                ),
            )
        return None

    for candidate in _candidate_suite_tesseract_paths(source_env):
        if candidate.is_file():
            return TesseractInstallation(
                executable=candidate,
                tessdata_dir=_resolve_tessdata_dir(
                    candidate, tessdata_dir, source_env, probe_adjacent=True
                ),
            )

    system_path = _which("tesseract")
    if system_path:
        exe = Path(system_path)
        return TesseractInstallation(
            executable=exe,
            tessdata_dir=_resolve_tessdata_dir(
                exe, tessdata_dir, source_env, probe_adjacent=False
            ),
        )
    return None


def _clean_paragraph(text: str) -> str:
    cleaned = _INVALID_XML.sub("", text).strip()
    if not cleaned:
        return ""
    # Preserve visible hyphens across soft line wraps, matching corpus_pdf.py.
    cleaned = re.sub(r"(?<=\w)-\n(?=\w)", "-", cleaned).replace("\u00ad\n", "")
    return " ".join(cleaned.split())


def _normalize_ocr_text(text: str) -> list[str]:
    """Split raw OCR text into clean, non-empty XML-safe paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    paragraphs: list[str] = []
    for block in re.split(r"\n[ \t]*\n+", normalized):
        cleaned = _clean_paragraph(block)
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _observations_to_paragraphs(boxes: Sequence[VisionTextBox]) -> list[str]:
    """Order Vision text observations into reading-order paragraphs."""
    valid = [
        VisionTextBox(b.x0, b.y0, b.x1, b.y1, text)
        for b in boxes
        if (text := _INVALID_XML.sub("", b.text).strip())
    ]
    if not valid:
        return []

    sorted_boxes = sorted(valid, key=lambda b: (-b.y1, b.x0))

    # Find a two-column gutter near the page center, mirroring corpus_pdf.py.
    cuts = (pct / 100.0 for pct in range(30, 71, 2))
    split = min(
        cuts,
        key=lambda x: (sum(b.x0 < x < b.x1 for b in sorted_boxes), abs(x - 0.5)),
    )

    ordered: list[tuple[VisionTextBox, bool]] = []
    band: list[VisionTextBox] = []

    def flush_band() -> bool:
        left = [b for b in band if b.x0 < split]
        right = [b for b in band if b.x0 >= split]
        is_two_column = bool(
            left
            and right
            and min(b.x0 for b in right) - max(b.x1 for b in left) >= 0.025
            and min(left[0].y1, right[0].y1)
            > max(min(b.y0 for b in left), min(b.y0 for b in right))
        )
        if is_two_column:
            for idx, item in enumerate(left):
                ordered.append((item, idx == 0))
            for idx, item in enumerate(right):
                ordered.append((item, idx == 0))
        else:
            for item in band:
                ordered.append((item, False))
        band.clear()
        return is_two_column

    for box in sorted_boxes:
        if box.x0 < split < box.x1:
            was_two_column = flush_band()
            ordered.append((box, was_two_column))
        else:
            band.append(box)
    flush_band()

    heights = [max(b.y1 - b.y0, 1e-4) for b, _ in ordered]
    median_height = statistics.median(heights) if heights else 0.02

    paragraphs: list[str] = []
    current_lines: list[str] = []
    prev: VisionTextBox | None = None

    def flush_paragraph() -> None:
        if not current_lines:
            return
        joined = _clean_paragraph("\n".join(current_lines))
        if joined:
            paragraphs.append(joined)
        current_lines.clear()

    for box, force_break in ordered:
        if prev is not None:
            # Start a new paragraph on explicit column/band switch, column jump,
            # or large vertical gap.
            vertical_gap = prev.y0 - box.y1
            same_column = not (box.y1 > prev.y1 + median_height * 0.5)
            large_gap = vertical_gap > median_height * 0.9
            if force_break or not same_column or large_gap:
                flush_paragraph()
        current_lines.append(box.text)
        prev = box
    flush_paragraph()
    return paragraphs


def _vision_languages(lang: str) -> list[str]:
    """Map a Tesseract-style or BCP-47 language string to Vision language tags."""
    tags: list[str] = []
    for raw in re.split(r"[+,]", lang):
        token = raw.strip()
        if not token:
            continue
        mapped = _VISION_LANG_MAP.get(token.lower(), token)
        if mapped not in tags:
            tags.append(mapped)
    return tags or ["en-US"]


class VisionOCREngine:
    """Apple Vision.framework (``VNRecognizeTextRequest``) OCR backend for macOS 14+."""

    name = "vision"

    def __init__(self, *, lang: str = "eng") -> None:
        if not is_macos_14_or_newer():
            raise CorpusOCRUnavailableError(
                "Apple Vision OCR requires macOS 14 or later."
            )
        try:
            import Foundation
            import objc
            import Vision
        except ImportError as exc:
            raise CorpusOCRUnavailableError(
                "Apple Vision OCR requires pyobjc-framework-Vision. "
                "Install with: pip install 'chatty-text-fetch[ocr-macos]'"
            ) from exc
        self._foundation = Foundation
        self._vision = Vision
        self._objc = objc
        self._languages = _vision_languages(lang)

    def ocr_image(self, png_bytes: bytes) -> list[str]:
        with self._objc.autorelease_pool():
            ns_data = self._foundation.NSData.dataWithBytes_length_(
                png_bytes, len(png_bytes)
            )
            handler = self._vision.VNImageRequestHandler.alloc().initWithData_options_(
                ns_data, self._foundation.NSDictionary.dictionary()
            )
            if handler is None:
                raise CorpusOCRPageError(
                    "Apple Vision could not decode rendered page image"
                )
            request = self._vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(
                self._vision.VNRequestTextRecognitionLevelAccurate
            )
            request.setUsesLanguageCorrection_(True)
            if self._languages:
                request.setRecognitionLanguages_(self._languages)
            success, error = handler.performRequests_error_([request], None)
            if not success:
                detail = str(error) if error is not None else "unknown Vision error"
                raise CorpusOCRPageError(f"Apple Vision OCR failed: {detail}")

            boxes: list[VisionTextBox] = []
            for obs in request.results() or []:
                candidates = obs.topCandidates_(1)
                if not candidates:
                    continue
                text = str(candidates[0].string())
                rect = obs.boundingBox()
                x0 = float(rect.origin.x)
                y0 = float(rect.origin.y)
                x1 = x0 + float(rect.size.width)
                y1 = y0 + float(rect.size.height)
                boxes.append(VisionTextBox(x0=x0, y0=y0, x1=x1, y1=y1, text=text))
            return _observations_to_paragraphs(boxes)


class TesseractOCREngine:
    """Cross-platform Tesseract OCR backend operating directly on rendered PNG bytes."""

    name = "tesseract"

    def __init__(
        self,
        executable: Path,
        *,
        tessdata_dir: Path | None = None,
        lang: str = "eng",
        dpi: int = DEFAULT_OCR_DPI,
        timeout: int = _TESSERACT_TIMEOUT_SECONDS,
    ) -> None:
        self.executable = Path(executable)
        self.tessdata_dir = Path(tessdata_dir) if tessdata_dir is not None else None
        self.lang = lang or "eng"
        self.dpi = dpi
        self.timeout = timeout

    def ocr_image(self, png_bytes: bytes) -> list[str]:
        cmd = [
            str(self.executable),
            "stdin",
            "stdout",
            "-l",
            self.lang,
            "--dpi",
            str(self.dpi),
        ]
        if self.tessdata_dir is not None:
            cmd.extend(["--tessdata-dir", str(self.tessdata_dir)])

        run_kwargs: dict[str, Any] = {
            "input": png_bytes,
            "capture_output": True,
            "check": False,
            "timeout": self.timeout,
        }
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            run_kwargs["creationflags"] = create_no_window

        try:
            completed = subprocess.run(cmd, **run_kwargs)
        except subprocess.TimeoutExpired as exc:
            raise CorpusOCRPageError(
                f"Tesseract timed out after {self.timeout}s"
            ) from exc
        except OSError as exc:
            raise CorpusOCRUnavailableError(
                f"Could not run Tesseract ({self.executable}): {exc}"
            ) from exc

        if completed.returncode != 0:
            stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
            detail = (
                _last_nonempty_line(stderr_text) or f"exit code {completed.returncode}"
            )
            lowered = stderr_text.lower()
            if any(marker in lowered for marker in _TESSERACT_SETUP_MARKERS):
                raise CorpusOCRUnavailableError(
                    f"Tesseract language data for '{self.lang}' is unavailable: {detail}. "
                    "Ensure eng.traineddata (or the requested language pack) is installed "
                    "and TESSDATA_PREFIX is set if using a custom location."
                )
            raise CorpusOCRPageError(
                f"Tesseract exited with code {completed.returncode}: {detail}"
            )

        stdout_text = completed.stdout.decode("utf-8", errors="replace")
        return _normalize_ocr_text(stdout_text)


def _last_nonempty_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def render_pdf_pages(
    path: Path,
    page_indices: Sequence[int],
    *,
    dpi: int = DEFAULT_OCR_DPI,
) -> Iterator[tuple[int, bytes]]:
    """Render selected 0-based PDF pages to PNG bytes using ``pypdfium2``."""
    if not page_indices:
        return
    if dpi < 36:
        raise ValueError(f"OCR DPI must be >= 36 (got {dpi})")

    pdfium, _ = require_rasterizer()
    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise CorpusOCRPageError(
            f"pypdfium2 could not open {path.name}: {exc}"
        ) from exc

    try:
        try:
            total_pages = len(pdf)
        except Exception as exc:
            raise CorpusOCRPageError(
                f"pypdfium2 could not read page count of {path.name}: {exc}"
            ) from exc
        for index in page_indices:
            if not 0 <= index < total_pages:
                raise CorpusOCRPageError(
                    f"Requested page index {index} out of range for {path.name} "
                    f"({total_pages} pages)"
                )
            page = None
            bitmap = None
            pil_image = None
            try:
                page = pdf[index]
                width, height = page.get_width(), page.get_height()
                scale = dpi / 72.0
                max_side = max(float(width), float(height))
                if max_side > 0 and max_side * scale > _MAX_RENDER_DIMENSION:
                    scale = _MAX_RENDER_DIMENSION / max_side
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                png_bytes = buf.getvalue()
            except CorpusOCRPageError:
                raise
            except Exception as exc:
                raise CorpusOCRPageError(
                    f"Failed to rasterize page {index + 1} of {path.name}: {exc}"
                ) from exc
            finally:
                if pil_image is not None:
                    pil_image.close()
                if bitmap is not None:
                    bitmap.close()
                if page is not None:
                    page.close()
            yield index, png_bytes
    finally:
        pdf.close()


def normalize_ocr_options(
    ocr: str | None = None,
    ocr_engine: str | None = None,
) -> tuple[OcrMode, OcrEngineChoice]:
    """Validate and normalize ``(ocr, ocr_engine)`` options."""
    mode_raw = (ocr or "auto").strip().lower()
    engine_raw = (ocr_engine or "auto").strip().lower()
    if mode_raw not in VALID_OCR_MODES:
        raise ValueError(
            f"Invalid --ocr value {ocr!r}; expected one of: {', '.join(VALID_OCR_MODES)}"
        )
    if engine_raw not in VALID_OCR_ENGINES:
        raise ValueError(
            f"Invalid --ocr-engine value {ocr_engine!r}; "
            f"expected one of: {', '.join(VALID_OCR_ENGINES)}"
        )
    if mode_raw == "force" and engine_raw == "off":
        raise ValueError("Cannot combine --ocr force with --ocr-engine off")
    if engine_raw == "off" or mode_raw == "off":
        return "off", "off"
    return mode_raw, engine_raw  # type: ignore[return-value]


def resolve_ocr_engine(
    engine: OcrEngineChoice = "auto",
    *,
    require_available: bool = False,
    check_rasterizer: bool = True,
    lang: str = "eng",
    dpi: int = DEFAULT_OCR_DPI,
    tesseract_cmd: str | Path | None = None,
    tessdata_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> OCREngine | None:
    """Resolve and instantiate the requested OCR backend.

    When ``engine == "auto"`` and ``require_available`` is False, returns ``None``
    if no local OCR backend (or ``pypdfium2``/``pillow``) is installed so digital
    PDFs can still be imported cleanly.
    """
    if engine == "off":
        return None

    explicit = engine in {"vision", "tesseract"}
    if check_rasterizer and not is_rasterizer_available():
        if require_available or explicit:
            raise CorpusOCRUnavailableError(
                f"PDF page rasterization requires pypdfium2 and pillow. {rasterizer_install_hint()}"
            )
        return None

    if engine == "vision":
        return VisionOCREngine(lang=lang)

    if engine == "tesseract":
        installation = find_tesseract(
            tesseract_cmd=tesseract_cmd,
            tessdata_dir=tessdata_dir,
            env=env,
        )
        if installation is None:
            raise CorpusOCRUnavailableError(
                "Tesseract OCR binary was not found. Install Tesseract "
                "(e.g. `brew install tesseract` on macOS, `sudo apt install "
                "tesseract-ocr tesseract-ocr-eng` on Debian/Ubuntu, or via the "
                "Chatty suite installer) or set TEXT_FETCH_TESSERACT_CMD."
            )
        return TesseractOCREngine(
            installation.executable,
            tessdata_dir=installation.tessdata_dir,
            lang=lang,
            dpi=dpi,
        )

    # engine == "auto": prefer Apple Vision on macOS 14+, then Tesseract.
    if is_macos_14_or_newer() and is_vision_available():
        try:
            return VisionOCREngine(lang=lang)
        except CorpusOCRUnavailableError:
            pass

    installation = find_tesseract(
        tesseract_cmd=tesseract_cmd,
        tessdata_dir=tessdata_dir,
        env=env,
    )
    if installation is not None:
        return TesseractOCREngine(
            installation.executable,
            tessdata_dir=installation.tessdata_dir,
            lang=lang,
            dpi=dpi,
        )

    if require_available:
        if is_macos_14_or_newer():
            raise CorpusOCRUnavailableError(
                "No local OCR engine is available. Install Apple Vision bindings "
                "with `pip install 'chatty-text-fetch[ocr-macos]'`, or install Tesseract "
                "(`brew install tesseract`) with `pip install 'chatty-text-fetch[ocr]'`."
            )
        raise CorpusOCRUnavailableError(
            "No local OCR engine is available. Install `pip install 'chatty-text-fetch[ocr]'` "
            "and Tesseract (`tesseract` + `eng.traineddata`), or set TEXT_FETCH_TESSERACT_CMD."
        )
    return None


__all__ = [
    "CorpusOCRError",
    "CorpusOCRPageError",
    "CorpusOCRUnavailableError",
    "DEFAULT_OCR_DPI",
    "OCREngine",
    "OcrEngineChoice",
    "OcrMode",
    "TesseractInstallation",
    "TesseractOCREngine",
    "VALID_OCR_ENGINES",
    "VALID_OCR_MODES",
    "VisionOCREngine",
    "VisionTextBox",
    "find_tesseract",
    "is_macos_14_or_newer",
    "is_rasterizer_available",
    "is_vision_available",
    "macos_version",
    "normalize_ocr_options",
    "rasterizer_install_hint",
    "render_pdf_pages",
    "require_rasterizer",
    "resolve_ocr_engine",
]
