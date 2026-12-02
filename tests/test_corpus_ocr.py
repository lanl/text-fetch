"""Unit tests for pluggable local OCR backends and pypdfium2 rasterization."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from text_fetch import corpus_ocr
from text_fetch.corpus_ocr import (
    CorpusOCRPageError,
    CorpusOCRUnavailableError,
    TesseractOCREngine,
    VisionTextBox,
    _normalize_ocr_text,
    _observations_to_paragraphs,
    _vision_languages,
    find_tesseract,
    normalize_ocr_options,
    render_pdf_pages,
    resolve_ocr_engine,
)


def test_normalize_ocr_options_valid_and_invalid() -> None:
    assert normalize_ocr_options("auto", "auto") == ("auto", "auto")
    assert normalize_ocr_options("FORCE", "Tesseract") == ("force", "tesseract")
    assert normalize_ocr_options("off", "vision") == ("off", "off")
    assert normalize_ocr_options("auto", "off") == ("off", "off")

    with pytest.raises(ValueError, match="Cannot combine --ocr force"):
        normalize_ocr_options("force", "off")
    with pytest.raises(ValueError, match="Invalid --ocr value"):
        normalize_ocr_options("always", "auto")
    with pytest.raises(ValueError, match="Invalid --ocr-engine value"):
        normalize_ocr_options("auto", "paddle")


def test_macos_version_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus_ocr.sys, "platform", "linux")
    assert corpus_ocr.macos_version() is None
    assert corpus_ocr.is_macos_14_or_newer() is False

    monkeypatch.setattr(corpus_ocr.sys, "platform", "darwin")
    monkeypatch.setattr(
        corpus_ocr.platform, "mac_ver", lambda: ("13.6.4", ("", "", ""), "arm64")
    )
    assert corpus_ocr.macos_version() == (13, 6, 4)
    assert corpus_ocr.is_macos_14_or_newer() is False

    monkeypatch.setattr(
        corpus_ocr.platform, "mac_ver", lambda: ("14.0", ("", "", ""), "arm64")
    )
    assert corpus_ocr.macos_version() == (14, 0)
    assert corpus_ocr.is_macos_14_or_newer() is True

    monkeypatch.setattr(
        corpus_ocr.platform, "mac_ver", lambda: ("26.5.1", ("", "", ""), "arm64")
    )
    assert corpus_ocr.macos_version() == (26, 5, 1)
    assert corpus_ocr.is_macos_14_or_newer() is True


def test_find_tesseract_prefers_explicit_then_suite_then_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe_name = "tesseract.exe" if corpus_ocr.os.name == "nt" else "tesseract"
    suite_home = tmp_path / "suite"
    suite_bin = suite_home / "tools" / "tesseract" / "bin" / exe_name
    suite_bin.parent.mkdir(parents=True)
    suite_bin.write_text("", encoding="utf-8")
    suite_tessdata = suite_home / "tools" / "tesseract" / "share" / "tessdata"
    suite_tessdata.mkdir(parents=True)
    (suite_tessdata / "eng.traineddata").write_bytes(b"fake")

    explicit_bin = tmp_path / "custom" / exe_name
    explicit_bin.parent.mkdir(parents=True)
    explicit_bin.write_text("", encoding="utf-8")

    path_bin = tmp_path / "usr" / "bin" / exe_name
    path_bin.parent.mkdir(parents=True)
    path_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        corpus_ocr.shutil,
        "which",
        lambda cmd, path=None: (
            str(path_bin)
            if cmd == "tesseract" and (path is None or str(path_bin.parent) in path)
            else None
        ),
    )

    # 1. Explicit command wins
    inst = find_tesseract(
        tesseract_cmd=explicit_bin,
        env={"CHATTY_SUITE_HOME": str(suite_home)},
    )
    assert inst is not None
    assert inst.executable == explicit_bin

    # 2. Suite-managed bundle wins over PATH and auto-discovers adjacent tessdata
    inst = find_tesseract(env={"CHATTY_SUITE_HOME": str(suite_home)})
    assert inst is not None
    assert inst.executable == suite_bin
    assert inst.tessdata_dir == suite_tessdata

    # 3. TESSDATA_PREFIX overrides adjacent tessdata
    custom_tessdata = tmp_path / "custom_tessdata"
    custom_tessdata.mkdir()
    inst = find_tesseract(
        env={
            "CHATTY_SUITE_HOME": str(suite_home),
            "TESSDATA_PREFIX": str(custom_tessdata),
        }
    )
    assert inst is not None
    assert inst.tessdata_dir == custom_tessdata

    # 4. System PATH fallback respects env["PATH"] and leaves tessdata_dir=None
    #    so system/Homebrew compiled-in tessdata paths (e.g. tesseract-lang) work.
    inst = find_tesseract(
        env={
            "CHATTY_SUITE_HOME": str(tmp_path / "empty_suite"),
            "PATH": str(path_bin.parent),
        }
    )
    assert inst is not None
    assert inst.executable == path_bin
    assert inst.tessdata_dir is None

    # Empty PATH in custom env does not leak os.environ PATH
    assert (
        find_tesseract(
            env={"CHATTY_SUITE_HOME": str(tmp_path / "empty_suite"), "PATH": ""}
        )
        is None
    )

    # 5. Missing explicit path returns None instead of silently falling back
    assert (
        find_tesseract(
            tesseract_cmd=tmp_path / "missing-tesseract",
            env={"CHATTY_SUITE_HOME": str(suite_home)},
        )
        is None
    )


def test_resolve_ocr_engine_platform_selection_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tess = tmp_path / "tesseract"
    fake_tess.write_text("", encoding="utf-8")
    monkeypatch.setattr(corpus_ocr, "is_rasterizer_available", lambda: True)

    class DummyVision:
        name = "vision"

        def __init__(self, *, lang: str = "eng") -> None:
            self.lang = lang

        def ocr_image(self, png_bytes: bytes) -> list[str]:
            return ["vision"]

    monkeypatch.setattr(corpus_ocr, "VisionOCREngine", DummyVision)

    # macOS 14+ with Vision available -> selects Vision
    monkeypatch.setattr(corpus_ocr, "is_macos_14_or_newer", lambda: True)
    monkeypatch.setattr(corpus_ocr, "is_vision_available", lambda: True)
    monkeypatch.setattr(
        corpus_ocr,
        "find_tesseract",
        lambda **_: corpus_ocr.TesseractInstallation(fake_tess),
    )
    engine = resolve_ocr_engine("auto")
    assert engine is not None
    assert engine.name == "vision"

    # macOS 14+ with Vision unavailable -> falls back to Tesseract
    monkeypatch.setattr(corpus_ocr, "is_vision_available", lambda: False)
    engine = resolve_ocr_engine("auto")
    assert isinstance(engine, TesseractOCREngine)
    assert engine.executable == fake_tess

    # macOS 14+ when Vision spec exists but constructor fails -> falls back to Tesseract
    class BrokenVision:
        def __init__(self, *, lang: str = "eng") -> None:
            raise CorpusOCRUnavailableError("broken pyobjc")

    monkeypatch.setattr(corpus_ocr, "is_vision_available", lambda: True)
    monkeypatch.setattr(corpus_ocr, "VisionOCREngine", BrokenVision)
    engine = resolve_ocr_engine("auto")
    assert isinstance(engine, TesseractOCREngine)
    monkeypatch.setattr(corpus_ocr, "VisionOCREngine", DummyVision)

    # Linux/Windows -> selects Tesseract even if Vision stub existed
    monkeypatch.setattr(corpus_ocr, "is_macos_14_or_newer", lambda: False)
    engine = resolve_ocr_engine("auto")
    assert isinstance(engine, TesseractOCREngine)

    # No backend available: auto optional returns None, require_available raises
    monkeypatch.setattr(corpus_ocr, "find_tesseract", lambda **_: None)
    assert resolve_ocr_engine("auto", require_available=False) is None
    with pytest.raises(CorpusOCRUnavailableError, match="No local OCR engine"):
        resolve_ocr_engine("auto", require_available=True)

    # Missing rasterizer: auto optional returns None, explicit engine raises
    monkeypatch.setattr(corpus_ocr, "is_rasterizer_available", lambda: False)
    assert resolve_ocr_engine("auto", require_available=False) is None
    with pytest.raises(CorpusOCRUnavailableError, match="pypdfium2"):
        resolve_ocr_engine("tesseract")


def test_vision_engine_rejected_off_macos_14(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus_ocr, "is_rasterizer_available", lambda: True)
    monkeypatch.setattr(corpus_ocr, "is_macos_14_or_newer", lambda: False)
    with pytest.raises(CorpusOCRUnavailableError, match="macOS 14"):
        resolve_ocr_engine("vision")


def test_tesseract_engine_invocation_and_error_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tess_bin = tmp_path / "tesseract"
    tessdata = tmp_path / "tessdata"
    captured: dict[str, object] = {}

    def fake_run(cmd, *, input, capture_output, check, timeout, **kwargs):
        captured["cmd"] = cmd
        captured["input"] = input
        return SimpleNamespace(
            returncode=0,
            stdout=b"First para-\ngraph line.\n\nSecond\x00 paragraph.\fThird paragraph.\n",
            stderr=b"",
        )

    monkeypatch.setattr(corpus_ocr.subprocess, "run", fake_run)
    engine = TesseractOCREngine(tess_bin, tessdata_dir=tessdata, lang="eng", dpi=250)
    paragraphs = engine.ocr_image(b"\x89PNG-fake")
    assert captured["cmd"] == [
        str(tess_bin),
        "stdin",
        "stdout",
        "-l",
        "eng",
        "--dpi",
        "250",
        "--tessdata-dir",
        str(tessdata),
    ]
    assert captured["input"] == b"\x89PNG-fake"
    assert paragraphs == [
        "First para-graph line.",
        "Second paragraph.",
        "Third paragraph.",
    ]

    # Missing traineddata -> CorpusOCRUnavailableError
    monkeypatch.setattr(
        corpus_ocr.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout=b"",
            stderr=b"Error opening data file /usr/share/tessdata/eng.traineddata\n",
        ),
    )
    with pytest.raises(CorpusOCRUnavailableError, match="eng.traineddata"):
        engine.ocr_image(b"\x89PNG-fake")

    # Broken dynamic library link -> CorpusOCRUnavailableError
    monkeypatch.setattr(
        corpus_ocr.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=127,
            stdout=b"",
            stderr=b"dyld: Library not loaded: @rpath/libleptonica.dylib\n",
        ),
    )
    with pytest.raises(CorpusOCRUnavailableError, match="Library not loaded"):
        engine.ocr_image(b"\x89PNG-fake")

    # Single-page runtime failure -> CorpusOCRPageError
    monkeypatch.setattr(
        corpus_ocr.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout=b"",
            stderr=b"Error in pixReadMem: invalid PNG\n",
        ),
    )
    with pytest.raises(CorpusOCRPageError, match="exited with code 1"):
        engine.ocr_image(b"\x89PNG-fake")

    # Timeout -> CorpusOCRPageError
    def timeout_run(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="tesseract", timeout=5)

    monkeypatch.setattr(corpus_ocr.subprocess, "run", timeout_run)
    with pytest.raises(CorpusOCRPageError, match="timed out"):
        engine.ocr_image(b"\x89PNG-fake")

    # Missing executable at runtime -> CorpusOCRUnavailableError
    def missing_run(*a, **kw):
        raise FileNotFoundError("no such file")

    monkeypatch.setattr(corpus_ocr.subprocess, "run", missing_run)
    with pytest.raises(CorpusOCRUnavailableError, match="Could not run Tesseract"):
        engine.ocr_image(b"\x89PNG-fake")


def test_observations_to_paragraphs_preserves_two_column_order_and_gaps() -> None:
    boxes = [
        # Full-width title spanning gutter
        VisionTextBox(0.10, 0.90, 0.90, 0.94, "Cedar Grove Study"),
        # Interleaved left/right column lines
        VisionTextBox(0.08, 0.80, 0.45, 0.83, "Left line one"),
        VisionTextBox(0.55, 0.80, 0.92, 0.83, "Right line one"),
        VisionTextBox(0.08, 0.76, 0.45, 0.79, "continues here."),
        VisionTextBox(0.55, 0.76, 0.92, 0.79, "also continues."),
        # New paragraph in left column after larger vertical gap
        VisionTextBox(0.08, 0.65, 0.45, 0.68, "Second left paragraph."),
        # New paragraph in right column
        VisionTextBox(0.55, 0.65, 0.92, 0.68, "Second right paragraph."),
    ]
    assert _observations_to_paragraphs(boxes) == [
        "Cedar Grove Study",
        "Left line one continues here.",
        "Second left paragraph.",
        "Right line one also continues.",
        "Second right paragraph.",
    ]


def test_vision_language_mapping_and_text_normalization() -> None:
    assert _vision_languages("eng") == ["en-US"]
    assert _vision_languages("eng+deu") == ["en-US", "de-DE"]
    assert _vision_languages("fr-FR") == ["fr-FR"]
    assert _normalize_ocr_text("Line-\nbreak\u00ad\nword\n\n\x07Clean.") == [
        "Line-breakword",
        "Clean.",
    ]


def test_render_pdf_pages_renders_selected_indices_clamps_scale_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[str] = []
    recorded_scales: list[float] = []

    class FakeImage:
        def save(self, buf, *, format: str) -> None:
            assert format == "PNG"
            buf.write(b"\x89PNG-rendered")

        def close(self) -> None:
            closed.append("pil")

    class FakeBitmap:
        def to_pil(self) -> FakeImage:
            return FakeImage()

        def close(self) -> None:
            closed.append("bitmap")

    class FakePage:
        def __init__(self, width: float, height: float) -> None:
            self._w = width
            self._h = height

        def get_width(self) -> float:
            return self._w

        def get_height(self) -> float:
            return self._h

        def render(self, *, scale: float) -> FakeBitmap:
            recorded_scales.append(scale)
            return FakeBitmap()

        def close(self) -> None:
            closed.append("page")

    class FakePdfDoc:
        def __init__(self, _path: str) -> None:
            self._pages = [
                FakePage(612, 792),
                FakePage(3000, 2000),  # oversized blueprint -> should clamp
                FakePage(612, 792),
            ]

        def __len__(self) -> int:
            return len(self._pages)

        def __getitem__(self, idx: int) -> FakePage:
            return self._pages[idx]

        def close(self) -> None:
            closed.append("doc")

    monkeypatch.setattr(
        corpus_ocr,
        "require_rasterizer",
        lambda: (SimpleNamespace(PdfDocument=FakePdfDoc), object()),
    )

    dummy_pdf = tmp_path / "mixed.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    rendered = list(render_pdf_pages(dummy_pdf, [1, 2], dpi=200))
    assert [idx for idx, _ in rendered] == [1, 2]
    assert all(data == b"\x89PNG-rendered" for _, data in rendered)
    # Page 1 (3000pt) was clamped to 4096 / 3000, while page 2 used 200 / 72
    assert recorded_scales[0] == pytest.approx(4096 / 3000)
    assert recorded_scales[1] == pytest.approx(200 / 72)
    assert closed == ["pil", "bitmap", "page", "pil", "bitmap", "page", "doc"]


def test_render_pdf_pages_wraps_len_and_getitem_errors_and_closes_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[str] = []

    class BadLenDoc:
        def __init__(self, _path: str) -> None:
            pass

        def __len__(self) -> int:
            raise RuntimeError("broken page tree")

        def close(self) -> None:
            closed.append("bad_len_doc")

    monkeypatch.setattr(
        corpus_ocr,
        "require_rasterizer",
        lambda: (SimpleNamespace(PdfDocument=BadLenDoc), object()),
    )
    dummy_pdf = tmp_path / "broken.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with pytest.raises(CorpusOCRPageError, match="broken page tree"):
        list(render_pdf_pages(dummy_pdf, [0]))
    assert closed == ["bad_len_doc"]

    class BadGetItemDoc:
        def __init__(self, _path: str) -> None:
            pass

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> object:
            raise RuntimeError(f"corrupt page {idx}")

        def close(self) -> None:
            closed.append("bad_item_doc")

    monkeypatch.setattr(
        corpus_ocr,
        "require_rasterizer",
        lambda: (SimpleNamespace(PdfDocument=BadGetItemDoc), object()),
    )
    with pytest.raises(CorpusOCRPageError, match="corrupt page 1"):
        list(render_pdf_pages(dummy_pdf, [1]))
    assert closed == ["bad_len_doc", "bad_item_doc"]


def test_observations_to_paragraphs_keeps_single_line_two_columns_separate() -> None:
    boxes = [
        VisionTextBox(0.08, 0.80, 0.42, 0.83, "Left column entry."),
        VisionTextBox(0.58, 0.80, 0.92, 0.83, "Right column entry."),
    ]
    assert _observations_to_paragraphs(boxes) == [
        "Left column entry.",
        "Right column entry.",
    ]


def test_observations_to_paragraphs_merges_single_column_multiline_paragraphs() -> None:
    boxes = [
        VisionTextBox(0.10, 0.88, 0.90, 0.91, "First full-width line with a hyphen-"),
        VisionTextBox(0.10, 0.84, 0.88, 0.87, "ated word continuing across lines"),
        VisionTextBox(0.10, 0.80, 0.45, 0.83, "ending on a shorter line."),
        # Larger vertical gap starts second paragraph
        VisionTextBox(0.10, 0.70, 0.90, 0.73, "Second paragraph begins here"),
        VisionTextBox(0.10, 0.66, 0.85, 0.69, "and wraps onto a second line."),
    ]
    assert _observations_to_paragraphs(boxes) == [
        "First full-width line with a hyphen-ated word continuing across lines ending on a shorter line.",
        "Second paragraph begins here and wraps onto a second line.",
    ]


def test_vision_ocr_engine_mocked_pyobjc_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    state: dict[str, object] = {
        "handler_is_none": False,
        "perform_result": (True, None),
        "observations": [],
        "options_seen": None,
        "languages_seen": None,
    }

    class FakeCandidate:
        def __init__(self, text: str) -> None:
            self._text = text

        def string(self) -> str:
            return self._text

    class FakeObs:
        def __init__(
            self, text: str | None, x: float, y: float, w: float, h: float
        ) -> None:
            self._text = text
            self._rect = SimpleNamespace(
                origin=SimpleNamespace(x=x, y=y),
                size=SimpleNamespace(width=w, height=h),
            )

        def topCandidates_(self, _n: int):
            return [] if self._text is None else [FakeCandidate(self._text)]

        def boundingBox(self):
            return self._rect

    class FakeRequest:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setRecognitionLevel_(self, level) -> None:
            self.level = level

        def setUsesLanguageCorrection_(self, flag: bool) -> None:
            self.correction = flag

        def setRecognitionLanguages_(self, langs: list[str]) -> None:
            state["languages_seen"] = list(langs)

        def results(self):
            return state["observations"]

    class FakeHandler:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithData_options_(self, _data, options):
            state["options_seen"] = options
            return None if state["handler_is_none"] else self

        def performRequests_error_(self, _requests, _err):
            return state["perform_result"]

    native_options = object()
    fake_foundation = SimpleNamespace(
        NSDictionary=SimpleNamespace(dictionary=lambda: native_options),
        NSData=SimpleNamespace(dataWithBytes_length_=lambda b, n: (b, n)),
    )
    fake_vision = SimpleNamespace(
        VNImageRequestHandler=FakeHandler,
        VNRecognizeTextRequest=FakeRequest,
        VNRequestTextRecognitionLevelAccurate=1,
    )
    fake_objc = SimpleNamespace(autorelease_pool=nullcontext)

    monkeypatch.setattr(corpus_ocr, "is_macos_14_or_newer", lambda: True)
    monkeypatch.setitem(corpus_ocr.sys.modules, "Foundation", fake_foundation)
    monkeypatch.setitem(corpus_ocr.sys.modules, "Vision", fake_vision)
    monkeypatch.setitem(corpus_ocr.sys.modules, "objc", fake_objc)

    engine = corpus_ocr.VisionOCREngine(lang="eng")

    # Happy path including an empty-candidate observation
    state["observations"] = [
        FakeObs(None, 0.1, 0.9, 0.3, 0.03),
        FakeObs("Scanned heading", 0.1, 0.85, 0.8, 0.04),
        FakeObs("Body sentence.", 0.1, 0.70, 0.6, 0.03),
    ]
    assert engine.ocr_image(b"\x89PNG") == ["Scanned heading", "Body sentence."]
    assert state["options_seen"] is native_options
    assert state["languages_seen"] == ["en-US"]

    # Vision handler returning None -> CorpusOCRPageError
    state["handler_is_none"] = True
    with pytest.raises(CorpusOCRPageError, match="could not decode"):
        engine.ocr_image(b"not-a-png")
    state["handler_is_none"] = False

    # Vision performRequests returning (False, error) -> CorpusOCRPageError
    state["perform_result"] = (False, "NSError(-1)")
    with pytest.raises(CorpusOCRPageError, match="NSError"):
        engine.ocr_image(b"\x89PNG")
