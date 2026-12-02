"""Convert local Markdown, plain text, and PDFs to the JATS used by LitKit."""

from __future__ import annotations

import errno
import io
import logging
import math
import os
import re
import shutil
import tarfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Literal

import yaml
from lxml import etree
from markdown_it import MarkdownIt
from markdown_it.token import Token

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_SUFFIXES = _TEXT_SUFFIXES | {".pdf"}
_HEADER_KEYS = ("title", "abstract", "summary", "description")
_HEADER_FIELD = re.compile(r"^(?:" + "|".join(_HEADER_KEYS) + r")[ \t]*:", re.MULTILINE)
_FRONT_MATTER = re.compile(
    r"\A---[ \t]*\n(.*?)^(?:---|\.\.\.)[ \t]*(?:\n|$)", re.MULTILINE | re.DOTALL
)
_MARKDOWN = MarkdownIt("commonmark", {"html": False})

_ARCHIVE_MODES: dict[str, tuple[str, str]] = {
    "tar": ("w", ".tar"),
    "tar.gz": ("w:gz", ".tar.gz"),
    "tgz": ("w:gz", ".tgz"),
}
_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")
_BYTE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
}
# Two 512-byte zero blocks terminate every tar archive.
_TAR_EOF_BYTES = 1024
_COPY_BUFFER_BYTES = 1024 * 1024
_WIN_ERROR_NOT_SAME_DEVICE = 17
_MAX_INLINE_SUMMARY_ISSUES = 3
_FSYNC_UNSUPPORTED_ERRNOS = {
    code
    for name in ("EINVAL", "EROFS", "EOPNOTSUPP", "ENOTSUP")
    if (code := getattr(errno, name, None)) is not None
}


class CorpusFileError(ValueError):
    """Per-file conversion error carrying an actionable status and reason."""

    def __init__(
        self,
        status: Literal["skipped", "failed"],
        reason: str,
        detail: str | None = None,
    ) -> None:
        self.status: Literal["skipped", "failed"] = status
        self.reason = reason
        self.detail = detail or reason
        message = (
            f"{reason}: {detail}"
            if detail and reason.lower() not in detail.lower()
            else self.detail
        )
        super().__init__(message)


@dataclass(frozen=True)
class CorpusFileOutcome:
    """Outcome for a single source document during corpus import."""

    path: Path
    relative: Path
    status: Literal["imported", "skipped", "failed"]
    reason: str | None = None
    detail: str | None = None
    is_pdf: bool = False
    pdf_backend: str | None = None
    total_pages: int = 0
    ocrd_pages: int = 0
    ocr_engine: str | None = None
    skipped_ocr_pages: tuple[int, ...] = ()


@dataclass(frozen=True)
class _ConvertedDocument:
    """Internal conversion payload + per-document PDF/OCR metadata."""

    data: bytes
    mtime: float
    is_pdf: bool = False
    pdf_backend: str | None = None
    total_pages: int = 0
    ocrd_pages: int = 0
    ocr_engine: str | None = None
    skipped_ocr_pages: tuple[int, ...] = ()


@dataclass
class CorpusImportResult:
    """Structured result returned by :func:`import_corpus`."""

    imported: int
    skipped: int
    failed: int
    outputs: list[Path] = field(default_factory=list)
    manifest: Path | None = None
    outcomes: list[CorpusFileOutcome] = field(default_factory=list)
    rank: int = 0
    world_size: int = 1
    total_discovered: int = 0
    assigned: int = 0

    @property
    def pdf_imported(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "imported" and o.is_pdf)

    @property
    def pdf_docling(self) -> int:
        return sum(
            1
            for o in self.outcomes
            if o.status == "imported" and o.is_pdf and o.pdf_backend == "docling"
        )

    @property
    def pdf_grobid(self) -> int:
        return sum(
            1
            for o in self.outcomes
            if o.status == "imported" and o.is_pdf and o.pdf_backend == "grobid"
        )

    @property
    def pdf_with_ocr(self) -> int:
        return sum(
            1
            for o in self.outcomes
            if o.status == "imported"
            and o.is_pdf
            and o.pdf_backend not in {"docling", "grobid"}
            and o.ocrd_pages > 0
        )

    @property
    def pdf_digital(self) -> int:
        return (
            self.pdf_imported - self.pdf_with_ocr - self.pdf_docling - self.pdf_grobid
        )

    @property
    def ocrd_pages(self) -> int:
        return sum(o.ocrd_pages for o in self.outcomes if o.status == "imported")

    @property
    def ocr_engines_used(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    o.ocr_engine
                    for o in self.outcomes
                    if o.status == "imported" and o.ocr_engine
                }
            )
        )

    def format_summary(self, target: Path | None = None) -> str:
        """Build a concise, human-readable end-of-run summary."""
        doc_noun = "document" if self.imported == 1 else "documents"
        parts = [f"Imported {self.imported} {doc_noun}"]
        if self.world_size > 1:
            parts.append(f"(rank {self.rank}/{self.world_size})")

        if self.outputs:
            if (
                len(self.outputs) == 1
                and target is not None
                and target == self.outputs[0]
            ):
                parts.append(f"into {self.outputs[0]}")
            elif target is not None and (
                len(self.outputs) > 1 or target != self.outputs[0]
            ):
                shard_noun = "shard" if len(self.outputs) == 1 else "shards"
                parts.append(f"into {len(self.outputs)} {shard_noun} in {target}")
            elif len(self.outputs) == 1:
                parts.append(f"into {self.outputs[0]}")
            else:
                parts.append(f"into {len(self.outputs)} shards")

        details: list[str] = []
        if self.assigned == 0 and self.world_size > 1:
            details.append("0 assigned")

        if self.pdf_imported > 0:
            pdf_segments: list[str] = []
            fast_count = self.pdf_digital + self.pdf_with_ocr
            if fast_count > 0 or (self.pdf_docling == 0 and self.pdf_grobid == 0):
                fast_part = f"{self.pdf_digital} digital, {self.pdf_with_ocr} with OCR"
                if self.ocrd_pages > 0:
                    page_noun = "page" if self.ocrd_pages == 1 else "pages"
                    engines = self.ocr_engines_used
                    engine_suffix = f" via {', '.join(engines)}" if engines else ""
                    fast_part += f", {self.ocrd_pages} OCR {page_noun}{engine_suffix}"
                pdf_segments.append(fast_part)
            if self.pdf_docling > 0:
                pdf_segments.append(f"{self.pdf_docling} via docling")
            if self.pdf_grobid > 0:
                pdf_segments.append(f"{self.pdf_grobid} via grobid")
            pdf_part = ", ".join(pdf_segments)
            if self.pdf_imported < self.imported:
                pdf_part = f"PDFs: {pdf_part}"
            details.append(pdf_part)

        issues = [o for o in self.outcomes if o.status in {"skipped", "failed"}]
        if issues:
            if len(issues) <= _MAX_INLINE_SUMMARY_ISSUES:
                for status_label, count in (
                    ("skipped", self.skipped),
                    ("failed", self.failed),
                ):
                    if not count:
                        continue
                    items = [
                        f"{o.relative.as_posix()} [{o.reason or status_label}]"
                        for o in issues
                        if o.status == status_label
                    ]
                    details.append(f"{count} {status_label}: {', '.join(items)}")
            else:
                counts: list[str] = []
                if self.skipped:
                    counts.append(f"{self.skipped} skipped")
                if self.failed:
                    counts.append(f"{self.failed} failed")
                reason_counts = Counter(o.reason or o.status for o in issues)
                breakdown = ", ".join(
                    f"{n} {reason}" for reason, n in reason_counts.most_common()
                )
                details.append(f"{', '.join(counts)}: {breakdown}")

        if self.manifest is not None:
            details.append(f"manifest: {self.manifest}")

        summary = " ".join(parts)
        if details:
            summary += f" ({'; '.join(details)})"
        return summary


def parse_byte_size(value: str | int) -> int:
    """Parse a positive byte size such as ``1048576``, ``512M``, or ``1GiB``."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid byte size: {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("Byte size must be a positive integer")
        return value
    match = _BYTE_SIZE_RE.match(value)
    if not match:
        raise ValueError(
            f"Invalid byte size {value!r}; use an integer or suffix like 512M, 1G, or 256MB"
        )
    unit = match.group(2).lower()
    if unit not in _BYTE_UNITS:
        raise ValueError(
            f"Unknown byte size unit {match.group(2)!r}; use B, K/KB/KiB, M/MB/MiB, G/GB/GiB, or T/TB/TiB"
        )
    try:
        amount = float(match.group(1))
        scaled = amount * _BYTE_UNITS[unit]
        if not math.isfinite(scaled):
            raise OverflowError("byte size overflow")
        size = int(scaled)
    except OverflowError as exc:
        raise ValueError(f"Byte size is too large: {value!r}") from exc
    if size <= 0:
        raise ValueError("Byte size must be greater than zero")
    return size


def resolve_slurm_array(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    """Derive 0-based ``(rank, world_size)`` from SLURM job-array environment variables."""
    source = os.environ if env is None else env
    raw_id = source.get("SLURM_ARRAY_TASK_ID")
    raw_count = source.get("SLURM_ARRAY_TASK_COUNT")
    if not raw_id or not raw_count:
        missing = [
            name
            for name, val in (
                ("SLURM_ARRAY_TASK_ID", raw_id),
                ("SLURM_ARRAY_TASK_COUNT", raw_count),
            )
            if not val
        ]
        raise ValueError(
            f"--slurm-array requires {', '.join(missing)} to be set in the environment"
        )
    try:
        task_id = int(raw_id)
        task_count = int(raw_count)
    except ValueError as exc:
        raise ValueError(
            f"Invalid SLURM array environment values: "
            f"SLURM_ARRAY_TASK_ID={raw_id!r}, SLURM_ARRAY_TASK_COUNT={raw_count!r}"
        ) from exc

    raw_min = source.get("SLURM_ARRAY_TASK_MIN")
    raw_step = source.get("SLURM_ARRAY_TASK_STEP")
    try:
        task_min = int(raw_min) if raw_min else 0
        task_step = int(raw_step) if raw_step else 1
    except ValueError as exc:
        raise ValueError(
            f"Invalid SLURM array bounds: "
            f"SLURM_ARRAY_TASK_MIN={raw_min!r}, SLURM_ARRAY_TASK_STEP={raw_step!r}"
        ) from exc

    if task_count < 1:
        raise ValueError(f"SLURM_ARRAY_TASK_COUNT must be >= 1 (got {task_count})")
    if task_step < 1:
        raise ValueError(f"SLURM_ARRAY_TASK_STEP must be >= 1 (got {task_step})")
    offset = task_id - task_min
    if offset < 0 or offset % task_step != 0:
        raise ValueError(
            f"SLURM_ARRAY_TASK_ID={task_id} does not align with "
            f"SLURM_ARRAY_TASK_MIN={task_min} and SLURM_ARRAY_TASK_STEP={task_step}"
        )
    rank = offset // task_step
    if not 0 <= rank < task_count:
        raise ValueError(
            f"Derived SLURM rank {rank} is outside [0, {task_count}); "
            "use a contiguous --array specification or pass --rank/--world-size explicitly"
        )
    return rank, task_count


def resolve_staging_dir(
    tmp_dir: Path | None,
    fallback: Path,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Choose the local staging directory: explicit ``tmp_dir`` > ``LOCAL_SSD`` > ``TMPDIR`` > ``fallback``."""
    source = os.environ if env is None else env
    chosen: Path | None = tmp_dir
    if chosen is None:
        for var in ("LOCAL_SSD", "TMPDIR"):
            raw = source.get(var, "").strip()
            if raw:
                chosen = Path(raw)
                break
    if chosen is None:
        chosen = fallback
    if chosen.exists() and not chosen.is_dir():
        raise ValueError(f"Staging path is not a directory: {chosen}")
    chosen.mkdir(parents=True, exist_ok=True)
    return chosen


def _is_cross_device_error(exc: OSError) -> bool:
    return (
        exc.errno == errno.EXDEV
        or getattr(exc, "winerror", None) == _WIN_ERROR_NOT_SAME_DEVICE
    )


def _publish_file(staged: Path, destination: Path) -> None:
    """Atomically move ``staged`` to ``destination``, handling cross-filesystem copies safely."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(staged, destination)
        return
    except OSError as exc:
        if not _is_cross_device_error(exc):
            raise

    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as dst:
            tmp_path = Path(dst.name)
            with staged.open("rb") as src:
                shutil.copyfileobj(src, dst, length=_COPY_BUFFER_BYTES)
            dst.flush()
            try:
                os.fsync(dst.fileno())
            except OSError as sync_exc:
                if sync_exc.errno not in _FSYNC_UNSUPPORTED_ERRNOS:
                    raise
        shutil.copymode(staged, tmp_path)
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    staged.unlink(missing_ok=True)


def _archive_mode_for_format(fmt: str) -> tuple[str, str]:
    normalized = fmt.lower().lstrip(".")
    if normalized not in _ARCHIVE_MODES:
        raise ValueError(
            f"Unsupported archive format {fmt!r}; expected 'tar', 'tar.gz', or 'tgz'"
        )
    return _ARCHIVE_MODES[normalized]


def _archive_mode_for_output(output: Path) -> tuple[str, str] | None:
    name = output.name.lower()
    if name.endswith(".tar.gz"):
        return _ARCHIVE_MODES["tar.gz"]
    if name.endswith(".tgz"):
        return _ARCHIVE_MODES["tgz"]
    if name.endswith(".tar"):
        return _ARCHIVE_MODES["tar"]
    return None


def _shard_filename(
    prefix: str, shard_index: int, ext: str, *, rank: int, world_size: int
) -> str:
    if world_size > 1:
        rank_width = max(4, len(str(world_size - 1)))
        return f"{prefix}-rank{rank:0{rank_width}d}-shard{shard_index:05d}{ext}"
    return f"{prefix}-{shard_index:05d}{ext}"


def _shard_name_pattern(
    prefix: str, ext: str, *, rank: int, world_size: int
) -> re.Pattern[str]:
    if world_size > 1:
        rank_width = max(4, len(str(world_size - 1)))
        pattern = rf"^{re.escape(prefix)}-rank{rank:0{rank_width}d}-shard\d{{5,}}{re.escape(ext)}$"
    else:
        pattern = rf"^{re.escape(prefix)}-\d{{5,}}{re.escape(ext)}$"
    return re.compile(pattern, re.IGNORECASE)


def _write_manifest(
    manifest_path: Path, shards: Sequence[Path], staging_dir: Path
) -> Path:
    manifest_resolved = manifest_path.resolve()
    manifest_dir = manifest_resolved.parent
    shard_resolved_paths = [shard.resolve() for shard in shards]
    if manifest_resolved in shard_resolved_paths:
        raise ValueError(
            f"--manifest path {manifest_path} collides with an output archive"
        )
    lines: list[str] = []
    for shard_resolved in shard_resolved_paths:
        if shard_resolved.is_relative_to(manifest_dir):
            lines.append(shard_resolved.relative_to(manifest_dir).as_posix())
        else:
            lines.append(shard_resolved.as_posix())
    payload = ("\n".join(lines) + "\n") if lines else ""
    staged_manifest = staging_dir / f"manifest-{os.getpid()}.txt"
    staged_manifest.write_bytes(payload.encode("utf-8"))
    _publish_file(staged_manifest, manifest_path)
    return manifest_path


def _tar_member_bytes(member: tarfile.TarInfo, payload_size: int) -> int:
    header_bytes = len(member.tobuf(tarfile.PAX_FORMAT))
    padded_payload = ((payload_size + 511) // 512) * 512
    return header_bytes + padded_payload


def _build_tar_member(relative: Path, data: bytes, mtime: float) -> tarfile.TarInfo:
    member = tarfile.TarInfo(relative.as_posix() + ".xml")
    member.size = len(data)
    # The tar header stores seconds. LitKit also compares the fraction.
    member.mtime = int(mtime)
    member.pax_headers = {"mtime": str(mtime)}
    return member


def _read_header(text: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    # BaseLoader keeps scalar values as written (including dates and numbers).
    try:
        fields = yaml.load(match[1], Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        # Two thematic breaks can surround ordinary Markdown or plain text.
        if _HEADER_FIELD.search(match[1]):
            raise CorpusFileError(
                "failed",
                "invalid YAML front matter",
                f"Invalid YAML front matter: {exc}",
            ) from exc
        return {}, text
    if not isinstance(fields, dict) or not any(key in fields for key in _HEADER_KEYS):
        return {}, text
    header = {}
    for key in _HEADER_KEYS:
        if key in fields:
            if not isinstance(fields[key], str):
                raise CorpusFileError(
                    "failed",
                    "invalid YAML front matter",
                    f"Expected text for {key!r} in YAML front matter",
                )
            header[key] = fields[key].strip()
    return header, text[match.end() :]


def _inline_text(tokens: Sequence[Token]) -> str:
    parts = []
    for token in tokens:
        if token.children:
            parts.append(_inline_text(token.children))
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append("\n")
        else:
            parts.append(token.content)
    return "".join(parts)


def _markdown_blocks(text: str) -> Iterator[tuple[int, str]]:
    """Yield heading levels and body paragraphs in source order (level zero is body)."""
    level = 0
    for token in _MARKDOWN.parse(text):
        if token.type == "heading_open" and token.level == 0:
            level = int(token.tag[1:])
        elif token.type == "inline":
            yield level, _inline_text(token.children or [])
            level = 0
        elif token.type in {"fence", "code_block"}:
            yield 0, token.content.rstrip("\n")


def document_to_jats(text: str, source: Path) -> bytes:
    """Convert one document. The corpus-relative source path identifies it in JATS."""
    suffix = source.suffix.lower()
    if suffix not in _TEXT_SUFFIXES:
        raise CorpusFileError(
            "failed",
            "unsupported file type",
            "Expected a .md, .markdown, or .txt document",
        )
    if "\x00" in text:
        raise CorpusFileError(
            "failed",
            "binary or NUL bytes",
            "Expected UTF-8 text without NUL characters",
        )
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    header, text = _read_header(text)
    if suffix == ".txt":
        blocks = [(0, p.strip()) for p in re.split(r"\n\s*\n", text)]
    else:
        blocks = list(_markdown_blocks(text))

    paragraphs = [value for level, value in blocks if not level and value.strip()]
    if not paragraphs:
        raise CorpusFileError("skipped", "no body text", "Document has no body text")
    first_heading = next(
        (value for level, value in blocks if level and value.strip()), ""
    )
    title = header.get("title") or first_heading or source.stem
    summary = (
        header.get("abstract") or header.get("summary") or header.get("description")
    )

    body = etree.Element("body")
    sections = [(0, body)]
    for index, (level, value) in enumerate(blocks):
        if not value.strip():
            continue
        if level:
            if index == 0 and value == title:
                continue
            while sections[-1][0] >= level:
                sections.pop()
            section = etree.SubElement(sections[-1][1], "sec")
            etree.SubElement(section, "title").text = value
            sections.append((level, section))
        else:
            etree.SubElement(sections[-1][1], "p").text = value

    return _serialize_jats(source, title, summary, paragraphs, body)


def _serialize_jats(
    source: Path, title: str, summary: str | None, lead: list[str], body: etree._Element
) -> bytes:
    article = etree.Element("article")
    meta = etree.SubElement(etree.SubElement(article, "front"), "article-meta")
    etree.SubElement(
        meta,
        "article-id",
        {"pub-id-type": "publisher-id", "specific-use": "corpus-source"},
    ).text = source.as_posix()
    titles = etree.SubElement(meta, "title-group")
    etree.SubElement(titles, "article-title").text = title
    abstract = etree.SubElement(meta, "abstract")
    if not summary:
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(lead), maxsplit=3)
        summary = " ".join(" ".join(sentences[:3]).split()[:100])
        abstract.set("abstract-type", "excerpt")
    etree.SubElement(abstract, "p").text = summary
    article.append(body)
    return etree.tostring(
        article, encoding="UTF-8", xml_declaration=True, pretty_print=True
    )


def _convert_document(
    path: Path,
    relative: Path,
    *,
    pdf_backend: Literal["fast", "docling", "grobid"] = "fast",
    docling_converter_resolver: Callable[[], object] | None = None,
    grobid_client: object | None = None,
    grobid_xslt: Path | None = None,
    ocr_mode: Literal["auto", "force", "off"] = "auto",
    ocr_engine_choice: Literal["auto", "vision", "tesseract", "off"] = "auto",
    ocr_engine_resolver: Callable[[], object | None] | None = None,
    ocr_dpi: int | None = None,
    ocr_lang: str = "eng",
) -> _ConvertedDocument:
    """Read and convert one document into JATS XML with PDF/OCR metadata."""
    try:
        mtime = path.stat().st_mtime
        if path.suffix.lower() == ".pdf":
            if pdf_backend == "docling":
                from .corpus_docling import (
                    DEFAULT_DOCLING_DPI,
                    extract_pdf_with_docling,
                )

                converter = (
                    docling_converter_resolver()
                    if docling_converter_resolver is not None
                    else None
                )
                docling_res = extract_pdf_with_docling(
                    path,
                    relative,
                    converter=converter,  # type: ignore[arg-type]
                    dpi=DEFAULT_DOCLING_DPI if ocr_dpi is None else ocr_dpi,
                )
                return _ConvertedDocument(
                    data=docling_res.jats_bytes,
                    mtime=mtime,
                    is_pdf=True,
                    pdf_backend="docling",
                    total_pages=docling_res.total_pages,
                )

            if pdf_backend == "grobid":
                from .grobid import GROBIDClient, get_default_xslt_path

                client = (
                    grobid_client
                    if isinstance(grobid_client, GROBIDClient)
                    else GROBIDClient()
                )
                xslt = grobid_xslt or get_default_xslt_path()
                tei_xml = client.process_pdf(
                    path.read_bytes(), full_text=True, ocr=False
                )
                if not tei_xml:
                    raise CorpusFileError(
                        "failed",
                        "GROBID conversion failed",
                        f"GROBID returned no TEI XML for {path.name}",
                    )
                jats_xml = client.tei_to_jats(
                    tei_xml, xslt, corpus_source=relative.as_posix()
                )
                if not jats_xml:
                    raise CorpusFileError(
                        "failed",
                        "GROBID conversion failed",
                        f"TEI to JATS conversion failed for {path.name}",
                    )
                from .pmc import JATSValidator, ValidationStatus

                validation = JATSValidator().validate(jats_xml)
                if validation.status == ValidationStatus.INVALID:
                    raise CorpusFileError(
                        "failed",
                        "GROBID conversion failed",
                        f"GROBID produced invalid JATS XML for {path.name}",
                    )
                if validation.status == ValidationStatus.INCOMPLETE:
                    raise CorpusFileError(
                        "skipped",
                        "no extractable text",
                        f"GROBID extracted no usable text from {path.name}",
                    )
                return _ConvertedDocument(
                    data=jats_xml.encode("utf-8"),
                    mtime=mtime,
                    is_pdf=True,
                    pdf_backend="grobid",
                )

            from .corpus_ocr import DEFAULT_OCR_DPI
            from .corpus_pdf import extract_pdf, summary_for_pdf

            extraction = extract_pdf(
                path,
                ocr=ocr_mode,
                ocr_engine=ocr_engine_choice,
                engine_resolver=ocr_engine_resolver,  # type: ignore[arg-type]
                dpi=DEFAULT_OCR_DPI if ocr_dpi is None else ocr_dpi,
                lang=ocr_lang,
            )
            summary, lead = summary_for_pdf(extraction.title, extraction.pages)
            body = etree.Element("body")
            for number, paragraphs in enumerate(extraction.pages, start=1):
                section = etree.SubElement(
                    body, "sec", {"sec-type": "page", "id": f"page-{number}"}
                )
                etree.SubElement(section, "label").text = str(number)
                for paragraph in paragraphs:
                    etree.SubElement(section, "p").text = " ".join(paragraph.split())
            data = _serialize_jats(relative, extraction.title, summary, lead, body)
            return _ConvertedDocument(
                data=data,
                mtime=mtime,
                is_pdf=True,
                pdf_backend="fast",
                total_pages=extraction.total_pages,
                ocrd_pages=extraction.ocrd_pages,
                ocr_engine=extraction.ocr_engine,
                skipped_ocr_pages=extraction.skipped_ocr_pages,
            )
        return _ConvertedDocument(
            data=document_to_jats(path.read_text(encoding="utf-8"), relative),
            mtime=mtime,
        )
    except CorpusFileError:
        raise
    except UnicodeDecodeError as exc:
        raise CorpusFileError("failed", "invalid UTF-8", str(exc)) from exc
    except OSError as exc:
        raise CorpusFileError("failed", "unreadable file", str(exc)) from exc
    except ValueError as exc:
        raise CorpusFileError("failed", "invalid document", str(exc)) from exc


def _source_files(root: Path) -> Iterator[Path]:
    def report_error(error: OSError) -> None:
        raise error

    for directory, _, names in root.walk(on_error=report_error):
        for name in names:
            path = directory / name
            if path.suffix.lower() not in _SUFFIXES:
                continue
            try:
                if S_ISREG(path.stat().st_mode):
                    yield path
            except OSError:
                # Yield unreadable files/dangling symlinks so per-file fault
                # tolerance records them (or --strict fails on them).
                yield path


def _validate_shard_prefix(prefix: str) -> None:
    if (
        not prefix
        or "/" in prefix
        or "\\" in prefix
        or prefix in {".", ".."}
        or Path(prefix).name != prefix
    ):
        raise ValueError(
            f"Invalid shard prefix {prefix!r}; use a plain filename prefix without path separators"
        )


def _resolve_rank_params(
    rank: int | None, world_size: int | None, slurm_array: bool
) -> tuple[int, int]:
    if slurm_array:
        if rank is not None or world_size is not None:
            raise ValueError("Cannot combine --slurm-array with --rank or --world-size")
        return resolve_slurm_array()
    if rank is None and world_size is None:
        return 0, 1
    if rank is None or world_size is None:
        raise ValueError("--rank and --world-size must be provided together")
    if world_size < 1:
        raise ValueError(f"--world-size must be >= 1 (got {world_size})")
    if not 0 <= rank < world_size:
        raise ValueError(f"--rank must be between 0 and {world_size - 1} (got {rank})")
    return rank, world_size


def _iter_converted_members(
    assigned_files: Sequence[Path],
    root: Path,
    *,
    fail_fast: bool,
    outcomes: list[CorpusFileOutcome],
    on_outcome: Callable[[CorpusFileOutcome], None] | None,
    pdf_backend: Literal["fast", "docling", "grobid"] = "fast",
    docling_converter_resolver: Callable[[], object] | None = None,
    grobid_client: object | None = None,
    grobid_xslt: Path | None = None,
    ocr_mode: Literal["auto", "force", "off"] = "auto",
    ocr_engine_choice: Literal["auto", "vision", "tesseract", "off"] = "auto",
    ocr_engine_resolver: Callable[[], object | None] | None = None,
    ocr_dpi: int | None = None,
    ocr_lang: str = "eng",
) -> Iterator[tuple[tarfile.TarInfo, bytes]]:
    """Convert assigned files, recording outcomes and yielding ``(TarInfo, xml_bytes)``."""
    for path in assigned_files:
        relative = path.relative_to(root)
        is_pdf = path.suffix.lower() == ".pdf"
        try:
            converted = _convert_document(
                path,
                relative,
                pdf_backend=pdf_backend,
                docling_converter_resolver=docling_converter_resolver,
                grobid_client=grobid_client,
                grobid_xslt=grobid_xslt,
                ocr_mode=ocr_mode,
                ocr_engine_choice=ocr_engine_choice,
                ocr_engine_resolver=ocr_engine_resolver,
                ocr_dpi=ocr_dpi,
                ocr_lang=ocr_lang,
            )
        except CorpusFileError as exc:
            if fail_fast:
                raise CorpusFileError(
                    exc.status, exc.reason, f"{path}: {exc.detail}"
                ) from exc
            outcome = CorpusFileOutcome(
                path=path,
                relative=relative,
                status=exc.status,
                reason=exc.reason,
                detail=exc.detail,
                is_pdf=is_pdf,
                pdf_backend=pdf_backend if is_pdf else None,
            )
            outcomes.append(outcome)
            if exc.status == "skipped":
                logger.warning(
                    "Skipping %s (%s): %s",
                    relative.as_posix(),
                    exc.reason,
                    exc.detail,
                )
            else:
                logger.warning(
                    "Failed to import %s (%s): %s",
                    relative.as_posix(),
                    exc.reason,
                    exc.detail,
                )
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        outcome = CorpusFileOutcome(
            path=path,
            relative=relative,
            status="imported",
            is_pdf=converted.is_pdf,
            pdf_backend=converted.pdf_backend,
            total_pages=converted.total_pages,
            ocrd_pages=converted.ocrd_pages,
            ocr_engine=converted.ocr_engine,
            skipped_ocr_pages=converted.skipped_ocr_pages,
        )
        outcomes.append(outcome)
        if on_outcome is not None:
            on_outcome(outcome)
        yield (
            _build_tar_member(relative, converted.data, converted.mtime),
            converted.data,
        )


def import_corpus(
    source: Path,
    output: Path | None = None,
    *,
    out_dir: Path | None = None,
    archive_format: str | None = None,
    shard_size: int | None = None,
    shard_bytes: int | None = None,
    shard_prefix: str = "corpus",
    manifest: Path | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    slurm_array: bool = False,
    tmp_dir: Path | None = None,
    strict: bool = False,
    pdf_backend: str = "auto",
    docling_model: str | None = None,
    docling_revision: str | None = None,
    docling_device: str | None = None,
    docling_runtime: str | None = None,
    grobid_url: str | None = None,
    xslt_path: Path | None = None,
    ocr: str = "auto",
    ocr_engine: str = "auto",
    ocr_lang: str = "eng",
    ocr_dpi: int | None = None,
    tesseract_cmd: str | Path | None = None,
    tessdata_dir: str | Path | None = None,
    on_outcome: Callable[[CorpusFileOutcome], None] | None = None,
) -> CorpusImportResult:
    """Import local Markdown, text, and PDF documents into JATS XML or tar shard(s).

    Supports fault-tolerant directory imports (skipping/logging corrupt, encrypted,
    or unreadable files unless ``strict=True``), pluggable PDF backends
    (``fast`` + per-page OCR, ``docling`` IBM Granite-Docling, or ``grobid``),
    uncompressed ``.tar`` and compressed ``.tar.gz``/``.tgz`` archives,
    deterministic sharding (``out_dir`` + ``shard_size``/``shard_bytes`` +
    optional ``manifest``), SLURM-array / rank partitioning, and node-local
    staging via ``tmp_dir`` / ``LOCAL_SSD`` / ``TMPDIR``.
    """
    from .corpus_docling import (
        normalize_docling_device,
        normalize_docling_runtime,
        normalize_pdf_backend,
        resolve_cached_docling_for_auto,
        resolve_docling_backend,
    )
    from .corpus_ocr import (
        DEFAULT_OCR_DPI,
        normalize_ocr_options,
        resolve_ocr_engine,
    )

    if (output is None) == (out_dir is None):
        raise ValueError("Specify exactly one of --out or --out-dir")

    requested_pdf_backend = normalize_pdf_backend(pdf_backend)
    normalized_docling_runtime = normalize_docling_runtime(docling_runtime)
    normalized_docling_device = normalize_docling_device(docling_device)
    ocr_mode, ocr_engine_choice = normalize_ocr_options(ocr, ocr_engine)
    effective_ocr_dpi = DEFAULT_OCR_DPI if ocr_dpi is None else ocr_dpi
    if effective_ocr_dpi < 36:
        raise ValueError(f"OCR DPI must be >= 36 (got {effective_ocr_dpi})")

    resolved_rank, resolved_world_size = _resolve_rank_params(
        rank, world_size, slurm_array
    )

    if shard_size is not None and shard_size < 1:
        raise ValueError(f"--shard-size must be >= 1 (got {shard_size})")
    if shard_bytes is not None and shard_bytes < 1:
        raise ValueError(f"--shard-bytes must be >= 1 (got {shard_bytes})")

    single_xml = False
    tar_mode = "w"
    tar_ext = ".tar"

    if output is not None:
        if shard_size is not None or shard_bytes is not None:
            raise ValueError("--shard-size and --shard-bytes require --out-dir")
        single_xml = output.suffix.lower() == ".xml"
        if single_xml:
            if archive_format is not None:
                raise ValueError("--format cannot be used with single .xml output")
            if manifest is not None:
                raise ValueError("--manifest cannot be used with single .xml output")
            if resolved_world_size > 1:
                raise ValueError(
                    "Rank partitioning cannot be used with single .xml output"
                )
        else:
            inferred = _archive_mode_for_output(output)
            if inferred is None:
                raise ValueError(
                    "Use .tar, .tar.gz, or .tgz for a corpus, or .xml for a single document"
                )
            if archive_format is not None:
                requested = _archive_mode_for_format(archive_format)
                if requested != inferred:
                    raise ValueError(
                        f"--format {archive_format!r} does not match output extension {output.name!r}"
                    )
            if manifest is not None and manifest.resolve() == output.resolve():
                raise ValueError(
                    f"--manifest path {manifest} collides with output archive {output}"
                )
            tar_mode, tar_ext = inferred
    else:
        assert out_dir is not None
        _validate_shard_prefix(shard_prefix)
        tar_mode, tar_ext = _archive_mode_for_format(archive_format or "tar")
        if manifest is not None:
            manifest_resolved = manifest.resolve()
            shard_pattern = _shard_name_pattern(
                shard_prefix,
                tar_ext,
                rank=resolved_rank,
                world_size=resolved_world_size,
            )
            if manifest_resolved.parent == out_dir.resolve() and shard_pattern.match(
                manifest_resolved.name
            ):
                raise ValueError(
                    f"--manifest path {manifest} collides with shard naming in {out_dir}"
                )

    if not source.exists():
        raise ValueError(f"Input path does not exist: {source}")

    source_is_dir = source.is_dir()
    if source_is_dir:
        if single_xml:
            raise ValueError("XML output requires a single input file")
        root = source
        all_files = sorted(
            _source_files(source),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        if not all_files:
            raise ValueError(f"No Markdown, TXT, or PDF documents found in {source}")
    else:
        if source.suffix.lower() not in _SUFFIXES:
            raise ValueError(f"Expected a Markdown, TXT, or PDF document: {source}")
        root = source.parent
        all_files = [source]

    assigned_files = all_files[resolved_rank::resolved_world_size]
    has_assigned_pdfs = any(p.suffix.lower() == ".pdf" for p in assigned_files)

    auto_docling_target: tuple[Literal["mlx", "transformers"], Path] | None = None
    effective_pdf_backend: Literal["fast", "docling", "grobid"]
    if requested_pdf_backend == "auto":
        # Honor explicit OCR flags/config by keeping auto on the fast+OCR backend.
        explicit_ocr_requested = ocr_mode != "auto" or ocr_engine_choice != "auto"
        if has_assigned_pdfs and not explicit_ocr_requested:
            auto_docling_target = resolve_cached_docling_for_auto(
                model_id=docling_model,
                revision=docling_revision,
                device=normalized_docling_device,
                runtime=normalized_docling_runtime,
            )
        effective_pdf_backend = "docling" if auto_docling_target is not None else "fast"
    else:
        effective_pdf_backend = requested_pdf_backend

    docling_converter_loaded = False
    cached_docling_converter: object | None = None

    def get_docling_converter() -> object:
        nonlocal docling_converter_loaded, cached_docling_converter
        if not docling_converter_loaded:
            if auto_docling_target is not None:
                auto_runtime, auto_snapshot = auto_docling_target
                cached_docling_converter = resolve_docling_backend(
                    model_id=str(auto_snapshot),
                    device=normalized_docling_device,
                    runtime=auto_runtime,
                    local_files_only=True,
                )
            else:
                cached_docling_converter = resolve_docling_backend(
                    model_id=docling_model,
                    revision=docling_revision,
                    device=normalized_docling_device,
                    runtime=normalized_docling_runtime,
                )
            docling_converter_loaded = True
        assert cached_docling_converter is not None
        return cached_docling_converter

    grobid_client: object | None = None
    resolved_grobid_xslt: Path | None = None
    if has_assigned_pdfs:
        if effective_pdf_backend == "docling":
            # Fail fast upfront if Granite-Docling runtime or offline snapshot is missing.
            get_docling_converter()
        elif effective_pdf_backend == "grobid":
            from .grobid import GROBIDClient, get_default_xslt_path

            client = GROBIDClient(grobid_url)
            if not client.is_available():
                raise ValueError(
                    f"GROBID server is not reachable at {client.url}. "
                    "Start GROBID or pass --pdf-backend fast or --pdf-backend docling."
                )
            grobid_client = client
            resolved_grobid_xslt = xslt_path or get_default_xslt_path()

    ocr_engine_resolved = False
    cached_ocr_engine: object | None = None

    def get_ocr_engine() -> object | None:
        nonlocal ocr_engine_resolved, cached_ocr_engine
        if not ocr_engine_resolved:
            cached_ocr_engine = resolve_ocr_engine(
                ocr_engine_choice,
                require_available=(ocr_mode == "force"),
                lang=ocr_lang,
                dpi=effective_ocr_dpi,
                tesseract_cmd=tesseract_cmd,
                tessdata_dir=tessdata_dir,
            )
            ocr_engine_resolved = True
        return cached_ocr_engine

    # In force mode with the fast backend, fail fast upfront when there are PDFs
    # to OCR rather than discovering a missing backend partway through staging shards.
    if effective_pdf_backend == "fast" and ocr_mode == "force" and has_assigned_pdfs:
        get_ocr_engine()

    ocr_engine_resolver: Callable[[], object | None] | None = (
        get_ocr_engine
        if (effective_pdf_backend == "fast" and ocr_mode != "off")
        else None
    )
    docling_converter_resolver: Callable[[], object] | None = (
        get_docling_converter if effective_pdf_backend == "docling" else None
    )

    # Single-file input without multi-rank partitioning should always fail fast on error.
    fail_fast = strict or (not source_is_dir and resolved_world_size == 1)

    target_dir = output.parent if output is not None else out_dir
    assert target_dir is not None
    target_dir.mkdir(parents=True, exist_ok=True)
    staging_root = resolve_staging_dir(tmp_dir, target_dir)

    outcomes: list[CorpusFileOutcome] = []
    published_outputs: list[Path] = []

    with TemporaryDirectory(
        prefix="text-fetch-corpus-", dir=staging_root
    ) as staging_str:
        staging_dir = Path(staging_str)

        if single_xml:
            assert output is not None
            relative = Path(source.name)
            try:
                converted = _convert_document(
                    source,
                    relative,
                    pdf_backend=effective_pdf_backend,
                    docling_converter_resolver=docling_converter_resolver,
                    grobid_client=grobid_client,
                    grobid_xslt=resolved_grobid_xslt,
                    ocr_mode=ocr_mode,
                    ocr_engine_choice=ocr_engine_choice,
                    ocr_engine_resolver=ocr_engine_resolver,
                    ocr_dpi=effective_ocr_dpi,
                    ocr_lang=ocr_lang,
                )
            except CorpusFileError as exc:
                raise CorpusFileError(
                    exc.status, exc.reason, f"{source}: {exc.detail}"
                ) from exc
            staged = staging_dir / output.name
            staged.write_bytes(converted.data)
            _publish_file(staged, output)
            published_outputs.append(output)
            outcome = CorpusFileOutcome(
                path=source,
                relative=relative,
                status="imported",
                is_pdf=converted.is_pdf,
                pdf_backend=converted.pdf_backend,
                total_pages=converted.total_pages,
                ocrd_pages=converted.ocrd_pages,
                ocr_engine=converted.ocr_engine,
                skipped_ocr_pages=converted.skipped_ocr_pages,
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            return CorpusImportResult(
                imported=1,
                skipped=0,
                failed=0,
                outputs=published_outputs,
                manifest=None,
                outcomes=outcomes,
                rank=resolved_rank,
                world_size=resolved_world_size,
                total_discovered=1,
                assigned=1,
            )

        if output is not None:
            # Single archive mode (--out)
            if not assigned_files:
                written_manifest = (
                    _write_manifest(manifest, [], staging_dir)
                    if manifest is not None
                    else None
                )
                return CorpusImportResult(
                    imported=0,
                    skipped=0,
                    failed=0,
                    outputs=[],
                    manifest=written_manifest,
                    outcomes=[],
                    rank=resolved_rank,
                    world_size=resolved_world_size,
                    total_discovered=len(all_files),
                    assigned=0,
                )

            staged = staging_dir / output.name
            imported_count = 0
            with tarfile.open(staged, tar_mode) as archive:  # type: ignore[call-overload]
                for member, data in _iter_converted_members(
                    assigned_files,
                    root,
                    fail_fast=fail_fast,
                    outcomes=outcomes,
                    on_outcome=on_outcome,
                    pdf_backend=effective_pdf_backend,
                    docling_converter_resolver=docling_converter_resolver,
                    grobid_client=grobid_client,
                    grobid_xslt=resolved_grobid_xslt,
                    ocr_mode=ocr_mode,
                    ocr_engine_choice=ocr_engine_choice,
                    ocr_engine_resolver=ocr_engine_resolver,
                    ocr_dpi=effective_ocr_dpi,
                    ocr_lang=ocr_lang,
                ):
                    archive.addfile(member, io.BytesIO(data))
                    imported_count += 1

            skipped_count = sum(1 for o in outcomes if o.status == "skipped")
            failed_count = sum(1 for o in outcomes if o.status == "failed")
            if imported_count == 0:
                if resolved_world_size == 1:
                    first = outcomes[0]
                    raise ValueError(
                        f"No documents could be imported ({skipped_count} skipped, "
                        f"{failed_count} failed; first error: {first.path}: {first.detail})"
                    )
                written_manifest = (
                    _write_manifest(manifest, [], staging_dir)
                    if manifest is not None
                    else None
                )
                return CorpusImportResult(
                    imported=0,
                    skipped=skipped_count,
                    failed=failed_count,
                    outputs=[],
                    manifest=written_manifest,
                    outcomes=outcomes,
                    rank=resolved_rank,
                    world_size=resolved_world_size,
                    total_discovered=len(all_files),
                    assigned=len(assigned_files),
                )

            _publish_file(staged, output)
            published_outputs.append(output)
            written_manifest = (
                _write_manifest(manifest, published_outputs, staging_dir)
                if manifest is not None
                else None
            )
            return CorpusImportResult(
                imported=imported_count,
                skipped=skipped_count,
                failed=failed_count,
                outputs=published_outputs,
                manifest=written_manifest,
                outcomes=outcomes,
                rank=resolved_rank,
                world_size=resolved_world_size,
                total_discovered=len(all_files),
                assigned=len(assigned_files),
            )

        # Sharded directory mode (--out-dir)
        assert out_dir is not None
        shard_index = 0
        current_stack: ExitStack | None = None
        current_archive: tarfile.TarFile | None = None
        current_staged: Path | None = None
        current_final: Path | None = None
        current_docs = 0
        current_bytes = _TAR_EOF_BYTES
        imported_count = 0
        deferred_shards: list[tuple[Path, Path]] = []

        def open_next_shard() -> None:
            nonlocal shard_index, current_stack, current_archive, current_staged
            nonlocal current_final, current_docs, current_bytes
            filename = _shard_filename(
                shard_prefix,
                shard_index,
                tar_ext,
                rank=resolved_rank,
                world_size=resolved_world_size,
            )
            shard_index += 1
            current_staged = staging_dir / filename
            current_final = out_dir / filename
            stack = ExitStack()
            try:
                archive = stack.enter_context(
                    tarfile.open(current_staged, tar_mode)  # type: ignore[call-overload]  # noqa: SIM115
                )
            except BaseException:
                stack.close()
                raise
            current_stack = stack
            current_archive = archive
            current_docs = 0
            current_bytes = _TAR_EOF_BYTES

        def close_current_shard() -> None:
            nonlocal current_stack, current_archive, current_staged, current_final
            if current_stack is None:
                return
            assert current_staged is not None and current_final is not None
            current_stack.close()
            current_stack = None
            current_archive = None
            if fail_fast:
                deferred_shards.append((current_staged, current_final))
            else:
                _publish_file(current_staged, current_final)
                published_outputs.append(current_final)
            current_staged = None
            current_final = None

        try:
            for member, data in _iter_converted_members(
                assigned_files,
                root,
                fail_fast=fail_fast,
                outcomes=outcomes,
                on_outcome=on_outcome,
                pdf_backend=effective_pdf_backend,
                docling_converter_resolver=docling_converter_resolver,
                grobid_client=grobid_client,
                grobid_xslt=resolved_grobid_xslt,
                ocr_mode=ocr_mode,
                ocr_engine_choice=ocr_engine_choice,
                ocr_engine_resolver=ocr_engine_resolver,
                ocr_dpi=effective_ocr_dpi,
                ocr_lang=ocr_lang,
            ):
                member_bytes = _tar_member_bytes(member, len(data))
                should_roll = (
                    current_archive is not None
                    and current_docs > 0
                    and (
                        (shard_size is not None and current_docs >= shard_size)
                        or (
                            shard_bytes is not None
                            and current_bytes + member_bytes > shard_bytes
                        )
                    )
                )
                if should_roll:
                    close_current_shard()
                if current_archive is None:
                    open_next_shard()
                assert current_archive is not None
                current_archive.addfile(member, io.BytesIO(data))
                current_docs += 1
                current_bytes += member_bytes
                imported_count += 1

            close_current_shard()
        except BaseException:
            if current_stack is not None:
                current_stack.close()
            raise

        skipped_count = sum(1 for o in outcomes if o.status == "skipped")
        failed_count = sum(1 for o in outcomes if o.status == "failed")
        if imported_count == 0 and assigned_files and resolved_world_size == 1:
            first = outcomes[0]
            raise ValueError(
                f"No documents could be imported ({skipped_count} skipped, "
                f"{failed_count} failed; first error: {first.path}: {first.detail})"
            )

        for staged_path, final_path in deferred_shards:
            _publish_file(staged_path, final_path)
            published_outputs.append(final_path)

        written_manifest = (
            _write_manifest(manifest, published_outputs, staging_dir)
            if manifest is not None
            else None
        )

    return CorpusImportResult(
        imported=imported_count,
        skipped=skipped_count,
        failed=failed_count,
        outputs=published_outputs,
        manifest=written_manifest,
        outcomes=outcomes,
        rank=resolved_rank,
        world_size=resolved_world_size,
        total_discovered=len(all_files),
        assigned=len(assigned_files),
    )


__all__ = [
    "CorpusFileError",
    "CorpusFileOutcome",
    "CorpusImportResult",
    "document_to_jats",
    "import_corpus",
    "parse_byte_size",
    "resolve_slurm_array",
    "resolve_staging_dir",
]
