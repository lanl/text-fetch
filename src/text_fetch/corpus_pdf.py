"""Read the text layer of a PDF for local corpus import, with per-page OCR."""

from __future__ import annotations

import logging
import re
import struct
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from lxml import etree
from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LAParams, LTFigure, LTImage, LTPage, LTTextBox
from pdfminer.pdfdocument import (
    PDFDocument,
    PDFEncryptionError,
    PDFPasswordIncorrect,
)
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import PDFException, PDFStream, resolve1
from pdfminer.psparser import PSException
from pdfminer.utils import decode_text

from .corpus import CorpusFileError
from .corpus_ocr import (
    DEFAULT_OCR_DPI,
    CorpusOCRPageError,
    OCREngine,
    OcrEngineChoice,
    OcrMode,
    normalize_ocr_options,
    rasterizer_install_hint,
    render_pdf_pages,
    resolve_ocr_engine,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Unmapped glyphs in otherwise readable PDFs can produce XML-forbidden characters.
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_DOT_LEADER = re.compile(r"(?:\.[ \t]*){4,}|…{2,}")
_PAGE_NUMBER = re.compile(r"(?:page\s+)?(?:\d+|[ivxlcdm]+)(?:\s+(?:of|/)\s+\d+)?", re.I)
_ABSTRACT = re.compile(
    r"^(?i:abstract)(?:[ \t]*[:.\-–—][ \t]*|[ \t]+(?=[A-Z][^\n]*[.!?](?:\s|$))|[ \t]*$)",
    re.M,
)
_NEXT_SECTION = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.)[ \t]+[A-Z][^\n]{0,78}(?<![.!?])$"
    r"|(?i:introduction|overview|references|(?:table of )?contents)[ \t]*$"
    r"|(?i:key[ -]?words|index terms)\b)",
    re.M,
)

# Per-page scan detection thresholds:
# - Any page with zero extractable text and at least one visible raster image
#   needs OCR.
# - A page with sparse text (e.g., a page number, header, or watermark stamp)
#   and dominant raster image coverage also needs OCR.
_MIN_DIGITAL_TEXT_CHARS = 40
_DOMINANT_IMAGE_COVERAGE = 0.35

_UNSET: object = object()


@dataclass(frozen=True)
class PageMetrics:
    """Text-density and raster-image metrics for one physical PDF page."""

    text_chars: int
    image_count: int
    image_coverage: float


@dataclass(frozen=True)
class PdfExtraction:
    """Extracted PDF title, per-page paragraphs, and OCR provenance."""

    title: str
    pages: list[list[str]]
    ocr_page_numbers: tuple[int, ...] = ()
    ocr_engine: str | None = None
    skipped_ocr_pages: tuple[int, ...] = ()

    @property
    def total_pages(self) -> int:
        return len(self.pages)

    @property
    def ocrd_pages(self) -> int:
        return len(self.ocr_page_numbers)


def _usable_title(text: str) -> str:
    title = " ".join(_INVALID_XML.sub("", text).split())
    return "" if title.casefold() in {"untitled", "untitled document"} else title


def _pdf_title(document: PDFDocument) -> str:
    for info in document.info:
        value = resolve1(info.get("Title"))
        if isinstance(value, bytes):
            text = (
                value.decode("utf-8-sig", errors="replace")
                if value.startswith(b"\xef\xbb\xbf")
                else decode_text(value)
            )
            if title := _usable_title(text):
                return title

    # Some PDF writers only set the Dublin Core title in the XMP packet.
    stream = resolve1(document.catalog.get("Metadata"))
    if isinstance(stream, PDFStream):
        try:
            xml = etree.fromstring(
                stream.get_data(),
                etree.XMLParser(resolve_entities=False, no_network=True),
            )
        except (
            etree.XMLSyntaxError,
            PSException,
            PDFException,
            zlib.error,
            struct.error,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            ZeroDivisionError,
            ValueError,
            AssertionError,
            NotImplementedError,
            RecursionError,
        ):
            return ""
        dc_title = xml.find(".//{http://purl.org/dc/elements/1.1/}title")
        if dc_title is not None:
            translations = dc_title.findall(
                ".//{http://www.w3.org/1999/02/22-rdf-syntax-ns#}li"
            )
            translations.sort(
                key=lambda node: node.get("{http://www.w3.org/XML/1998/namespace}lang")
                != "x-default"
            )
            for node in translations or [dc_title]:
                if title := _usable_title(node.text or ""):
                    return title
    return ""


def _text_boxes(layout: LTPage | LTFigure) -> Iterator[LTTextBox]:
    for item in layout:
        if isinstance(item, LTTextBox):
            yield item
        elif isinstance(item, LTFigure):
            yield from _text_boxes(item)


def _page_images(layout: LTPage | LTFigure) -> Iterator[LTImage]:
    for item in layout:
        if isinstance(item, LTImage):
            yield item
        elif isinstance(item, LTFigure):
            yield from _page_images(item)


def _page_metrics(page: LTPage, paragraphs: Sequence[str]) -> PageMetrics:
    text_chars = sum(len("".join(p.split())) for p in paragraphs)
    page_area = max(float(page.width) * float(page.height), 1.0)
    visible_images = 0
    covered_area = 0.0
    for image in _page_images(page):
        ix0 = max(float(page.x0), float(image.x0))
        iy0 = max(float(page.y0), float(image.y0))
        ix1 = min(float(page.x1), float(image.x1))
        iy1 = min(float(page.y1), float(image.y1))
        area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        if area > 0.0:
            visible_images += 1
            covered_area += area
    coverage = min(1.0, covered_area / page_area)
    return PageMetrics(
        text_chars=text_chars,
        image_count=visible_images,
        image_coverage=coverage,
    )


def page_needs_ocr(metrics: PageMetrics) -> bool:
    """Return True if a physical page appears to be scanned / image-only."""
    if metrics.image_count == 0:
        return False
    if metrics.text_chars == 0:
        return True
    return (
        metrics.text_chars < _MIN_DIGITAL_TEXT_CHARS
        and metrics.image_coverage >= _DOMINANT_IMAGE_COVERAGE
    )


def _page_paragraphs(page: LTPage) -> list[str]:
    # Find a gutter near the center; the two columns can have different widths.
    boxes = sorted(_text_boxes(page), key=lambda box: (-box.y1, box.x0))
    center = (page.x0 + page.x1) / 2
    cuts = (page.x0 + page.width * pct / 100 for pct in range(30, 71, 2))
    split = min(
        cuts, key=lambda x: (sum(b.x0 < x < b.x1 for b in boxes), abs(x - center))
    )
    # A box spanning the gutter (often a heading) separates horizontal bands.
    # Within a band, two vertically overlapping columns with a clear gutter read
    # down the left column first. Sparse single-column notes retain vertical order.
    ordered: list[LTTextBox] = []
    band: list[LTTextBox] = []

    def flush_band() -> None:
        left = [box for box in band if box.x0 < split]
        right = [box for box in band if box.x0 >= split]
        if (
            left
            and right
            and min(b.x0 for b in right) - max(b.x1 for b in left) >= page.width * 0.025
            and min(left[0].y1, right[0].y1)
            > max(min(b.y0 for b in left), min(b.y0 for b in right))
        ):
            ordered.extend(left + right)
        else:
            ordered.extend(band)
        band.clear()

    for box in boxes:
        if box.x0 < split < box.x1:
            flush_band()
            ordered.append(box)
        else:
            band.append(box)
    flush_band()
    paragraphs = []
    for box in ordered:
        text = _INVALID_XML.sub("", box.get_text()).strip()
        if text:
            # Keep a visible hyphen attached to its word across a soft line wrap.
            paragraphs.append(
                re.sub(r"(?<=\w)-\n(?=\w)", "-", text).replace("\u00ad\n", "")
            )
    return paragraphs


def extract_pdf(
    path: Path,
    *,
    ocr: OcrMode = "auto",
    ocr_engine: OcrEngineChoice = "auto",
    engine_instance: OCREngine | None | object = _UNSET,
    engine_resolver: Callable[[], OCREngine | None] | None = None,
    dpi: int = DEFAULT_OCR_DPI,
    lang: str = "eng",
    tesseract_cmd: str | Path | None = None,
    tessdata_dir: str | Path | None = None,
    render_pages: Callable[[Path, Sequence[int], int], Iterator[tuple[int, bytes]]]
    | None = None,
) -> PdfExtraction:
    """Extract PDF title and per-page paragraphs with optional selective OCR.

    In ``ocr="auto"`` mode, only pages detected as scanned/image-only are
    rasterized via ``pypdfium2`` and passed to the resolved OCR engine.
    In ``ocr="force"`` mode, every physical page is OCR'd.
    In ``ocr="off"`` mode, only the existing PDF text layer is read.
    Exact 1-based physical page indices are always preserved.
    """
    mode, engine_choice = normalize_ocr_options(ocr, ocr_engine)

    pages: list[list[str]] = []
    metrics_per_page: list[PageMetrics] = []

    with path.open("rb") as stream:
        try:
            document = PDFDocument(PDFParser(stream))
            title = _pdf_title(document) or path.stem
            resources = PDFResourceManager()
            device = PDFPageAggregator(resources, laparams=LAParams(all_texts=True))
            interpreter = PDFPageInterpreter(resources, device)
            for page in PDFPage.create_pages(document):
                interpreter.process_page(page)
                layout = device.get_result()
                paragraphs = _page_paragraphs(layout)
                pages.append(paragraphs)
                metrics_per_page.append(_page_metrics(layout, paragraphs))
        except PDFPasswordIncorrect as exc:
            raise CorpusFileError(
                "skipped", "password-protected", "PDF requires a password"
            ) from exc
        except PDFEncryptionError as exc:
            raise CorpusFileError(
                "skipped",
                "password-protected",
                f"PDF encryption is unsupported: {exc}",
            ) from exc
        except (
            PSException,
            PDFException,
            zlib.error,
            struct.error,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            ZeroDivisionError,
            ValueError,
            AssertionError,
            NotImplementedError,
            RecursionError,
        ) as exc:
            raise CorpusFileError(
                "failed", "corrupt PDF", f"Cannot read PDF: {exc}"
            ) from exc

    if mode == "force":
        pages_to_ocr = list(range(len(pages)))
    elif mode == "auto":
        pages_to_ocr = [
            idx for idx, m in enumerate(metrics_per_page) if page_needs_ocr(m)
        ]
    else:
        pages_to_ocr = []

    ocr_page_numbers: list[int] = []
    skipped_ocr_pages: list[int] = []
    used_engine_name: str | None = None

    if pages_to_ocr:
        resolved_engine: OCREngine | None
        if engine_instance is not _UNSET:
            resolved_engine = engine_instance  # type: ignore[assignment]
        elif engine_resolver is not None:
            resolved_engine = engine_resolver()
        else:
            resolved_engine = resolve_ocr_engine(
                engine_choice,
                require_available=(mode == "force"),
                check_rasterizer=(render_pages is None),
                lang=lang,
                dpi=dpi,
                tesseract_cmd=tesseract_cmd,
                tessdata_dir=tessdata_dir,
            )

        if resolved_engine is None:
            skipped_ocr_pages = [idx + 1 for idx in pages_to_ocr]
        else:
            used_engine_name = resolved_engine.name
            try:
                rendered = (
                    render_pages(path, pages_to_ocr, dpi)
                    if render_pages is not None
                    else render_pdf_pages(path, pages_to_ocr, dpi=dpi)
                )
                try:
                    for page_idx, png_bytes in rendered:
                        ocr_paragraphs = resolved_engine.ocr_image(png_bytes)
                        if ocr_paragraphs:
                            pages[page_idx] = ocr_paragraphs
                            ocr_page_numbers.append(page_idx + 1)
                        elif mode == "force":
                            pages[page_idx] = []
                finally:
                    close_rendered = getattr(rendered, "close", None)
                    if callable(close_rendered):
                        close_rendered()
            except CorpusOCRPageError as exc:
                raise CorpusFileError("failed", "OCR failed", str(exc)) from exc

    if not any(pages):
        if mode == "off" or skipped_ocr_pages:
            hint = f" {rasterizer_install_hint()}" if mode != "off" else ""
            raise CorpusFileError(
                "skipped",
                "no extractable text (OCR is needed)",
                f"PDF has no extractable text. OCR is needed to import it.{hint}",
            )
        if pages_to_ocr and used_engine_name is not None:
            raise CorpusFileError(
                "skipped",
                "no extractable text after OCR",
                f"PDF yielded no extractable text after OCR ({used_engine_name}).",
            )
        raise CorpusFileError(
            "skipped",
            "no extractable text (OCR is needed)",
            "PDF has no extractable text. OCR is needed to import it.",
        )

    if skipped_ocr_pages:
        logger.warning(
            "Skipped OCR on scanned page(s) %s of %s because no local OCR backend is available. %s",
            ", ".join(str(n) for n in skipped_ocr_pages),
            path.name,
            rasterizer_install_hint(),
        )

    return PdfExtraction(
        title=title,
        pages=pages,
        ocr_page_numbers=tuple(ocr_page_numbers),
        ocr_engine=used_engine_name if ocr_page_numbers else None,
        skipped_ocr_pages=tuple(skipped_ocr_pages),
    )


def read_pdf(
    path: Path,
    *,
    ocr: OcrMode = "auto",
    ocr_engine: OcrEngineChoice = "auto",
) -> tuple[str, list[list[str]]]:
    """Return the title and ordered text boxes for every physical page."""
    result = extract_pdf(path, ocr=ocr, ocr_engine=ocr_engine)
    return result.title, result.pages


def _summary_blocks(page: list[str], title: str) -> Iterator[str]:
    """Omit contents entries and page furniture from stage one only."""
    contents = False
    last_leader = max(
        (i for i, box in enumerate(page) if _DOT_LEADER.search(box)), default=-1
    )
    for i, box in enumerate(page):
        lines = []
        for line in box.splitlines():
            line = line.strip()
            if line.casefold() in {"contents", "table of contents"}:
                contents = True
            elif _DOT_LEADER.search(line):
                contents = i != last_leader
            elif line.casefold() != title.casefold() and not _PAGE_NUMBER.fullmatch(
                line
            ):
                if (
                    contents
                    and i >= last_leader
                    and line.endswith((".", "。"))
                    and _is_prose(line)
                ):
                    contents = False
                if contents:
                    continue
                lines.append(line)
        if text := "\n".join(lines).strip():
            yield text


def _is_prose(text: str) -> bool:
    # Contents listings can span multiple lines in a single layout box.
    if re.search(r"^(?:\d+\.\d+(?:\.\d+)*\b|\d+[.)]\s)", text, re.M):
        return False
    words = text.split()
    return bool(
        text
        and text[0].isalnum()
        and (
            len(words) >= 15
            or (len(words) >= 5 and re.search(r"(?<!\d)[.!?](?:\s|$)", text))
            or (len(text) >= 15 and re.search(r"[。！？]", text))
        )
    )


def _labeled_abstract(boxes: list[str]) -> str | None:
    for i, box in enumerate(boxes):
        label = _ABSTRACT.search(box)
        if label is None:
            continue
        parts = []
        for j in range(i, len(boxes)):
            paragraph = boxes[j] if j != i else box[label.end() :].strip()
            boundary = _NEXT_SECTION.search(paragraph)
            if boundary:
                parts.append(paragraph[: boundary.start()])
                break
            if (
                parts
                and 1 < len(paragraph.split()) <= 8
                and paragraph.istitle()
                and paragraph[-1].isalpha()
            ):
                break
            if paragraph:
                parts.append(paragraph)
        else:
            # Without a clear end, only the first labeled paragraph is identifiable.
            parts = parts[:1]
        if abstract := " ".join(" ".join(parts).split()):
            return abstract
    return None


def summary_for_pdf(title: str, pages: list[list[str]]) -> tuple[str | None, list[str]]:
    """Prefer a labeled abstract, otherwise excerpt the first substantive paragraph."""
    candidates = [box for page in pages for box in _summary_blocks(page, title)]
    if abstract := _labeled_abstract(candidates):
        return abstract, []
    for box in candidates:
        if _is_prose(box):
            return None, [box]
    # A document made entirely of short notes can still supply an excerpt.
    return None, candidates or [box for page in pages for box in page]
