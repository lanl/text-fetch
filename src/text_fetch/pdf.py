"""Local PDF processing via GROBID.

Provides batch processing of PDF directories with TEI caching
and JATS conversion.
"""

from __future__ import annotations

__all__ = [
    "PDFProcessingResult",
    "find_pdfs",
    "process_pdf",
    "process_pdf_batch",
]

import logging
import os
import re
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from filelock import FileLock
from lxml import etree as ET

from text_fetch.common import clean, file_identity, sha1_of_file, staged_file
from text_fetch.grobid import GROBIDClient, get_default_xslt_path
from text_fetch.ocr import OCRFailedError, OCRUnavailableError, require_ocrmypdf
from text_fetch.pmc import JATSValidator, ValidationStatus
from text_fetch.preprint_files import (
    owns_legacy_pdf_name,
    pdf_filename,
    recorded_pdf_digests,
)

if TYPE_CHECKING:
    from text_fetch.workspace import DOIPlan, Workspace

logger = logging.getLogger(__name__)


@dataclass
class PDFProcessingResult:
    """Result of processing a single PDF."""

    pdf_path: str
    sha1: str
    tei_path: str | None = None
    jats_path: str | None = None
    source: str = "unknown"  # grobid-fulltext, grobid-header, cache
    validation: ValidationStatus = ValidationStatus.INCOMPLETE
    metadata: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    tei_xml: str | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for manifest."""
        return {
            "pdf_path": self.pdf_path,
            "sha1": self.sha1,
            "tei_path": self.tei_path,
            "jats_path": self.jats_path,
            "source": self.source,
            "validation": self.validation.value,
            "metadata": self.metadata,
            "notes": self.notes,
        }


def find_pdfs(root_dir: str | Path) -> list[Path]:
    """Recursively find all PDF files in a directory.

    Args:
        root_dir: Directory to scan.

    Returns:
        Sorted list of PDF file paths.
    """
    root = Path(root_dir)
    pdfs = sorted(root.rglob("*.pdf"))
    return pdfs


def _parse_tei_metadata(
    tei_xml: str, normalize_unicode: bool = False
) -> dict[str, str]:
    """Extract metadata from TEI XML.

    Returns dict with: first_author, year, title, journal, DOI, PMID, PMCID
    """
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}

    root = ET.fromstring(tei_xml.encode("utf-8"))
    if root.tag != "{http://www.tei-c.org/ns/1.0}TEI":
        raise ValueError("Expected a TEI document in the TEI namespace")

    def tei_text(xpath: str) -> str:
        nodes = root.xpath(xpath, namespaces=ns)
        if not nodes:
            return ""
        if isinstance(nodes[0], str):
            return clean(nodes[0], normalize_unicode)
        txt = "".join(nodes[0].itertext())
        return clean(txt, normalize_unicode)

    def first_match(xpaths: list[str]) -> str:
        for xp in xpaths:
            v = tei_text(xp)
            if v:
                return v
        return ""

    metadata: dict[str, str] = {}

    # DOI
    metadata["DOI"] = first_match(
        [
            "//tei:teiHeader//tei:idno[@type='DOI']/text()",
            "//tei:teiHeader//tei:ptr[@type='DOI']/@target",
        ]
    )

    # PMID/PMCID
    metadata["PMID"] = first_match(["//tei:teiHeader//tei:idno[@type='PMID']/text()"])
    metadata["PMCID"] = first_match(
        [
            "//tei:teiHeader//tei:idno[@type='PMCID']/text()",
            "//tei:teiHeader//tei:idno[@type='PMC']/text()",
        ]
    )

    # Title
    metadata["title"] = first_match(
        [
            "//tei:teiHeader//tei:biblStruct/tei:analytic/"
            "tei:title[not(@type) or @type='main']/text()",
            "//tei:teiHeader//tei:biblStruct/tei:monogr/"
            "tei:title[not(@type) or @type='main']/text()",
            "//tei:teiHeader//tei:titleStmt/tei:title/text()",
        ]
    )

    # Journal
    metadata["journal"] = first_match(
        [
            "//tei:teiHeader//tei:biblStruct/tei:monogr/tei:title[@level='j']/text()",
        ]
    )

    # Year
    yraw = first_match(
        [
            "//tei:teiHeader//tei:biblStruct/tei:monogr/tei:imprint/tei:date/@when",
            "//tei:teiHeader//tei:biblStruct/tei:monogr/tei:imprint/tei:date/text()",
        ]
    )
    if yraw:
        m = re.search(r"(19|20|21)\d{2}", yraw)
        if m:
            metadata["year"] = m.group(0)

    # First author
    metadata["first_author"] = first_match(
        [
            "//tei:teiHeader//tei:biblStruct/tei:analytic/"
            "tei:author[1]/tei:persName/tei:surname/text()",
            "//tei:teiHeader//tei:biblStruct/tei:monogr/"
            "tei:author[1]/tei:persName/tei:surname/text()",
            "(//tei:teiHeader//tei:surname/text())[1]",
        ]
    )

    return {k: v for k, v in metadata.items() if v}


ProgressCallback = Callable[[str, int, int], None]

# OCR output is cached under its own mode. Earlier versions cached TEI under
# "-ocr" modes without doing OCR, so those entries are never read as OCR output.
OCR_MODE_SUFFIX = "-ocrmypdf"


def plain_legacy_mode(mode: str | None) -> str | None:
    """Read an OCR legacy TEI mode as the extraction it really was.

    Versions before OCRmyPDF support never did OCR: GROBID ignored their `ocr`
    field. TEI they cached under `fulltext-ocr` or `header-ocr` is a plain
    `fulltext` or `header` extraction.
    """
    if mode is not None and mode.endswith("-ocr"):
        return mode.removesuffix("-ocr")
    return mode


def _read_cached_tei(
    result: PDFProcessingResult, path: Path, normalize_unicode: bool
) -> bool:
    """Load TEI cached at `path` into `result`; False if it can't be used."""
    try:
        cached_tei = path.read_text(encoding="utf-8")
        metadata = _parse_tei_metadata(cached_tei, normalize_unicode)
    except FileNotFoundError:
        return False
    except (OSError, ValueError, ET.XMLSyntaxError) as e:
        result.notes.append(f"tei_cache_read_error:{e}")
        return False
    result.tei_xml = cached_tei
    result.metadata = metadata
    result.source = "cache"
    result.tei_path = str(path)
    return True


def _save_tei(result: PDFProcessingResult, path: Path, tei: str) -> None:
    try:
        with staged_file(path) as staged:
            staged.write_text(tei, encoding="utf-8")
        result.tei_path = str(path)
    except (OSError, UnicodeError) as exc:
        result.notes.append(f"tei_save_error:{exc}")


def process_pdf(
    pdf_path: Path,
    grobid_client: GROBIDClient,
    xslt_path: Path,
    tei_cache_dir: Path | None = None,
    jats_output_dir: Path | None = None,
    prefer_fulltext: bool = True,
    normalize_unicode: bool = False,
    ocr: bool = False,
    legacy_tei_mode: str | None = None,
    *,
    _legacy_history: dict[str, set[str]] | None = None,
) -> PDFProcessingResult:
    """Process a single PDF through GROBID pipeline.

    Args:
        pdf_path: Path to PDF file.
        grobid_client: GROBID client instance.
        xslt_path: Path to tei2jats.xsl stylesheet.
        tei_cache_dir: Directory for TEI cache (optional).
        jats_output_dir: Directory for JATS output (optional).
        prefer_fulltext: If True, use processFulltextDocument first.
        normalize_unicode: If True, convert Unicode to ASCII.
        ocr: If True, run OCRmyPDF on the PDF before GROBID. If OCRmyPDF
            can't process this file, the result carries an `ocr_failed` note
            and uses the plain extraction: the cached one for this mode, or
            GROBID's extraction of the original, cached under the plain mode.
            The next run tries OCR again.
        legacy_tei_mode: Known extraction mode of older unmarked cache files.
            `fulltext-ocr` and `header-ocr` are read as `fulltext` and
            `header` (see `plain_legacy_mode`).

    Returns:
        PDFProcessingResult with the extracted or cached TEI in `tei_xml`.

    Raises:
        OCRUnavailableError: If `ocr` is set and OCRmyPDF is missing or can't run.
    """
    legacy_tei_mode = plain_legacy_mode(legacy_tei_mode)
    sha1 = sha1_of_file(str(pdf_path))
    result = PDFProcessingResult(
        pdf_path=str(pdf_path),
        sha1=sha1,
    )

    tei_cache_path = None
    candidates = []
    plain_mode = "fulltext" if prefer_fulltext else "header"
    if tei_cache_dir:
        mode = plain_mode
        if ocr:
            mode += OCR_MODE_SUFFIX
        tei_cache_path = tei_cache_dir / f"{sha1}.{mode}.tei.xml"
        candidates.append(tei_cache_path)
        if mode == legacy_tei_mode:
            legacy = tei_cache_dir / f"{pdf_path.stem}.{sha1[:8]}.tei.xml"
            known = (_legacy_history or {}).get(f"{tei_cache_dir.name}/{legacy.name}")
            if not known or known == {sha1}:
                candidates.append(legacy)
    for candidate in candidates:
        try:
            cached_tei = candidate.read_text(encoding="utf-8")
            metadata = _parse_tei_metadata(cached_tei, normalize_unicode)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, ET.XMLSyntaxError) as e:
            result.notes.append(f"tei_cache_read_error:{e}")
        else:
            if tei_cache_path is not None and candidate != tei_cache_path:
                if not (
                    owns_legacy_pdf_name(
                        candidate.parent,
                        candidate.name,
                        f"tei:{sha1}:{legacy_tei_mode}",
                    )
                    # Earlier versions claimed the same plain extraction under
                    # an OCR mode (see plain_legacy_mode).
                    or owns_legacy_pdf_name(
                        candidate.parent,
                        candidate.name,
                        f"tei:{sha1}:{legacy_tei_mode}-ocr",
                        claim=False,
                    )
                ):
                    continue
                _save_tei(result, tei_cache_path, cached_tei)
            result.tei_xml = cached_tei
            result.metadata = metadata
            result.source = "cache"
            result.tei_path = result.tei_path or str(candidate)
            logger.debug("Loaded TEI from cache: %s", candidate)
            return result

    pdf_content = pdf_path.read_bytes()
    try:
        tei_xml = grobid_client.process_pdf(
            pdf_content, full_text=prefer_fulltext, ocr=ocr
        )
    except OCRFailedError as exc:
        logger.warning("OCR failed for %s; using the original PDF: %s", pdf_path, exc)
        result.notes.append(f"ocr_failed:{exc}")
        # This extraction isn't OCR output: cache it under the plain mode, and
        # reuse one cached there, so a file that never OCRs is sent once.
        if tei_cache_dir:
            tei_cache_path = tei_cache_dir / f"{sha1}.{plain_mode}.tei.xml"
            if _read_cached_tei(result, tei_cache_path, normalize_unicode):
                return result
        tei_xml = grobid_client.process_pdf(
            pdf_content, full_text=prefer_fulltext, ocr=False
        )
    if not tei_xml:
        result.notes.append("grobid_processing_failed")
        return result
    result.source = "grobid-fulltext" if prefer_fulltext else "grobid-header"
    try:
        result.metadata = _parse_tei_metadata(tei_xml, normalize_unicode)
    except (ValueError, ET.XMLSyntaxError) as e:
        result.notes.append(f"invalid_tei_xml:{e}")
        return result
    result.tei_xml = tei_xml

    if tei_cache_path:
        _save_tei(result, tei_cache_path, tei_xml)
    return result


def process_pdf_batch(
    pdf_dir: Path,
    output_dir: Path,
    workspace: Workspace | None = None,
    grobid_url: str = "http://localhost:8070",
    xslt_path: Path | str | None = None,
    prefer_fulltext: bool = True,
    save_tei: bool = True,
    resolve_ncbi: bool = False,
    email: str | None = None,
    api_key: str | None = None,
    normalize_unicode: bool = False,
    ocr: bool = False,
    progress_callback: ProgressCallback | None = None,
    legacy_tei_mode: str | None = None,
    include_corpus_source: bool = False,
) -> dict[str, Any]:
    """Process all PDFs in a directory.

    Args:
        pdf_dir: Directory containing PDFs.
        output_dir: Output directory for JATS files (if workspace is None).
        workspace: Optional workspace for deduplication.
        grobid_url: GROBID service URL.
        xslt_path: Path to TEI→JATS stylesheet. Defaults to tei2jats.xsl in
            the working directory if present, otherwise the bundled stylesheet.
        prefer_fulltext: Use fulltext mode in GROBID.
        save_tei: Cache TEI XML files.
        resolve_ncbi: Resolve DOIs to PMID/PMCID.
        email: Email for NCBI API (required if resolve_ncbi).
        api_key: NCBI API key (optional).
        normalize_unicode: Convert Unicode to ASCII.
        ocr: Run OCRmyPDF on each PDF before GROBID (see `process_pdf`).
        progress_callback: Optional callback(pdf_name, current, total).
        legacy_tei_mode: Known extraction mode of older unmarked cache files.
        include_corpus_source: If True, attach each PDF's relative POSIX path as
            ``<article-id pub-id-type="publisher-id" specific-use="corpus-source">``
            in the generated JATS XML.

    With a workspace, every PDF is extracted before any article is saved,
    and the extractions are kept in a temporary folder in the workspace's
    metadata folder until then. A DOI that a PDF's earlier article holds then
    goes to the first PDF that claims it, as in a fresh run (see
    `Workspace.plan_pdf_batch`).

    Returns:
        Dictionary with processing statistics and results.

    Raises:
        OCRUnavailableError: If `ocr` is set and OCRmyPDF is missing or stops
            working, which would fail every remaining file the same way.
            With a workspace, nothing has been saved.
    """
    pdfs = find_pdfs(pdf_dir)
    total = len(pdfs)

    if total == 0:
        return {
            "total": 0,
            "valid": 0,
            "incomplete": 0,
            "duplicates_skipped": 0,
            "errors": 0,
            "results": [],
        }
    if ocr:
        require_ocrmypdf()

    # Set up directories based on workspace or output_dir
    if workspace:
        valid_dir = workspace.valid_dir
        incomplete_dir = workspace.incomplete_dir
        output_path = workspace.path
        search_id = workspace._get_next_search_id()
    else:
        output_path = Path(output_dir)
        valid_dir = output_path / "valid"
        incomplete_dir = output_path / "incomplete"
        search_id = None
        valid_dir.mkdir(parents=True, exist_ok=True)
        incomplete_dir.mkdir(parents=True, exist_ok=True)

    tei_cache_dir = output_path / "tei_cache" if save_tei else None
    # Earlier JATS and TEI names used only eight digest digits. Detect
    # ambiguous legacy inputs before processing either member of a pair.
    stem_counts = Counter(p.stem.casefold() for p in pdfs)
    legacy_digests: dict[tuple[str, str], set[str]] = {}
    legacy_keys = {}
    for p in pdfs:
        if stem_counts[p.stem.casefold()] > 1:
            with suppress(OSError):  # The per-PDF pass reports read errors.
                digest = sha1_of_file(str(p))
                key = (p.stem.casefold(), digest[:8])
                legacy_keys[p] = key
                legacy_digests.setdefault(key, set()).add(digest)
    ambiguous_inputs = {
        path for path, key in legacy_keys.items() if len(legacy_digests[key]) > 1
    }

    @cache
    def legacy_history() -> dict[str, set[str]]:
        return recorded_pdf_digests(workspace)

    # Initialize clients
    grobid = GROBIDClient(grobid_url)

    # Optional NCBI client for ID resolution
    ncbi = None
    if resolve_ncbi and email:
        from text_fetch.ncbi import NCBIClient

        ncbi = NCBIClient(email=email, api_key=api_key)

    xslt = Path(xslt_path) if xslt_path is not None else Path("tei2jats.xsl")
    if xslt_path is None and not xslt.is_file():
        xslt = get_default_xslt_path()

    results: list[dict[str, Any]] = []
    valid_count = 0
    incomplete_count = 0
    duplicates_skipped = 0
    error_count = 0
    # With a workspace, the extractions to save once every PDF is extracted:
    # (position in results, result, DOI, article name, JATS file, valid).
    extracted: list[tuple[int, PDFProcessingResult, str | None, str, Path, bool]] = []
    plan: DOIPlan | None = None
    # Articles that hold their PDF's extraction from this run, by file identity.
    confirmed: set[tuple[int, int]] = set()

    def confirm(path: Path | None) -> None:
        if path is not None and (identity := file_identity(path)) is not None:
            confirmed.add(identity)

    validator = JATSValidator()

    def convert(
        result: PDFProcessingResult, corpus_source: str | None
    ) -> tuple[str, bool] | None:
        """The JATS article and whether it's valid; None (an error) if none."""
        nonlocal error_count
        tei_xml, result.tei_xml = result.tei_xml, None
        if not tei_xml:
            error_count += 1
            return None
        jats_xml = (
            grobid.tei_to_jats(tei_xml, xslt, corpus_source=corpus_source)
            if corpus_source
            else grobid.tei_to_jats(tei_xml, xslt)
        )
        if not jats_xml:
            result.notes.append("jats_conversion_failed")
            error_count += 1
            return None
        validation = validator.validate(jats_xml)
        result.validation = validation.status
        return jats_xml, validation.status == ValidationStatus.VALID

    def save(
        result: PDFProcessingResult,
        doi: str | None,
        jats_filename: str,
        jats_xml: str,
        is_valid: bool,
    ) -> None:
        nonlocal valid_count, incomplete_count, duplicates_skipped

        if workspace:
            file_path = workspace.add_file(
                jats_content=jats_xml,
                doi=doi,
                source="pdf",
                search_id=search_id or "search_001",
                is_valid=is_valid,
                filename=jats_filename,
                pdf_sha1=result.sha1,
                plan=plan,
            )
            if file_path is not None:
                confirm(file_path)
            elif doi and not workspace.has_other_pdf_source(
                doi, jats_filename, result.sha1
            ):
                # Unchanged: the PDF's article already has this extraction.
                confirm(workspace.doi_owner_file(doi))
        else:
            dest_dir = valid_dir if is_valid else incomplete_dir
            file_path = dest_dir / jats_filename
            # Competing batches can finish in different modes.
            # Serialize publication and removal of the old class.
            with FileLock(output_path / ".text-fetch-pdf.lock", mode=0o666):
                old_path = (incomplete_dir if is_valid else valid_dir) / jats_filename
                with staged_file(file_path) as staged:
                    staged.write_text(jats_xml, encoding="utf-8")
                try:
                    old_path.unlink(missing_ok=True)
                except OSError:
                    if os.path.lexists(old_path):
                        # The old article can't be deleted (a locked file, a
                        # read-only folder): leave it as the only copy.
                        file_path.unlink()
                    raise

        if file_path is None:
            duplicates_skipped += 1
            result.notes.append("duplicate_doi_skipped")
        else:
            result.jats_path = str(file_path)
            if is_valid:
                valid_count += 1
            else:
                incomplete_count += 1

    def remove_earlier(
        result: PDFProcessingResult, doi: str, jats_filename: str, owner: Path
    ) -> bool:
        assert workspace is not None
        candidates = workspace.earlier_pdf_articles(doi, jats_filename, confirmed)
        try:
            removed = workspace.remove_earlier_pdf_articles(
                doi, jats_filename, owner, confirmed, plan
            )
        except Exception:
            # Report what was removed before the failure.
            for path in candidates:
                if not os.path.lexists(path):
                    name = path.relative_to(workspace.path).as_posix()
                    result.notes.append(f"removed_earlier_article:{name}")
            raise
        for path in removed:
            name = path.relative_to(workspace.path).as_posix()
            logger.info(
                "Removed %s, saved from an earlier extraction of %s: the new "
                "extraction has DOI %s, which %s owns",
                name,
                result.pdf_path,
                doi,
                owner.relative_to(workspace.path).as_posix(),
            )
            result.notes.append(f"removed_earlier_article:{name}")
        return bool(removed)

    def settled_owner(doi: str) -> Path | None:
        """The DOI's owner, if this run can't change it: not a PDF's, or confirmed."""
        assert workspace is not None
        owner = workspace.doi_owner_file(doi)
        entry = workspace.doi_index.get(doi) or {}
        if owner is not None and (
            entry.get("source") != "pdf" or file_identity(owner) in confirmed
        ):
            return owner
        return None

    def skip_duplicate(
        result: PDFProcessingResult, doi: str, jats_filename: str
    ) -> None:
        """Skip a PDF whose DOI another article owns, and settle its earlier one.

        What the PDF's earlier extraction saved is removed if the DOI's owner
        is settled, and kept and reported otherwise.
        """
        nonlocal duplicates_skipped
        assert workspace is not None
        logger.debug("Skipping duplicate: %s", doi)
        if owner := settled_owner(doi):
            remove_earlier(result, doi, jats_filename, owner)
        for path in workspace.earlier_pdf_articles(doi, jats_filename, confirmed):
            entry = workspace.doi_index.get(doi)
            owner = workspace.doi_owner_file(doi)
            if entry is None:
                reason = "no article owns it now"
            elif owner is None:
                reason = f"the article that owns it, {entry.get('file')}, is missing"
            else:
                reason = (
                    f"the article that owns it, "
                    f"{owner.relative_to(workspace.path).as_posix()}, is another "
                    "PDF's article that this run didn't confirm as current"
                )
            name = path.relative_to(workspace.path).as_posix()
            logger.warning(
                "Kept %s, saved from an earlier extraction of %s: the new "
                "extraction has DOI %s, but %s",
                name,
                result.pdf_path,
                doi,
                reason,
            )
            result.notes.append(f"kept_earlier_article:{name}")
        workspace.record_duplicate_skip(doi)
        duplicates_skipped += 1
        result.notes.append("duplicate_doi_skipped")

    def failed(
        pdf_path: str | Path, e: Exception, partial: PDFProcessingResult | None = None
    ) -> dict[str, Any]:
        nonlocal error_count
        logger.error("Failed to process %s: %s", pdf_path, e)
        error_count += 1
        # Removals made before the failure happened: report them.
        removed = [
            note
            for note in (partial.notes if partial else [])
            if note.startswith("removed_earlier_article:")
        ]
        return PDFProcessingResult(
            pdf_path=str(pdf_path), sha1="", notes=[f"processing_error:{e}", *removed]
        ).to_dict()

    def settle(
        position: int,
        result: PDFProcessingResult,
        doi: str | None,
        jats_filename: str,
        jats_xml: str | None,
        is_valid: bool = False,
    ) -> None:
        """Save an extraction, or skip it as a duplicate if `jats_xml` is None."""
        try:
            if jats_xml is None:
                skip_duplicate(result, doi or "", jats_filename)
            else:
                save(result, doi, jats_filename, jats_xml, is_valid)
            results[position] = result.to_dict()
        except Exception as e:
            results[position] = failed(result.pdf_path, e, result)

    with (
        workspace.batch_articles() if workspace else nullcontext(),
        TemporaryDirectory(dir=workspace.meta_dir, prefix="pdf-batch-")
        if workspace
        else nullcontext(None) as stage_dir,
    ):
        for i, pdf_path in enumerate(pdfs, 1):
            if progress_callback:
                progress_callback(pdf_path.name, i, total)

            current: PDFProcessingResult | None = None
            try:
                # Process PDF to get TEI
                result = current = process_pdf(
                    pdf_path,
                    grobid,
                    xslt,
                    tei_cache_dir=tei_cache_dir,
                    jats_output_dir=None,  # We handle JATS saving manually
                    prefer_fulltext=prefer_fulltext,
                    normalize_unicode=normalize_unicode,
                    ocr=ocr,
                    legacy_tei_mode=legacy_tei_mode
                    if pdf_path not in ambiguous_inputs
                    else None,
                    _legacy_history=legacy_history() if legacy_tei_mode else None,
                )

                # NCBI ID resolution (DOI -> PMID/PMCID)
                if ncbi and result.metadata.get("DOI"):
                    try:
                        result_doi = result.metadata["DOI"]
                        mapping = ncbi.convert_doi_to_ids([result_doi])
                        ids = mapping.get(result_doi, {})
                        pmid = ids.get("pmid")
                        pmcid = ids.get("pmcid")
                        if pmid:
                            result.metadata["PMID"] = pmid
                        if pmcid:
                            result.metadata["PMCID"] = pmcid
                    except Exception as e:
                        result.notes.append(f"ncbi_error:{e}")

                doi = result.metadata.get("DOI")
                jats_filename = pdf_filename(
                    output_path,
                    pdf_path.stem,
                    result.sha1,
                    workspace,
                    ambiguous_legacy=pdf_path in ambiguous_inputs,
                    doi=doi,
                    history=legacy_history,
                )
                corpus_source = (
                    pdf_path.relative_to(pdf_dir).as_posix()
                    if include_corpus_source
                    else None
                )
                converted = convert(result, corpus_source)
                if converted is not None:
                    jats_xml, is_valid = converted
                    if stage_dir is None:
                        save(result, doi, jats_filename, jats_xml, is_valid)
                    else:
                        staged = Path(stage_dir) / f"{len(results)}.xml"
                        staged.write_bytes(jats_xml.encode("utf-8"))
                        extracted.append(
                            (len(results), result, doi, jats_filename, staged, is_valid)
                        )
                results.append(result.to_dict())

            except OCRUnavailableError:
                raise
            except Exception as e:
                results.append(failed(pdf_path, e, current))

        if workspace is not None:
            plan, saves = workspace.plan_pdf_batch(
                [(name, result.sha1, doi) for _, result, doi, name, _, _ in extracted],
                search_id or "search_001",
            )
            # Save in input order, then settle the duplicates, whose DOIs'
            # articles are then the ones this run saved.
            duplicates = []
            for (position, result, doi, name, staged, is_valid), saving in zip(
                extracted, saves, strict=True
            ):
                if (not saving and doi) or (
                    doi
                    and workspace.has_other_pdf_source(doi, name, result.sha1)
                    and not workspace.may_take(doi, name, plan)
                ):
                    duplicates.append((position, result, doi, name))
                    continue
                jats_xml = staged.read_bytes().decode("utf-8")
                settle(position, result, doi, name, jats_xml, is_valid)
            for position, result, doi, name in duplicates:
                settle(position, result, doi, name, None)

        # A copy of a PDF may save again an article another copy removed.
        root = workspace.path if workspace else output_path
        for record in results:
            record["notes"] = [
                note
                for note in record["notes"]
                if not note.startswith("removed_earlier_article:")
                or not (root / note.split(":", 1)[1]).exists()
            ]

    # Clean up
    if ncbi:
        ncbi.close()

    return {
        "total": total,
        "valid": valid_count,
        "incomplete": incomplete_count,
        "duplicates_skipped": duplicates_skipped,
        "errors": error_count,
        "results": results,
    }
