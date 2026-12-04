"""OSTI.GOV client for DOE-funded reports, articles, theses and patents.

OSTI.GOV (https://www.osti.gov) indexes the research output of the U.S.
Department of Energy and links each record that has public full text to a
PDF. The search API needs no key. text-fetch only asks for records with full
text, downloads each PDF and converts it to JATS with GROBID.
"""

from __future__ import annotations

__all__ = [
    "OstiClient",
    "OstiRecord",
    "fetch_osti",
]

import logging
import re
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import requests

from .authors import Author, AuthorMatcher, AuthorPaper, osti_author
from .checkpoint import (
    FetchCheckpoint,
    compute_config_hash,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
    trim_search_results,
)
from .common import RateLimiter, error_code, staged_file
from .publication_types import NO_TYPE_FILTERS, TypeSelection

if TYPE_CHECKING:
    from .workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass
class OstiRecord:
    """Metadata of an OSTI.GOV record."""

    osti_id: str  # e.g., "3019978"
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    product_type: str = ""  # e.g., "Technical Report", "Journal Article", "Patent"
    doi: str | None = None  # Lowercase; reports usually have 10.2172/<osti_id>
    publication_date: str | None = None  # YYYY-MM-DD
    entry_date: str | None = None  # YYYY-MM-DD, when OSTI added or last changed it
    report_number: str | None = None
    journal_name: str | None = None
    research_orgs: list[str] = field(default_factory=list)
    fulltext_url: str | None = None
    author_details: list[Author] = field(default_factory=list)

    @property
    def id_short(self) -> str:
        """Identifier for filenames and checkpoints."""
        return self.osti_id


def _api_date(value: str, name: str) -> str:
    """Convert a YYYY-MM-DD date to the MM/DD/YYYY form OSTI expects."""
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"{name} must be a date in YYYY-MM-DD form: {value!r}"
        ) from None
    return parsed.strftime("%m/%d/%Y")


def _iso_date(value: Any) -> str | None:
    if isinstance(value, str) and re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return value[:10]
    return None


def _check_author(name: str) -> None:
    """Refuse names in initials form, which OSTI.GOV matches to the wrong records.

    OSTI matches each word of the name anywhere in a record's author list, so
    "hlavacek ws" finds nothing and "Hlavacek, W" mostly finds other people.
    """
    if "," not in name and len(name.split()) > 1:
        raise ValueError(
            'OSTI.GOV searches author names written "Last, First", such as '
            f'"Hlavacek, William"; {name!r} would match other people\'s records '
            "or none. In a search config, set source_options.osti.author."
        )


def _author_name(value: Any) -> str:
    """Remove the affiliation and ORCID that OSTI appends to each name."""
    if not isinstance(value, str):
        return ""
    return value.split(" [", 1)[0].split(" (ORCID:", 1)[0].strip()


class OstiClient:
    """Search OSTI.GOV records and download their full-text PDFs."""

    BASE_URL = "https://www.osti.gov/api/v1/records"
    RATE_LIMIT = 1.0
    PAGE_SIZE = 100
    # Some scanned historical reports run to hundreds of megabytes
    MAX_PDF_BYTES = 250 * 1024 * 1024

    def __init__(self) -> None:
        self.limiter = RateLimiter(self.RATE_LIMIT)
        self.session = requests.Session()
        from . import __version__

        self.session.headers.update(
            {
                "User-Agent": f"text-fetch/{__version__} (https://github.com/lanl/text-fetch)",
                # The API answers in XML unless asked for JSON
                "Accept": "application/json",
            }
        )

    def _get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        self.limiter.wait()
        response = self.session.get(url, params=params, timeout=60)
        response.raise_for_status()
        return response

    @staticmethod
    def _records(response: requests.Response) -> list[Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise requests.RequestException("OSTI returned invalid JSON") from exc
        if not isinstance(data, list):
            raise requests.RequestException("Invalid OSTI response")
        return data

    @staticmethod
    def search_params(
        query: str | None = None,
        author: str | None = None,
        product_types: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        entry_from: str | None = None,
    ) -> dict[str, Any]:
        """Build search parameters for records with full text.

        Dates are YYYY-MM-DD. ``date_from`` and ``date_to`` bound the
        publication date; ``entry_from`` is the earliest date OSTI added or
        changed a record.

        Raises:
            ValueError: If a date isn't YYYY-MM-DD, or the author isn't
                written "Last, First" (a surname alone is allowed).
        """
        params: dict[str, Any] = {"has_fulltext": "true"}
        if query:
            params["q"] = query
        if author:
            _check_author(author)
            params["author"] = author
        if product_types:
            params["product_type"] = ",".join(product_types)
        for name, value, label in (
            ("publication_date_start", date_from, "date_from"),
            ("publication_date_end", date_to, "date_to"),
            ("entry_date_start", entry_from, "entry_from"),
        ):
            if value:
                params[name] = _api_date(value, label)
        return params

    def _search_page(
        self, params: dict[str, Any], page: int, rows: int
    ) -> tuple[list[Any], int]:
        response = self._get(self.BASE_URL, {**params, "page": page, "rows": rows})
        records = self._records(response)
        try:
            total = int(response.headers["X-Total-Count"])
        except (KeyError, ValueError):
            raise requests.RequestException("OSTI omitted the result count") from None
        if total < 0:
            raise requests.RequestException("Invalid OSTI result count")
        return records, total

    def iter_search(
        self,
        query: str | None = None,
        author: str | None = None,
        product_types: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        entry_from: str | None = None,
        max_results: int | None = None,
    ) -> Iterator[OstiRecord]:
        """Iterate over matching records with full text, in OSTI.GOV's order.

        Each record is yielded once, even if a new record shifts the pages
        while the search runs.

        Raises:
            requests.RequestException: If a page can't be read, or the
                search ends before every record was returned.
        """
        params = self.search_params(
            query, author, product_types, date_from, date_to, entry_from
        )
        rows = min(max_results or self.PAGE_SIZE, self.PAGE_SIZE)
        page = 1
        received = 0
        seen: set[str] = set()
        while True:
            records, total = self._search_page(params, page, rows)
            for raw in records:
                record = self.parse_record(raw)
                if record.osti_id in seen:
                    continue
                seen.add(record.osti_id)
                yield record
                if max_results and len(seen) >= max_results:
                    return
            received += len(records)
            if received >= total:
                return
            if not records:
                raise requests.RequestException(
                    f"OSTI search ended after {received} of {total} records"
                )
            page += 1

    @staticmethod
    def normalize_id(value: str) -> str:
        """Return the numeric OSTI ID from an ID or an OSTI.GOV record URL."""
        text = value.strip()
        if "://" in text:
            url = urlsplit(text)
            if url.hostname not in ("osti.gov", "www.osti.gov"):
                raise ValueError(f"Not an OSTI.GOV URL: {value}")
            # Record pages may add a title slug: /biblio/1395287-some-title
            segment = unquote(url.path).rstrip("/").rsplit("/", 1)[-1]
            text = re.sub(r"^([0-9]+)-.*", r"\1", segment)
        text = re.sub(r"^osti(?:_id)?[:_ ]?", "", text, flags=re.IGNORECASE)
        if not re.fullmatch(r"[0-9]{1,12}", text):
            raise ValueError(
                f"Unrecognized OSTI identifier {value!r}. Supply the OSTI ID, "
                "for example 3019978, or the record's OSTI.GOV URL."
            )
        return str(int(text))

    def get_by_id(self, value: str) -> OstiRecord | None:
        """Look up a record by OSTI ID or URL; None if OSTI has no such record."""
        osti_id = self.normalize_id(value)
        try:
            response = self._get(f"{self.BASE_URL}/{osti_id}")
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        records = self._records(response)
        if not records:
            return None
        record = self.parse_record(records[0])
        if record.osti_id != osti_id:
            raise requests.RequestException(
                f"OSTI returned record {record.osti_id} for {osti_id}"
            )
        return record

    @staticmethod
    def parse_record(raw: Any) -> OstiRecord:
        """Read an OSTI.GOV JSON record."""
        if not isinstance(raw, dict):
            raise requests.RequestException("Malformed OSTI record")
        osti_id = str(raw.get("osti_id", "")).strip()
        if not re.fullmatch(r"[0-9]+", osti_id):
            raise requests.RequestException(
                f"OSTI record has an invalid ID: {osti_id!r}"
            )
        fulltext_url = None
        for link in raw.get("links") or []:
            if not isinstance(link, dict) or link.get("rel") != "fulltext":
                continue
            href = link.get("href")
            if isinstance(href, str) and href.startswith(("https://", "http://")):
                fulltext_url = href
                break
        doi = raw.get("doi")
        doi = doi.strip().lower() if isinstance(doi, str) and doi.strip() else None
        orgs = raw.get("research_orgs")
        return OstiRecord(
            osti_id=osti_id,
            title=str(raw.get("title") or ""),
            authors=[
                name for a in raw.get("authors") or [] if (name := _author_name(a))
            ],
            author_details=[
                osti_author(a) for a in raw.get("authors") or [] if isinstance(a, str)
            ],
            abstract=str(raw.get("description") or ""),
            product_type=str(raw.get("product_type") or ""),
            doi=doi,
            publication_date=_iso_date(raw.get("publication_date")),
            entry_date=_iso_date(raw.get("entry_date")),
            report_number=raw.get("report_number") or None,
            journal_name=raw.get("journal_name") or None,
            research_orgs=[o for o in orgs if isinstance(o, str)]
            if isinstance(orgs, list)
            else [],
            fulltext_url=fulltext_url,
        )

    def download_pdf(self, record: OstiRecord) -> bytes | None:
        """Download a record's full-text PDF, or None if it isn't available."""
        if not record.fulltext_url:
            logger.warning("OSTI record %s has no full-text link", record.osti_id)
            return None
        try:
            self.limiter.wait()
            with self.session.get(
                record.fulltext_url,
                headers={"Accept": "application/pdf"},
                timeout=120,
                stream=True,
            ) as response:
                response.raise_for_status()
                chunks = []
                size = 0
                for chunk in response.iter_content(chunk_size=1 << 16):
                    size += len(chunk)
                    if size > self.MAX_PDF_BYTES:
                        logger.warning(
                            "OSTI full text for %s exceeds %d MB; skipped",
                            record.osti_id,
                            self.MAX_PDF_BYTES >> 20,
                        )
                        return None
                    chunks.append(chunk)
        except requests.RequestException as exc:
            logger.warning(
                "Could not download OSTI full text for %s: %s", record.osti_id, exc
            )
            return None
        content = b"".join(chunks)
        if not content.lstrip().startswith(b"%PDF-"):
            logger.warning(
                "OSTI full text for %s is not a PDF (%s)",
                record.osti_id,
                record.fulltext_url,
            )
            return None
        return content


def _already_saved(workspace: Workspace, output_path: Path, osti_id: str) -> bool:
    """Whether the workspace holds the JATS of a record that has no DOI."""
    from .preprint_files import preprint_filename

    name = preprint_filename(output_path, "osti", osti_id, workspace)
    return any(
        (directory / name).is_file()
        for directory in (workspace.valid_dir, workspace.incomplete_dir)
    )


def fetch_osti(
    query: str | None = None,
    author: str | None = None,
    product_types: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    osti_ids: list[str] | None = None,
    output_dir: str | Path = "osti_output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    keep_pdfs: bool = False,
    types: TypeSelection = NO_TYPE_FILTERS,
    author_matcher: AuthorMatcher | None = None,
) -> dict[str, Any]:
    """Fetch OSTI.GOV records with full text and convert their PDFs to JATS.

    Pipeline:
    1. Search OSTI.GOV for records with full text (or look up OSTI IDs)
    2. Download each PDF
    3. Convert via GROBID → JATS
    4. Validate and save

    Args:
        query: OSTI search terms. AND, OR, quotes and parentheses work.
        author: Author name written "Last, First", for example
            "Hlavacek, William", or a surname alone. OSTI matches each word
            anywhere in a record's author list, so initials match poorly.
        product_types: OSTI product types, such as "Technical Report",
            "Journal Article", "Conference", "Thesis/Dissertation" or
            "Patent". A record of any of them matches.
        date_from: Earliest publication date (YYYY-MM-DD).
        date_to: Latest publication date (YYYY-MM-DD).
        osti_ids: Alternative - list of OSTI IDs or record URLs to fetch.
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        grobid_url: GROBID service URL.
        xslt_path: Path to tei2jats.xsl.
        max_results: Maximum records; 0 means unlimited.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(osti_id, current, total).
        resume: Resume from checkpoint if available.
        keep_pdfs: Save downloaded originals under pdfs/osti/ in the output or workspace.
        update: Fetch the records OSTI added or changed since this search's
            last complete run, with a seven-day overlap (requires workspace).
            A list of ``osti_ids`` isn't a search, so it is fetched in full
            and doesn't set the date.

    Returns:
        Statistics dict.

    Raises:
        ValueError: If neither a search criterion nor an OSTI ID is given,
            a date isn't YYYY-MM-DD, or the author isn't "Last, First".
        RuntimeError: If GROBID isn't available.
    """
    from .grobid import GROBIDClient
    from .pmc import JATSValidator, ValidationStatus, save_preprint_article

    if not osti_ids and not (query or author or product_types or date_from or date_to):
        raise ValueError(
            "OSTI search needs a query, author, product type or date range, "
            "or a list of OSTI IDs"
        )
    # Check the dates and author before anything is written
    OstiClient.search_params(author=author, date_from=date_from, date_to=date_to)

    search_id: str | None
    if workspace:
        search_id = workspace._get_next_search_id()
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        search_id = None

    search_key = compute_config_hash(
        {
            "query": query,
            "author": author,
            "product_types": sorted(product_types or []),
            **types.to_dict(),
            "date_from": date_from,
            "date_to": date_to,
            **({"keep_pdfs": True} if keep_pdfs else {}),
        }
    )
    # The publication dates stay as requested. An update narrows the search
    # to records OSTI added or changed since the last complete run.
    if author_matcher:
        search_key = compute_config_hash(
            {"search": search_key, "author_profile": author_matcher.key}
        )
    entry_from = None
    if update and workspace and not osti_ids:
        entry_from = workspace.get_update_since("osti", search_key)
        if verbose:
            if entry_from:
                logger.info(
                    "Update mode: records added or changed since %s", entry_from
                )
            else:
                logger.info(
                    "Update mode: no previous fetch, proceeding with full fetch"
                )

    stats: dict[str, Any] = {
        "source": "osti",
        "articles_found": 0,
        "pdfs_downloaded": 0,
        "pdfs_kept": 0,
        "converted": 0,
        "fetched": 0,
        "valid": 0,
        "incomplete": 0,
        "skipped": 0,
        "duplicates_skipped": 0,
        "errors": 0,
        "resumed_from": 0,
    }

    client = OstiClient()

    # The next update starts from when this search runs
    searched_at = datetime.now(UTC).isoformat()
    records: list[OstiRecord] = []
    if osti_ids:
        for value in osti_ids:
            try:
                record = client.get_by_id(value)
                if record is None:
                    raise ValueError("no such record")
                if not record.fulltext_url:
                    raise ValueError("OSTI.GOV has no public full text for it")
            except (ValueError, requests.RequestException) as exc:
                logger.error("Could not fetch OSTI record %s: %s", value, exc)
                stats["errors"] += 1
                continue
            records.append(record)
    else:
        try:
            records = list(
                client.iter_search(
                    query=query,
                    author=author,
                    product_types=product_types,
                    date_from=date_from,
                    date_to=date_to,
                    entry_from=entry_from,
                    # In a workspace, one more than the limit tells whether
                    # the search was cut, which keeps the update date
                    max_results=(max_results + 1 if workspace else max_results)
                    if max_results and not types
                    else None,
                )
            )
        except requests.RequestException as exc:
            stats["errors"] = 1
            stats["search_error"] = f"OSTI search failed: {exc}"
            stats["search_error_code"] = error_code(exc)
            logger.error(stats["search_error"])
            return stats

    if types:
        records, stats["type_filters_removed"] = types.select(
            records, lambda r: [r.product_type]
        )
    limited = not osti_ids and trim_search_results(records, max_results)
    stats["articles_found"] = len(records)

    if author_matcher:
        rows = author_matcher.select(
            (AuthorPaper.from_osti(r) for r in records), workspace, save=True
        )
        stats["author_matches"] = rows
        records = [r for r, row in zip(records, rows, strict=True) if row["accepted"]]

    if verbose:
        logger.info("Found %d OSTI records with full text", len(records))

    if not records:
        # A search that found nothing is complete
        if workspace and not osti_ids and not limited:
            workspace.update_source_record(
                "osti", 0, config_hash=search_key, searched_at=searched_at
            )
        return stats

    fetch_config = {
        "query": query,
        "author": author,
        "product_types": product_types,
        **types.to_dict(),
        "date_from": date_from,
        "date_to": date_to,
        "entry_from": entry_from,
        **({"author_profile": author_matcher.key} if author_matcher else {}),
        "osti_ids": osti_ids,
        "max_results": max_results,
        **({"keep_pdfs": True} if keep_pdfs else {}),
    }

    checkpoint: FetchCheckpoint | None = None
    checkpoint_path = get_checkpoint_path(output_path, "osti")

    if resume:
        checkpoint = load_checkpoint_if_exists(output_path, "osti")
        if checkpoint:
            if not checkpoint.validate_config(fetch_config):
                logger.warning("Config changed since checkpoint. Starting fresh.")
                checkpoint = None
            else:
                stats["resumed_from"] = checkpoint.completed_count
                if verbose:
                    logger.info(
                        "Resuming from checkpoint: %d completed",
                        checkpoint.completed_count,
                    )

    if checkpoint is None:
        checkpoint = FetchCheckpoint.create(
            config=fetch_config,
            source="osti",
            total_expected=len(records),
            output_path=output_path,
        )
        checkpoint.reset_save_tracking()

    if xslt_path is None:
        from .grobid import get_default_xslt_path

        xslt_path = get_default_xslt_path()

    grobid_client = GROBIDClient(url=grobid_url)
    grobid_ready = None if keep_pdfs else grobid_client.is_available()
    if grobid_ready is False:
        raise RuntimeError(f"GROBID not available at {grobid_client.url}")

    validator = JATSValidator()
    total = len(records)

    with workspace.batch_articles() if workspace else nullcontext():
        for i, record in enumerate(records):
            if progress_callback:
                progress_callback(record.osti_id, i, total)

            target = output_path / "pdfs" / "osti" / f"{record.osti_id}.pdf"
            completed = checkpoint.should_skip(record.osti_id)
            duplicate = workspace is not None and (
                workspace.has_doi(record.doi)
                if record.doi
                else _already_saved(workspace, output_path, record.osti_id)
            )

            try:
                pdf_bytes = None
                if not (completed or duplicate) or (keep_pdfs and not target.is_file()):
                    pdf_bytes = client.download_pdf(record)
                    if pdf_bytes is None:
                        stats["errors"] += 1
                        checkpoint.mark_failed(record.osti_id, "Failed to download PDF")
                        checkpoint.save_if_needed(checkpoint_path)
                        continue
                    stats["pdfs_downloaded"] += 1
                    if keep_pdfs:
                        # Publish the complete original before conversion, including on retries.
                        with staged_file(target) as staged:
                            staged.write_bytes(pdf_bytes)
                        stats["pdfs_kept"] += 1

                if completed:
                    checkpoint.mark_complete(record.osti_id)
                    stats["skipped"] += 1
                    continue
                if duplicate and workspace is not None:
                    workspace.record_duplicate_skip(
                        record.doi or f"osti:{record.osti_id}"
                    )
                    stats["duplicates_skipped"] += 1
                    checkpoint.mark_complete(record.osti_id)
                    continue

                assert pdf_bytes is not None
                if grobid_ready is None:
                    grobid_ready = grobid_client.is_available()
                if not grobid_ready:
                    stats["error"] = f"GROBID not available at {grobid_client.url}"
                    raise RuntimeError(stats["error"])
                jats = grobid_client.pdf_to_jats(pdf_bytes, xslt_path)
                if jats is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(record.osti_id, "GROBID conversion failed")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue
                stats["converted"] += 1

                result = save_preprint_article(
                    jats,
                    source="osti",
                    identifier=record.osti_id,
                    doi=record.doi,
                    output_dir=output_path,
                    validator=validator,
                    workspace=workspace,
                    search_id=search_id,
                    publication_types=[record.product_type]
                    if record.product_type
                    else [],
                )
                if result.duplicate_skipped:
                    stats["duplicates_skipped"] += 1
                elif result.status == ValidationStatus.VALID:
                    stats["valid"] += 1
                else:
                    stats["incomplete"] += 1

                checkpoint.mark_complete(record.osti_id)
                checkpoint.save_if_needed(checkpoint_path)

            except Exception as e:
                logger.error("Error processing OSTI record %s: %s", record.osti_id, e)
                stats["errors"] += 1
                checkpoint.mark_failed(record.osti_id, str(e))
                checkpoint.save_if_needed(checkpoint_path)

    stats["fetched"] = stats["valid"] + stats["incomplete"]

    # Keep the checkpoint until every record is complete, so --resume
    # retries the failed and unfinished records and skips the rest
    ids = [r.osti_id for r in records]
    if finish_checkpoint(checkpoint, output_path, ids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # A complete search sets the date the next update starts from
    if workspace and not osti_ids and not limited and stats["errors"] == 0:
        workspace.update_source_record(
            "osti",
            stats["fetched"],
            config_hash=search_key,
            searched_at=searched_at,
        )

    if verbose:
        logger.info(
            "Fetch complete: %d downloaded, %d converted, %d valid, %d errors",
            stats["pdfs_downloaded"],
            stats["converted"],
            stats["valid"],
            stats["errors"],
        )

    return stats
