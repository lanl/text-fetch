"""ChemRxiv API client for preprint fetching."""

from __future__ import annotations

__all__ = [
    "CHEMRXIV_CATEGORIES",
    "ChemrxivArticle",
    "ChemrxivClient",
    "fetch_chemrxiv",
    "get_category_id",
    "get_category_ids",
]

import logging
import re
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urljoin, urlsplit

import requests
from lxml import etree, html

from .checkpoint import (
    FetchCheckpoint,
    compute_config_hash,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
    trim_search_results,
)
from .common import RateLimiter, error_code

if TYPE_CHECKING:
    from .workspace import Workspace

logger = logging.getLogger(__name__)

# ChemRxiv categories with their IDs
# Note: IDs may need verification against live API
CHEMRXIV_CATEGORIES: dict[str, int] = {
    "analytical_chemistry": 1,
    "biochemistry": 2,
    "biological_chemistry": 3,
    "catalysis": 4,
    "chemical_biology": 5,
    "chemical_engineering": 6,
    "chemical_physics": 7,
    "computational_chemistry": 8,
    "earth_space_chemistry": 9,
    "electrochemistry": 10,
    "energy": 11,
    "environmental_chemistry": 12,
    "inorganic_chemistry": 13,
    "materials_chemistry": 14,
    "medicinal_chemistry": 15,
    "nanoscience": 16,
    "organic_chemistry": 17,
    "organometallic_chemistry": 18,
    "physical_chemistry": 19,
    "polymer_chemistry": 20,
    "supramolecular_chemistry": 21,
    "theoretical_chemistry": 22,
}


def get_category_id(name: str) -> int | None:
    """Get category ID by name.

    Args:
        name: Category name (case-insensitive, spaces/underscores OK).

    Returns:
        Category ID or None if not found.
    """
    normalized = name.lower().replace(" ", "_").replace("-", "_")
    return CHEMRXIV_CATEGORIES.get(normalized)


def get_category_ids(names: list[str]) -> list[int]:
    """Get category IDs for a list of names.

    Args:
        names: List of category names.

    Returns:
        List of found category IDs.
    """
    ids = []
    for name in names:
        cat_id = get_category_id(name)
        if cat_id is not None:
            ids.append(cat_id)
    return ids


@dataclass
class ChemrxivArticle:
    """ChemRxiv article metadata."""

    item_id: str  # e.g., "item_2024-abc123"
    doi: str  # e.g., "10.26434/chemrxiv-2024-abc123"
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    subjects: list[str]
    published_date: datetime
    version: int = 1
    license: str | None = None
    pdf_url: str | None = None

    @property
    def id_short(self) -> str:
        """Short ID for filenames."""
        # "item_2024-abc123" -> "2024-abc123"
        return self.item_id.removeprefix("item_")


class ChemrxivClient:
    """Search ChemRxiv DOI registrations through the Crossref REST API."""

    BASE_URL = "https://api.crossref.org"
    WORKS = "/prefixes/10.26434/works"
    RATE_LIMIT = 1.0
    CATEGORY_ERROR = (
        "Crossref does not provide ChemRxiv category filters. "
        "Use a search term or posting-date range."
    )

    def __init__(self) -> None:
        self.limiter = RateLimiter(self.RATE_LIMIT)
        self.session = requests.Session()
        from . import __version__

        self.session.headers.update(
            {
                "User-Agent": f"text-fetch/{__version__} (https://github.com/lanl/text-fetch)"
            }
        )

    def _request(
        self, endpoint: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.limiter.wait()
        response = self.session.get(
            f"{self.BASE_URL}{endpoint}", params=params, timeout=30
        )
        response.raise_for_status()
        data = response.json()
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, dict):
            raise requests.RequestException("Invalid Crossref response")
        return message

    def _search_page(
        self,
        term: str | None,
        category_ids: list[int] | None,
        date_from: str | None,
        date_to: str | None,
        rows: int,
        *,
        cursor: str | None = None,
        skip: int = 0,
    ) -> tuple[list, int, str | None]:
        if category_ids:
            raise requests.RequestException(self.CATEGORY_ERROR)
        filters = ["type:posted-content"]
        for name, value in (
            ("from-posted-date", date_from),
            ("until-posted-date", date_to),
        ):
            if value:
                filters.append(f"{name}:{value}")
        params: dict[str, Any] = {
            "filter": ",".join(filters),
            "rows": min(rows, 50),
            "sort": "created",
            "order": "desc",
        }
        if term:
            params["query.bibliographic"] = term
        if cursor is not None:
            params["cursor"] = cursor
        else:
            params["offset"] = skip
        message = self._request(self.WORKS, params)
        items = message.get("items")
        total = message.get("total-results")
        if not isinstance(items, list) or not isinstance(total, int) or total < 0:
            raise requests.RequestException("Invalid Crossref works page")
        return items, total, message.get("next-cursor")

    def search(
        self,
        term: str | None = None,
        category_ids: list[int] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 50,
        skip: int = 0,
    ) -> tuple[list[ChemrxivArticle], int]:
        """Return a page of ChemRxiv registrations and the search hit count.

        Date bounds are inclusive posting dates. Crossref permits offsets up to
        10,000. Use iter_search to page through a larger set.
        """
        if category_ids:
            raise ValueError(self.CATEGORY_ERROR)
        try:
            rows, total, _ = self._search_page(
                term, category_ids, date_from, date_to, limit, skip=skip
            )
        except requests.RequestException as exc:
            logger.error("Crossref search failed: %s", exc)
            return [], 0
        return [a for row in rows if (a := self._parse_item(row)) is not None], total

    def iter_search(
        self,
        term: str | None = None,
        category_ids: list[int] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        max_results: int | None = None,
    ) -> Iterator[ChemrxivArticle]:
        """Iterate over Crossref cursor pages, newest DOI registrations first."""
        size = min(max_results or 50, 50)
        cursor = "*"
        received = yielded = 0
        previous_ids: list[str] = []
        while True:
            rows, total, next_cursor = self._search_page(
                term, category_ids, date_from, date_to, size, cursor=cursor
            )
            ids = [row.get("DOI", "") if isinstance(row, dict) else "" for row in rows]
            if rows and ids == previous_ids:
                raise requests.RequestException("Crossref repeated a search page")
            for row in rows:
                article = self._parse_item(row)
                if article is not None:
                    yield article
                    yielded += 1
                    if max_results and yielded >= max_results:
                        return
            received += len(rows)
            if received >= total:
                return
            if not rows or not next_cursor:
                raise requests.RequestException(
                    f"Crossref search ended after {received} of {total} records"
                )
            # A Crossref cursor may stay the same while serving a new page.
            previous_ids = ids
            cursor = next_cursor

    @staticmethod
    def normalize_id(item_id: str) -> str:
        """Return an item_ identifier for a ChemRxiv DOI, short ID or article URL."""
        value = item_id.strip()
        if "://" in value:
            url = urlsplit(value)
            if url.hostname not in (
                "doi.org",
                "dx.doi.org",
                "chemrxiv.org",
                "www.chemrxiv.org",
            ):
                raise ValueError(f"Not a ChemRxiv URL: {item_id}")
            value = unquote(url.path.lstrip("/"))
            if "10.26434/" in value.lower():
                value = value[value.lower().index("10.26434/") :]
            else:
                value = value.rsplit("/", 1)[-1]
        value = value.lower().removeprefix("doi:").removeprefix("item_")
        value = (
            value.removeprefix("10.26434/")
            .removeprefix("chemrxiv-")
            .removeprefix("chemrxiv.")
        )
        if not re.fullmatch(r"(?:[0-9]{4}-[a-z0-9-]+|[0-9]+)(?:[./]v[0-9]+)?", value):
            raise ValueError(
                f"Unrecognized ChemRxiv identifier {item_id!r}. Supply the ChemRxiv DOI."
            )
        return f"item_{value}"

    def get_by_id(self, item_id: str) -> ChemrxivArticle | None:
        """Resolve a DOI, publisher article URL or DOI-derived short ID."""
        short = self.normalize_id(item_id).removeprefix("item_")
        sep = "-" if "-" in short else "."
        return self.get_by_doi(f"10.26434/chemrxiv{sep}{short}")

    def get_by_doi(self, doi: str) -> ChemrxivArticle | None:
        """Resolve the exact registered version of a ChemRxiv DOI."""
        doi = doi.strip().lower()
        if not doi.startswith(("10.26434/chemrxiv.", "10.26434/chemrxiv-")):
            raise ValueError(f"Not a ChemRxiv DOI: {doi!r}")
        try:
            record = self._request(f"/works/{quote(doi, safe='/')}")
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            raise
        if str(record.get("DOI", "")).lower() != doi:
            raise requests.RequestException(
                f"Crossref returned a different DOI for {doi}"
            )
        return self._parse_item(record)

    @staticmethod
    def _parse_item(item: dict[str, Any]) -> ChemrxivArticle | None:
        """Read metadata, posting date and a deposited PDF link from a Crossref work."""
        if not isinstance(item, dict):
            raise requests.RequestException("Malformed Crossref work")
        doi = str(item.get("DOI", "")).lower()
        if not doi.startswith(("10.26434/chemrxiv.", "10.26434/chemrxiv-")):
            return None
        try:
            year, month, day = item["posted"]["date-parts"][0]
            published = datetime(year, month, day, tzinfo=UTC)
            item_id = ChemrxivClient.normalize_id(doi)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise requests.RequestException(
                f"Invalid ChemRxiv DOI or posting date for {doi}"
            ) from exc
        authors = [
            a.get("name") or " ".join(filter(None, (a.get("given"), a.get("family"))))
            for a in item.get("author", [])
        ]
        abstract = item.get("abstract") or ""
        if "<" in abstract:
            try:
                element = html.fragment_fromstring(abstract, create_parent="div")
                abstract = " ".join(element.text_content().split())
            except (ValueError, etree.ParserError):
                pass
        pdf_url = None
        for link in item.get("link", []):
            url = link.get("URL", "")
            path = urlsplit(url).path.lower()
            if url.startswith(("https://", "http://")) and (
                link.get("content-type") == "application/pdf"
                or "/doi/pdf/" in path
                or path.endswith(".pdf")
            ):
                pdf_url = url
                break
        version = re.search(r"[-./]v([0-9]+)$", doi)
        return ChemrxivArticle(
            item_id=item_id,
            doi=doi,
            title=(item.get("title") or [""])[0],
            authors=[name for name in authors if name],
            abstract=abstract,
            categories=[],
            subjects=item.get("subject", []),
            published_date=published,
            version=int(version[1]) if version else 1,
            license=next(
                (entry["URL"] for entry in item.get("license", []) if entry.get("URL")),
                None,
            ),
            pdf_url=pdf_url,
        )

    def _get_pdf(self, url: str) -> bytes:
        self.limiter.wait()
        response = self.session.get(url, timeout=60)
        response.raise_for_status()
        content: bytes = response.content
        if not content.lstrip().startswith(b"%PDF-"):
            raise requests.RequestException(f"The response from {url} was not a PDF")
        return content

    def _repository_pdfs(self, article: ChemrxivArticle) -> Iterator[str]:
        """Find open mirrors whose own page identifies the exact DOI and file."""
        self.limiter.wait()
        response = self.session.get(
            f"https://api.openalex.org/works/https://doi.org/{quote(article.doi, safe='/')}",
            timeout=30,
        )
        response.raise_for_status()
        work = response.json()
        requested = article.doi.casefold()
        if (
            not isinstance(work, dict)
            or str(work.get("doi")).casefold() != f"https://doi.org/{requested}"
        ):
            # OpenAlex may consolidate the preprint with another version.
            return
        for loc in work.get("locations") or []:
            if (
                not isinstance(loc, dict)
                or not loc.get("is_oa")
                or (loc.get("source") or {}).get("type") != "repository"
            ):
                continue
            pdf = loc.get("pdf_url") or ""
            landing = loc.get("landing_page_url") or ""
            if (
                not pdf.startswith("https://")
                or not landing.startswith("https://")
                or pdf == article.pdf_url
                or pdf == landing
            ):
                continue
            try:
                self.limiter.wait()
                page = self.session.get(landing, timeout=30)
                page.raise_for_status()
                doc = html.fromstring(page.content)
            except (requests.RequestException, etree.ParserError, ValueError) as exc:
                logger.info("Could not read repository record %s: %s", landing, exc)
                continue
            meta = [
                (m.get("name", "").lower(), m.get("content", "").strip())
                for m in doc.iter("meta")
            ]
            if not any(
                name in ("citation_doi", "dc.identifier", "dc.identifier.doi")
                and unquote(value)
                .lower()
                .removeprefix("https://doi.org/")
                .removeprefix("doi:")
                == requested
                for name, value in meta
            ):
                continue
            links = [a.get("href", "") for a in doc.iter("a")]
            links.extend(
                value
                for name, value in meta
                if name in ("citation_pdf_url", "dc.identifier")
            )
            if any(urljoin(page.url, link) == pdf for link in links):
                yield pdf

    def download_pdf(self, article: ChemrxivArticle) -> bytes | None:
        """Try the deposited PDF and then DOI-verified open repository copies."""
        if article.pdf_url:
            try:
                return self._get_pdf(article.pdf_url)
            except requests.RequestException as exc:
                logger.info("Publisher PDF unavailable for %s: %s", article.doi, exc)
        try:
            for url in self._repository_pdfs(article):
                try:
                    return self._get_pdf(url)
                except requests.RequestException as exc:
                    logger.info("Repository PDF unavailable at %s: %s", url, exc)
        except requests.RequestException as exc:
            logger.warning("OpenAlex lookup failed for %s: %s", article.doi, exc)
        logger.warning("No downloadable PDF for %s", article.doi)
        return None


def fetch_chemrxiv(
    term: str | None = None,
    category_ids: list[int] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    item_ids: list[str] | None = None,
    output_dir: str | Path = "chemrxiv_output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
) -> dict[str, Any]:
    """Fetch ChemRxiv articles and convert to JATS.

    Pipeline:
    1. Search ChemRxiv API
    2. Download PDFs
    3. Convert via GROBID → JATS
    4. Validate and save

    Args:
        term: Search query.
        category_ids: Filter by category IDs.
        date_from: Start date (YYYY-MM-DD).
        date_to: End date (YYYY-MM-DD).
        item_ids: Alternative - list of item IDs to fetch.
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        grobid_url: GROBID service URL.
        xslt_path: Path to tei2jats.xsl.
        max_results: Maximum articles.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(item_id, current, total).
        resume: Resume from checkpoint if available.
        update: Fetch by posting date with a seven-day overlap after this
            search's last complete run (requires workspace). A list of ``item_ids``
            isn't a search, so it is fetched in full and doesn't set the
            date.

    Returns:
        Statistics dict.
    """
    from .grobid import GROBIDClient
    from .pmc import JATSValidator, ValidationStatus, save_preprint_article

    # Determine output path and search_id
    search_id: str | None
    if workspace:
        search_id = workspace._get_next_search_id()
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        search_id = None

    # Handle update mode - adjust date_from based on last fetch
    search_key = compute_config_hash(
        {
            "term": term,
            "category_ids": sorted(category_ids or []),
            "date_from": date_from,
            "date_to": date_to,
        }
    )
    effective_date_from = date_from
    if update and workspace:
        last_fetch = workspace.get_update_since("chemrxiv", search_key)
        if last_fetch:
            # Start at the later of the requested date and the last fetch
            effective_date_from = max(date_from or last_fetch, last_fetch)
            if verbose:
                logger.info("Update mode: fetching papers since %s", last_fetch)
        else:
            if verbose:
                logger.info(
                    "Update mode: no previous fetch, proceeding with full fetch"
                )

    # Initialize stats
    stats: dict[str, Any] = {
        "source": "chemrxiv",
        "articles_found": 0,
        "pdfs_downloaded": 0,
        "converted": 0,
        "valid": 0,
        "incomplete": 0,
        "skipped": 0,
        "duplicates_skipped": 0,
        "errors": 0,
        "resumed_from": 0,
    }

    # Initialize clients
    client = ChemrxivClient()

    # Get articles. The next update starts from when this search runs.
    searched_at = datetime.now(UTC).isoformat()
    if item_ids:
        articles = []
        for item_id in item_ids:
            try:
                article = client.get_by_id(item_id)
                if article is None:
                    raise ValueError("DOI not found in Crossref")
            except (ValueError, requests.RequestException) as exc:
                logger.error("Could not fetch ChemRxiv item %s: %s", item_id, exc)
                stats["errors"] += 1
                continue
            articles.append(article)
    elif (
        update
        and date_to
        and effective_date_from
        and effective_date_from > date_to
        and effective_date_from != date_from
    ):
        articles = []
    else:
        try:
            articles = list(
                client.iter_search(
                    term=term,
                    category_ids=category_ids,
                    date_from=effective_date_from,
                    date_to=date_to,
                    max_results=max_results + 1
                    if workspace and max_results
                    else max_results,
                )
            )
        except requests.RequestException as exc:
            stats["errors"] = 1
            stats["search_error"] = f"ChemRxiv search failed: {exc}"
            stats["search_error_code"] = error_code(exc)
            logger.error(stats["search_error"])
            return stats

    limited = not item_ids and trim_search_results(articles, max_results)
    stats["articles_found"] = len(articles)

    if verbose:
        logger.info("Found %d articles", len(articles))

    if not articles:
        # A search that found nothing is complete
        if workspace and not item_ids:
            workspace.update_source_record(
                "chemrxiv", 0, config_hash=search_key, searched_at=searched_at
            )
        return stats

    # Build config for checkpoint
    fetch_config = {
        "term": term,
        "category_ids": category_ids,
        "date_from": effective_date_from,
        "date_to": date_to,
        "item_ids": item_ids,
        "max_results": max_results,
    }

    # Load or create checkpoint
    checkpoint: FetchCheckpoint | None = None
    checkpoint_path = get_checkpoint_path(output_path, "chemrxiv")

    if resume:
        checkpoint = load_checkpoint_if_exists(output_path, "chemrxiv")
        if checkpoint:
            # Validate config hasn't changed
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
            source="chemrxiv",
            total_expected=len(articles),
            output_path=output_path,
        )
        checkpoint.reset_save_tracking()

    # Resolve XSLT path - use bundled package resource
    if xslt_path is None:
        from .grobid import get_default_xslt_path

        xslt_path = get_default_xslt_path()

    # Initialize GROBID
    grobid_client = GROBIDClient(url=grobid_url)
    if not grobid_client.is_available():
        msg = f"GROBID not available at {grobid_client.url}"
        raise RuntimeError(msg)

    # Process articles
    validator = JATSValidator()
    total = len(articles)

    with workspace.batch_articles() if workspace else nullcontext():
        for i, article in enumerate(articles):
            if progress_callback:
                progress_callback(article.item_id, i, total)

            # Skip papers completed earlier; failed ones are retried
            if checkpoint.should_skip(article.item_id):
                stats["skipped"] += 1
                continue

            # Check for duplicate DOI in workspace
            if workspace and article.doi and workspace.has_doi(article.doi):
                logger.debug("Skipping duplicate DOI: %s", article.doi)
                workspace.record_duplicate_skip(article.doi)
                stats["duplicates_skipped"] += 1
                # Mark as complete in checkpoint to avoid retry
                checkpoint.mark_complete(article.item_id)
                continue

            try:
                # Download PDF
                pdf_bytes = client.download_pdf(article)
                if pdf_bytes is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(article.item_id, "Failed to download PDF")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue
                stats["pdfs_downloaded"] += 1

                # Convert to JATS via GROBID
                jats = grobid_client.pdf_to_jats(pdf_bytes, xslt_path)
                if jats is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(article.item_id, "GROBID conversion failed")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue
                stats["converted"] += 1

                result = save_preprint_article(
                    jats,
                    source="chemrxiv",
                    identifier=article.id_short,
                    doi=article.doi,
                    output_dir=output_path,
                    validator=validator,
                    workspace=workspace,
                    search_id=search_id,
                )
                if result.duplicate_skipped:
                    stats["duplicates_skipped"] += 1
                elif result.status == ValidationStatus.VALID:
                    stats["valid"] += 1
                else:
                    stats["incomplete"] += 1

                # Mark complete and save checkpoint periodically
                checkpoint.mark_complete(article.item_id)
                checkpoint.save_if_needed(checkpoint_path)

            except Exception as e:
                logger.error("Error processing %s: %s", article.item_id, e)
                stats["errors"] += 1
                checkpoint.mark_failed(article.item_id, str(e))
                checkpoint.save_if_needed(checkpoint_path)

    # Keep the checkpoint until every paper is complete, so --resume
    # retries the failed and unfinished papers and skips the rest
    ids = [a.item_id for a in articles]
    if finish_checkpoint(checkpoint, output_path, ids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # Update workspace source record only if no errors
    if workspace and not item_ids and not limited and stats["errors"] == 0:
        workspace.update_source_record(
            "chemrxiv",
            stats["valid"] + stats["incomplete"],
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
