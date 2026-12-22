"""bioRxiv/medRxiv API client for preprint fetching."""

from __future__ import annotations

__all__ = [
    "BIORXIV_CATEGORIES",
    "MEDRXIV_CATEGORIES",
    "BiorxivArticle",
    "BiorxivClient",
    "fetch_biorxiv",
    "fetch_medrxiv",
]

import logging
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import requests

from .checkpoint import (
    FetchCheckpoint,
    compute_config_hash,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
    trim_search_results,
)
from .common import RateLimiter, error_code
from .europepmc import EuropePMCClient
from .preprint_files import doi_suffix

if TYPE_CHECKING:
    from collections.abc import Callable

    from .workspace import Workspace

logger = logging.getLogger(__name__)

Server = Literal["biorxiv", "medrxiv"]

# bioRxiv categories (use underscore for spaces in API)
BIORXIV_CATEGORIES = [
    "animal_behavior_and_cognition",
    "biochemistry",
    "bioengineering",
    "bioinformatics",
    "biophysics",
    "cancer_biology",
    "cell_biology",
    "clinical_trials",
    "developmental_biology",
    "ecology",
    "epidemiology",
    "evolutionary_biology",
    "genetics",
    "genomics",
    "immunology",
    "microbiology",
    "molecular_biology",
    "neuroscience",
    "paleontology",
    "pathology",
    "pharmacology_and_toxicology",
    "physiology",
    "plant_biology",
    "scientific_communication_and_education",
    "synthetic_biology",
    "systems_biology",
    "zoology",
]

# medRxiv categories
MEDRXIV_CATEGORIES = [
    "addiction_medicine",
    "allergy_and_immunology",
    "anesthesia",
    "cardiovascular_medicine",
    "dentistry_and_oral_medicine",
    "dermatology",
    "emergency_medicine",
    "endocrinology",
    "epidemiology",
    "forensic_medicine",
    "gastroenterology",
    "genetic_and_genomic_medicine",
    "geriatric_medicine",
    "health_economics",
    "health_informatics",
    "health_policy",
    "health_systems_and_quality_improvement",
    "hematology",
    "hiv_aids",
    "infectious_diseases",
    "intensive_care_and_critical_care_medicine",
    "medical_education",
    "medical_ethics",
    "nephrology",
    "neurology",
    "nursing",
    "nutrition",
    "obstetrics_and_gynecology",
    "occupational_and_environmental_health",
    "oncology",
    "ophthalmology",
    "orthopedics",
    "otolaryngology",
    "pain_medicine",
    "palliative_medicine",
    "pathology",
    "pediatrics",
    "pharmacology_and_therapeutics",
    "primary_care_research",
    "psychiatry_and_clinical_psychology",
    "public_and_global_health",
    "radiology_and_imaging",
    "rehabilitation_medicine_and_physical_therapy",
    "respiratory_medicine",
    "rheumatology",
    "sexual_and_reproductive_health",
    "sports_medicine",
    "surgery",
    "toxicology",
    "transplantation",
    "urology",
]


@dataclass
class BiorxivArticle:
    """bioRxiv/medRxiv article metadata."""

    doi: str  # e.g., "10.1101/2024.01.15.123456"
    title: str
    authors: list[str]
    abstract: str
    category: str
    date: datetime
    version: int = 1
    license: str | None = None
    jatsxml_url: str | None = None  # Direct JATS download URL
    server: Server = "biorxiv"
    published_doi: str | None = None  # If published in journal

    @property
    def pdf_url(self) -> str:
        """Construct PDF download URL."""
        return (
            f"https://www.{self.server}.org/content/{self.doi}v{self.version}.full.pdf"
        )

    @property
    def id_short(self) -> str:
        """Short ID for filenames.

        "10.1101/2024.01.15.123456" -> "2024.01.15.123456"
        """
        return doi_suffix(self.doi)


def _recent_dates(days: int) -> tuple[str, str]:
    """Inclusive date interval covering the most recent N calendar days."""
    if days < 1:
        raise ValueError("days must be positive")
    today = datetime.now().date()
    return (today - timedelta(days=days - 1)).isoformat(), today.isoformat()


def listing_dates(
    start_date: str | None, end_date: str | None, days: int | None
) -> tuple[str, str]:
    """Freeze both bounds of a posting-date listing before paging it."""
    if days or not (start_date or end_date):
        return _recent_dates(days or 30)
    # Both preprint servers began after 2000. The details API needs two
    # dates even when the user wants everything up to an end date.
    end = end_date or datetime.now().strftime("%Y-%m-%d")
    return start_date or min("2000-01-01", end), end


class BiorxivClient:
    """bioRxiv/medRxiv API client with rate limiting.

    Both servers share the same API at api.biorxiv.org.
    """

    BASE_URL = "https://api.biorxiv.org"

    # Be respectful - 1 request per second
    RATE_LIMIT = 1.0

    def __init__(self, server: Server = "biorxiv") -> None:
        """Initialize client.

        Args:
            server: "biorxiv" or "medrxiv".
        """
        self.server = server
        self.limiter = RateLimiter(self.RATE_LIMIT)
        # Why the last request returned None, for the error a caller raises
        self.last_error: Exception | None = None
        self.session = requests.Session()
        from . import __version__

        self.session.headers.update(
            {
                "User-Agent": f"text-fetch/{__version__} (scientific literature acquisition)",
            }
        )

    def _request(self, endpoint: str) -> dict[str, Any] | None:
        """Make API request with rate limiting.

        Args:
            endpoint: API endpoint path.

        Returns:
            JSON response dict or None on failure.
        """
        self.limiter.wait()
        url = f"{self.BASE_URL}{endpoint}"

        self.last_error = None
        try:
            resp = self.session.get(url, timeout=30)
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
        except requests.RequestException as e:
            logger.error("API request failed: %s - %s", url, e)
            self.last_error = e
            return None
        except ValueError as e:
            logger.error("Invalid JSON response: %s", e)
            self.last_error = e
            return None

    def get_recent(
        self,
        days: int = 30,
        category: str | None = None,
        cursor: int = 0,
    ) -> tuple[list[BiorxivArticle], int | None]:
        """Fetch recent articles.

        Args:
            days: Number of recent days.
            category: Optional category filter (use underscore for spaces).
            cursor: Pagination cursor.

        Returns:
            Tuple of (articles, next_cursor). next_cursor is None if no more pages.
        """
        start_date, end_date = _recent_dates(days)
        return self.get_by_date_range(start_date, end_date, category, cursor)

    def get_by_date_range(
        self,
        start_date: str,
        end_date: str,
        category: str | None = None,
        cursor: int = 0,
        *,
        raise_on_error: bool = False,
    ) -> tuple[list[BiorxivArticle], int | None]:
        """Fetch articles by date range.

        Args:
            start_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
            category: Optional category filter.
            cursor: Pagination cursor.
            raise_on_error: Report a failed or incomplete listing page.

        Returns:
            Tuple of (articles, next_cursor).
        """
        endpoint = f"/details/{self.server}/{start_date}/{end_date}/{cursor}"
        if category:
            endpoint += f"?category={category.replace(' ', '_')}"

        data = self._request(endpoint)
        if not raise_on_error:
            return self._parse_response(data, cursor)
        try:
            if data is None:
                raise ValueError("no response") from self.last_error
            rows = data["collection"]
            msg = data["messages"][0]
            status = msg.get("status", "ok")
            if status == "no posts found" and rows == [] and cursor == 0:
                return [], None
            if status != "ok" or not isinstance(rows, list):
                raise ValueError(f"invalid listing (status {status})")
            if not rows and (cursor or int(msg.get("total", 0))):
                raise ValueError("missing promised records")
            return self._parse_response(data, cursor)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise requests.RequestException(
                f"Invalid {self.server} listing at cursor {cursor}: {exc}"
            ) from exc

    def _doi_details(self, doi: str) -> dict[str, Any] | None:
        return self._request(f"/details/{self.server}/{doi}/na")

    def get_by_doi(self, doi: str) -> BiorxivArticle | None:
        """Fetch single article by DOI.

        Args:
            doi: Article DOI (e.g., "10.1101/2024.01.15.123456").

        Returns:
            BiorxivArticle or None if not found.
        """
        doi = self.normalize_doi(doi).casefold()
        data = self._doi_details(doi)
        articles, _ = self._parse_response(data)
        if any(a.doi.casefold() != doi for a in articles) or any(
            row.get("server", self.server).casefold() != self.server
            for row in (data or {}).get("collection", [])
        ):
            raise requests.RequestException(
                f"Record belongs to a different DOI or server than {self.server}/{doi}"
            )
        return max(articles, key=lambda a: a.version, default=None)

    def _latest_by_doi(self, doi: str) -> BiorxivArticle | None:
        """Resolve a discovery hit to the latest version on the requested server."""
        data = self._doi_details(doi)
        if not data:
            raise requests.RequestException(
                f"Could not retrieve {self.server} DOI {doi}"
            )
        try:
            status = data["messages"][0]["status"]
            rows = data["collection"]
            if status == "no posts found" and rows == []:
                return None
            if status != "ok" or not isinstance(rows, list) or not rows:
                raise ValueError(f"unexpected collection or status ({status})")
            for row in rows:
                if (
                    row["doi"].casefold() != doi
                    or row.get("server", self.server).casefold() != self.server
                ):
                    raise ValueError("record belongs to a different DOI or server")
            latest = max(rows, key=lambda row: int(row["version"]))
            return self._parse_item(latest)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise requests.RequestException(
                f"Invalid {self.server} metadata for DOI {doi}: {exc}"
            ) from exc

    def get_by_dois(self, dois: list[str]) -> list[BiorxivArticle]:
        """Fetch multiple articles by DOI.

        Args:
            dois: List of DOIs.

        Returns:
            List of found articles.
        """
        articles = []
        for doi in dois:
            article = self.get_by_doi(doi)
            if article:
                articles.append(article)
        return articles

    def _parse_response(
        self, data: dict[str, Any] | None, cursor: int = 0
    ) -> tuple[list[BiorxivArticle], int | None]:
        """Parse API response into articles.

        Returns:
            Tuple of (articles, next_cursor).
        """
        if not data:
            return [], None

        articles = []
        collection = data.get("collection", [])

        for item in collection:
            try:
                article = self._parse_item(item)
                if article:
                    articles.append(article)
            except Exception as e:
                logger.warning("Failed to parse item: %s", e)

        # Extract next cursor from messages
        next_cursor = None
        messages = data.get("messages", [])
        if messages and collection:
            msg = messages[0]
            current_cursor = int(msg.get("cursor", cursor))
            if current_cursor != cursor:
                raise ValueError(
                    f"Requested cursor {cursor}, received {current_cursor}"
                )
            count = int(msg.get("count", len(collection)))
            if count > 0 and cursor + count < int(msg.get("total", 0)):
                next_cursor = cursor + count

        return articles, next_cursor

    def _parse_item(self, item: dict[str, Any]) -> BiorxivArticle | None:
        """Parse single item from API response."""
        doi = item.get("doi")
        if not doi:
            return None

        # Parse authors (semicolon-separated)
        authors_str = item.get("authors", "")
        authors = [a.strip() for a in authors_str.split(";") if a.strip()]

        # Parse date
        date_str = item.get("date", "")
        try:
            date = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            date = datetime.now()

        # Version
        version = int(item.get("version", 1))

        # Published DOI (if not "NA")
        published = item.get("published")
        published_doi = published if published and published != "NA" else None
        category = item.get("category")

        return BiorxivArticle(
            doi=doi,
            title=item.get("title", ""),
            authors=authors,
            abstract=item.get("abstract", ""),
            category=category if isinstance(category, str) else "",
            date=date,
            version=version,
            license=item.get("license"),
            jatsxml_url=item.get("jatsxml"),
            server=self.server,
            published_doi=published_doi,
        )

    def iter_by_date_range(
        self,
        start_date: str,
        end_date: str,
        category: str | None = None,
        max_results: int | None = None,
    ) -> Iterator[BiorxivArticle]:
        """Iterate through all articles in date range.

        Handles pagination automatically.

        Args:
            start_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
            category: Optional category filter.
            max_results: Maximum articles to yield.

        Yields:
            BiorxivArticle objects.
        """
        cursor = 0
        count = 0

        while True:
            articles, next_cursor = self.get_by_date_range(
                start_date, end_date, category, cursor, raise_on_error=True
            )

            for article in articles:
                yield article
                count += 1
                if max_results and count >= max_results:
                    return

            if next_cursor is None:
                break
            cursor = next_cursor

    def europepmc_query(
        self, query: str, start_date: str | None, end_date: str | None
    ) -> str:
        """The Europe PMC query that discovers this server's preprints."""
        query = f'SRC:PPR AND PUBLISHER:"{self.server}" AND ({query})'
        if start_date or end_date:
            query += f" AND FIRST_PDATE:[{start_date or '*'} TO {end_date or '*'}]"
        return query

    def first_listing_page(
        self, start_date: str, end_date: str, category: str | None = None
    ) -> tuple[list[BiorxivArticle], int]:
        """The first page of a date-range listing and the listing's total.

        Raises:
            requests.RequestException: If the listing fails or is invalid.
        """
        endpoint = f"/details/{self.server}/{start_date}/{end_date}/0"
        if category:
            endpoint += f"?category={category.replace(' ', '_')}"
        data = self._request(endpoint)
        try:
            if data is None:
                raise ValueError("no response") from self.last_error
            msg = data["messages"][0]
            status = msg.get("status", "ok")
            if status == "no posts found":
                return [], 0
            total = int(msg.get("total", 0))
            if status != "ok" or total < 0:
                raise ValueError(f"invalid listing (status {status})")
            articles, _ = self._parse_response(data, 0)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise requests.RequestException(
                f"Invalid {self.server} listing: {exc}"
            ) from exc
        return articles, total

    def search_europepmc(
        self,
        query: str,
        start_date: str | None,
        end_date: str | None,
        category: str | None,
        max_results: int,
    ) -> list[BiorxivArticle]:
        """Discover matching preprints and resolve their DOIs on this server."""
        query = self.europepmc_query(query, start_date, end_date)

        wanted_category = category.replace("_", " ").casefold() if category else None
        articles = []
        seen: set[str] = set()
        for hit in EuropePMCClient().iter_search(
            query, result_type="lite", raise_on_error=True
        ):
            if not hit.doi:
                continue
            if not isinstance(hit.doi, str):
                raise requests.RequestException(
                    f"Invalid DOI on Europe PMC record {hit.id}"
                )
            doi = self.normalize_doi(hit.doi).casefold()
            if doi in seen:
                continue
            seen.add(doi)
            article = self._latest_by_doi(doi)
            if article is None:
                continue
            if (
                wanted_category
                and article.category.replace("_", " ").casefold() != wanted_category
            ):
                continue
            articles.append(article)
            if max_results and len(articles) >= max_results:
                break
        return articles

    def search(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        category: str | None = None,
        days: int | None = None,
        max_results: int = 100,
    ) -> list[BiorxivArticle]:
        """Search for articles.

        Either provide date range OR days (for recent articles).

        Args:
            start_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
            category: Category filter.
            days: Alternative to date range - get N recent days.
            max_results: Maximum results.

        Returns:
            List of matching articles.
        """
        start_date, end_date = listing_dates(start_date, end_date, days)

        return list(
            self.iter_by_date_range(start_date, end_date, category, max_results)
        )

    def download_jats(self, article: BiorxivArticle) -> str | None:
        """Download JATS XML for article.

        Args:
            article: Article with jatsxml_url.

        Returns:
            JATS XML string or None on failure.
        """
        if not article.jatsxml_url:
            logger.debug("No JATS URL for %s", article.doi)
            return None

        self.limiter.wait()

        try:
            resp = self.session.get(article.jatsxml_url, timeout=60)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            logger.warning("Failed to download JATS for %s: %s", article.doi, e)
            return None

    def download_pdf(self, article: BiorxivArticle) -> bytes | None:
        """Download PDF for article.

        Args:
            article: Article to download.

        Returns:
            PDF bytes or None on failure.
        """
        self.limiter.wait()

        try:
            resp = self.session.get(article.pdf_url, timeout=60)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as e:
            logger.warning("Failed to download PDF for %s: %s", article.doi, e)
            return None

    @staticmethod
    def normalize_doi(doi: str) -> str:
        """Normalize DOI format.

        Handles:
        - https://doi.org/10.1101/...
        - doi:10.1101/...
        - 10.1101/...

        Returns:
            Clean DOI (10.1101/...).
        """
        doi = doi.strip()
        # Remove URL prefix
        for prefix in ["https://doi.org/", "http://doi.org/", "doi:"]:
            if doi.lower().startswith(prefix.lower()):
                doi = doi[len(prefix) :]
        return doi


def _fetch_preprints(
    server: Server,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    days: int | None = None,
    dois: list[str] | None = None,
    output_dir: str | Path = "output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    search_query: str | None = None,
) -> dict[str, Any]:
    """Internal function to fetch preprints from bioRxiv or medRxiv.

    Pipeline:
    1. Search API
    2. Download JATS directly (preferred)
    3. Fall back to PDF→GROBID→JATS if no JATS available
    4. Validate and save

    Args:
        server: "biorxiv" or "medrxiv".
        start_date: Start date (YYYY-MM-DD).
        end_date: End date (YYYY-MM-DD).
        category: Category filter.
        days: Alternative - recent N days.
        dois: Alternative - list of DOIs to fetch.
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        grobid_url: GROBID service URL (for PDF fallback).
        xslt_path: Path to tei2jats.xsl.
        max_results: Maximum articles.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(doi, current, total).
        resume: Resume from checkpoint if available.
        update: Fetch by posting date with a seven-day overlap after this
            search's last complete run (requires workspace). A list of ``dois``
            isn't a search, so it is fetched in full and doesn't set the date.
        search_query: Europe PMC author/keyword clauses for preprint discovery.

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

    # Handle update mode - adjust start_date based on last fetch
    search_key = compute_config_hash(
        {
            "start_date": start_date,
            "end_date": end_date,
            "days": days,
            "category": category,
            "query": search_query,
        }
    )
    effective_start_date = start_date
    effective_days = days
    if update and workspace:
        last_fetch = workspace.get_update_since(server, search_key)
        if last_fetch:
            effective_start_date = max(start_date or last_fetch, last_fetch)
            effective_days = None  # Use date range instead of days
            if verbose:
                logger.info("Update mode: fetching papers since %s", last_fetch)
        else:
            if verbose:
                logger.info(
                    "Update mode: no previous fetch, proceeding with full fetch"
                )

    # Initialize stats
    stats: dict[str, Any] = {
        "source": server,
        "articles_found": 0,
        "fetched": 0,
        "jats_direct": 0,
        "pdf_converted": 0,
        "valid": 0,
        "incomplete": 0,
        "skipped": 0,
        "duplicates_skipped": 0,
        "errors": 0,
        "resumed_from": 0,
    }

    # Initialize clients
    client = BiorxivClient(server=server)
    grobid_client = None

    # The next update starts from when this search runs
    searched_at = datetime.now(UTC).isoformat()
    search_limit = max_results + 1 if workspace and max_results else max_results
    try:
        if dois:
            articles = client.get_by_dois([client.normalize_doi(d) for d in dois])
        elif (
            update
            and end_date
            and effective_start_date
            and effective_start_date > end_date
            and effective_start_date != start_date
        ):
            articles = []
        elif search_query:
            search_start = effective_start_date
            search_end = end_date
            if effective_days:
                search_start, search_end = _recent_dates(effective_days)
            articles = client.search_europepmc(
                search_query, search_start, search_end, category, max_results
            )
        else:
            search_end = end_date
            if effective_start_date and not search_end and not effective_days:
                search_end = datetime.now().strftime("%Y-%m-%d")
            articles = client.search(
                start_date=effective_start_date,
                end_date=search_end,
                category=category,
                days=effective_days,
                max_results=search_limit,
            )
    except requests.RequestException as exc:
        stats["errors"] = 1
        stats["search_error"] = f"{server} search failed: {exc}"
        stats["search_error_code"] = error_code(exc)
        logger.error(stats["search_error"])
        return stats

    limited = not dois and trim_search_results(articles, max_results)
    # Each extra Europe PMC candidate requires a separate server DOI lookup.
    # Stop at the requested count and conservatively keep the previous date.
    if (
        workspace
        and not dois
        and search_query
        and max_results
        and len(articles) == max_results
    ):
        logger.warning(
            "Preprint discovery reached its result limit. The workspace update date will stay unchanged."
        )
        limited = True
    stats["articles_found"] = len(articles)

    if verbose:
        logger.info("Found %d articles", len(articles))

    if not articles:
        # A search that found nothing is complete
        if workspace and not dois:
            workspace.update_source_record(
                server, 0, config_hash=search_key, searched_at=searched_at
            )
        return stats

    # Build config for checkpoint
    fetch_config = {
        "server": server,
        "start_date": effective_start_date,
        "end_date": end_date,
        "category": category,
        "days": effective_days,
        "dois": dois,
        "max_results": max_results,
    }

    if search_query:
        fetch_config["search_query"] = search_query

    # Load or create checkpoint
    checkpoint: FetchCheckpoint | None = None
    checkpoint_path = get_checkpoint_path(output_path, server)

    if resume:
        checkpoint = load_checkpoint_if_exists(output_path, server)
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
            source=server,
            total_expected=len(articles),
            output_path=output_path,
        )
        checkpoint.reset_save_tracking()

    # Resolve XSLT path for GROBID fallback - use bundled package resource
    if xslt_path is None:
        from .grobid import get_default_xslt_path

        xslt_path = get_default_xslt_path()

    # Process articles
    validator = JATSValidator()
    total = len(articles)

    with workspace.batch_articles() if workspace else nullcontext():
        for i, article in enumerate(articles):
            if progress_callback:
                progress_callback(article.doi, i, total)

            # Skip papers completed earlier; failed ones are retried
            if checkpoint.should_skip(article.doi):
                stats["skipped"] += 1
                continue

            # Check for duplicate DOI in workspace
            if workspace and workspace.has_doi(article.doi):
                logger.debug("Skipping duplicate DOI: %s", article.doi)
                workspace.record_duplicate_skip(article.doi)
                stats["duplicates_skipped"] += 1
                # Mark as complete in checkpoint to avoid retry
                checkpoint.mark_complete(article.doi)
                continue

            try:
                jats = None

                # Try direct JATS download first
                if article.jatsxml_url:
                    jats = client.download_jats(article)
                    if jats:
                        stats["jats_direct"] += 1

                publisher_jats = bool(jats)
                # Fall back to PDF→GROBID
                if jats is None and xslt_path:
                    if grobid_client is None:
                        grobid_client = GROBIDClient(url=grobid_url)
                        if not grobid_client.is_available():
                            logger.warning(
                                "GROBID not available, skipping PDF fallback"
                            )
                            grobid_client = None

                    if grobid_client:
                        pdf_bytes = client.download_pdf(article)
                        if pdf_bytes:
                            jats = grobid_client.pdf_to_jats(pdf_bytes, xslt_path)
                            if jats:
                                stats["pdf_converted"] += 1

                if jats is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(article.doi, "Failed to fetch JATS or PDF")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue

                result = save_preprint_article(
                    jats,
                    publisher_jats=publisher_jats,
                    source=server,
                    identifier=article.doi,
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
                checkpoint.mark_complete(article.doi)
                checkpoint.save_if_needed(checkpoint_path)

            except Exception as e:
                logger.error("Error processing %s: %s", article.doi, e)
                stats["errors"] += 1
                checkpoint.mark_failed(article.doi, str(e))
                checkpoint.save_if_needed(checkpoint_path)

    stats["fetched"] = stats["valid"] + stats["incomplete"]

    # Keep the checkpoint until every paper is complete, so --resume
    # retries the failed and unfinished papers and skips the rest
    ids = [a.doi for a in articles]
    if finish_checkpoint(checkpoint, output_path, ids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # Update workspace source record only if no errors
    if workspace and not dois and stats["errors"] == 0 and not limited:
        workspace.update_source_record(
            server, stats["fetched"], config_hash=search_key, searched_at=searched_at
        )

    if verbose:
        logger.info(
            "Fetch complete: %d direct JATS, %d via GROBID, %d valid, %d errors",
            stats["jats_direct"],
            stats["pdf_converted"],
            stats["valid"],
            stats["errors"],
        )

    return stats


def fetch_biorxiv(
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    days: int | None = None,
    dois: list[str] | None = None,
    output_dir: str | Path = "biorxiv_output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    search_query: str | None = None,
) -> dict[str, Any]:
    """Fetch bioRxiv articles and save as JATS.

    Pipeline:
    1. Search bioRxiv API
    2. Download JATS directly (preferred)
    3. Fall back to PDF→GROBID→JATS if no JATS available
    4. Validate and save

    Args:
        start_date: Start date (YYYY-MM-DD).
        end_date: End date (YYYY-MM-DD).
        category: Category filter.
        days: Alternative - recent N days.
        dois: Alternative - list of DOIs to fetch.
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        grobid_url: GROBID service URL (for PDF fallback).
        xslt_path: Path to tei2jats.xsl.
        max_results: Maximum articles.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(doi, current, total).
        resume: Resume from checkpoint if available.
        update: Fetch by posting date with a seven-day overlap after this
            search's last complete run (requires workspace). A list of ``dois``
            isn't a search, so it is fetched in full and doesn't set the date.
        search_query: Europe PMC author/keyword clauses for preprint discovery.

    Returns:
        Statistics dict.
    """
    return _fetch_preprints(
        server="biorxiv",
        start_date=start_date,
        end_date=end_date,
        category=category,
        days=days,
        dois=dois,
        output_dir=output_dir,
        workspace=workspace,
        grobid_url=grobid_url,
        xslt_path=xslt_path,
        max_results=max_results,
        verbose=verbose,
        progress_callback=progress_callback,
        resume=resume,
        update=update,
        search_query=search_query,
    )


def fetch_medrxiv(
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    days: int | None = None,
    dois: list[str] | None = None,
    output_dir: str | Path = "medrxiv_output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    search_query: str | None = None,
) -> dict[str, Any]:
    """Fetch medRxiv articles and save as JATS.

    See fetch_biorxiv for full documentation.
    """
    return _fetch_preprints(
        server="medrxiv",
        start_date=start_date,
        end_date=end_date,
        category=category,
        days=days,
        dois=dois,
        output_dir=output_dir,
        workspace=workspace,
        grobid_url=grobid_url,
        xslt_path=xslt_path,
        max_results=max_results,
        verbose=verbose,
        progress_callback=progress_callback,
        resume=resume,
        update=update,
        search_query=search_query,
    )
