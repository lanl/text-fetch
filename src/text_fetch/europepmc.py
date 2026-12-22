"""Europe PMC API client for full-text article fetching.

Europe PMC (European PubMed Central) provides access to ~39 million life
sciences records with native JATS XML full-text (no GROBID needed).

Key advantages over NCBI PMC:
- Native JATS XML output
- Cursor-based pagination (fast for deep queries)
- Lucene query syntax
- No documented rate limit (we use 5 req/sec to be respectful)
"""

from __future__ import annotations

__all__ = [
    "EuropePMCClient",
    "EuropePMCArticle",
    "ExpansionResult",
    "IncompleteListError",
    "PmcidResolution",
    "expand_papers",
    "fetch_europepmc",
    "filter_full_text_since",
    "resolve_expanded_pmcids",
]

import contextlib
import logging
from collections.abc import Callable, Collection, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import requests

from .authors import Author, AuthorMatcher, AuthorPaper, epmc_author
from .common import RateLimiter, error_code, normalize_pmcid
from .publication_types import NO_TYPE_FILTERS, TypeSelection, ordered_items
from .query import DateRange

if TYPE_CHECKING:
    from .workspace import Workspace

logger = logging.getLogger(__name__)


class IncompleteListError(RuntimeError):
    """A citation or reference list could not be read in full.

    Raised when a page request fails, or when pages run out before
    ``hitCount`` items arrived, so a partial list is never mistaken for the
    whole one.

    Attributes:
        items: The items read before the failure.
    """

    def __init__(
        self, message: str, items: list[dict], total: int | None = None
    ) -> None:
        super().__init__(message)
        self.items = items
        self.total = total


@dataclass
class EuropePMCArticle:
    """Europe PMC article metadata."""

    id: str  # Internal ID
    source: str  # MED, PMC, PPR, etc.
    pmid: str | None
    pmcid: str | None
    doi: str | None
    title: str
    authors: list[str]
    abstract: str
    journal: str
    pub_year: int | None
    first_publication_date: datetime | None
    is_open_access: bool
    has_full_text: bool
    author_details: list[Author] = field(default_factory=list)
    publication_types: list[str] = field(default_factory=list)

    @property
    def id_for_filename(self) -> str:
        """ID suitable for filename."""
        if self.pmcid:
            return self.pmcid
        if self.pmid:
            return f"PMID{self.pmid}"
        return f"EPMC{self.id}"


class _PartialSearchPage(requests.RequestException):
    """A valid cursor page containing one or more unreadable records."""

    def __init__(
        self,
        cursor: str,
        articles: list[EuropePMCArticle],
        next_cursor: str | None,
        total: int,
        received: int,
    ) -> None:
        super().__init__(f"Invalid search records for cursor {cursor}")
        self.page = articles, next_cursor, total
        self.received = received


@dataclass
class ExpansionResult:
    """Result of citation/reference expansion.

    Attributes:
        expanded_papers: Papers discovered through expansion, grouped by depth.
        config: Expansion configuration used.
        seed_coverage: Statistics about seed paper citation/reference availability.
        expansion_stats: Statistics about the expansion results.
        id_issues: Problems encountered with paper identifiers.
        layers: Summary of papers at each depth level.
    """

    expanded_papers: dict[int, list[dict]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    seed_coverage: dict[str, Any] = field(default_factory=dict)
    expansion_stats: dict[str, Any] = field(default_factory=dict)
    id_issues: dict[str, list[str]] = field(default_factory=dict)
    layers: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_expanded(self) -> int:
        """Total number of unique expanded papers."""
        return sum(len(papers) for papers in self.expanded_papers.values())

    @property
    def all_papers(self) -> list[dict]:
        """Flat list of all expanded papers."""
        result: list[dict] = []
        for papers in self.expanded_papers.values():
            result.extend(papers)
        return result


class EuropePMCClient:
    """Europe PMC REST API client.

    Provides search and full-text download from Europe PMC.

    Example:
        >>> client = EuropePMCClient()
        >>> articles, next_cursor, total = client.search('AUTH:"hlavacek ws"')
        >>> for article in articles:
        ...     print(article.title)
    """

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"

    # Europe PMC doesn't document rate limits, but be respectful
    # Can likely handle 5-10 req/sec safely
    RATE_LIMIT = 5.0

    def __init__(self) -> None:
        """Initialize client."""
        self.limiter = RateLimiter(self.RATE_LIMIT)
        self.session = requests.Session()
        # Why the last request returned None, for the error a caller raises
        self.last_error: Exception | None = None
        from . import __version__

        self.session.headers.update(
            {
                "User-Agent": (
                    f"text-fetch/{__version__} (scientific literature acquisition)"
                ),
                "Accept": "application/json, application/xml",
            }
        )

    def _request(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 5,
        retry_delay: float = 30.0,
    ) -> dict[str, Any] | None:
        """Make API request with rate limiting and retry for transient errors.

        Args:
            endpoint: API endpoint path.
            params: Query parameters.
            max_retries: Number of retries for 502, 503, 504, or a timeout.
            retry_delay: Seconds to wait between retries.

        Returns:
            JSON response dict or None on failure.
        """
        import time

        url = f"{self.BASE_URL}{endpoint}"
        self.last_error = None

        for attempt in range(max_retries + 1):
            self.limiter.wait()

            try:
                resp = self.session.get(url, params=params, timeout=30)
                resp.raise_for_status()
                result: dict[str, Any] = resp.json()
                return result

            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else None
                # Transient errors - retry
                if status_code in (502, 503, 504) and attempt < max_retries:
                    logger.warning(
                        "API returned %d, retrying in %.0fs (%d/%d): %s",
                        status_code,
                        retry_delay,
                        attempt + 1,
                        max_retries,
                        url,
                    )
                    time.sleep(retry_delay)
                    continue
                logger.error("API request failed: %s - %s", url, e)
                self.last_error = e
                return None

            except (requests.exceptions.Timeout, requests.exceptions.ReadTimeout) as e:
                if attempt < max_retries:
                    logger.warning(
                        "Request timed out, retrying in %.0fs (%d/%d): %s",
                        retry_delay,
                        attempt + 1,
                        max_retries,
                        url,
                    )
                    time.sleep(retry_delay)
                    continue
                logger.error(
                    "API request timed out after %d retries: %s", max_retries, url
                )
                self.last_error = e
                return None

            except requests.RequestException as e:
                logger.error("API request failed: %s - %s", url, e)
                self.last_error = e
                return None

            except ValueError as e:
                logger.error("Invalid JSON response: %s", e)
                self.last_error = e
                return None

        return None

    def _request_xml(self, endpoint: str) -> str | None:
        """Make API request expecting XML response."""
        self.limiter.wait()
        url = f"{self.BASE_URL}{endpoint}"

        try:
            resp = self.session.get(url, timeout=60)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            logger.error("API request failed: %s - %s", url, e)
            return None

    def search(
        self,
        query: str,
        page_size: int = 100,
        cursor: str = "*",
        result_type: str = "core",
        *,
        raise_on_error: bool = False,
    ) -> tuple[list[EuropePMCArticle], str | None, int]:
        """Search for articles.

        Args:
            query: Lucene query string.
            page_size: Results per page (max 1000).
            cursor: Cursor for pagination (* for start).
            result_type: "core" for full metadata, "lite" for minimal.
            raise_on_error: Raise if the service fails to return a search page.

        Returns:
            Tuple of (articles, next_cursor, total_count).
            next_cursor is None if no more results.
        """
        params = {
            "query": query,
            "format": "json",
            "pageSize": min(page_size, 1000),
            "cursorMark": cursor,
            "resultType": result_type,
        }

        data = self._request("/search", params)
        if not raise_on_error:
            return self._parse_search_response(data, cursor)

        try:
            if data is None:
                raise ValueError("no response") from self.last_error
            total = data["hitCount"]
            records = data["resultList"]["result"]
            if not isinstance(total, int) or total < 0 or not isinstance(records, list):
                raise ValueError("invalid hitCount or result list")
            articles, next_cursor, _ = self._parse_search_response(data, cursor)
            if len(records) > total:
                raise ValueError("invalid search records")
            if len(records) != len(articles):
                raise _PartialSearchPage(
                    cursor, articles, next_cursor, total, len(records)
                )
            return articles, next_cursor, total
        except (KeyError, TypeError, ValueError) as exc:
            raise requests.RequestException(
                f"Invalid Europe PMC search page for cursor {cursor}: {exc}"
            ) from exc

    def iter_search(
        self,
        query: str,
        max_results: int | None = None,
        page_size: int = 100,
        *,
        result_type: str = "core",
        raise_on_error: bool = False,
    ) -> Iterator[EuropePMCArticle]:
        """Iterate through all search results.

        Handles cursor pagination automatically.

        Args:
            query: Lucene query string.
            max_results: Maximum articles to yield.
            page_size: Results per page.
            result_type: "core" for full metadata, "lite" for minimal.
            raise_on_error: Raise if any search page fails.

        Yields:
            EuropePMCArticle objects.
        """
        cursor = "*"
        count = 0
        received = 0
        incomplete = False
        while True:
            try:
                articles, next_cursor, total = self.search(
                    query=query,
                    page_size=page_size,
                    cursor=cursor,
                    result_type=result_type,
                    raise_on_error=raise_on_error,
                )
                rows = len(articles)
            except _PartialSearchPage as exc:
                # Retain usable records across pages and report the shortfall
                # after consumers have had a chance to match their requested IDs.
                articles, next_cursor, total = exc.page
                rows = exc.received
                incomplete = True
            received += rows
            for article in articles:
                yield article
                count += 1
                if max_results and count >= max_results:
                    break
            if max_results and count >= max_results:
                break
            if raise_on_error:
                if received >= total:
                    break
                if not rows or next_cursor is None:
                    raise requests.RequestException(
                        f"Europe PMC search ended after {received} of {total} records"
                    )
            if next_cursor is None or next_cursor == cursor:
                break
            cursor = next_cursor

        if raise_on_error and incomplete:
            raise requests.RequestException(
                "Invalid search records in Europe PMC response"
            )

    def _parse_search_response(
        self,
        data: dict[str, Any] | None,
        current_cursor: str,
    ) -> tuple[list[EuropePMCArticle], str | None, int]:
        """Parse search response."""
        if not data:
            return [], None, 0

        total = data.get("hitCount", 0)
        next_cursor = data.get("nextCursorMark")

        # If cursor unchanged, no more results
        if next_cursor == current_cursor:
            next_cursor = None

        articles = []
        result_list = data.get("resultList", {}).get("result", [])

        for item in result_list:
            try:
                article = self._parse_article(item)
                if article:
                    articles.append(article)
            except Exception as e:
                logger.warning("Failed to parse article: %s", e)

        return articles, next_cursor, total

    def _parse_article(self, item: dict[str, Any]) -> EuropePMCArticle | None:
        """Parse single article from response."""
        article_id = item.get("id")
        if not article_id:
            return None
        if any(
            item.get(key) is not None and not isinstance(item[key], str | int)
            for key in ("pmid", "pmcid")
        ):
            raise ValueError("expected string PMID and PMCID fields")

        # Parse authors from authorString or authorList
        authors = []
        if item.get("authorList"):
            for author in item["authorList"].get("author", []):
                first = author.get("firstName", "")
                last = author.get("lastName", "")
                name = f"{first} {last}".strip()
                if name:
                    authors.append(name)
        elif item.get("authorString"):
            # Fall back to author string parsing
            authors = [a.strip() for a in item["authorString"].split(",")]

        # Parse publication date
        pub_date = None
        date_str = item.get("firstPublicationDate")
        if date_str:
            with contextlib.suppress(ValueError):
                pub_date = datetime.strptime(date_str, "%Y-%m-%d")

        # Parse year
        pub_year = None
        year_str = item.get("pubYear")
        if year_str:
            with contextlib.suppress(ValueError):
                pub_year = int(year_str)

        # PMC-source articles always have full-text (PMC doesn't accept without it)
        # but API sometimes returns hasFullText=null for PMC articles
        source = item.get("source", "")
        has_full_text = item.get("hasFullText") == "Y" or source == "PMC"

        # Canonical PMC123 form; a malformed value is kept so the fetch
        # counts it as an error instead of skipping the article unseen
        pmcid = item.get("pmcid")
        if pmcid:
            with contextlib.suppress(ValueError):
                pmcid = normalize_pmcid(pmcid)

        type_list = item.get("pubTypeList")
        labels = type_list.get("pubType") if isinstance(type_list, dict) else None
        if isinstance(labels, list) and all(isinstance(label, str) for label in labels):
            publication_types = [label for label in labels if label.strip()]
        else:
            publication_types = []
        if not publication_types and isinstance(item.get("pubType"), str):
            publication_types = [
                label.strip() for label in item["pubType"].split(";") if label.strip()
            ]

        return EuropePMCArticle(
            id=article_id,
            source=source,
            pmid=str(item["pmid"]) if item.get("pmid") is not None else None,
            pmcid=pmcid,
            doi=item.get("doi"),
            title=item.get("title", ""),
            authors=authors,
            author_details=[
                epmc_author(a) for a in (item.get("authorList") or {}).get("author", [])
            ],
            abstract=item.get("abstractText", ""),
            journal=item.get("journalTitle")
            or (item.get("journalInfo") or {}).get("journal", {}).get("title", ""),
            publication_types=publication_types,
            pub_year=pub_year,
            first_publication_date=pub_date,
            is_open_access=item.get("isOpenAccess") == "Y",
            has_full_text=has_full_text,
        )

    def get_full_text_xml(self, pmcid: str) -> str | None:
        """Download full-text JATS XML for article.

        Args:
            pmcid: PMC ID (e.g., "PMC123456" or "123456").

        Returns:
            JATS XML string or None if not available.
        """
        # Endpoint: /{PMCID}/fullTextXML, with the PMC prefix
        # (/PMC/{number}/fullTextXML returns 404)
        pmcid = self.normalize_pmcid(pmcid)
        return self._request_xml(f"/{pmcid}/fullTextXML")

    def get_by_pmcid(self, pmcid: str) -> EuropePMCArticle | None:
        """Fetch article metadata by PMC ID.

        Args:
            pmcid: PMC ID.

        Returns:
            EuropePMCArticle or None.
        """
        pmcid = self.normalize_pmcid(pmcid)
        query = f"PMCID:{pmcid}"
        articles, _, _ = self.search(query, page_size=1)
        return articles[0] if articles else None

    def get_by_pmid(self, pmid: str) -> EuropePMCArticle | None:
        """Fetch article metadata by PubMed ID.

        Args:
            pmid: PubMed ID.

        Returns:
            EuropePMCArticle or None.
        """
        query = f"EXT_ID:{pmid} AND SRC:MED"
        articles, _, _ = self.search(query, page_size=1)
        return articles[0] if articles else None

    def batch_lookup_pmids(
        self,
        pmids: list[str],
        batch_size: int = 50,
    ) -> dict[str, EuropePMCArticle]:
        """Look up multiple PMIDs in batches.

        Uses Europe PMC's multi-ID search: EXT_ID:(id1 OR id2 OR ...)
        This is ~10× faster than individual lookups for large lists.

        Args:
            pmids: List of PMID strings (without prefix).
            batch_size: Number of IDs per API call (max ~100 recommended).

        Returns:
            Dict mapping PMID → EuropePMCArticle (only for found articles).

        Example:
            >>> client = EuropePMCClient()
            >>> results = client.batch_lookup_pmids(["12345678", "23456789"])
            >>> for pmid, article in results.items():
            ...     print(f"{pmid}: {article.pmcid}")
        """
        found, _failed = self.lookup_pmids(pmids, batch_size=batch_size)
        return found

    def lookup_pmids(
        self,
        pmids: list[str],
        batch_size: int = 50,
    ) -> tuple[dict[str, EuropePMCArticle], list[str]]:
        """Look up PMIDs in batches, and report the ones that couldn't be.

        Like :meth:`batch_lookup_pmids`, but a batch whose search request
        fails is reported instead of looking like PMIDs Europe PMC doesn't
        know.

        Args:
            pmids: PMID strings (without prefix).
            batch_size: Number of IDs per API call.

        Returns:
            ``(found, failed)``: a dict mapping each PMID found to its
            article, and the PMIDs whose lookup request failed.
        """
        return self._lookup_ids(pmids, "PMID", batch_size)

    def _lookup_ids(
        self, ids: list[str], kind: Literal["PMID", "PMCID"], batch_size: int = 50
    ) -> tuple[dict[str, EuropePMCArticle], list[str]]:
        """Search for normalized identifiers, retaining matches from partial pages."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        found: dict[str, EuropePMCArticle] = {}
        failed: list[str] = []
        unique = list(dict.fromkeys(ids))
        for i in range(0, len(unique), batch_size):
            batch = unique[i : i + batch_size]
            wanted = set(batch)
            clause = " OR ".join(batch)
            query = (
                f"EXT_ID:({clause}) AND SRC:MED"
                if kind == "PMID"
                else f"PMCID:({clause})"
            )
            try:
                for article in self.iter_search(query, raise_on_error=True):
                    key = article.pmid if kind == "PMID" else article.pmcid
                    if key and key in wanted:
                        found[key] = article
                        wanted.remove(key)
                        if not wanted:
                            break
            except requests.RequestException as exc:
                logger.warning("Lookup of %d %ss failed: %s", len(batch), kind, exc)
                failed.extend(key for key in batch if key not in found)

        return found, failed

    def refresh_workspace_types(self, workspace: Workspace) -> None:
        """Recheck stored papers even when a date or type filter excludes them."""
        paths = workspace.saved_pmc_articles()
        found, failed = self._lookup_ids(list(paths), "PMCID")
        incomplete = set(failed)
        with workspace.batch_articles():
            for pmcid, names in paths.items():
                article = found.get(pmcid)
                labels = article.publication_types if article else []
                for name in names:
                    if not workspace.refresh_types(name, "europepmc", labels or None):
                        incomplete.add(pmcid)
        if incomplete:
            raise requests.RequestException(
                f"Publication-type refresh incomplete for {len(incomplete)} papers"
            )

    def get_by_doi(self, doi: str) -> EuropePMCArticle | None:
        """Fetch article metadata by DOI.

        Args:
            doi: Article DOI.

        Returns:
            EuropePMCArticle or None.
        """
        query = f'DOI:"{doi}"'
        articles, _, _ = self.search(query, page_size=1)
        return articles[0] if articles else None

    @staticmethod
    def normalize_pmcid(pmcid: str) -> str:
        """Normalize PMC ID format.

        Handles:
        - PMC123456
        - 123456
        - pmc123456

        Returns:
            Clean PMC ID (PMC123456).

        Raises:
            ValueError: If the value is not a PMC ID.
        """
        return normalize_pmcid(pmcid)

    def get_citations(
        self,
        source: str,
        identifier: str,
        page: int = 1,
        page_size: int = 1000,
    ) -> tuple[list[dict], int | None]:
        """Get papers that cite the given paper.

        Args:
            source: Data source (MED, PMC, PPR, etc.).
            identifier: Identifier (PMID, PMCID, PPR ID, etc.).
            page: Page number (1-indexed).
            page_size: Results per page (max 1000).

        Returns:
            Tuple of (list of citation dicts, total count). The total is None
            if the response didn't include ``hitCount``; on a failed request
            the result is ``([], 0)``.
        """
        return self._get_linked("citations", source, identifier, page, page_size)

    def get_references(
        self,
        source: str,
        identifier: str,
        page: int = 1,
        page_size: int = 1000,
    ) -> tuple[list[dict], int | None]:
        """Get papers cited by the given paper (references).

        Args:
            source: Data source (MED, PMC, PPR, etc.).
            identifier: Identifier (PMID, PMCID, PPR ID, etc.).
            page: Page number (1-indexed).
            page_size: Results per page (max 1000).

        Returns:
            Tuple of (list of reference dicts, total count). The total is None
            if the response didn't include ``hitCount``; on a failed request
            the result is ``([], 0)``.
        """
        return self._get_linked("references", source, identifier, page, page_size)

    def _get_linked(
        self,
        kind: str,
        source: str,
        identifier: str,
        page: int,
        page_size: int,
    ) -> tuple[list[dict], int | None]:
        """Fetch one page of citations or references.

        Uses ``/{source}/{id}/{kind}?page=&pageSize=&format=json``; the older
        ``/{kind}/{page}/{pageSize}/json`` path form returns 404.
        """
        data = self._get_linked_page(kind, source, identifier, page, page_size)
        if data is None:
            return [], 0
        return self._parse_linked(kind, data)

    def _get_linked_page(
        self,
        kind: str,
        source: str,
        identifier: str,
        page: int,
        page_size: int,
    ) -> dict[str, Any] | None:
        """Request one page of citations or references; None on failure."""
        # PMC IDs keep their prefix: /PMC/3531190/citations finds nothing
        if source == "PMC":
            identifier = self.normalize_pmcid(identifier)

        params = {"page": page, "pageSize": min(page_size, 1000), "format": "json"}
        return self._request(f"/{source}/{identifier}/{kind}", params)

    @staticmethod
    def _parse_linked(kind: str, data: dict[str, Any]) -> tuple[list[dict], int | None]:
        """Split a citations/references response into (items, hitCount)."""

        # citations -> citationList.citation, references -> referenceList.reference
        item_key = kind[:-1]
        items = data.get(f"{item_key}List", {}).get(item_key, [])
        # Handle case where API returns a single item as dict instead of list
        if isinstance(items, dict):
            items = [items]

        # A missing or unparseable hitCount means "unknown": page until a
        # short page instead
        try:
            total = int(data["hitCount"])
        except (KeyError, TypeError, ValueError, OverflowError):
            total = None
        return items, total

    def get_all_citations(
        self,
        source: str,
        identifier: str,
        max_results: int | None = None,
    ) -> list[dict]:
        """Get all citations with automatic pagination.

        Args:
            source: Data source (MED, PMC, PPR, etc.).
            identifier: Identifier (PMID, PMCID, PPR ID, etc.).
            max_results: Optional cap on total results.

        Returns:
            List of all citation dicts.

        Raises:
            IncompleteListError: If the list could not be read in full; its
                ``items`` holds what was read.
        """
        return self._get_all_linked("citations", source, identifier, max_results)

    def get_all_references(
        self,
        source: str,
        identifier: str,
        max_results: int | None = None,
    ) -> list[dict]:
        """Get all references with automatic pagination.

        Args:
            source: Data source (MED, PMC, PPR, etc.).
            identifier: Identifier (PMID, PMCID, PPR ID, etc.).
            max_results: Optional cap on total results.

        Returns:
            List of all reference dicts.

        Raises:
            IncompleteListError: If the list could not be read in full; its
                ``items`` holds what was read.
        """
        return self._get_all_linked("references", source, identifier, max_results)

    # Upper bound on pages per list (100,000 items), so a response that never
    # signals its end (no hitCount, or a hitCount that keeps growing) can't
    # page forever against a shared API
    MAX_LINKED_PAGES = 100

    def _get_all_linked(
        self,
        kind: str,
        source: str,
        identifier: str,
        max_results: int | None,
    ) -> list[dict]:
        """Collect every page of citations or references.

        Pages until ``hitCount`` items have arrived (or, without a
        ``hitCount``, until a short page), at most ``MAX_LINKED_PAGES`` pages.

        Raises:
            IncompleteListError: If a page request fails, pages run out
                before ``hitCount`` items arrived, or the page limit is hit.
        """
        all_items: list[dict] = []
        page = 1
        page_size = min(max_results or 1000, 1000)

        while True:
            data = self._get_linked_page(kind, source, identifier, page, page_size)
            if data is None:
                raise IncompleteListError(
                    f"{kind} of {source}/{identifier}: request for page {page} "
                    f"failed after {len(all_items)} items",
                    all_items,
                )
            items, total = self._parse_linked(kind, data)

            if not items:
                if total is not None and len(all_items) < total:
                    raise IncompleteListError(
                        f"{kind} of {source}/{identifier}: page {page} was empty "
                        f"after {len(all_items)} of {total} items",
                        all_items,
                        total,
                    )
                break

            all_items.extend(items)

            # Check if we've reached max_results
            if max_results and len(all_items) >= max_results:
                all_items = all_items[:max_results]
                break

            # Check if we've fetched all available: by hitCount when the
            # response has one, otherwise by a short page
            if total is not None:
                if len(all_items) >= total:
                    break
            elif len(items) < page_size:
                break

            if page >= self.MAX_LINKED_PAGES:
                raise IncompleteListError(
                    f"{kind} of {source}/{identifier}: stopped after {page} pages "
                    f"({len(all_items)} items) without reaching the end",
                    all_items,
                )
            page += 1

        return all_items

    @staticmethod
    def build_query(
        author: str | None = None,
        keywords: list[str] | None = None,
        title_keywords: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        open_access_only: bool = True,
        has_full_text: bool = True,
    ) -> str:
        """Build Lucene query string.

        Args:
            author: Author name.
            keywords: Keywords to search anywhere.
            title_keywords: Keywords in title only.
            date_from: Start date (YYYY-MM-DD).
            date_to: End date (YYYY-MM-DD).
            open_access_only: Only open access articles.
            has_full_text: Only articles with full-text.

        Returns:
            Lucene query string.
        """
        parts = []

        if author:
            parts.append(f'AUTH:"{author}"')

        if keywords:
            kw_parts = [f'"{kw}"' for kw in keywords]
            parts.append(f"({' OR '.join(kw_parts)})")

        if title_keywords:
            for kw in title_keywords:
                parts.append(f'TITLE:"{kw}"')

        if date_from or date_to:
            start = date_from or "*"
            end = date_to or "*"
            parts.append(f"FIRST_PDATE:[{start} TO {end}]")

        if open_access_only:
            parts.append("OPEN_ACCESS:Y")

        if has_full_text:
            parts.append("HAS_FT:Y")

        return " AND ".join(parts) if parts else "*"


# =============================================================================
# Expansion Helper Functions
# =============================================================================


def _get_best_id(paper: dict) -> tuple[str | None, str | None]:
    """Extract best identifier for Europe PMC citation/reference API.

    For citation/reference lookups, we must use the article's ACTUAL source
    and primary identifier, not just any available ID.

    Priority: Use article's source + corresponding ID
    - MED source → use PMID
    - PMC source → use PMCID, with its PMC prefix
    - Other sources (PPR, AGR, ...) → use source + id

    Args:
        paper: Paper metadata dict with source, id, pmcid, pmid, and/or doi.

    Returns:
        (source, identifier) tuple for Europe PMC API, or (None, None).
    """
    source = paper.get("source", "")
    paper_id = paper.get("id")

    # Use the article's actual source and corresponding ID
    if source == "MED":
        pmid = paper.get("pmid") or paper_id
        if pmid:
            return ("MED", str(pmid))

    if source == "PMC":
        for candidate in (paper.get("pmcid"), paper_id):
            if candidate:
                with contextlib.suppress(ValueError):
                    return ("PMC", normalize_pmcid(candidate))

    # Other sources are looked up under their own ID (/PPR/PPR123/...);
    # /MED/PPR123/... finds nothing
    if source and source not in ("MED", "PMC") and paper_id:
        return (source, str(paper_id))

    # Fallback: try pmcid if available (for papers without source info)
    pmcid = paper.get("pmcid")
    if pmcid:
        with contextlib.suppress(ValueError):
            return ("PMC", normalize_pmcid(pmcid))

    # Fallback: try pmid if available
    pmid = paper.get("pmid") or paper_id
    if pmid:
        return ("MED", str(pmid))

    # DOI requires search lookup, not direct API call
    return (None, None)


def _get_identity_keys(paper: dict) -> set[str]:
    """Get every identifier a paper is known by, for deduplication.

    Seeds from search carry a DOI, PMID and PMCID, while citation and
    reference records usually carry only ``source`` and ``id``. Two records
    are the same paper if they share any of these keys.

    Args:
        paper: Paper metadata dict.

    Returns:
        Set of keys such as ``doi:10.1/x``, ``pmcid:PMC1``, ``pmid:123`` and
        ``PPR:PPR123``; empty if the paper has no usable ID.
    """
    keys: set[str] = set()
    source = paper.get("source") or ""
    paper_id = paper.get("id")

    doi = paper.get("doi")
    if doi:
        keys.add(f"doi:{str(doi).strip().lower()}")

    for pmcid in (paper.get("pmcid"), paper_id if source == "PMC" else None):
        if pmcid:
            with contextlib.suppress(ValueError):
                keys.add(f"pmcid:{normalize_pmcid(pmcid)}")

    for pmid in (paper.get("pmid"), paper_id if source == "MED" else None):
        if pmid:
            keys.add(f"pmid:{str(pmid).strip()}")

    if source and paper_id and source not in ("MED", "PMC"):
        keys.add(f"{source}:{str(paper_id).strip()}")

    return keys


def _article_to_dict(article: EuropePMCArticle) -> dict:
    """Convert EuropePMCArticle to dict for expansion processing."""
    return {
        "id": article.id,
        "source": article.source,
        "pmid": article.pmid,
        "pmcid": article.pmcid,
        "doi": article.doi,
        "title": article.title,
    }


# =============================================================================
# Expansion Function
# =============================================================================


def _type_expansion_layer(
    client: EuropePMCClient, papers: list[dict], types: TypeSelection, prior: set[str]
) -> tuple[list[dict], dict[str, int], int]:
    """Resolve type evidence before a breadth-first layer spends its budget."""
    ids = [_get_best_id(paper) for paper in papers]
    pmcids = [id_ for source, id_ in ids if source == "PMC" and id_]
    pmids = [
        id_
        for source, id_ in ids
        if source == "MED" and id_ and id_.isascii() and id_.isdecimal()
    ]
    pmc, failed_pmc = client._lookup_ids(pmcids, "PMCID")
    med, failed_med = client._lookup_ids(pmids, "PMID")
    if failed_pmc or failed_med:
        raise requests.RequestException(
            "Could not check publication types for all expansion candidates"
        )
    unique = []
    for paper, (source, identifier) in zip(papers, ids, strict=True):
        records = {"PMC": pmc, "MED": med}.get(source or "", {})
        record = records.get(identifier or "")
        if record:
            paper["publication_types"] = record.publication_types
            for key in ("pmcid", "pmid", "doi"):
                if value := getattr(record, key):
                    paper[key] = value
        elif source == "PPR":
            paper["publication_types"] = ["Preprint"]
        keys = _get_identity_keys(paper)
        if not keys.intersection(prior):
            unique.append(paper)
        prior.update(keys)
    chosen, removed = types.select(
        unique, lambda paper: paper.get("publication_types", [])
    )
    return chosen, removed, len(papers) - len(unique)


class _ExpansionDates:
    """Resolve publication dates at the precision needed for an inclusive interval."""

    def __init__(self, dates: DateRange) -> None:
        if errors := dates.validate():
            raise ValueError(", ".join(errors))
        self.start = (dates.start or "0001/01/01").replace("/", "-")
        self.end = (dates.end or "9999/12/31").replace("/", "-")
        self.resolved: dict[tuple[str, str], bool | None] = {}
        self.excluded: list[tuple[set[str], bool]] = []
        self.eligible_keys: set[str] = set()

    def _classify(self, exact: Any, year: Any) -> bool | None:
        """True inside, False outside, None when more precision is needed."""
        if isinstance(exact, str):
            try:
                value = datetime.strptime(exact, "%Y-%m-%d").date().isoformat()
                return self.start <= value <= self.end
            except ValueError:
                pass
        year = str(year)
        if len(year) != 4 or not year.isascii() or not year.isdecimal():
            return None
        first, last = year + "-01-01", year + "-12-31"
        if first > self.end or last < self.start:
            return False
        if self.start <= first and last <= self.end:
            return True
        return None

    def filter(
        self, client: EuropePMCClient, papers: list[dict], seen: set[str]
    ) -> tuple[list[dict], bool]:
        """Resolve only missing/ambiguous dates and retain partial lookup successes."""
        pending: dict[str, set[str]] = {"PMC": set(), "MED": set()}
        states = []
        for paper in papers:
            keys = _get_identity_keys(paper)
            status = self._classify(
                paper.get("firstPublicationDate") or paper.get("publicationDate"),
                paper.get("pubYear") or paper.get("year"),
            )
            source, identifier = _get_best_id(paper)
            native_id = (source, identifier) if source and identifier else None
            if (
                keys
                and not keys & seen
                and status is None
                and native_id
                and native_id[0] in pending
                and native_id not in self.resolved
            ):
                pending[native_id[0]].add(native_id[1])
            states.append((keys, status, native_id))

        failed = False
        for source, ids in pending.items():
            if not ids:
                continue
            found, failures = client._lookup_ids(
                sorted(ids), "PMCID" if source == "PMC" else "PMID"
            )
            failed_ids = set(failures)
            failed |= bool(failed_ids)
            for identifier in ids - failed_ids:
                article = found.get(identifier)
                decision = None
                if article:
                    exact = article.first_publication_date
                    decision = self._classify(
                        exact.date().isoformat() if exact else None, article.pub_year
                    )
                self.resolved[source, identifier] = decision

        kept = []
        for paper, (keys, status, native_id) in zip(papers, states, strict=True):
            if not keys or keys & seen:
                kept.append(paper)
                continue
            if status is None and native_id:
                status = self.resolved.get(native_id)
            if status:
                kept.append(paper)
                self.eligible_keys.update(keys)
            else:
                self.excluded.append((keys, status is None))
        return kept, failed

    def statistics(self) -> dict[str, int]:
        """Count each discoverable excluded paper once across citation lists."""
        counted = set(self.eligible_keys)
        excluded = unknown = 0
        # Prefer a known out-of-range date over an undated duplicate.
        for keys, undated in sorted(self.excluded, key=lambda item: item[1]):
            if not keys & counted:
                excluded += 1
                unknown += undated
            counted.update(keys)
        return {"excluded_by_date": excluded, "unknown_publication_date": unknown}


def expand_papers(
    client: EuropePMCClient,
    seeds: list[EuropePMCArticle],
    expand_references: bool = False,
    expand_citations: bool = False,
    depth: int = 1,
    max_expansion: int | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    *,
    types: TypeSelection = NO_TYPE_FILTERS,
    collect_seed_links: bool = False,
    expansion_date_range: DateRange | None = None,
) -> ExpansionResult:
    """Expand seed papers by following citation relationships.

    Uses breadth-first search to discover related papers through
    citation and reference links.

    Args:
        client: Europe PMC client instance.
        seeds: List of seed papers to expand from.
        expand_references: If True, follow references (papers seeds cite).
        expand_citations: If True, follow citations (papers citing seeds).
        depth: Number of expansion hops (1 = direct only).
        max_expansion: Optional cap on total expanded papers.
        expansion_date_range: Optional inclusive publication dates for linked papers.
        progress_callback: Optional callback(stage, current, total).
        collect_seed_links: Count distinct seeds directly linked to each expanded
            paper, inspecting the remaining seeds even after filling the cap.

    Returns:
        ExpansionResult with expanded papers and metadata.
    """
    from collections import deque

    # Track configuration
    config: dict[str, Any] = {
        "expand_references": expand_references,
        "expand_citations": expand_citations,
        "depth": depth,
        "max_expansion": max_expansion,
    }

    dates = _ExpansionDates(expansion_date_range) if expansion_date_range else None
    if expansion_date_range:
        config["expansion_date_range"] = expansion_date_range.to_dict()

    # Initialize tracking
    seen_keys: set[str] = set()
    id_issues: dict[str, list[str]] = {
        "no_id": [],
        "lookup_failed": [],
        "retry_seeds": [],
    }

    # Add seeds to seen set
    seeds_with_citations = 0
    seeds_with_references = 0
    seeds_with_both = 0
    seeds_with_neither = 0

    for seed in seeds:
        seen_keys |= _get_identity_keys(_article_to_dict(seed))

    # Determine expansion directions
    directions: list[str] = []
    if expand_references:
        directions.append("references")
    if expand_citations:
        directions.append("citations")

    if not directions:
        # No expansion requested
        return ExpansionResult(
            expanded_papers={},
            config=config,
            seed_coverage={
                "total_seeds": len(seeds),
                "seeds_with_citations": 0,
                "seeds_with_references": 0,
                "seeds_with_both": 0,
                "seeds_with_neither": len(seeds),
                "citation_coverage_pct": 0.0,
                "reference_coverage_pct": 0.0,
            },
            expansion_stats={
                "references_found": 0,
                "citations_found": 0,
                "total_unique": 0,
                "duplicates_skipped": 0,
            },
            id_issues=id_issues,
            layers=[{"depth": 0, "type": "seed", "count": len(seeds)}],
        )

    # BFS expansion
    expanded_papers: dict[int, list[dict]] = {}
    # Identifiers for one expanded paper point to the same set of direct seeds.
    seed_links: dict[str, set[tuple[str, str]]] = {}
    total_refs_found = 0
    total_cites_found = 0
    duplicates_skipped = 0
    # Whether max_expansion stopped the expansion, and the papers it is known
    # to have left out (more may exist in lists it didn't fetch)
    max_reached = False
    left_out = 0
    left_out_keys: set[str] = set()

    def count_left_out(papers: list[dict]) -> int:
        count = 0
        for related_paper in papers:
            keys = _get_identity_keys(related_paper)
            if keys and not keys & seen_keys and not keys & left_out_keys:
                left_out_keys.update(keys)
                count += 1
        return count

    # Queue: (paper_dict, current_depth)
    queue: deque[tuple[dict, int]] = deque()

    # Initialize queue with seeds
    for seed in seeds:
        seed_dict = _article_to_dict(seed)
        seed_dict["_seed_pmcid"] = seed.pmcid
        queue.append((seed_dict, 0))

    processed_at_depth: dict[int, int] = {0: 0}
    total_seeds = len(seeds)

    # Ranking applies within a hop across all seed and link directions. Collect
    # only that frontier before choosing which papers can be fetched or expanded.
    pending_layer: list[dict] = []
    typed_identities = seen_keys.copy() if types else set()
    filtered_counts: dict[str, int] = {}
    while queue or pending_layer:
        if not queue:
            eligible, removed, duplicates = _type_expansion_layer(
                client, pending_layer, types, typed_identities
            )
            duplicates_skipped += duplicates
            for group, n in removed.items():
                filtered_counts[group] = filtered_counts.get(group, 0) + n
            level = pending_layer[0]["_expansion_depth"]
            pending_layer.clear()
            if max_expansion:
                available = max_expansion - sum(
                    len(items) for items in expanded_papers.values()
                )
                if len(eligible) > available:
                    max_reached = True
                    left_out += len(eligible) - available
                    eligible = eligible[:available]
            expanded_papers[level].extend(eligible)
            if level < depth:
                if (
                    max_expansion
                    and sum(map(len, expanded_papers.values())) >= max_expansion
                ):
                    max_reached = True
                    break
                queue.extend((row, level) for row in eligible if _get_best_id(row)[0])
            continue
        paper, current_depth = queue.popleft()

        # Don't expand beyond max depth
        if current_depth >= depth:
            continue

        # Check max_expansion limit
        total_expanded = sum(len(p) for p in expanded_papers.values())
        count_links = collect_seed_links and current_depth == 0
        if (
            not types
            and max_expansion
            and total_expanded >= max_expansion
            and not count_links
        ):
            max_reached = True
            break

        # Get best ID for API lookup
        source, identifier = _get_best_id(paper)
        if not source or not identifier:
            title = paper.get("title", "Unknown")[:50]
            id_issues["no_id"].append(title)
            continue

        # Track progress
        processed_at_depth[current_depth] = processed_at_depth.get(current_depth, 0) + 1
        if progress_callback and current_depth == 0:
            progress_callback("expanding", processed_at_depth[0], total_seeds)

        covered: set[str] = set()

        # Get related papers
        next_depth = current_depth + 1
        if next_depth not in expanded_papers:
            expanded_papers[next_depth] = []

        for direction in directions:
            # If the other direction filled the budget, fetch at most one row
            # to retain coverage for this seed. The list never gets fetched twice.
            total_so_far = sum(len(p) for p in expanded_papers.values())
            coverage_only = bool(
                not types
                and max_expansion
                and total_so_far >= max_expansion
                and not count_links
            )
            if coverage_only and current_depth:
                max_reached = True
                break
            try:
                try:
                    get_all = (
                        client.get_all_citations
                        if direction == "citations"
                        else client.get_all_references
                    )
                    related = (
                        get_all(source, identifier, max_results=1)
                        if coverage_only
                        else get_all(source, identifier)
                    )
                except IncompleteListError as e:
                    # Use what arrived, and report the shortfall
                    logger.warning("Incomplete expansion list: %s", e)
                    id_issues["lookup_failed"].append(f"{source}/{identifier}")
                    if paper.get("_seed_pmcid"):
                        id_issues["retry_seeds"].append(paper["_seed_pmcid"])
                    related = e.items
                    if e.total is not None and e.total > 0:
                        covered.add(direction)

                if related:
                    covered.add(direction)
                received = len(related)
                if dates:
                    related, dates_failed = dates.filter(client, related, seen_keys)
                    if dates_failed:
                        id_issues["lookup_failed"].append(
                            f"{source}/{identifier}: publication date"
                        )
                        if paper.get("_seed_pmcid"):
                            id_issues["retry_seeds"].append(paper["_seed_pmcid"])
                if coverage_only:
                    if received:
                        max_reached = True
                        left_out += count_left_out(related)
                    break

                if direction == "citations":
                    total_cites_found += received
                else:
                    total_refs_found += received

                for index, related_paper in enumerate(related):
                    identity_keys = _get_identity_keys(related_paper)
                    if not identity_keys:
                        continue

                    # A match on any identifier (DOI, PMCID, PMID, source:id)
                    # means the paper is a seed or was already found; its
                    # other identifiers now name the same paper too
                    if identity_keys & seen_keys:
                        if count_links:
                            for key in identity_keys:
                                if key in seed_links:
                                    links = seed_links[key]
                                    links.add((source, identifier))
                                    for alias in identity_keys:
                                        seed_links[alias] = links
                                    break
                        seen_keys |= identity_keys
                        duplicates_skipped += 1
                        continue

                    # Check max_expansion
                    total_so_far = sum(len(p) for p in expanded_papers.values())
                    if not types and max_expansion and total_so_far >= max_expansion:
                        max_reached = True
                        if count_links:
                            left_out += count_left_out([related_paper])
                            continue
                        left_out += count_left_out(related[index:])
                        break

                    seen_keys |= identity_keys

                    if count_links:
                        links = {(source, identifier)}
                        for key in identity_keys:
                            seed_links[key] = links

                    # Add paper type annotation
                    related_paper["_expansion_type"] = direction
                    related_paper["_expansion_depth"] = next_depth
                    related_paper["_seed_pmcid"] = paper.get("_seed_pmcid")
                    if types:
                        pending_layer.append(related_paper)
                        continue
                    expanded_papers[next_depth].append(related_paper)

                    # Queue for further expansion if we have a usable ID
                    if _get_best_id(related_paper)[0] and next_depth < depth:
                        queue.append((related_paper, next_depth))

            except Exception as e:
                logger.warning(
                    "Failed to get %s for %s/%s: %s",
                    direction,
                    source,
                    identifier,
                    e,
                )
                id_issues["lookup_failed"].append(f"{source}/{identifier}")
                if paper.get("_seed_pmcid"):
                    id_issues["retry_seeds"].append(paper["_seed_pmcid"])

        if current_depth == 0:
            seeds_with_citations += "citations" in covered
            seeds_with_references += "references" in covered
            seeds_with_both += len(covered) == 2
            seeds_with_neither += not covered

    if collect_seed_links:
        for papers in expanded_papers.values():
            for item in papers:
                item["seed_links"] = len(
                    {
                        seed
                        for key in _get_identity_keys(item)
                        for seed in seed_links.get(key, ())
                    }
                )

    # Build layers summary
    layers: list[dict[str, Any]] = [{"depth": 0, "type": "seed", "count": len(seeds)}]
    for d in sorted(expanded_papers.keys()):
        papers_at_depth = expanded_papers[d]
        refs_at_depth = sum(
            1 for p in papers_at_depth if p.get("_expansion_type") == "references"
        )
        cites_at_depth = sum(
            1 for p in papers_at_depth if p.get("_expansion_type") == "citations"
        )
        if refs_at_depth > 0:
            layers.append({"depth": d, "type": "reference", "count": refs_at_depth})
        if cites_at_depth > 0:
            layers.append({"depth": d, "type": "citation", "count": cites_at_depth})

    # Calculate coverage percentages
    cite_pct = (seeds_with_citations / len(seeds) * 100) if seeds else 0.0
    ref_pct = (seeds_with_references / len(seeds) * 100) if seeds else 0.0

    return ExpansionResult(
        expanded_papers=expanded_papers,
        config=config,
        seed_coverage={
            "total_seeds": len(seeds),
            "seeds_with_citations": seeds_with_citations,
            "seeds_with_references": seeds_with_references,
            "seeds_with_both": seeds_with_both,
            "seeds_with_neither": seeds_with_neither,
            "citation_coverage_pct": round(cite_pct, 1),
            "reference_coverage_pct": round(ref_pct, 1),
        },
        expansion_stats={
            "references_found": total_refs_found,
            "citations_found": total_cites_found,
            "total_unique": sum(len(p) for p in expanded_papers.values()),
            "duplicates_skipped": duplicates_skipped,
            "lookup_failed": len(id_issues["lookup_failed"]),
            "max_reached": max_reached,
            "truncated_by_max": left_out,
            **({"type_filters_removed": filtered_counts} if filtered_counts else {}),
            **(dates.statistics() if dates else {}),
        },
        id_issues=id_issues,
        layers=layers,
    )


@dataclass
class PmcidResolution:
    """PMC IDs of expanded papers, as found by :func:`resolve_expanded_pmcids`.

    Every paper is counted in exactly one of ``pmcids``, ``already_listed``,
    ``without_pmcid`` and ``lookup_failed``.

    Attributes:
        pmcids: PMC IDs to download, each once, in the order found.
        by_direction: The same PMC IDs, grouped by ``_expansion_type``
            ("references" or "citations").
        already_listed: Papers whose PMC ID is excluded (a seed's) or was
            already found for another paper.
        without_pmcid: Papers with no PMC ID, by ``_expansion_type``. Their
            full text can't be downloaded.
        lookup_failed: Papers whose PMID lookup request failed, so whether
            they have a PMC ID is unknown.
    """

    pmcids: list[str] = field(default_factory=list)
    by_direction: dict[str, list[str]] = field(default_factory=dict)
    already_listed: int = 0
    without_pmcid: dict[str, int] = field(default_factory=dict)
    lookup_failed: int = 0
    retry_seeds: set[str] = field(default_factory=set)

    @property
    def total_without_pmcid(self) -> int:
        """Number of papers with no PMC ID, in every direction."""
        return sum(self.without_pmcid.values())


def resolve_expanded_pmcids(
    client: EuropePMCClient,
    papers: list[dict],
    exclude: Collection[str] = (),
) -> PmcidResolution:
    """Find the PMC ID of each paper found by citation expansion.

    Citation and reference records carry only ``source`` and ``id``: a
    PMC-source record's ID is its PMC ID, and a MED-source record's ID is a
    PMID, which is looked up in batches. Other records (preprints, Agricola)
    have no PMC ID.

    Args:
        client: Europe PMC client for the PMID lookups.
        papers: Expanded paper records, as in ``ExpansionResult.all_papers``.
        exclude: Normalized PMC IDs already being fetched, such as the
            seeds'.

    Returns:
        The PMC IDs to download and the count of every paper left out.
    """
    # (direction, PMC ID, PMID to look up) for each paper, in order
    entries: list[tuple[str, str | None, str | None]] = []
    for paper in papers:
        direction = str(paper.get("_expansion_type") or "")
        source = paper.get("source")
        paper_id = paper.get("id")
        pmcid = None
        for candidate in (paper.get("pmcid"), paper_id if source == "PMC" else None):
            if candidate:
                with contextlib.suppress(ValueError):
                    pmcid = normalize_pmcid(candidate)
                    break
        raw_pmid = paper.get("pmid") or (paper_id if source == "MED" else None)
        pmid = str(raw_pmid).strip() if raw_pmid else ""
        # Only a numeric PMID goes into the lookup query
        if pmcid is None and pmid.isascii() and pmid.isdecimal():
            entries.append((direction, None, pmid))
        else:
            entries.append((direction, pmcid, None))

    pmids = [pmid for _, _, pmid in entries if pmid is not None]
    found, failed = client.lookup_pmids(pmids) if pmids else ({}, [])
    failed_set = set(failed)

    resolution = PmcidResolution()
    listed = set(exclude)
    for (direction, known_pmcid, lookup_pmid), paper in zip(
        entries, papers, strict=True
    ):
        pmcid = known_pmcid
        if lookup_pmid is not None:
            if lookup_pmid in failed_set:
                resolution.lookup_failed += 1
                if seed := paper.get("_seed_pmcid"):
                    resolution.retry_seeds.add(seed)
                continue
            article = found.get(lookup_pmid)
            if article is not None and article.pmcid:
                with contextlib.suppress(ValueError):
                    pmcid = normalize_pmcid(article.pmcid)
        if pmcid is None:
            resolution.without_pmcid[direction] = (
                resolution.without_pmcid.get(direction, 0) + 1
            )
        elif pmcid in listed:
            resolution.already_listed += 1
        else:
            listed.add(pmcid)
            resolution.pmcids.append(pmcid)
            resolution.by_direction.setdefault(direction, []).append(pmcid)

    return resolution


# =============================================================================
# Fetch Function
# =============================================================================


def filter_full_text_since(query: str, since: str | None) -> str:
    """Limit a search to papers whose full text arrived on or after a date.

    ``--update`` selects Europe PMC papers by the date Europe PMC received
    their full text (``FT_CDATE``), not by publication date: full text
    often appears months after a paper is published.

    Args:
        query: Europe PMC query.
        since: Date (YYYY-MM-DD), or None for no limit.

    Returns:
        The query, limited to full text received since ``since``.
    """
    if not since:
        return query
    return f"({query}) AND FT_CDATE:[{since} TO *]"


def fetch_europepmc(
    query: str | None = None,
    author: str | None = None,
    keywords: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    pmcids: list[str] | None = None,
    output_dir: str | Path = "europepmc_output",
    workspace: Workspace | None = None,
    max_results: int | None = None,
    open_access_only: bool = True,
    verbose: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    email: str | None = None,
    api_key: str | None = None,
    checkpoint_name: str = "europepmc",
    keep_checkpoint: bool = False,
    set_update_date: bool = True,
    *,
    checkpoint_pmcids: list[str] | None = None,
    types: TypeSelection = NO_TYPE_FILTERS,
    author_matcher: AuthorMatcher | None = None,
) -> dict[str, Any]:
    """Fetch Europe PMC articles and save as JATS.

    Pipeline:
    1. Search Europe PMC or use provided PMCIDs
    2. Filter for full-text availability
    3. Download JATS XML (uses NCBI for PMC-source articles)
    4. Validate and save

    Note: Europe PMC doesn't host full-text XML for PMC-source articles.
    For articles with source="PMC", this function uses NCBI's efetch API
    to download the full-text. This requires the email parameter.

    Args:
        query: Raw Lucene query string (overrides other search params).
        author: Author name for search.
        keywords: Keywords for search.
        date_from: Start date (YYYY-MM-DD).
        date_to: End date (YYYY-MM-DD).
        pmcids: Alternative - list of PMC IDs to fetch directly. An empty
            list fetches nothing (it does not fall back to a search).
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        max_results: Maximum articles to fetch (None = unlimited).
        open_access_only: Only fetch open access articles.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(pmcid, current, total).
        resume: Resume from checkpoint if available.
        update: Fetch by full-text availability with a seven-day overlap after
            this search's last complete run (requires workspace). The date filters
            ``FT_CDATE`` in both built and explicit queries. Explicit ``pmcids``
            apply publication-type filters and preferences before the result limit
            and leave the search's update date unchanged.
        email: Email for NCBI API (required for PMC-source articles).
        api_key: Optional NCBI API key for higher rate limits.
        checkpoint_name: Checkpoint to save progress in and resume from,
            ``.text-fetch/checkpoint-<name>.json``. A fetch done in steps,
            such as the seed and expanded papers of a citation expansion,
            gives each step its own name.
        checkpoint_pmcids: Full list from the expansion plan when this run
            fetches only a prefix. A later uncapped resume uses the same checkpoint.
        keep_checkpoint: Save the checkpoint at the end even when every
            paper is done, for a caller that removes it after its last step.
        set_update_date: After a complete search, set the date the
            workspace's next ``update`` starts from. A search whose papers
            are fetched in more steps, such as the seeds of a citation
            expansion, passes False and sets it after its last step.

    Returns:
        Statistics dict with:
        - source: "europepmc"
        - articles_found: Number from search
        - full_text_available: Number with full-text
        - fetched: Number downloaded
        - valid: Number passing validation
        - incomplete: Number incomplete
        - skipped: Number skipped (duplicates)
        - duplicates_skipped: Number of DOI duplicates (workspace mode)
        - errors: Number of errors (including entries of ``pmcids`` that
          aren't PMC IDs, which are skipped without a request)
        - resumed_from: Number of papers already completed (if resumed)
        - unfinished: Number of papers with a PMC ID that are not done, so
          ``--resume`` would retry them
    """
    from .checkpoint import (
        FetchCheckpoint,
        compute_config_hash,
        finish_checkpoint,
        get_checkpoint_path,
        load_checkpoint_if_exists,
        trim_search_results,
    )
    from .ncbi import NCBIClient
    from .pmc import JATSValidator, save_pmc_article

    # Determine output path and search_id
    search_id: str | None
    if workspace:
        search_id = workspace._get_next_search_id()
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        search_id = None

    # Update mode: search for the full text received since the last
    # complete fetch. A requested date range still filters publication date.
    if pmcids is None and query is None:
        query = EuropePMCClient.build_query(
            author=author,
            keywords=keywords,
            date_from=date_from,
            date_to=date_to,
            open_access_only=open_access_only,
            has_full_text=True,
        )
    if pmcids is None:
        query = types.steps("europepmc", query or "")[-1][1]
    search_key = compute_config_hash(
        {
            "query": query,
            **types.to_dict(),
            **({"author_profile": author_matcher.key} if author_matcher else {}),
        }
    )
    update_since = None
    if update and workspace and pmcids is None:
        update_since = workspace.get_update_since("europepmc", search_key)
        if verbose:
            if update_since:
                logger.info(
                    "Update mode: fetching papers with full text since %s",
                    update_since,
                )
            else:
                logger.info(
                    "Update mode: no previous fetch, proceeding with full fetch"
                )
    # The next update starts from when this search runs
    searched_at = datetime.now(UTC).isoformat()

    # Initialize stats
    stats: dict[str, Any] = {
        "source": "europepmc",
        "articles_found": 0,
        "full_text_available": 0,
        "fetched": 0,
        "valid": 0,
        "incomplete": 0,
        "skipped": 0,
        "duplicates_skipped": 0,
        "errors": 0,
        "resumed_from": 0,
        "unfinished": 0,
    }

    if pmcids is None:
        assert query is not None
        query = filter_full_text_since(query, update_since)

    # Build config for checkpoint
    fetch_config = {
        "query": query,
        **({"author_profile": author_matcher.key} if author_matcher else {}),
        "author": author,
        "keywords": keywords,
        "date_from": date_from,
        "date_to": date_to,
        "pmcids": checkpoint_pmcids if checkpoint_pmcids is not None else pmcids,
        **types.to_dict(),
        "max_results": max_results,
        "open_access_only": open_access_only,
    }

    # Load or create checkpoint
    checkpoint = None
    checkpoint_path = get_checkpoint_path(output_path, checkpoint_name)

    if resume:
        checkpoint = load_checkpoint_if_exists(output_path, checkpoint_name)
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

    client = EuropePMCClient()

    if update and workspace and not keep_checkpoint:
        try:
            client.refresh_workspace_types(workspace)
        except requests.RequestException as exc:
            stats.update(
                errors=1, search_error=str(exc), search_error_code=error_code(exc)
            )
            return stats

    # Get articles either by search or by PMCIDs. An empty list means
    # "fetch nothing", not "search everything": with no search terms the
    # query would match all of Europe PMC's open-access full text.
    duplicate_ids = 0
    if pmcids is not None:
        requested = []
        for pmcid in pmcids:
            try:
                requested.append(normalize_pmcid(pmcid))
            except ValueError as e:
                logger.error("Skipping %r: %s", pmcid, e)
                stats["errors"] += 1

        unique = list(dict.fromkeys(requested))
        duplicate_ids = len(requested) - len(unique)
        stats["ids_matched"] = len(unique)
        requested = unique if types else unique[: max_results or None]
        stats["ids_selected"] = len(requested)

        # A saved plan already knows these IDs. Skip completed papers before
        # their metadata lookup, including when the metadata service is down.
        if keep_checkpoint and checkpoint is not None and not types:
            remaining = [i for i in requested if not checkpoint.should_skip(i)]
            stats["skipped"] = len(requested) - len(remaining)
            requested = remaining
        found, failed = client._lookup_ids(requested, "PMCID")
        failed_ids = set(failed)
        articles = []
        for pmcid in requested:
            if pmcid in found:
                articles.append(found[pmcid])
            else:
                if pmcid not in failed_ids:
                    logger.error("PMCID not found in Europe PMC: %s", pmcid)
                stats["errors"] += 1
        if types:
            articles, stats["type_filters_removed"] = types.select(
                articles, lambda a: a.publication_types
            )
            stats["ids_matched"] = len(articles)
            articles = articles[: max_results or None]
            stats["ids_selected"] = len(articles)
        stats["articles_found"] = len(articles) + stats["skipped"]
    else:
        # Execute the filtered query used by the checkpoint.
        assert query is not None

        if verbose:
            logger.info("Query: %s", query)

        try:
            limit = max_results + 1 if workspace and max_results else max_results
            articles = ordered_items(
                types.tiers("europepmc", query),
                limit,
                lambda term, cap: client.iter_search(
                    term, max_results=cap, raise_on_error=True
                ),
            )
        except requests.RequestException as exc:
            stats["errors"] = 1
            stats["search_error"] = f"Europe PMC search failed: {exc}"
            stats["search_error_code"] = error_code(exc)
            logger.error(stats["search_error"])
            return stats
        limited = trim_search_results(articles, max_results)
        set_update_date = set_update_date and not limited
        stats["articles_found"] = len(articles)

    if author_matcher:
        rows = author_matcher.select(
            (AuthorPaper.from_epmc(a) for a in articles), workspace, save=True
        )
        stats["author_matches"] = rows
        articles = [a for a, row in zip(articles, rows, strict=True) if row["accepted"]]

    if verbose:
        logger.info("Found %d articles", len(articles))

    # Filter for articles with PMCIDs - these can be downloaded from NCBI
    # regardless of Europe PMC's has_full_text flag
    fetchable = [a for a in articles if a.pmcid]
    stats["full_text_available"] = len(fetchable) + stats["skipped"]
    stats["skipped"] += duplicate_ids

    if verbose:
        logger.info("%d have PMCIDs (downloadable from NCBI)", len(fetchable))

    if not fetchable:
        # A search that found nothing to download is complete
        if set_update_date and workspace and pmcids is None and not stats["errors"]:
            workspace.update_source_record(
                "europepmc", 0, config_hash=search_key, searched_at=searched_at
            )
        return stats

    if checkpoint is None:
        checkpoint = FetchCheckpoint.create(
            config=fetch_config,
            source=checkpoint_name,
            total_expected=len(fetchable),
            output_path=output_path,
        )
        checkpoint.reset_save_tracking()

    # Check if we have email for NCBI downloads
    # All articles with PMCIDs must be downloaded from NCBI
    if fetchable and not email:
        logger.warning(
            "Found %d articles with PMCIDs but no email provided. "
            "PMCID articles require NCBI API (--email or NCBI_EMAIL env var "
            "or ncbi.email in text-fetch.toml). "
            "All articles will be skipped.",
            len(fetchable),
        )

    # Create NCBI client if needed (lazy initialization)
    ncbi_client: NCBIClient | None = None

    # Process articles
    validator = JATSValidator()
    total = len(fetchable)

    with (
        checkpoint.save_on_interrupt(checkpoint_path),
        workspace.batch_articles() if workspace else nullcontext(),
    ):
        for i, article in enumerate(fetchable):
            # We know pmcid is not None because we filtered for it above
            if article.pmcid is None:
                continue  # Should never happen due to filter, but satisfies mypy
            article_pmcid: str = article.pmcid

            if progress_callback:
                progress_callback(article_pmcid, i, total)

            # Skip papers completed earlier; failed ones are retried
            if checkpoint.should_skip(article_pmcid):
                stats["skipped"] += 1
                continue

            # Check for duplicate DOI in workspace
            if workspace and article.doi and workspace.has_doi(article.doi):
                logger.debug("Skipping duplicate DOI: %s", article.doi)
                workspace.record_duplicate_skip(article.doi)
                stats["duplicates_skipped"] += 1
                # Mark as complete in checkpoint to avoid retry
                checkpoint.mark_complete(article_pmcid)
                continue

            if update and workspace and workspace.has_file(f"{article_pmcid}.xml"):
                stats["skipped"] += 1
                checkpoint.mark_complete(article_pmcid)
                continue

            try:
                # Download full-text XML
                # ALL articles with PMCIDs: download from NCBI (most reliable)
                # Europe PMC may not have full-text for non-PMC-source articles
                if not email:
                    # Skip all PMCID articles if no email
                    stats["skipped"] += 1
                    checkpoint.mark_failed(
                        article_pmcid,
                        "PMCID articles require --email for NCBI download",
                    )
                    checkpoint.save_if_needed(checkpoint_path)
                    continue

                # Initialize NCBI client on first use
                if ncbi_client is None:
                    ncbi_client = NCBIClient(email=email, api_key=api_key)
                    if verbose:
                        logger.info("Using NCBI for full-text downloads")

                xml_content = ncbi_client.fetch_pmc_xml(
                    article_pmcid, raise_on_invalid=True
                )

                if xml_content is None:
                    stats["skipped"] += 1
                    checkpoint.mark_failed(article_pmcid, "Full text unavailable")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue

                # Validate content
                result = validator.validate(xml_content)
                is_valid = result.status.value == "valid"

                # Save to appropriate location
                if workspace:
                    # Use workspace to save file (handles DOI indexing)
                    saved = workspace.add_file(
                        jats_content=xml_content,
                        doi=article.doi,
                        source="europepmc",
                        search_id=search_id or "",
                        is_valid=is_valid,
                        filename=f"{article_pmcid}.xml",
                        publication_types=article.publication_types,
                    )
                    if saved is None:
                        stats["duplicates_skipped"] += 1
                        checkpoint.mark_complete(article_pmcid)
                        continue
                else:
                    # Save with standard method
                    _saved_path, result, _entry = save_pmc_article(
                        pmcid=article_pmcid,
                        xml_content=xml_content,
                        output_dir=output_path,
                        validator=validator,
                    )

                stats["fetched"] += 1
                if is_valid:
                    stats["valid"] += 1
                else:
                    stats["incomplete"] += 1

                # Mark complete and save checkpoint periodically
                checkpoint.mark_complete(article_pmcid)
                checkpoint.save_if_needed(checkpoint_path)

            except Exception as e:
                logger.error("Error processing %s: %s", article_pmcid, e)
                stats["errors"] += 1
                checkpoint.mark_failed(article_pmcid, str(e))
                checkpoint.save_if_needed(checkpoint_path)

    # Keep the checkpoint until every paper is complete, so --resume
    # retries the failed and unfinished papers and skips the rest
    ids = [a.pmcid for a in fetchable if a.pmcid]
    stats["unfinished"] = len({i for i in ids if not checkpoint.is_complete(i)})
    if keep_checkpoint:
        checkpoint.save(checkpoint_path)
    elif finish_checkpoint(checkpoint, output_path, ids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # Move the update date only when the search's papers are all done. One
    # that failed or was skipped, such as for want of an email or because
    # its full text was unavailable, is then fetched by the next update.
    if (
        set_update_date
        and workspace
        and pmcids is None
        and stats["errors"] == 0
        and stats["unfinished"] == 0
    ):
        workspace.update_source_record(
            "europepmc",
            stats["fetched"],
            config_hash=search_key,
            searched_at=searched_at,
        )

    if verbose:
        logger.info(
            "Fetch complete: %d fetched, %d valid, %d errors",
            stats["fetched"],
            stats["valid"],
            stats["errors"],
        )

    return stats
