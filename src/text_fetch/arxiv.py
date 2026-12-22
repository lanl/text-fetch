"""arXiv API client for preprint fetching."""

from __future__ import annotations

__all__ = ["ArxivClient", "ArxivArticle", "build_query", "fetch_arxiv"]

import logging
import re
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests

from .checkpoint import (
    FetchCheckpoint,
    compute_config_hash,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
    trim_search_results,
)
from .common import MAX_RETRY_WAIT, RateLimiter, error_code, retry_after_seconds
from .preprint_files import preprint_filename

if TYPE_CHECKING:
    from .query import SearchConfig
    from .workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass
class ArxivArticle:
    """arXiv article metadata."""

    arxiv_id: str  # e.g., "2301.12345" or "hep-th/9901001"
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: datetime
    updated: datetime | None = None
    doi: str | None = None
    pdf_url: str | None = None

    @property
    def id_for_url(self) -> str:
        """Get ID suitable for URL construction."""
        # Remove version suffix if present
        return re.sub(r"v\d+$", "", self.arxiv_id)


def build_query(
    author: str | None = None,
    title_keywords: list[str] | None = None,
    abstract_keywords: list[str] | None = None,
    categories: list[str] | None = None,
    all_keywords: list[str] | None = None,
) -> str:
    """Build arXiv query string.

    arXiv query syntax:
    - au:author_name (author)
    - ti:keyword (title)
    - abs:keyword (abstract)
    - all:keyword (anywhere)
    - cat:category (e.g., q-bio.MN, cs.AI)
    - AND, OR, ANDNOT operators

    Args:
        author: Author name to search.
        title_keywords: Keywords to search in title.
        abstract_keywords: Keywords to search in abstract.
        categories: arXiv categories to filter.
        all_keywords: Keywords to search anywhere.

    Returns:
        arXiv query string.
    """
    parts = []

    if author:
        # Handle multi-word author names
        parts.append(f'au:"{author}"')

    if title_keywords:
        kw_parts = [f'ti:"{kw}"' for kw in title_keywords]
        parts.append(f"({' OR '.join(kw_parts)})")

    if abstract_keywords:
        kw_parts = [f'abs:"{kw}"' for kw in abstract_keywords]
        parts.append(f"({' OR '.join(kw_parts)})")

    if all_keywords:
        kw_parts = [f'all:"{kw}"' for kw in all_keywords]
        parts.append(f"({' OR '.join(kw_parts)})")

    if categories:
        cat_parts = [f"cat:{cat}" for cat in categories]
        parts.append(f"({' OR '.join(cat_parts)})")

    return " AND ".join(parts)


def search_query(config: SearchConfig | None, query: str | None) -> str:
    """Combine a raw arXiv query with structured criteria, grouping Boolean terms."""
    if config is None:
        return query or ""
    structured = config.to_arxiv_query()
    return f"({query}) AND ({structured})" if query else structured


class ArxivClient:
    """arXiv API client with rate limiting."""

    BASE_URL = "https://export.arxiv.org/api/query"
    PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"

    # arXiv requests 3-second delay between requests
    RATE_LIMIT = 3.0
    MAX_RETRIES = 3
    PAGE_SIZE = 1000
    # The live API rejects offsets at and above 10,000.
    RESULT_WINDOW = 10_000

    def __init__(self) -> None:
        """Initialize arXiv client."""
        self.limiter = RateLimiter(1.0 / self.RATE_LIMIT)  # 1 req per 3 sec
        self.session = requests.Session()
        self.window_truncated = False

    def search(
        self,
        query: str,
        max_results: int = 100,
        start: int = 0,
        *,
        strict_records: bool = False,
    ) -> list[ArxivArticle]:
        """Search arXiv and return list of articles.

        Args:
            query: arXiv query string (see build_query for syntax).
            max_results: Maximum results, or 0 for the full API result window.
            start: Starting index for pagination.
            strict_records: Raise if a returned entry could not be parsed.

        Returns:
            List of ArxivArticle objects.

        Raises:
            requests.RequestException: If the search request fails. HTTP 429
                and 5xx responses are retried before raising.
        """
        if start < 0 or max_results < 0:
            raise ValueError("start and max_results must be nonnegative")
        articles: list[ArxivArticle] = []
        self.window_truncated = False
        while start < self.RESULT_WINDOW:
            size = min(self.PAGE_SIZE, self.RESULT_WINDOW - start)
            if max_results:
                size = min(size, max_results - len(articles))
            page, count, total = self._search_page(query, start, size)
            if strict_records and len(page) != count:
                raise ET.ParseError("Unparseable entry in arXiv search results")
            articles.extend(
                page[: max_results - len(articles)] if max_results else page
            )
            start += count
            if (max_results and len(articles) >= max_results) or (
                total is not None and start >= total
            ):
                return articles
            if count == 0 or (total is None and count < size):
                if total is not None and start < total:
                    raise ET.ParseError(
                        f"arXiv search ended at {start} of {total} results"
                    )
                return articles

        self.window_truncated = True
        logger.warning(
            "arXiv limits each query to %d results. Narrow the query to retrieve more.",
            self.RESULT_WINDOW,
        )
        return articles

    def _search_page(
        self, query: str, start: int, size: int
    ) -> tuple[list[ArxivArticle], int, int | None]:
        params: dict[str, str | int] = {
            "search_query": query,
            "start": start,
            "max_results": size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        return self._request_feed(params)

    def get_by_ids(self, ids: list[str]) -> list[ArxivArticle]:
        """Resolve exact versioned or unversioned arXiv IDs, in bounded batches."""
        found = []
        for start in range(0, len(ids), 50):
            batch = ids[start : start + 50]
            articles, _, _ = self._request_feed(
                {"id_list": ",".join(batch), "max_results": len(batch)}
            )
            by_id = {a.arxiv_id: a for a in articles}
            by_base = {a.id_for_url: a for a in articles}
            for identifier in batch:
                article = by_id.get(identifier) or by_base.get(identifier)
                if article is None:
                    raise ValueError(f"arXiv did not return requested ID {identifier}")
                found.append(article)
        return found

    def _request_feed(
        self, params: dict[str, str | int]
    ) -> tuple[list[ArxivArticle], int, int | None]:
        for attempt in range(self.MAX_RETRIES + 1):
            self.limiter.wait()
            resp = self.session.get(self.BASE_URL, params=params, timeout=30)
            retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
            if not retryable or attempt == self.MAX_RETRIES:
                break
            delay = retry_after_seconds(
                resp.headers.get("Retry-After"), self.RATE_LIMIT * 2**attempt
            )
            if delay > MAX_RETRY_WAIT:
                break
            logger.warning(
                "arXiv returned HTTP %d, retrying in %.1fs", resp.status_code, delay
            )
            time.sleep(delay)

        resp.raise_for_status()
        return self._parse_atom_feed(resp.text)

    def _parse_atom_feed(
        self, xml_content: str
    ) -> tuple[list[ArxivArticle], int, int | None]:
        """Return parsed articles, raw entry count, and OpenSearch total."""
        # arXiv uses Atom namespace
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "arxiv": "http://arxiv.org/schemas/atom",
        }

        articles = []
        root = ET.fromstring(xml_content)
        if root.tag != f"{{{ns['atom']}}}feed":
            raise ET.ParseError("Expected an arXiv Atom feed")

        entries = root.findall("atom:entry", ns)
        for entry in entries:
            entry_id = entry.findtext("atom:id", "", ns)
            if entry_id.startswith(
                ("http://arxiv.org/api/errors", "https://arxiv.org/api/errors")
            ):
                raise ET.ParseError(
                    entry.findtext("atom:summary", "arXiv rejected the query", ns)
                )
            try:
                article = self._parse_entry(entry, ns)
                if article:
                    articles.append(article)
            except Exception as e:
                logger.warning("Failed to parse entry: %s", e)

        total = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
        try:
            return articles, len(entries), int(total) if total is not None else None
        except ValueError as exc:
            raise ET.ParseError(f"Invalid arXiv result count: {total}") from exc

    def _parse_entry(
        self, entry: ET.Element, ns: dict[str, str]
    ) -> ArxivArticle | None:
        """Parse single Atom entry."""
        # Extract ID (format: http://arxiv.org/abs/2301.12345v1)
        id_elem = entry.find("atom:id", ns)
        if id_elem is None or id_elem.text is None:
            return None
        arxiv_id = id_elem.text.split("/abs/")[-1]

        # Title
        title_elem = entry.find("atom:title", ns)
        title = ""
        if title_elem is not None and title_elem.text:
            title = title_elem.text.strip()

        # Authors
        authors = []
        for author in entry.findall("atom:author", ns):
            name = author.find("atom:name", ns)
            if name is not None and name.text:
                authors.append(name.text)

        # Abstract
        summary_elem = entry.find("atom:summary", ns)
        abstract = ""
        if summary_elem is not None and summary_elem.text:
            abstract = summary_elem.text.strip()

        # Categories
        categories = []
        for cat in entry.findall("arxiv:primary_category", ns):
            term = cat.get("term")
            if term:
                categories.append(term)
        for cat in entry.findall("atom:category", ns):
            term = cat.get("term")
            if term and term not in categories:
                categories.append(term)

        # Dates
        published_elem = entry.find("atom:published", ns)
        if published_elem is not None and published_elem.text:
            published = datetime.fromisoformat(
                published_elem.text.replace("Z", "+00:00")
            )
        else:
            published = datetime.now()

        updated_elem = entry.find("atom:updated", ns)
        updated = None
        if updated_elem is not None and updated_elem.text:
            updated = datetime.fromisoformat(updated_elem.text.replace("Z", "+00:00"))

        # DOI (if available)
        # Check arxiv:doi element first (most reliable)
        doi = None
        doi_elem = entry.find("arxiv:doi", ns)
        if doi_elem is not None and doi_elem.text:
            doi = doi_elem.text.strip()
        # Fall back to link with title="doi"
        if not doi:
            for link in entry.findall("atom:link", ns):
                if link.get("title") == "doi":
                    href = link.get("href", "")
                    doi = href.replace("http://dx.doi.org/", "").replace(
                        "https://doi.org/", ""
                    )
                    break

        article = ArxivArticle(
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            abstract=abstract,
            categories=categories,
            published=published,
            updated=updated,
            doi=doi,
        )
        article.pdf_url = self.PDF_URL_TEMPLATE.format(arxiv_id=article.arxiv_id)
        return article

    def download_pdf(self, article: ArxivArticle) -> bytes | None:
        """Download PDF for an article.

        Args:
            article: ArxivArticle with pdf_url.

        Returns:
            PDF content as bytes, or None on failure.
        """
        if not article.pdf_url:
            return None

        self.limiter.wait()

        try:
            resp = self.session.get(article.pdf_url, timeout=60)
            resp.raise_for_status()
            content: bytes = resp.content
            return content
        except requests.RequestException as e:
            logger.error("Failed to download PDF for %s: %s", article.arxiv_id, e)
            return None


def fetch_arxiv(
    config: Any = None,
    query: str | None = None,
    output_dir: str | Path = "arxiv_output",
    workspace: Workspace | None = None,
    grobid_url: str | None = None,
    xslt_path: str | Path | None = None,
    max_results: int = 100,
    verbose: bool = False,
    progress_callback: Any = None,
    resume: bool = False,
    update: bool = False,
    *,
    arxiv_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch arXiv articles and convert to JATS.

    Pipeline:
    1. Search arXiv with query
    2. Download PDFs
    3. Convert via GROBID → JATS
    4. Validate and save

    Args:
        arxiv_ids: Exact arXiv identifiers to fetch without a search.
        config: SearchConfig instance (optional if query provided).
        query: Raw arXiv query (optional if config provided).
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        grobid_url: GROBID service URL.
        xslt_path: Path to tei2jats.xsl.
        max_results: Maximum articles to fetch.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(arxiv_id, current, total).
        resume: Resume from checkpoint if available.
        update: Overlap the last complete run of this search by seven days
            of arXiv submissions (requires workspace).

    Returns:
        Statistics dict with search/fetch/conversion results.

    Raises:
        ValueError: If neither config nor query provided.
        RuntimeError: If GROBID service is not available.
    """
    from .grobid import GROBIDClient
    from .pmc import JATSValidator, ValidationStatus, save_preprint_article

    # Validate inputs
    if arxiv_ids is not None and (config is not None or query is not None):
        raise ValueError("arxiv_ids cannot be combined with a search")
    if config is None and query is None and arxiv_ids is None:
        raise ValueError("Either config or query must be provided")

    # Build query
    arxiv_query = search_query(config, query)

    # Determine output path and search_id
    search_id: str | None
    if workspace:
        search_id = workspace._get_next_search_id()
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        search_id = None

    # Handle update mode - add date filter to query
    effective_query = str(arxiv_query) if arxiv_query else ""
    search_key = compute_config_hash({"query": effective_query})
    if update and workspace and arxiv_ids is None:
        last_fetch = workspace.get_update_since("arxiv", search_key)
        if last_fetch:
            # The API answers an open range, [YYYYMMDD TO *], with HTTP 500.
            # It takes YYYYMMDDHHMM bounds. A fixed upper bound keeps the
            # query, and so a resumed fetch's checkpoint, the same each day.
            start = last_fetch.replace("-", "")
            date_filter = f"submittedDate:[{start}0000 TO 300012312359]"
            if effective_query:
                effective_query = f"({effective_query}) AND {date_filter}"
            else:
                effective_query = date_filter
            if verbose:
                logger.info("Update mode: fetching papers since %s", last_fetch)
        else:
            if verbose:
                logger.info(
                    "Update mode: no previous fetch, proceeding with full fetch"
                )

    # Default XSLT path - use bundled package resource
    if xslt_path is None:
        from .grobid import get_default_xslt_path

        xslt_path = get_default_xslt_path()

    # Initialize stats
    stats: dict[str, Any] = {
        "source": "arxiv",
        "query": effective_query,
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
    arxiv_client = ArxivClient()
    grobid_client = GROBIDClient(url=grobid_url)

    # Check GROBID availability
    if not grobid_client.is_available():
        raise RuntimeError(f"GROBID not available at {grobid_client.url}")

    if verbose:
        logger.info("Query: %s", effective_query)
        logger.info("GROBID: %s", grobid_client.url)

    # Search arXiv. The next update starts from when this search runs.
    searched_at = datetime.now(UTC).isoformat()
    try:
        if arxiv_ids is None:
            articles = arxiv_client.search(
                effective_query,
                max_results=max_results + 1
                if workspace and max_results
                else max_results,
                strict_records=workspace is not None,
            )
        else:
            articles = arxiv_client.get_by_ids(arxiv_ids[: max_results or None])
    except (requests.RequestException, ET.ParseError) as e:
        stats["errors"] = 1
        stats["search_error"] = f"arXiv search failed: {e}"
        stats["search_error_code"] = error_code(e)
        logger.error(stats["search_error"])
        return stats
    limited = (
        trim_search_results(articles, max_results) or arxiv_client.window_truncated
    )
    stats["articles_found"] = len(articles)

    if verbose:
        logger.info("Found %d articles", len(articles))

    if not articles:
        # Update workspace source record even if no results
        if workspace and arxiv_ids is None:
            workspace.update_source_record(
                "arxiv", 0, config_hash=search_key, searched_at=searched_at
            )
        return stats

    # Build config for checkpoint
    fetch_config: dict[str, Any] = {
        "query": effective_query,
        "max_results": max_results,
    }

    if arxiv_ids is not None:
        fetch_config["arxiv_ids"] = arxiv_ids

    # Load or create checkpoint
    checkpoint: FetchCheckpoint | None = None
    checkpoint_path = get_checkpoint_path(output_path, "arxiv")

    if resume:
        checkpoint = load_checkpoint_if_exists(output_path, "arxiv")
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
            source="arxiv",
            total_expected=len(articles),
            output_path=output_path,
        )
        checkpoint.reset_save_tracking()

    # Process each article
    validator = JATSValidator()
    total = len(articles)

    with workspace.batch_articles() if workspace else nullcontext():
        for i, article in enumerate(articles):
            if progress_callback:
                progress_callback(article.arxiv_id, i, total)

            # Skip papers completed earlier; failed ones are retried
            if checkpoint.should_skip(article.arxiv_id):
                stats["skipped"] += 1
                continue

            # Check for duplicate DOI in workspace
            if workspace and article.doi and workspace.has_doi(article.doi):
                logger.debug("Skipping duplicate DOI: %s", article.doi)
                workspace.record_duplicate_skip(article.doi)
                stats["duplicates_skipped"] += 1
                # Mark as complete in checkpoint to avoid retry
                checkpoint.mark_complete(article.arxiv_id)
                continue

            if (
                update
                and workspace
                and workspace.has_file(
                    preprint_filename(output_path, "arxiv", article.arxiv_id, workspace)
                )
            ):
                stats["skipped"] += 1
                checkpoint.mark_complete(article.arxiv_id)
                continue

            try:
                # Download PDF
                pdf_bytes = arxiv_client.download_pdf(article)
                if pdf_bytes is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(article.arxiv_id, "Failed to download PDF")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue
                stats["pdfs_downloaded"] += 1

                # Convert to JATS via GROBID
                jats = grobid_client.pdf_to_jats(pdf_bytes, xslt_path)
                if jats is None:
                    stats["errors"] += 1
                    checkpoint.mark_failed(article.arxiv_id, "GROBID conversion failed")
                    checkpoint.save_if_needed(checkpoint_path)
                    continue
                stats["converted"] += 1

                result = save_preprint_article(
                    jats,
                    source="arxiv",
                    identifier=article.arxiv_id,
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
                checkpoint.mark_complete(article.arxiv_id)
                checkpoint.save_if_needed(checkpoint_path)

            except Exception as e:
                logger.error("Error processing %s: %s", article.arxiv_id, e)
                stats["errors"] += 1
                checkpoint.mark_failed(article.arxiv_id, str(e))
                checkpoint.save_if_needed(checkpoint_path)

    # Keep the checkpoint until every paper is complete, so --resume
    # retries the failed and unfinished papers and skips the rest
    ids = [a.arxiv_id for a in articles]
    if finish_checkpoint(checkpoint, output_path, ids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # Update workspace source record only if no errors
    if workspace and arxiv_ids is None and stats["errors"] == 0 and not limited:
        workspace.update_source_record(
            "arxiv",
            stats["valid"] + stats["incomplete"],
            config_hash=search_key,
            searched_at=searched_at,
        )

    if verbose:
        logger.info(
            "Fetch complete: %d converted, %d valid, %d incomplete, %d errors",
            stats["converted"],
            stats["valid"],
            stats["incomplete"],
            stats["errors"],
        )

    return stats
