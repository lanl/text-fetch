"""NCBI E-utilities wrapper.

Provides a rate-limited client for interacting with NCBI E-utilities API,
including ESearch, ID conversion, and PMC OA retrieval.
"""

from __future__ import annotations

__all__ = [
    "NCBIClient",
    "NCBIError",
    "NCBIRateLimitError",
    "NCBIRequestError",
]

import contextlib
import logging
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from io import StringIO
from typing import Any

import requests

from text_fetch.common import (
    MAX_RETRY_WAIT,
    RateLimiter,
    normalize_pmcid,
    retry_after_seconds,
)

logger = logging.getLogger(__name__)


class NCBIError(Exception):
    """Base exception for NCBI API errors."""

    pass


class NCBIRateLimitError(NCBIError):
    """Raised when NCBI rate limit is exceeded."""

    pass


class NCBIRequestError(NCBIError):
    """Raised when an NCBI API request fails."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        response: requests.Response | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class NCBIClient:
    """NCBI E-utilities API client with rate limiting.

    Handles rate limiting according to NCBI guidelines:
    - Without API key: max 3 requests/second
    - With API key: max 10 requests/second

    Args:
        email: Required email for NCBI API identification.
        api_key: Optional NCBI API key for higher rate limits.
        tool: Tool name for NCBI identification (default: "text-fetch").
        max_retries: Maximum number of retry attempts for failed requests.
        retry_delay: Initial delay in seconds between retries (exponential backoff).
        timeout: Request timeout in seconds.

    Example:
        >>> client = NCBIClient(email="user@example.com")
        >>> pmids = client.esearch("hlavacek ws[author]")
    """

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    ID_CONVERTER_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
    PUBMED_WINDOW = 9999

    def __init__(
        self,
        email: str,
        api_key: str | None = None,
        tool: str = "text-fetch",
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: float = 30.0,
    ) -> None:
        if not email:
            raise ValueError("Email is required for NCBI API access")

        self.email = email
        self.api_key = api_key
        self.tool = tool
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout

        # NCBI rate limits: 3/sec without key, 10/sec with key
        # We use slightly lower values to be safe
        rate = 9.0 if api_key else 3.0
        self.limiter = RateLimiter(rate)

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": f"{tool}/1.0 ({email})",
            }
        )

    def _base_params(self) -> dict[str, str]:
        """Return base parameters required for all NCBI requests."""
        params: dict[str, str] = {
            "email": self.email,
            "tool": self.tool,
        }
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _request_raw(
        self,
        endpoint: str,
        params: dict[str, Any],
        base_url: str | None = None,
    ) -> requests.Response:
        """Make rate-limited request with retry logic.

        Args:
            endpoint: API endpoint (e.g., "esearch.fcgi").
            params: Request parameters.
            base_url: Optional base URL override (for ID converter, etc.).

        Returns:
            Raw requests.Response object.

        Raises:
            NCBIRequestError: If the request fails after all retries.
        """
        url = f"{base_url or self.BASE_URL}/{endpoint}"
        all_params = {**self._base_params(), **params}

        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self.limiter.wait()

            try:
                logger.debug(
                    "NCBI request: %s (attempt %d/%d)",
                    endpoint,
                    attempt + 1,
                    self.max_retries + 1,
                )
                response = self.session.get(
                    url,
                    params=all_params,
                    timeout=self.timeout,
                )

                # Check for rate limiting (HTTP 429)
                if response.status_code == 429 and attempt < self.max_retries:
                    retry_after = retry_after_seconds(
                        response.headers.get("Retry-After"), 60
                    )
                    if retry_after > MAX_RETRY_WAIT:
                        response.raise_for_status()
                    logger.warning(
                        "NCBI rate limit hit, waiting %d seconds", retry_after
                    )
                    time.sleep(retry_after)
                    continue

                # Check for server errors (5xx) - retry
                if response.status_code >= 500:
                    logger.warning(
                        "NCBI server error %d, retrying...", response.status_code
                    )
                    if attempt < self.max_retries:
                        time.sleep(self.retry_delay * (2**attempt))
                        continue
                    raise NCBIRequestError(
                        f"Server error: {response.status_code}",
                        status_code=response.status_code,
                    )

                # Raise for client errors (4xx)
                response.raise_for_status()

                return response

            except requests.exceptions.Timeout as e:
                last_error = e
                logger.warning(
                    "Request timeout (attempt %d/%d)",
                    attempt + 1,
                    self.max_retries + 1,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2**attempt))
                    continue

            except requests.exceptions.ConnectionError as e:
                last_error = e
                logger.warning(
                    "Connection error (attempt %d/%d)",
                    attempt + 1,
                    self.max_retries + 1,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2**attempt))
                    continue

            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else None
                raise NCBIRequestError(
                    f"HTTP error {status_code} from NCBI {endpoint}",
                    status_code=status_code,
                    response=e.response,
                ) from e

        # All retries exhausted
        raise NCBIRequestError(
            f"Request failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _request(
        self,
        endpoint: str,
        params: dict[str, Any],
        base_url: str | None = None,
    ) -> dict[str, Any]:
        """Make rate-limited request to NCBI and parse JSON response.

        Args:
            endpoint: API endpoint (e.g., "esearch.fcgi").
            params: Request parameters.
            base_url: Optional base URL override (for ID converter, etc.).

        Returns:
            Parsed JSON response as a dictionary.

        Raises:
            NCBIRequestError: If the request fails after all retries.
        """
        response = self._request_raw(endpoint, params, base_url)
        try:
            data: dict[str, Any] = response.json()
            return data
        except requests.exceptions.JSONDecodeError as e:
            raise NCBIRequestError(f"Invalid JSON response: {e}") from e

    def _request_xml(
        self,
        endpoint: str,
        params: dict[str, Any],
        base_url: str | None = None,
    ) -> str:
        """Make rate-limited request expecting XML response.

        Args:
            endpoint: API endpoint.
            params: Request parameters.
            base_url: Optional base URL override.

        Returns:
            Raw XML response as string.

        Raises:
            NCBIRequestError: If the request fails after all retries.
        """
        response = self._request_raw(endpoint, params, base_url)
        return response.text

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> NCBIClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def esearch(
        self,
        query: str,
        db: str = "pubmed",
        max_results: int = 10000,
        use_history: bool = False,
    ) -> dict[str, Any]:
        """Search a database and return matching IDs.

        Args:
            query: Search query using PubMed query syntax.
                   Examples: "hlavacek ws[author]", "systems biology[tiab]"
            db: Database to search (default: "pubmed").
            max_results: Maximum number of results to return (default: 10000).
            use_history: If True, store results on server for later retrieval.

        Returns:
            Dictionary with search results containing:
            - idlist: List of matching IDs (PMIDs for pubmed)
            - count: Total number of matches (may exceed max_results)
            - querytranslation: How NCBI interpreted the query
            - webenv, querykey: For history-based retrieval (if use_history=True)

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> result = client.esearch("hlavacek ws[author]")
            >>> pmids = result["idlist"]
            >>> print(f"Found {result['count']} papers, retrieved {len(pmids)}")
        """
        params: dict[str, Any] = {
            "db": db,
            "term": query,
            "retmax": max_results,
            "retmode": "json",
        }

        if use_history:
            params["usehistory"] = "y"

        response = self._request("esearch.fcgi", params)

        # Extract esearchresult from response
        if not isinstance(response, dict):
            raise NCBIRequestError("Invalid ESearch response: expected a JSON object")
        result = response.get("esearchresult")
        if not isinstance(result, dict):
            detail = response.get("error") or "missing ESearch result object"
            raise NCBIRequestError(f"Invalid ESearch response: {detail}")
        if result.get("ERROR"):
            raise NCBIRequestError(f"ESearch failed: {result['ERROR']}")
        try:
            count = int(result["count"])
            if count < 0 or not isinstance(result["idlist"], list):
                raise ValueError("invalid count or ID list")
        except (KeyError, TypeError, ValueError) as exc:
            raise NCBIRequestError(f"Invalid ESearch response: {exc}") from exc

        # Normalize the response structure
        return {
            "idlist": result.get("idlist", []),
            "count": count,
            "querytranslation": result.get("querytranslation", ""),
            "webenv": result.get("webenv", ""),
            "querykey": result.get("querykey", ""),
        }

    def search_pubmed(self, query: str, max_results: int = 0) -> tuple[list[str], int]:
        """Return selected PMIDs and the full hit count. Zero selects all matches.

        PubMed enforces a 9,999-record window even on its history server.
        Like EDirect, divide larger searches into disjoint UID ranges.
        """
        if max_results < 0:
            raise ValueError("max_results must be nonnegative")
        size = min(max_results or self.PUBMED_WINDOW, self.PUBMED_WINDOW)
        selected: dict[str, None] = {}
        ranges: list[tuple[int, int | None]] = [(1, None)]
        total = target = 0
        while ranges:
            low, high = ranges.pop()
            if high is not None:
                term = f"({query}) AND {low}:{high}[uid]"
            elif low > 1:
                term = f"({query}) NOT 1:{low - 1}[uid]"
            else:
                term = query
            page = self.esearch(term, max_results=size)
            count = page["count"]
            ids: list[str] = page["idlist"]
            if term == query:
                total = count
                target = min(max_results, total) if max_results else total
            if any(
                not isinstance(uid, str) or not uid.isascii() or not uid.isdecimal()
                for uid in ids
            ):
                raise NCBIRequestError("PubMed returned an invalid PMID")
            numbers = [int(uid) for uid in ids]
            if (
                len(ids) != min(size, count)
                or len(set(numbers)) != len(ids)
                or any(n < low or (high is not None and n > high) for n in numbers)
            ):
                raise NCBIRequestError(
                    "PubMed returned an incomplete or invalid PMID page"
                )
            for uid in ids:
                selected[uid] = None
                if len(selected) == target:
                    return list(selected), total
            if len(ids) < count:
                # Split inside the observed page even for sparse ranges. The
                # uppermost interval stays open to PMIDs beyond this page.
                mid = (min(numbers) + max(numbers)) // 2
                ranges.extend([(low, mid), (mid + 1, high)])

        if len(selected) != target:
            raise NCBIRequestError(
                f"PubMed returned {len(selected)} of {target} requested PMIDs"
            )
        return list(selected), total

    def pubmed_records(self, pmids: list[str]) -> Iterator[ET.Element]:
        """Yield each requested PMID's PubMed metadata in the given order."""
        for start in range(0, len(pmids), 100):
            batch = pmids[start : start + 100]
            body = self._request_xml(
                "efetch.fcgi",
                {
                    "db": "pubmed",
                    "id": ",".join(batch),
                    "retmode": "xml",
                },
            )
            try:
                root = ET.fromstring(body)
            except ET.ParseError as exc:
                raise NCBIRequestError(f"Invalid PubMed metadata: {exc}") from exc
            records = {
                item.findtext("./MedlineCitation/PMID")
                or item.findtext("./BookDocument/PMID"): item
                for item in root
            }
            for pmid in batch:
                if pmid not in records:
                    raise NCBIRequestError(f"PubMed metadata is missing PMID {pmid}")
                yield records[pmid]

    def summarize_pubmed(
        self, pmids: list[str], *, require_complete: bool = False
    ) -> list[dict[str, Any]]:
        """Title, date, DOI and PMCID of PubMed records, via ESummary.

        Records are returned in the order given; a PMID ESummary doesn't
        return is left out. With `require_complete`, missing records, record
        errors and unavailable publication-type fields raise NCBIRequestError.

        Raises:
            NCBIRequestError: If the request fails or the response isn't an
                ESummary result.
        """
        if not pmids:
            return []
        response = self._request(
            "esummary.fcgi",
            {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"},
        )
        result = response.get("result") if isinstance(response, dict) else None
        if not isinstance(result, dict):
            raise NCBIRequestError("Invalid ESummary response: no result object")

        def text(value: Any) -> str | None:
            return value.strip() or None if isinstance(value, str) else None

        records: list[dict[str, Any]] = []
        for pmid in pmids:
            doc = result.get(pmid)
            if not isinstance(doc, dict) or doc.get("error"):
                if require_complete:
                    raise NCBIRequestError(
                        f"Missing or errored ESummary record for PMID {pmid}"
                    )
                continue
            labels = doc.get("pubtype")
            if require_complete and (
                not isinstance(labels, list)
                or not all(isinstance(v, str) for v in labels)
            ):
                raise NCBIRequestError(
                    f"Missing publication types in ESummary record for PMID {pmid}"
                )
            ids: dict[str, str] = {}
            for entry in doc.get("articleids") or []:
                if isinstance(entry, dict) and isinstance(entry.get("value"), str):
                    ids.setdefault(str(entry.get("idtype")), entry["value"])
            pmcid = text(ids.get("pmc"))
            if pmcid:
                try:
                    pmcid = normalize_pmcid(pmcid)
                except ValueError:
                    pmcid = None
            records.append(
                {
                    "pmid": pmid,
                    "title": text(doc.get("title")),
                    "publication_types": doc.get("pubtype") or [],
                    "date": text(doc.get("sortpubdate")) or text(doc.get("pubdate")),
                    "doi": text(ids.get("doi")),
                    "pmcid": pmcid,
                }
            )
        return records

    def pmids_for_pmcids(self, pmcids: list[str]) -> dict[str, str]:
        """Resolve saved PMC IDs to PubMed IDs for refreshing their metadata."""
        from itertools import batched

        pmids = {}
        for batch in batched(pmcids, 100):
            data = self._request(
                "",
                {"ids": ",".join(batch), "idtype": "pmcid", "format": "json"},
                base_url=self.ID_CONVERTER_URL.rstrip("/"),
            )
            for record in data["records"]:
                if record.get("pmcid") in batch and record.get("pmid"):
                    pmids[record["pmcid"]] = str(record["pmid"])
        return pmids

    def esearch_ids(
        self,
        query: str,
        db: str = "pubmed",
        max_results: int = 10000,
    ) -> list[str]:
        """Search and return just the list of IDs.

        PubMed searches can span multiple ESearch windows.

        Args:
            query: Search query using PubMed query syntax.
            db: Database to search (default: "pubmed").
            max_results: Maximum number of results to return. For PubMed, zero
                requests all matches.

        Returns:
            List of matching IDs (PMIDs for pubmed database).

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> pmids = client.esearch_ids("hlavacek ws[author]")
            >>> print(f"Found {len(pmids)} papers")
        """
        if db == "pubmed":
            return self.search_pubmed(query, max_results)[0]
        result = self.esearch(query, db=db, max_results=max_results)
        idlist: list[str] = result["idlist"]
        return idlist

    def convert_ids(
        self,
        ids: list[str],
        id_type: str = "pmid",
    ) -> dict[str, str | None]:
        """Convert PMIDs to PMCIDs or vice versa.

        Uses the NCBI ID Converter service to map between identifiers.
        Only returns entries that have corresponding PMC full-text.

        Args:
            ids: List of IDs to convert (PMIDs by default).
            id_type: Type of input IDs ("pmid", "pmcid", or "doi").

        Returns:
            Dictionary mapping input IDs to PMCIDs.
            Value is None if no PMCID exists for that ID.
            Only PMIDs with PMC full-text will have non-None values.

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> mapping = client.convert_ids(["12345", "67890"])
            >>> for pmid, pmcid in mapping.items():
            ...     if pmcid:
            ...         print(f"PMID {pmid} -> {pmcid}")
        """
        if not ids:
            return {}

        # Process in batches of 200 (API limit)
        batch_size = 200
        results: dict[str, str | None] = {}

        for i in range(0, len(ids), batch_size):
            batch = ids[i : i + batch_size]
            batch_results = self._convert_ids_batch(batch, id_type)
            results.update(batch_results)

        return results

    def _convert_ids_batch(
        self,
        ids: list[str],
        id_type: str,
    ) -> dict[str, str | None]:
        """Convert a single batch of IDs (internal method).

        Args:
            ids: List of IDs (max 200).
            id_type: Type of input IDs.

        Returns:
            Dictionary mapping input IDs to PMCIDs.
        """
        # ID converter uses a different URL and format
        params: dict[str, Any] = {
            "ids": ",".join(ids),
            "idtype": id_type,
            "format": "json",
        }

        response = self._request(
            "",
            params,
            base_url=self.ID_CONVERTER_URL.rstrip("/"),
        )

        results: dict[str, str | None] = {id_: None for id_ in ids}
        requested = _index_requested_ids(ids, id_type)

        # Parse the response
        records = response.get("records", [])
        for record in records:
            pmcid = record.get("pmcid")
            if not pmcid:
                continue
            for input_id in _match_requested_ids(record, requested, id_type):
                results[input_id] = pmcid

        return results

    def convert_doi_to_ids(
        self,
        dois: list[str],
    ) -> dict[str, dict[str, str | None]]:
        """Convert DOIs to both PMID and PMCID.

        Uses the NCBI ID Converter service to get both PMID and PMCID for DOIs.

        Args:
            dois: List of DOIs to convert.

        Returns:
            Dictionary mapping DOIs to dicts with 'pmid' and 'pmcid' keys.
            Values are None if not available.

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> mapping = client.convert_doi_to_ids(["10.1234/example"])
            >>> for doi, ids in mapping.items():
            ...     print(f"{doi}: PMID={ids['pmid']}, PMCID={ids['pmcid']}")
        """
        if not dois:
            return {}

        # Process in batches of 200 (API limit)
        batch_size = 200
        results: dict[str, dict[str, str | None]] = {}

        for i in range(0, len(dois), batch_size):
            batch = dois[i : i + batch_size]
            batch_results = self._convert_doi_to_ids_batch(batch)
            results.update(batch_results)

        return results

    def _convert_doi_to_ids_batch(
        self,
        dois: list[str],
    ) -> dict[str, dict[str, str | None]]:
        """Convert a single batch of DOIs to PMID/PMCID (internal method).

        Args:
            dois: List of DOIs (max 200).

        Returns:
            Dictionary mapping DOIs to dicts with 'pmid' and 'pmcid' keys.
        """
        params: dict[str, Any] = {
            "ids": ",".join(dois),
            "idtype": "doi",
            "format": "json",
        }

        response = self._request(
            "",
            params,
            base_url=self.ID_CONVERTER_URL.rstrip("/"),
        )

        # Initialize with None values
        results: dict[str, dict[str, str | None]] = {
            doi: {"pmid": None, "pmcid": None} for doi in dois
        }

        requested = _index_requested_ids(dois, "doi")

        # Parse the response
        records = response.get("records", [])
        for record in records:
            pmid = record.get("pmid")
            pmcid = record.get("pmcid")
            for doi in _match_requested_ids(record, requested, "doi"):
                if pmid:
                    results[doi]["pmid"] = str(pmid)
                if pmcid:
                    results[doi]["pmcid"] = pmcid

        return results

    def get_pmcids(self, pmids: list[str]) -> dict[str, str]:
        """Get PMCIDs for a list of PMIDs (only those with PMC full-text).

        Convenience method that filters out PMIDs without PMCIDs.

        Args:
            pmids: List of PubMed IDs.

        Returns:
            Dictionary mapping PMIDs to PMCIDs (only includes PMIDs
            that have corresponding PMC full-text).

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> pmids = client.esearch_ids("hlavacek ws[author]")
            >>> pmcids = client.get_pmcids(pmids)
            >>> print(f"{len(pmcids)} of {len(pmids)} have PMC full-text")
        """
        mapping = self.convert_ids(pmids, id_type="pmid")
        return {pmid: pmcid for pmid, pmcid in mapping.items() if pmcid is not None}

    def fetch_pmc_xml(
        self, pmcid: str, *, raise_on_invalid: bool = False
    ) -> str | None:
        """Fetch full-text JATS/NXML from PubMed Central.

        Retrieves the full-text XML (JATS format) for a PMC article using
        the E-utilities efetch endpoint.

        Args:
            pmcid: PMC ID (with or without "PMC" prefix,
                   e.g., "PMC12345" or "12345").
            raise_on_invalid: Raise if the response contains neither an article
                nor an explicit unavailable-article message.

        Returns:
            Full-text XML string (JATS/NXML format) if available,
            None otherwise.

        Raises:
            ValueError: If ``pmcid`` is not a PMC ID (no request is made).
            NCBIRequestError: If the request fails after all retries.

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> xml_content = client.fetch_pmc_xml("PMC7012345")
            >>> if xml_content:
            ...     print(f"Retrieved {len(xml_content)} bytes of XML")
        """
        # efetch takes the numeric part of the PMCID
        pmcid_num = normalize_pmcid(pmcid)[3:]

        params: dict[str, Any] = {
            "db": "pmc",
            "id": pmcid_num,
            "retmode": "xml",
        }

        try:
            xml_content = self._request_xml("efetch.fcgi", params)
        except NCBIRequestError as e:
            if e.status_code in (404, 410):
                logger.warning("PMC article not available: PMC%s (%s)", pmcid_num, e)
                return None
            if e.status_code == 400 and e.response is not None:
                # A bad API key also gets a 400. Only skip an explicit missing ID.
                with contextlib.suppress(ValueError, ET.ParseError):
                    if _pmc_article_xml(e.response.text) is None:
                        return None
            raise

        try:
            return _pmc_article_xml(xml_content)
        except (ValueError, ET.ParseError) as e:
            message = f"No usable JATS/NXML in NCBI response for PMC{pmcid_num}"
            if raise_on_invalid:
                raise NCBIRequestError(message) from e
            logger.warning(message)
            return None

    def fetch_pmc_xml_batch(
        self,
        pmcids: list[str],
    ) -> dict[str, str | None]:
        """Fetch full-text JATS/NXML for multiple PMC articles.

        Retrieves full-text XML for each PMCID, handling failures gracefully.

        Args:
            pmcids: List of PMC IDs (with or without "PMC" prefix).

        Returns:
            Dictionary mapping PMCIDs to XML content
            (or None if unavailable).

        Example:
            >>> client = NCBIClient(email="user@example.com")
            >>> results = client.fetch_pmc_xml_batch(
            ...     ["PMC7012345", "PMC7012346"]
            ... )
            >>> successful = sum(1 for v in results.values() if v)
            >>> print(f"Retrieved {successful} of {len(results)} articles")
        """
        results: dict[str, str | None] = {}

        for pmcid in pmcids:
            try:
                # Normalize to include PMC prefix for consistent keys
                pmcid_norm = normalize_pmcid(pmcid)
            except ValueError as e:
                logger.error("Skipping %r: %s", pmcid, e)
                results[pmcid] = None
                continue

            try:
                xml_content = self.fetch_pmc_xml(pmcid)
                results[pmcid_norm] = xml_content
            except NCBIRequestError as e:
                logger.error("Failed to fetch %s: %s", pmcid_norm, e)
                results[pmcid_norm] = None

        return results


def _pmc_article_xml(body: str) -> str | None:
    """Read the EFetch envelope. Return raw JATS or None for an explicit missing ID."""
    with StringIO(body) as stream:
        starts = ET.iterparse(stream, events=("start",))
        _, root = next(starts)
        root_tag = root.tag.rsplit("}", 1)[-1]
        if root_tag == "article":
            return body
        # Stop at the article. Its body can contain entities defined by a JATS DTD.
        for _, element in starts:
            if (
                root_tag == "pmc-articleset"
                and element.tag.rsplit("}", 1)[-1] == "article"
                and root.find("{*}article") is element
            ):
                return body
    for element in (root, *root):
        if element.tag.rsplit("}", 1)[-1].lower() in ("error", "status"):
            message = "".join(element.itertext()).lower()
            if "id not found" in message or "pmcid is not available" in message:
                return None
    raise ValueError("Expected a PMC article or unavailable-article message")


def _id_key(value: str, id_type: str) -> str:
    """Normalize an identifier so the caller's form matches the converter's."""
    value = value.strip()
    if id_type == "doi":
        return value.lower()
    if id_type == "pmcid":
        try:
            return normalize_pmcid(value)
        except ValueError:
            return value.upper()
    return value


def _index_requested_ids(ids: list[str], id_type: str) -> dict[str, list[str]]:
    """Map each normalized ID to the caller's spellings of it."""
    by_key: dict[str, list[str]] = {}
    for id_ in ids:
        by_key.setdefault(_id_key(id_, id_type), []).append(id_)
    return by_key


def _match_requested_ids(
    record: dict[str, Any],
    requested: dict[str, list[str]],
    id_type: str,
) -> list[str]:
    """Return the caller's IDs that an ID converter record answers.

    The converter echoes each input as ``requested-id``. It returns ``pmid``
    as an integer and may change the case of DOIs and PMCIDs, so IDs are
    compared after normalization, falling back to the record's own ID field
    when the echo is missing.
    """
    for candidate in (record.get("requested-id"), record.get(id_type)):
        if candidate is None or candidate == "":
            continue
        matches = requested.get(_id_key(str(candidate), id_type))
        if matches:
            return matches
    return []
