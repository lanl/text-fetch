"""PubMed Central fetching and JATS validation.

Provides JATS/NXML validation for sorting articles into valid/incomplete
folders based on completeness criteria for RAG pipelines.
"""

from __future__ import annotations

__all__ = [
    "JATSValidator",
    "ValidationResult",
    "ValidationStatus",
    "fetch_pmc",
    "save_pmc_article",
    "save_preprint_article",
    "read_manifest",
    "write_manifest",
]

import hashlib
import json
import logging
from contextlib import nullcontext, suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

from .checkpoint import (
    FetchCheckpoint,
    compute_config_hash,
    finish_checkpoint,
    get_checkpoint_path,
    load_checkpoint_if_exists,
)
from .common import error_code, normalize_pmcid
from .preprint_files import article_filename, preprint_filename
from .publication_types import TypeSelection, jats_labels, ranked_page, type_metadata

if TYPE_CHECKING:
    from .query import SearchConfig
    from .workspace import Workspace

logger = logging.getLogger(__name__)

# Minimum body content threshold (characters) for "valid" status
# Matches litkit's fallback: uses first 800 chars of body if no title/abstract
BODY_MIN_CHARS = 800

# JATS namespace - used in GROBID-generated files
JATS_NS = "http://jats.nlm.nih.gov"


class ValidationStatus(Enum):
    """JATS document validation status."""

    VALID = "valid"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"  # Not valid XML at all


@dataclass
class ValidationResult:
    """Result of JATS document validation."""

    status: ValidationStatus
    has_title: bool
    has_abstract: bool
    has_body: bool
    body_chars: int = 0
    errors: list[str] = field(default_factory=list)
    pmcid: str | None = None
    duplicate_skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "status": self.status.value,
            "has_title": self.has_title,
            "has_abstract": self.has_abstract,
            "has_body": self.has_body,
            "body_chars": self.body_chars,
            "errors": self.errors,
            "pmcid": self.pmcid,
        }


class JATSValidator:
    """Validates JATS/NXML documents for completeness.

    Validation criteria for "valid" status (aligned with litkit requirements):
    - Has its own non-empty <article-title> OR non-empty <abstract>, OR
    - Has <body> with >= BODY_MIN_CHARS characters of content

    litkit uses title+abstract for Stage 1 embedding, but falls back to
    the first 800 chars of body if neither is present. Therefore, a doc
    is usable if it has (title or abstract) or sufficient body content.

    Documents with no usable content are marked "incomplete".
    Invalid XML is marked "invalid".

    Example:
        >>> validator = JATSValidator()
        >>> result = validator.validate(xml_content)
        >>> if result.status == ValidationStatus.VALID:
        ...     print("Document is complete for RAG")
    """

    def __init__(self, body_min_chars: int = BODY_MIN_CHARS) -> None:
        """Initialize validator.

        Args:
            body_min_chars: Minimum characters in body for valid status.
        """
        self.body_min_chars = body_min_chars

    def validate(self, xml_content: str | bytes) -> ValidationResult:
        """Validate JATS XML content.

        Args:
            xml_content: JATS/NXML text or encoded XML bytes.

        Returns:
            ValidationResult with status and field detection results.
        """
        errors: list[str] = []

        # Try to parse XML
        try:
            root = ET.fromstring(xml_content)
        except (ET.ParseError, LookupError, ValueError) as e:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                has_title=False,
                has_abstract=False,
                has_body=False,
                body_chars=0,
                errors=[f"XML parse error: {e}"],
            )

        # PMC EFetch returns the requested article inside a pmc-articleset.
        article = (
            root.find("{*}article")
            if root.tag.rsplit("}", 1)[-1] == "pmc-articleset"
            else root
        )
        has_title = has_abstract = False
        pmcid = None
        body_chars = 0
        if article is not None and article.tag in ("article", f"{{{JATS_NS}}}article"):
            ns = {"": JATS_NS} if article.tag != "article" else {}
            meta = article.find("front/article-meta", ns)
            if meta is not None:
                has_title = any(
                    self._get_all_text(title)
                    for title in meta.iterfind("title-group/article-title", ns)
                )
                has_abstract = any(
                    self._get_all_text(abstract)
                    for abstract in meta.iterfind("abstract", ns)
                )
                pmcid = self._extract_pmcid(meta, ns)
            body = article.find("body", ns)
            if body is not None:
                body_chars = len(self._get_all_text(body))
        has_body = body_chars >= self.body_min_chars

        # Build error list for incomplete documents
        if not has_title:
            errors.append("Missing or empty <article-title>")
        if not has_abstract:
            errors.append("Missing or empty <abstract>")
        if not has_body:
            if body_chars == 0:
                errors.append("Missing or empty <body>")
            else:
                errors.append(
                    f"Body too short: {body_chars} chars "
                    f"(minimum: {self.body_min_chars})"
                )

        # Determine status (aligned with litkit acceptance criteria)
        # Valid if: (title OR abstract) OR (body >= min chars)
        # litkit can use title+abstract for embedding, or fall back to body
        has_metadata = has_title or has_abstract
        if has_metadata or has_body:
            status = ValidationStatus.VALID
        else:
            status = ValidationStatus.INCOMPLETE

        return ValidationResult(
            status=status,
            has_title=has_title,
            has_abstract=has_abstract,
            has_body=has_body,
            body_chars=body_chars,
            errors=errors,
            pmcid=pmcid,
        )

    def validate_file(self, path: Path | str) -> ValidationResult:
        """Validate JATS XML from file.

        Args:
            path: Path to JATS/NXML file.

        Returns:
            ValidationResult with status and field detection results.
        """
        path = Path(path)
        try:
            xml_content = path.read_bytes()
        except OSError as e:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                has_title=False,
                has_abstract=False,
                has_body=False,
                errors=[f"File read error: {e}"],
            )
        return self.validate(xml_content)

    @staticmethod
    def _extract_pmcid(meta: ET.Element, ns: dict[str, str]) -> str | None:
        """Read the PMC identifier from the article's own metadata."""
        for article_id in meta.iterfind("article-id", ns):
            if (
                article_id.get("pub-id-type", "").lower() in ("pmc", "pmcid")
                and article_id.text
            ):
                with suppress(ValueError):
                    return normalize_pmcid(article_id.text)
        return None

    @staticmethod
    def _get_all_text(element: ET.Element) -> str:
        """Extract descendant text, collapsing whitespace to single spaces."""
        return " ".join(" ".join(element.itertext()).split())


@dataclass
class ManifestEntry:
    """Entry in the PMC download manifest."""

    pmcid: str
    filename: str
    status: str  # "valid" or "incomplete"
    has_title: bool
    has_abstract: bool
    has_body: bool
    body_chars: int
    saved_at: str  # ISO timestamp
    sha256: str  # Content hash for deduplication
    publication_types: list[str] = field(default_factory=list)
    source_types: dict[str, list[str]] = field(default_factory=dict)
    retracted: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestEntry:
        """Create from dictionary."""
        return cls(**data)


def compute_sha256(content: str | bytes) -> str:
    """Compute SHA256 hash of content."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def read_manifest(output_dir: Path | str) -> dict[str, ManifestEntry]:
    """Read existing manifest for incremental updates.

    Args:
        output_dir: Directory containing manifest.json.

    Returns:
        Dictionary mapping PMCID to ManifestEntry.
    """
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"

    if not manifest_path.exists():
        return {}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = {}
        for record in data.get("articles", []):
            if "pmcid" in record:
                entry = ManifestEntry.from_dict(record)
                # Old manifests could use any casing for the PMC prefix.
                with suppress(ValueError):
                    entry.pmcid = normalize_pmcid(entry.pmcid)
                entries[entry.pmcid] = entry
        return entries
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to read manifest: %s", e)
        return {}


def write_manifest(
    output_dir: Path | str,
    entries: dict[str, ManifestEntry],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write/update manifest.json with validation results.

    Args:
        output_dir: Directory to write manifest.json.
        entries: Dictionary mapping PMCID to ManifestEntry.
        metadata: Optional additional metadata to include.

    Returns:
        Path to written manifest file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"

    # Count statistics
    valid_count = sum(1 for e in entries.values() if e.status == "valid")
    incomplete_count = sum(1 for e in entries.values() if e.status == "incomplete")

    manifest_data = {
        "version": "1.0",
        "updated_at": datetime.now(UTC).isoformat(),
        "statistics": {
            "total": len(entries),
            "valid": valid_count,
            "incomplete": incomplete_count,
        },
        "articles": [e.to_dict() for e in entries.values()],
    }

    if metadata:
        manifest_data["metadata"] = metadata

    manifest_path.write_text(
        json.dumps(manifest_data, indent=2),
        encoding="utf-8",
    )

    logger.debug("Wrote manifest with %d entries to %s", len(entries), manifest_path)
    return manifest_path


def save_pmc_article(
    pmcid: str,
    xml_content: str,
    output_dir: Path | str,
    validator: JATSValidator | None = None,
    existing_manifest: dict[str, ManifestEntry] | None = None,
    *,
    source_types: dict[str, list[str]] | None = None,
    publisher_jats: bool = True,
) -> tuple[Path | None, ValidationResult, ManifestEntry]:
    """Save PMC article with validation-based folder sorting.

    Saves to output_dir/valid/ or output_dir/incomplete/ based on validation.
    Skips saving if PMCID already exists in manifest with same content hash.

    Args:
        pmcid: PMC identifier (e.g., "PMC12345") or source-qualified preprint ID.
        xml_content: JATS/NXML content.
        output_dir: Base output directory.
        validator: JATSValidator instance (creates default if None).
        existing_manifest: Existing manifest for duplicate detection.

    Returns:
        Tuple of (saved_path, validation_result, manifest_entry).
        saved_path is None if skipped due to duplicate.
    """
    # Older callers also use source-qualified IDs such as arxiv:hep-th/9901001.
    article_id = pmcid if ":" in pmcid else normalize_pmcid(pmcid)
    legacy_id = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    existing = existing_manifest or {}
    existing_entry = existing.get(article_id) or existing.get(legacy_id)
    output_dir = Path(output_dir)

    # Compute content hash for deduplication
    content_hash = compute_sha256(xml_content)

    evidence = {"jats": jats_labels(xml_content)} if publisher_jats else {}
    evidence.update(source_types or {})
    metadata = type_metadata(evidence)

    # Check for duplicate
    if (
        existing_entry
        and existing_entry.sha256 == content_hash
        and (output_dir / existing_entry.filename).is_file()
    ):
        logger.debug("Skipping %s: already in manifest with same hash", article_id)
        # Return existing info without re-saving
        result = ValidationResult(
            status=ValidationStatus(existing_entry.status),
            has_title=existing_entry.has_title,
            has_abstract=existing_entry.has_abstract,
            has_body=existing_entry.has_body,
            body_chars=existing_entry.body_chars,
            pmcid=article_id,
        )
        if source_types is not None or not existing_entry.source_types:
            existing_entry = replace(existing_entry, **metadata)
        return None, result, existing_entry

    # Validate content
    result = (validator or JATSValidator()).validate(xml_content)
    result.pmcid = article_id

    # Determine target folder
    if result.status == ValidationStatus.VALID:
        target_dir = output_dir / "valid"
    else:
        target_dir = output_dir / "incomplete"

    target_dir.mkdir(parents=True, exist_ok=True)

    source, separator, identifier = article_id.partition(":")
    if separator:
        filename = preprint_filename(output_dir, source, identifier)
    else:
        filename = article_filename(article_id)
        if existing_entry:
            old_name = Path(existing_entry.filename).name
            if (
                old_name.casefold() == filename.casefold()
                and (target_dir / old_name).is_file()
            ):
                filename = old_name
    file_path = target_dir / filename
    file_path.write_text(xml_content, encoding="utf-8")

    logger.debug(
        "Saved %s to %s (%s)",
        article_id,
        result.status.value,
        file_path,
    )

    # Create manifest entry
    entry = ManifestEntry(
        pmcid=article_id,
        filename=file_path.relative_to(output_dir).as_posix(),
        status=result.status.value,
        has_title=result.has_title,
        has_abstract=result.has_abstract,
        has_body=result.has_body,
        body_chars=result.body_chars,
        saved_at=datetime.now(UTC).isoformat(),
        sha256=content_hash,
        **metadata,
    )

    return file_path, result, entry


def save_preprint_article(
    xml_content: str,
    *,
    source: str,
    identifier: str,
    doi: str | None,
    output_dir: Path,
    validator: JATSValidator,
    workspace: Workspace | None,
    search_id: str | None,
    publication_types: list[str] | None = None,
    publisher_jats: bool = False,
) -> ValidationResult:
    """Save a source-qualified preprint and report a duplicate in the result."""
    if workspace is None:
        _, result, _ = save_pmc_article(
            f"{source}:{identifier}",
            xml_content,
            output_dir,
            validator,
            source_types={
                source: publication_types or (["Preprint"] if source != "osti" else [])
            },
            publisher_jats=publisher_jats,
        )
    else:
        result = validator.validate(xml_content)
        saved = workspace.add_file(
            jats_content=xml_content,
            doi=doi,
            source=source,
            search_id=search_id or "",
            is_valid=result.status == ValidationStatus.VALID,
            filename=preprint_filename(output_dir, source, identifier, workspace),
            publication_types=publication_types,
            publisher_jats=publisher_jats,
        )
        result.duplicate_skipped = saved is None
    return result


def fetch_pmc(
    config: SearchConfig | None = None,
    query: str | None = None,
    email: str = "",
    api_key: str | None = None,
    output_dir: str | Path = "pmc_output",
    workspace: Workspace | None = None,
    verbose: bool = False,
    progress_callback: Any = None,
    resume: bool = False,
    update: bool = False,
    max_results: int | None = None,
    *,
    types: TypeSelection | None = None,
    pmids: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch PMC articles via PubMed search.

    Pipeline:
    1. Build query from SearchConfig or raw string
    2. Search PubMed via esearch
    3. Convert PMIDs → PMCIDs (filter to those with full-text)
    4. Fetch JATS XML for each PMCID
    5. Validate and save to valid/incomplete folders
    6. Update manifest

    Args:
        pmids: Exact PubMed identifiers to fetch without searching.
        config: SearchConfig instance (optional if query provided).
        query: Raw PubMed query string (optional if config provided).
        email: Email for NCBI API (required).
        api_key: NCBI API key (optional, for higher rate limits).
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        verbose: Enable verbose logging.
        progress_callback: Optional callback(pmcid, current, total).
        resume: Resume from checkpoint if available.
        update: Skip the papers already in the workspace without
            downloading them (requires workspace). The search isn't limited
            by date: no PubMed date says when PMC received a paper's full
            text, which is often months after the paper was published.
        max_results: Maximum matching PMIDs to consider before full-text lookup.
            Defaults to the configured PMC limit, or unlimited. Zero means unlimited.

    Returns:
        Statistics dictionary with:
        - source: "pmc"
        - query: The PubMed query used
        - pmids_matched: Total number of PubMed hits
        - pmids_found: Number of PMIDs selected for full-text lookup
        - pmcids_available: Number with PMC full-text
        - fetched: Number successfully fetched
        - valid: Number passing validation
        - incomplete: Number incomplete
        - errors: Number of errors
        - skipped: Number skipped (already in the manifest, or with
          ``update``, already in the workspace)
        - duplicates_skipped: Number of DOI duplicates (workspace mode)
        - resumed_from: Number already completed (if resumed)

    Raises:
        ValueError: If neither config nor query provided, or email missing.

    Example:
        >>> from text_fetch.query import SearchConfig
        >>> config = SearchConfig(author="hlavacek ws")
        >>> stats = fetch_pmc(config=config, email="user@example.com")
        >>> print(f"Fetched {stats['fetched']} articles")
    """
    from text_fetch.ncbi import NCBIClient, NCBIError

    # Validate inputs
    if not email:
        raise ValueError("Email is required for NCBI API access")
    if pmids is not None and (config is not None or query is not None):
        raise ValueError("pmids cannot be combined with a search")
    if config is None and query is None and pmids is None:
        raise ValueError("Either config or query must be provided")

    # Build query string
    pubmed_query = (
        config.to_pubmed_query(filter_types=False) if config is not None else query
    )
    matcher = config.author_matcher("pmc") if config else None
    if max_results is None:
        max_results = config.result_limit("pmc") if config else 0

    # Determine output path and search_id
    search_id: str | None
    if workspace:
        search_id = workspace._get_next_search_id()
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        search_id = None

    # Update mode repeats the whole search and skips the papers already in
    # the workspace. A date filter would miss full text released late.
    effective_query = str(pubmed_query) if pubmed_query else ""
    if types is None:
        types = config.type_selection if config else TypeSelection()
    explicit_pmids = pmids is not None
    if not explicit_pmids:
        effective_query = types.steps("pmc", effective_query)[-1][1]
    search_key = compute_config_hash(
        {
            "query": effective_query,
            **types.to_dict(),
            **({"author_profile": matcher.key} if matcher else {}),
        }
    )
    skip_saved = update and workspace is not None
    if skip_saved and verbose:
        logger.info("Update mode: skipping papers already in the workspace")

    # Initialize stats
    stats: dict[str, Any] = {
        "source": "pmc",
        "query": effective_query,
        "pmids_matched": 0,
        "pmids_found": 0,
        "pmcids_available": 0,
        "fetched": 0,
        "valid": 0,
        "incomplete": 0,
        "errors": 0,
        "skipped": 0,
        "duplicates_skipped": 0,
        "resumed_from": 0,
    }

    # Load existing manifest for incremental updates (only if not using workspace)
    existing_manifest = read_manifest(output_path) if not workspace else {}
    manifest = dict(existing_manifest)

    if verbose:
        logger.info("Query: %s", effective_query)

    # Create NCBI client
    with NCBIClient(email=email, api_key=api_key) as client:
        # Step 1: Search PubMed. The update date is when this search runs.
        if verbose:
            logger.info("Searching PubMed...")
        searched_at = datetime.now(UTC).isoformat()
        labels: dict[str, list[str]] = {}
        try:
            if pmids is None:
                pmids, stats["pmids_matched"] = ranked_page(
                    types.tiers("pmc", effective_query),
                    max_results,
                    client.search_pubmed,
                    lambda term: client.esearch(term, max_results=0)["count"],
                )
            else:
                if any(not uid.isascii() or not uid.isdecimal() for uid in pmids):
                    raise ValueError("Expected numeric PubMed identifiers")
                pmids = list(dict.fromkeys(pmids))
                if types:
                    from itertools import batched

                    for batch in batched(pmids, 100):
                        for record in client.summarize_pubmed(
                            list(batch), require_complete=True
                        ):
                            labels[record["pmid"]] = record["publication_types"]
                    pmids, stats["type_filters_removed"] = types.select(
                        pmids, labels.__getitem__
                    )
                stats["pmids_matched"] = len(pmids)
                pmids = pmids[: max_results or None]
            complete_search = len(pmids) >= stats["pmids_matched"]
            if matcher:
                from .authors import AuthorPaper

                papers = (
                    AuthorPaper.from_pubmed(node)
                    for node in client.pubmed_records(pmids)
                )
                rows = matcher.select(papers, workspace, save=True)
                stats["author_matches"] = rows
                pmids = [
                    pmid
                    for pmid, row in zip(pmids, rows, strict=True)
                    if row["accepted"]
                ]
            if update and workspace:
                from itertools import batched

                paths = workspace.saved_pmc_articles()
                known_ids = client.pmids_for_pmcids(list(paths))
                by_pmid = {pmid: paths[pmcid] for pmcid, pmid in known_ids.items()}
                with workspace.batch_articles():
                    for batch in batched(known_ids.values(), 100):
                        for record in client.summarize_pubmed(
                            list(batch), require_complete=True
                        ):
                            for name in by_pmid[record["pmid"]]:
                                workspace.refresh_types(
                                    name, "pmc", record["publication_types"]
                                )

        except NCBIError as exc:
            stats["errors"] = 1
            stats["search_error"] = f"PubMed search failed: {exc}"
            stats["search_error_code"] = error_code(exc)
            logger.error(stats["search_error"])
            return stats
        stats["pmids_found"] = len(pmids)
        if workspace and not complete_search:
            logger.warning(
                "PubMed search was limited. The workspace update date will stay unchanged."
            )

        if verbose:
            logger.info(
                "Selected %d of %d matching PMIDs", len(pmids), stats["pmids_matched"]
            )

        if not pmids:
            if not workspace:
                write_manifest(
                    output_path, manifest, metadata={"query": effective_query}
                )
            if workspace and complete_search and not explicit_pmids:
                workspace.update_source_record(
                    "pmc", 0, config_hash=search_key, searched_at=searched_at
                )
            return stats

        # Step 2: Convert PMIDs to PMCIDs
        if verbose:
            logger.info("Converting PMIDs to PMCIDs...")
        pmcid_map = client.get_pmcids(pmids)
        stats["pmcids_available"] = len(pmcid_map)

        if verbose:
            logger.info(
                "%d of %d have PMC full-text",
                len(pmcid_map),
                len(pmids),
            )

        if not pmcid_map:
            if not workspace:
                write_manifest(
                    output_path, manifest, metadata={"query": effective_query}
                )
            if workspace and complete_search and not explicit_pmids:
                workspace.update_source_record(
                    "pmc", 0, config_hash=search_key, searched_at=searched_at
                )
            return stats

        from itertools import batched

        try:
            labels.update(
                {
                    record["pmid"]: record["publication_types"]
                    for batch in batched((i for i in pmcid_map if i not in labels), 100)
                    for record in client.summarize_pubmed(
                        list(batch), require_complete=True
                    )
                }
            )
        except NCBIError as exc:
            stats.update(
                errors=1,
                search_error=f"PubMed metadata lookup failed: {exc}",
                search_error_code=error_code(exc),
            )
            return stats
        # Build config for checkpoint
        fetch_config: dict[str, Any] = {
            "query": effective_query,
            **types.to_dict(),
        }
        if explicit_pmids:
            fetch_config["pmids"] = pmids
        if matcher:
            fetch_config["author_profile"] = matcher.key
        if max_results:
            fetch_config["max_results"] = max_results

        # Load or create checkpoint
        checkpoint: FetchCheckpoint | None = None
        checkpoint_path = get_checkpoint_path(output_path, "pmc")

        if resume:
            checkpoint = load_checkpoint_if_exists(output_path, "pmc")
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
                source="pmc",
                total_expected=len(pmcid_map),
                output_path=output_path,
            )
            checkpoint.reset_save_tracking()

        # Step 3: Fetch and save each article
        validator = JATSValidator()
        pmcids = list(pmcid_map.values())
        total = len(pmcids)
        has_unavailable_full_text = False

        with workspace.batch_articles() if workspace else nullcontext():
            for i, (pmid, pmcid) in enumerate(pmcid_map.items()):
                if progress_callback:
                    progress_callback(pmcid, i, total)

                # Skip papers completed earlier; failed ones are retried
                if checkpoint.should_skip(pmcid):
                    stats["skipped"] += 1
                    continue

                # Skip papers already saved, by this source or Europe PMC
                if skip_saved and workspace and workspace.has_file(f"{pmcid}.xml"):
                    stats["skipped"] += 1
                    checkpoint.mark_complete(pmcid)
                    continue

                try:
                    # Fetch XML
                    xml_content = client.fetch_pmc_xml(pmcid, raise_on_invalid=True)

                    if xml_content is None:
                        if explicit_pmids:
                            stats["unavailable"] = stats.get("unavailable", 0) + 1
                        has_unavailable_full_text = True
                        stats["skipped"] += 1
                        checkpoint.mark_failed(pmcid, "Full text unavailable")
                        checkpoint.save_if_needed(checkpoint_path)
                        continue

                    # Extract DOI for workspace deduplication
                    doi = _extract_doi_from_jats(xml_content)

                    # Check for duplicate DOI in workspace
                    if workspace and doi and workspace.has_doi(doi):
                        logger.debug("Skipping duplicate DOI: %s", doi)
                        workspace.record_duplicate_skip(doi)
                        stats["duplicates_skipped"] += 1
                        # Mark as complete in checkpoint to avoid retry
                        checkpoint.mark_complete(pmcid)
                        continue

                    # Validate content
                    result = validator.validate(xml_content)
                    is_valid = result.status == ValidationStatus.VALID

                    # Save to appropriate location
                    if workspace:
                        # Use workspace to save file (handles DOI indexing)
                        saved = workspace.add_file(
                            jats_content=xml_content,
                            doi=doi,
                            source="pmc",
                            search_id=search_id or "",
                            is_valid=is_valid,
                            filename=f"{pmcid}.xml",
                            publication_types=labels.get(pmid, []),
                        )
                        if saved is None:
                            stats["duplicates_skipped"] += 1
                            checkpoint.mark_complete(pmcid)
                            continue
                        stats["fetched"] += 1
                        if is_valid:
                            stats["valid"] += 1
                        else:
                            stats["incomplete"] += 1
                    else:
                        # Save with standard method
                        saved_path, result, entry = save_pmc_article(
                            pmcid=pmcid,
                            xml_content=xml_content,
                            output_dir=output_path,
                            validator=validator,
                            existing_manifest=existing_manifest,
                            source_types={"pmc": labels.get(pmid, [])},
                        )

                        # Update manifest
                        manifest[entry.pmcid] = entry

                        if saved_path is None:
                            stats["skipped"] += 1
                        else:
                            stats["fetched"] += 1
                            if result.status == ValidationStatus.VALID:
                                stats["valid"] += 1
                            else:
                                stats["incomplete"] += 1

                    # Mark complete and save checkpoint periodically
                    checkpoint.mark_complete(pmcid)
                    checkpoint.save_if_needed(checkpoint_path)

                except Exception as e:
                    logger.error("Error fetching %s: %s", pmcid, e)
                    stats["errors"] += 1
                    checkpoint.mark_failed(pmcid, str(e))
                    checkpoint.save_if_needed(checkpoint_path)

    # Keep the checkpoint until every paper is complete, so --resume
    # retries the failed and unfinished papers and skips the rest
    if finish_checkpoint(checkpoint, output_path, pmcids) and verbose:
        logger.info("Fetch complete, checkpoint cleared")

    # Write final manifest (only if not using workspace)
    if not workspace:
        write_manifest(output_path, manifest, metadata={"query": effective_query})

    # Keep the update window open for unavailable full text.
    if (
        workspace
        and complete_search
        and not explicit_pmids
        and stats["errors"] == 0
        and not has_unavailable_full_text
    ):
        workspace.update_source_record(
            "pmc", stats["fetched"], config_hash=search_key, searched_at=searched_at
        )

    if verbose:
        logger.info(
            "Fetch complete: %d fetched, %d valid, %d incomplete, %d errors",
            stats["fetched"],
            stats["valid"],
            stats["incomplete"],
            stats["errors"],
        )

    return stats


def _extract_doi_from_jats(xml_content: str) -> str | None:
    """Extract DOI from JATS XML content.

    Args:
        xml_content: JATS XML string.

    Returns:
        DOI string or None if not found.
    """
    try:
        root = ET.fromstring(xml_content)
        # Look for article-id with pub-id-type="doi"
        for article_id in root.iter("article-id"):
            pub_id_type = article_id.get("pub-id-type", "").lower()
            if pub_id_type == "doi" and article_id.text:
                return article_id.text.strip()
    except ET.ParseError:
        pass
    return None
