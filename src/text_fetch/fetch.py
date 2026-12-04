"""Unified multi-source fetch orchestrator."""

from __future__ import annotations

__all__ = [
    "ExpansionPlan",
    "unified_fetch",
    "deduplicate_by_doi",
]

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from .checkpoint import compute_config_hash
from .common import normalize_pmcid, staged_file
from .query import SearchConfig, SourceOptions

if TYPE_CHECKING:
    from .workspace import Workspace

logger = logging.getLogger(__name__)


def _valid_pmcids(values: list[Any]) -> list[str]:
    """Normalize PMC IDs, skipping (with a warning) any that aren't PMC IDs."""
    pmcids: list[str] = []
    for value in values:
        try:
            pmcids.append(normalize_pmcid(value))
        except ValueError:
            logger.warning("Skipping paper with invalid PMCID %r", value)
    return pmcids


@dataclass
class ExpansionPlan:
    """Saved expansion plan for resumption.

    Generated during dry-run, can be loaded later to skip
    the expansion analysis phase.
    """

    # Metadata
    created_at: str  # ISO timestamp
    text_fetch_version: str

    # Original query
    config_file: str
    query: str
    sources: list[str]

    # Seed papers (PMCIDs only - full metadata not needed for fetch)
    seed_pmcids: list[str]

    # Expanded papers (PMCIDs to fetch)
    expanded_pmcids: list[str]

    # Expansion settings used
    expansion_config: dict = field(default_factory=dict)

    # Statistics (for display)
    stats: dict = field(default_factory=dict)

    # When every paper in the plan was fetched (ISO timestamp), or None. A
    # fetched plan isn't reused by --resume.
    fetched_at: str | None = None

    # The file the plan was saved to or loaded from (not serialized)
    path: Path | None = field(default=None, repr=False, compare=False)

    # Keep a confirmed in-memory preview tied to the search that created it.
    # A plan imported from JSON only describes a list of articles to fetch.
    _preview_search: tuple[Path, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def from_json(cls, path: Path) -> ExpansionPlan:
        """Load expansion plan from JSON file.

        PMC IDs are normalized (``pmc123`` becomes ``PMC123``); entries that
        are not PMC IDs are skipped with a warning.
        """
        data = json.loads(path.read_text())
        return cls(
            created_at=data["created_at"],
            text_fetch_version=data["text_fetch_version"],
            config_file=data["config_file"],
            query=data["query"],
            sources=data["sources"],
            seed_pmcids=_valid_pmcids(data["seed_pmcids"]),
            expanded_pmcids=_valid_pmcids(data["expanded_pmcids"]),
            expansion_config=data.get("expansion_config", {}),
            stats=data.get("stats", {}),
            fetched_at=data.get("fetched_at"),
            path=path,
        )

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(
            {
                "created_at": self.created_at,
                "text_fetch_version": self.text_fetch_version,
                "config_file": self.config_file,
                "query": self.query,
                "sources": self.sources,
                "seed_pmcids": self.seed_pmcids,
                "expanded_pmcids": self.expanded_pmcids,
                "expansion_config": self.expansion_config,
                "stats": self.stats,
                "fetched_at": self.fetched_at,
            },
            indent=2,
        )

    def save(self, output_dir: Path) -> Path:
        """Save plan to output directory.

        Args:
            output_dir: Directory to save plan to.

        Returns:
            Path to saved plan file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_path = output_dir / ".expansion_plan.json"
        with staged_file(plan_path) as staged:
            staged.write_text(self.to_json(), encoding="utf-8")
        self.path = plan_path
        return plan_path

    @property
    def total_papers(self) -> int:
        """Total unique papers (seeds + expanded)."""
        return len(set(self.seed_pmcids) | set(self.expanded_pmcids))


def unified_fetch(
    config: SearchConfig | None = None,
    output_dir: str | Path = "",
    workspace: Workspace | None = None,
    email: str | None = None,
    api_key: str | None = None,
    grobid_url: str | None = None,
    verbose: bool = False,
    progress_callback: Callable[[str, str, int, int], None] | None = None,
    resume: bool = False,
    update: bool = False,
    expand_references: bool | None = None,
    expand_citations: bool | None = None,
    expansion_depth: int | None = None,
    max_expansion: int | None = None,
    dry_run: bool = False,
    expansion_plan: ExpansionPlan | None = None,
) -> dict[str, Any]:
    """Fetch articles from multiple sources using unified config.

    Each source is fetched in the order given. With expand_references or
    expand_citations, the europepmc source is fetched with citation
    expansion and the other sources are fetched without it. Outside a
    workspace, each source's files go in a folder named for the source.

    An expansion first saves its plan, the seed and expanded PMC IDs, as
    ``.expansion_plan.json`` at the top of the output directory or
    workspace. With ``resume``, a saved plan made for the same search and
    expansion settings is fetched instead of searching and expanding again,
    and each paper already saved is skipped.

    Args:
        config: SearchConfig with sources and query parameters.
        output_dir: Base output directory (used if workspace is None).
        workspace: Optional workspace for deduplication and output.
        email: NCBI email (required for the pmc and europepmc sources).
        api_key: NCBI API key (optional).
        grobid_url: GROBID URL (required for arxiv, chemrxiv, osti).
        verbose: Enable verbose logging.
        progress_callback: Optional callback(source, id, current, total).
        resume: Resume from checkpoints for interrupted fetches.
        update: Overlap each search's last complete run by seven days
            (requires workspace). An expansion searches for recent seeds
            and retries seeds with failed link or identifier lookups; a given
            expansion plan is fetched as it is.
        expand_references: Expand by following references (europepmc only).
            None uses the config's ``expand_references``.
        expand_citations: Expand by following citations (europepmc only).
            None uses the config's ``expand_citations``.
        expansion_depth: Number of expansion hops. None uses the config's
            ``expansion_depth``.
        max_expansion: Cap on total expanded papers; 0 means unlimited. None
            uses the config's ``max_expansion``, or no cap for a plan without
            a config. A plan's expanded papers are cut to the cap.
        dry_run: If True, preview the europepmc expansion and save a plan
            without downloading. Needs expand_references or
            expand_citations, europepmc as the only source, and no
            expansion_plan.
        expansion_plan: Pre-computed expansion plan. Its papers are fetched
            for the europepmc source without searching or expanding. Without
            a config, only the plan is fetched.

    Returns:
        Statistics dict with per-source stats and deduplication info.
        If dry_run=True, returns {"dry_run": True, "expansion_result": ...}.

    Raises:
        ValueError: If config is missing, if dry_run is set for a fetch it
            can't preview, or if expansion_plan is given without an email or
            with a config that has no europepmc source.
        requests.RequestException: If dry_run is set and the Europe PMC seed
            search fails. In a fetch, a failed search is recorded for its
            source instead.
    """
    if expansion_plan is not None:
        if dry_run:
            raise ValueError(
                "dry_run can't be used with expansion_plan, which is fetched as given"
            )
        _require_ncbi_email(email)

    # A plan without a config: fetch just the plan
    if expansion_plan is not None and config is None:
        output_path = Path(output_dir) if output_dir else Path(".")
        output_path.mkdir(parents=True, exist_ok=True)
        return _fetch_from_expansion_plan(
            plan=expansion_plan,
            output_dir=output_path if workspace else output_path / "europepmc",
            workspace=workspace,
            email=email,
            api_key=api_key,
            verbose=verbose,
            progress_callback=progress_callback,
            max_expansion=max_expansion,
            resume=resume,
        )

    # Require config for non-plan mode
    if config is None:
        raise ValueError("config is required when expansion_plan is not provided")

    sources = config.sources or ["pmc"]  # Default to PMC
    if expansion_plan is not None and "europepmc" not in sources:
        raise ValueError("expansion_plan needs the europepmc source")

    # An argument overrides the config's expansion setting
    if expand_references is None:
        expand_references = config.expand_references
    if expand_citations is None:
        expand_citations = config.expand_citations
    if expansion_depth is None:
        expansion_depth = config.expansion_depth
    if max_expansion is None:
        max_expansion = config.max_expansion
    max_expansion = max_expansion or None  # 0 means unlimited
    has_expansion = expand_references or expand_citations

    # A dry run can only preview a Europe PMC expansion. Anything else
    # would download in full, so refuse it before touching the disk.
    if dry_run and not (has_expansion and set(sources) == {"europepmc"}):
        raise ValueError(
            "dry_run previews citation expansion, which only the europepmc "
            "source supports; it needs expand_references or expand_citations "
            "and europepmc as the only source"
        )

    # When workspace is used, deduplication is automatic via DOI index
    if workspace:
        output_path = workspace.path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    if has_expansion:
        non_epmc = [s for s in sources if s != "europepmc"]
        if non_epmc:
            logger.warning(
                "Citation expansion is only supported for europepmc; "
                "fetching %s without expansion.",
                ", ".join(non_epmc),
            )

    # Overall stats
    stats: dict[str, Any] = {
        "sources": sources,
        "per_source": {},
        "total_fetched": 0,
        "total_valid": 0,
        "total_incomplete": 0,
        "total_errors": 0,
        "duplicates_removed": 0,
        "duplicates_skipped": 0,
        "unique_dois": [],
        "expansion": None,  # Will be set if expansion is used
    }

    # Dry run: preview the Europe PMC expansion and save the plan, which
    # goes at the top of the output directory
    if dry_run:
        expansion_result = _handle_europepmc_expansion(
            config=config,
            output_dir=output_path if workspace else output_path / "europepmc",
            plan_dir=output_path,
            workspace=workspace,
            email=email,
            api_key=api_key,
            expand_references=expand_references,
            expand_citations=expand_citations,
            expansion_depth=expansion_depth,
            max_expansion=max_expansion,
            dry_run=True,
            verbose=verbose,
            progress_callback=progress_callback,
            resume=resume,
            update=update,
        )
        return {
            "dry_run": True,
            "expansion_result": expansion_result,
            "seed_stats": expansion_result.get("seed_stats", {}),
        }

    for source in sources:
        # When using workspace, all files go to workspace dirs
        # When not using workspace, create source subdirs
        source_dir = output_path if workspace else (output_path / source)

        try:
            if source == "europepmc" and (has_expansion or expansion_plan):
                expansion_result = _handle_europepmc_expansion(
                    config=config,
                    output_dir=source_dir,
                    plan_dir=output_path,
                    workspace=workspace,
                    email=email,
                    api_key=api_key,
                    expand_references=expand_references,
                    expand_citations=expand_citations,
                    expansion_depth=expansion_depth,
                    max_expansion=max_expansion,
                    dry_run=False,
                    verbose=verbose,
                    progress_callback=progress_callback,
                    resume=resume,
                    update=update,
                    expansion_plan=expansion_plan,
                )
                pmcid_lookup = expansion_result.get("pmcid_lookup", {})
                stats["expansion"] = {
                    "expand_references": expand_references,
                    "expand_citations": expand_citations,
                    "expansion_depth": expansion_depth,
                    "seeds_fetched": expansion_result.get("seeds_fetched", 0),
                    "expanded_fetched": expansion_result.get("expanded_fetched", 0),
                    "total_unique": expansion_result.get("total_unique", 0),
                    "lookup_failed": expansion_result.get("expansion_stats", {}).get(
                        "lookup_failed", 0
                    ),
                    "without_pmcid": pmcid_lookup.get("without_pmcid", 0),
                    "pmid_lookup_failed": pmcid_lookup.get("lookup_failed", 0),
                    "plan_reused": expansion_result.get("plan_reused"),
                    **(
                        {
                            "excluded_by_date": expansion_result["expansion_stats"].get(
                                "excluded_by_date", 0
                            )
                        }
                        if config.expansion_date_range
                        else {}
                    ),
                }
                source_stats = _expansion_source_stats(expansion_result)
            else:
                source_stats = _fetch_from_source(
                    source=source,
                    config=config,
                    output_dir=source_dir,
                    workspace=workspace,
                    email=email,
                    api_key=api_key,
                    grobid_url=grobid_url,
                    verbose=verbose,
                    progress_callback=progress_callback,
                    resume=resume,
                    update=update,
                )
            stats["per_source"][source] = source_stats
            stats["total_fetched"] += source_stats.get("fetched", 0)
            stats["total_valid"] += source_stats.get("valid", 0)
            stats["total_incomplete"] += source_stats.get("incomplete", 0)
            stats["total_errors"] += source_stats.get("errors", 0)
            stats["duplicates_skipped"] += source_stats.get("duplicates_skipped", 0)
        except Exception as e:
            logger.error("Error fetching from %s: %s", source, e)
            stats["per_source"][source] = {"error": str(e)}
            stats["total_errors"] += 1

    # Deduplicate by DOI if requested (only if not using workspace)
    # Workspace handles deduplication via DOI index automatically
    if not workspace and config.deduplicate_by_doi:
        dedup_stats = deduplicate_by_doi(output_path)
        stats["duplicates_removed"] = dedup_stats["removed"]
        stats["unique_dois"] = dedup_stats["unique_dois"]

    # Write unified manifest (only if not using workspace)
    if not workspace:
        _write_unified_manifest(output_path, stats, config)

    return stats


def _require_ncbi_email(email: str | None) -> None:
    """Raise ValueError if no email is given for a Europe PMC download.

    Europe PMC full text is downloaded from NCBI, which requires an email.
    Without one, every article would be skipped.
    """
    if not email:
        raise ValueError(
            "NCBI email required: Europe PMC full text is downloaded from NCBI"
        )


# Counts of a Europe PMC fetch that an expansion reports for its seed and
# expanded papers (as seeds_<count> and expanded_<count>)
_FETCH_COUNTS = (
    "fetched",
    "valid",
    "incomplete",
    "errors",
    "duplicates_skipped",
    "resumed_from",
)


def _expansion_source_stats(result: dict[str, Any]) -> dict[str, Any]:
    """Europe PMC source stats for a fetch with expansion.

    Each count adds the seed papers and the expanded papers, and the seed
    and expanded fetched and valid counts are also kept separately.
    """
    stats: dict[str, Any] = {
        key: result.get(f"seeds_{key}", 0) + result.get(f"expanded_{key}", 0)
        for key in _FETCH_COUNTS
    }
    if "author_matches" in result.get("seed_stats", {}):
        stats["author_matches"] = result["seed_stats"]["author_matches"]
    for group in ("seeds", "expanded"):
        for key in ("fetched", "valid"):
            stats[f"{group}_{key}"] = result.get(f"{group}_{key}", 0)
    return stats


def _fetch_from_source(
    source: str,
    config: SearchConfig,
    output_dir: Path,
    workspace: Workspace | None,
    email: str | None,
    api_key: str | None,
    grobid_url: str | None,
    verbose: bool,
    progress_callback: Callable[[str, str, int, int], None] | None,
    resume: bool = False,
    update: bool = False,
) -> dict[str, Any]:
    """Fetch from a single source."""
    if source in ("arxiv", "chemrxiv", "biorxiv", "medrxiv") and config.type_selection:
        kept, _ = config.type_selection.select(["Preprint"], lambda label: [label])
        if not kept:
            return {
                "source": source,
                "articles_found": 0,
                "fetched": 0,
                "valid": 0,
                "incomplete": 0,
                "errors": 0,
            }
    matcher = config.author_matcher(source)
    if source == "pmc":
        from .pmc import fetch_pmc

        return fetch_pmc(
            config=config,
            email=email or "",
            api_key=api_key,
            output_dir=output_dir,
            workspace=workspace,
            max_results=config.result_limit(source),
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
        )

    elif source == "europepmc":
        from .europepmc import fetch_europepmc

        _require_ncbi_email(email)

        return fetch_europepmc(
            query=config.to_europepmc_query(filter_types=False),
            types=config.type_selection,
            author_matcher=matcher,
            output_dir=output_dir,
            workspace=workspace,
            max_results=config.result_limit(source),
            open_access_only=config.open_access_only,
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
            email=email,
            api_key=api_key,
        )

    elif source == "arxiv":
        from .arxiv import fetch_arxiv

        if not grobid_url:
            raise ValueError("GROBID URL required for arXiv")

        return fetch_arxiv(
            config=config,
            output_dir=output_dir,
            workspace=workspace,
            grobid_url=grobid_url,
            max_results=config.result_limit(source),
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
        )

    elif source in ("biorxiv", "medrxiv"):
        from .biorxiv import fetch_biorxiv, fetch_medrxiv

        params = config.to_biorxiv_params(source)
        fetch_fn = fetch_biorxiv if source == "biorxiv" else fetch_medrxiv

        return fetch_fn(
            output_dir=output_dir,
            workspace=workspace,
            grobid_url=grobid_url,
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
            **params,
        )

    elif source == "chemrxiv":
        from .chemrxiv import fetch_chemrxiv

        if not grobid_url:
            raise ValueError("GROBID URL required for ChemRxiv")

        params = config.to_chemrxiv_params()
        return fetch_chemrxiv(
            output_dir=output_dir,
            workspace=workspace,
            grobid_url=grobid_url,
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
            **params,
        )

    elif source == "osti":
        from .osti import fetch_osti

        if not grobid_url:
            raise ValueError("GROBID URL required for OSTI")

        return fetch_osti(
            output_dir=output_dir,
            workspace=workspace,
            grobid_url=grobid_url,
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, source),
            resume=resume,
            update=update,
            keep_pdfs=config.source_options.get("osti", SourceOptions()).keep_pdfs,
            types=config.type_selection,
            author_matcher=matcher,
            **config.to_osti_params(),
        )

    else:
        raise ValueError(f"Unknown source: {source}")


# Checkpoints of an expansion fetch: the seeds and the expanded papers are
# fetched in two steps, each resumed from its own checkpoint
_SEEDS_CHECKPOINT = "europepmc-seeds"
_EXPANDED_CHECKPOINT = "europepmc-expanded"

_PLAN_FILENAME = ".expansion_plan.json"


def _handle_europepmc_expansion(
    config: SearchConfig,
    output_dir: Path,
    plan_dir: Path,
    workspace: Workspace | None,
    email: str | None,
    api_key: str | None,
    expand_references: bool,
    expand_citations: bool,
    expansion_depth: int,
    max_expansion: int | None,
    dry_run: bool,
    verbose: bool,
    progress_callback: Callable[[str, str, int, int], None] | None,
    resume: bool = False,
    expansion_plan: ExpansionPlan | None = None,
    update: bool = False,
    *,
    seed_query: str | None = None,
    seed_pmcids: list[str] | None = None,
    confirm_expansion: Callable[[ExpansionPlan], bool] | None = None,
) -> dict[str, Any]:
    """Handle Europe PMC fetch with citation/reference expansion.

    The fetch follows an expansion plan: the one given, or with ``resume``
    the one saved in ``plan_dir`` if it was made for the same search and
    settings and not yet fetched in full. Otherwise the seed papers are
    searched for and expanded via citations and references, and the new
    plan is saved in ``plan_dir`` before anything is downloaded. Then the
    plan's seed papers and expanded papers are fetched. Once every paper is
    done, the saved plan is marked as fetched, and in a workspace, the
    plan's search sets the date the next ``update`` starts from.

    Args:
        config: Search configuration.
        output_dir: Output directory for the downloaded papers.
        plan_dir: Directory of the plan file, ``.expansion_plan.json``.
        workspace: Optional workspace.
        email: NCBI email for PMC downloads.
        api_key: NCBI API key.
        expand_references: Expand by following references.
        expand_citations: Expand by following citations.
        expansion_depth: Number of hops.
        max_expansion: Cap on expanded papers.
        dry_run: If True, return preview without fetching.
        verbose: Verbose logging.
        progress_callback: Progress callback.
        resume: Reuse a matching saved plan, and resume each download step
            from its checkpoint.
        expansion_plan: Plan to fetch instead of searching and expanding.
        seed_query: Native Europe PMC query in place of the config's query.
        seed_pmcids: Explicit normalized IDs in place of a seed search.
        confirm_expansion: Prompt after downloading the seeds, before expanded papers.
        update: Search by full-text availability, overlapping this search's
            last completion by seven days and retrying pending seeds.

    Returns:
        Dictionary with expansion statistics.

    Raises:
        ValueError: If dry_run is False and no email is given. The check
            comes first, so no search or expansion is wasted.
        requests.RequestException: If a page of the seed search fails.
    """
    if not dry_run:
        _require_ncbi_email(email)

    from .europepmc import filter_full_text_since

    base_query = (
        seed_query
        if seed_query is not None
        else config.to_europepmc_query(filter_types=False)
    )
    expansion_config: dict[str, Any] = {
        "expand_references": expand_references,
        "expand_citations": expand_citations,
        "depth": expansion_depth,
        "max_expansion": max_expansion,
        # The seed search's limit
        "max_results": config.result_limit("europepmc"),
        **config.type_selection.to_dict(),
    }
    matcher = config.author_matcher("europepmc")
    if matcher:
        expansion_config["author_profile"] = matcher.key
    if config.expansion_date_range:
        expansion_config["expansion_date_range"] = config.expansion_date_range.to_dict()
    if seed_pmcids is not None:
        limit = expansion_config["max_results"] or None
        # Ranking or excluding by type needs metadata for every explicit seed.
        expansion_config["seed_pmcids"] = (
            seed_pmcids if config.type_selection else seed_pmcids[:limit]
        )
        if limit and len(seed_pmcids) > limit:
            expansion_config["seed_ids_matched"] = len(seed_pmcids)
    search_key = compute_config_hash({"query": base_query, **expansion_config})
    update_since = (
        workspace.get_update_since("europepmc", search_key)
        if update and workspace and seed_pmcids is None
        else None
    )
    query = filter_full_text_since(base_query, update_since)
    retry_pmcids = []
    if workspace and (record := workspace.get_source_record("europepmc")):
        retry_pmcids = record.expansion_retries.get(search_key, [])
    plan_path = plan_dir / _PLAN_FILENAME

    plan = expansion_plan
    plan_reused = None
    if plan is None and resume:
        plan = _load_matching_plan(plan_path, query, expansion_config)
        if plan is not None:
            plan_reused = str(plan_path)
            logger.info("Using the expansion plan saved in %s", plan_path)
    if plan is None:
        plan = _build_expansion_plan(
            config=config,
            query=query,
            expansion_config=expansion_config,
            verbose=verbose,
            progress_callback=progress_callback,
            retry_pmcids=retry_pmcids,
            workspace=workspace,
        )
        # Saved before downloading, so an interrupted fetch can resume it
        plan.save(plan_dir)
        if verbose:
            logger.info("Expansion plan saved: %s", plan_path)

    result = _plan_preview(plan)
    result["plan_reused"] = plan_reused
    if dry_run:
        if workspace:
            plan._preview_search = (workspace.path, search_key)
        result["expansion_plan"] = plan
        result["plan_saved"] = str(plan_path)
        return result

    if update and workspace:
        from .europepmc import EuropePMCClient

        EuropePMCClient().refresh_workspace_types(workspace)
    if matcher and workspace and "author_matches" in plan.stats:
        workspace.remember_planned_author_matches(matcher, plan.stats["author_matches"])

    fetch_stats = _fetch_plan_papers(
        plan=plan,
        output_dir=output_dir,
        workspace=workspace,
        email=email,
        api_key=api_key,
        verbose=verbose,
        progress_callback=progress_callback,
        resume=resume,
        max_expansion=max_expansion,
        confirm_expansion=confirm_expansion,
    )
    if fetch_stats.pop("complete"):
        # An imported plan is an explicit list. Only a search run here may
        # advance its own date. Legacy plans lack evidence of completeness.
        if (
            workspace
            and (
                expansion_plan is None
                or plan._preview_search == (workspace.path, search_key)
            )
            and seed_pmcids is None
            and plan.stats.get("search_limited") is False
            and not plan.stats.get("invalid_seed_pmcids")
        ):
            workspace.update_source_record(
                "europepmc",
                fetch_stats["seeds_fetched"] + fetch_stats["expanded_fetched"],
                config_hash=search_key,
                searched_at=plan.created_at,
                retry_pmcids=(plan.stats["retried_seeds"], plan.stats["retry_seeds"]),
            )
        _mark_plan_fetched(plan)
    result.update(fetch_stats)
    return result


def _build_expansion_plan(
    config: SearchConfig,
    query: str,
    expansion_config: dict[str, Any],
    verbose: bool,
    progress_callback: Callable[[str, str, int, int], None] | None,
    retry_pmcids: list[str] | None = None,
    *,
    workspace: Workspace | None = None,
) -> ExpansionPlan:
    """Search for the seed papers, expand them, and list what to fetch.

    Expanded papers are listed by PMC ID, looked up from their PMIDs where
    the citation and reference records have none.

    Raises:
        requests.RequestException: If a page of the seed search fails.
    """
    import requests

    from .europepmc import (
        EuropePMCArticle,
        EuropePMCClient,
        expand_papers,
        resolve_expanded_pmcids,
    )
    from .preview import SAMPLE_SIZE, europepmc_sample

    client = EuropePMCClient()
    max_results = expansion_config["max_results"]
    # The plan is dated when its search runs, so the update after it is
    # fetched includes full text that arrived while it was being made
    created_at = datetime.now(UTC).isoformat()

    requested_pmcids = expansion_config.get("seed_pmcids")
    missing_seed_pmcids = 0
    types = config.type_selection
    type_counts: dict[str, int] = {}
    if requested_pmcids is not None:
        found, failed = client._lookup_ids(requested_pmcids, "PMCID")
        if failed:
            raise requests.RequestException(
                f"Europe PMC lookup failed for {len(failed)} requested seed PMCIDs"
            )
        seeds = [found[pmcid] for pmcid in requested_pmcids if pmcid in found]
        missing_seed_pmcids = len(requested_pmcids) - len(seeds)
        if types:
            seeds, type_counts = types.select(seeds, lambda a: a.publication_types)
            total_from_api = len(seeds)
            seeds = seeds[: max_results or None]
        else:
            total_from_api = expansion_config.get(
                "seed_ids_matched", len(requested_pmcids)
            )
    elif types:
        from .publication_types import ranked_page

        def page(term: str, size: int) -> tuple[list[EuropePMCArticle], int]:
            # The paginated walk raises on incomplete pages. Fetch the hit count
            # separately so the preview can report matches beyond a seed cap.
            hits = list(client.iter_search(term, max_results=size, raise_on_error=True))
            return hits, count(term) if size and len(hits) >= size else len(hits)

        def count(term: str) -> int:
            return client.search(term, page_size=1, raise_on_error=True)[2]

        steps = types.steps("europepmc", query)
        seeds, total_from_api = ranked_page(
            types.tiers("europepmc", steps[-1][1]), max_results or 0, page, count
        )
        type_counts = types.counts(steps, count, total_from_api)
    else:
        seeds = []
        cursor = "*"
        seen_cursors = {cursor}
        total_from_api = 0
        while True:
            try:
                batch, next_cursor, page_total = client.search(
                    query, cursor=cursor, raise_on_error=True
                )
            except requests.RequestException as exc:
                raise requests.RequestException(
                    f"Europe PMC search failed: {exc}"
                ) from exc
            if cursor == "*":
                total_from_api = page_total
            limit = min(total_from_api, max_results) if max_results else total_from_api
            seeds.extend(batch[: limit - len(seeds)])
            if progress_callback:
                progress_callback(
                    "europepmc", f"search:{len(seeds)}", len(seeds), limit
                )
            if len(seeds) >= limit:
                break
            if not batch or not next_cursor or next_cursor in seen_cursors:
                raise requests.RequestException(
                    f"Europe PMC search ended after {len(seeds)} of {limit} seed records"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    search_limited = bool(
        requested_pmcids is None and max_results and total_from_api > max_results
    )
    if search_limited:
        logger.warning(
            "Seed search was limited. The workspace update date will stay unchanged."
        )
    # A repeatedly failing citation/PMID lookup only reopens its seed.
    # Retry outside the date window and outside the new-seed result limit.
    retry_pmcids = retry_pmcids or []
    already_found = {s.pmcid for s in seeds}
    outstanding = [pmcid for pmcid in retry_pmcids if pmcid not in already_found]
    missing_retries = set(outstanding)
    if outstanding:
        recovered, _ = client._lookup_ids(outstanding, "PMCID")
        candidates = [recovered[pmcid] for pmcid in outstanding if pmcid in recovered]
        if types:
            candidates, _ = types.select(candidates, lambda a: a.publication_types)
        seeds.extend(candidates)
        # A successfully checked seed that is now excluded is no longer pending.
        missing_retries.difference_update(recovered)

    author_stats: dict[str, Any] = {}
    if matcher := config.author_matcher("europepmc"):
        from .authors import AuthorPaper

        rows = matcher.select(
            (AuthorPaper.from_epmc(s) for s in seeds), workspace, save=False
        )
        author_stats["author_matches"] = rows
        seeds = [s for s, row in zip(seeds, rows, strict=True) if row["accepted"]]

    # Filter to papers with PMCIDs (downloadable)
    seeds_with_pmcid = [s for s in seeds if s.pmcid]
    valid_seed_pmcids = _valid_pmcids([s.pmcid for s in seeds_with_pmcid])
    # Each PMCID once (the same seed can be listed twice)
    seed_pmcids = list(dict.fromkeys(valid_seed_pmcids))

    if verbose:
        logger.info(
            "Found %d seeds, %d with PMCIDs",
            len(seeds),
            len(seeds_with_pmcid),
        )

    # Phase 2: Expand via citations/references
    if verbose:
        logger.info(
            "Expanding: refs=%s, cites=%s, depth=%d",
            expansion_config["expand_references"],
            expansion_config["expand_citations"],
            expansion_config["depth"],
        )

    # Wrap progress callback for expansion
    def expansion_progress(stage: str, current: int, total: int) -> None:
        if progress_callback:
            progress_callback("europepmc", f"expand:{stage}", current, total)

    # Expand only seeds with a valid PMCID (a malformed one is never sent
    # on), each PMCID once
    valid_seeds: list[EuropePMCArticle] = []
    seen_seed_pmcids: set[str] = set()
    for seed in seeds_with_pmcid:
        try:
            seed_pmcid = normalize_pmcid(seed.pmcid or "")
        except ValueError:
            continue
        if seed_pmcid in seen_seed_pmcids:
            continue
        seen_seed_pmcids.add(seed_pmcid)
        valid_seeds.append(seed)

    expansion_result = expand_papers(
        client=client,
        seeds=valid_seeds,
        expand_references=expansion_config["expand_references"],
        expand_citations=expansion_config["expand_citations"],
        depth=expansion_config["depth"],
        max_expansion=expansion_config["max_expansion"],
        progress_callback=expansion_progress,
        types=types,
        expansion_date_range=config.expansion_date_range,
    )

    if (
        expansion_config["max_expansion"]
        and expansion_result.total_expanded >= expansion_config["max_expansion"]
    ):
        # The expansion budget can stop BFS before a pending seed's turn.
        # Keep its old date and pending IDs until the whole graph fits.
        search_limited = True
        logger.warning(
            "Expansion reached its paper limit. The workspace update date will stay unchanged."
        )

    # Phase 3: Find each expanded paper's PMCID. Citation and reference
    # records carry a PMID or other ID, rarely a PMCID.
    resolution = resolve_expanded_pmcids(
        client, expansion_result.all_papers, exclude=seed_pmcids
    )
    if verbose:
        logger.info(
            "%d expanded papers have a PMCID; %d have none",
            len(resolution.pmcids),
            resolution.total_without_pmcid,
        )
    if resolution.lookup_failed:
        logger.warning(
            "PMID lookup failed for %d expanded papers; they are left out",
            resolution.lookup_failed,
        )

    return ExpansionPlan(
        created_at=created_at,
        text_fetch_version=__version__,
        config_file=str(config.source_path or ""),
        query=query,
        sources=["europepmc"],
        seed_pmcids=seed_pmcids,
        expanded_pmcids=resolution.pmcids,
        expansion_config=expansion_config,
        stats={
            **author_stats,
            "search_limited": search_limited,
            "retried_seeds": retry_pmcids,
            "retry_seeds": sorted(
                missing_retries
                | resolution.retry_seeds
                | set(expansion_result.id_issues.get("retry_seeds", []))
            ),
            "seed_query": types.steps("europepmc", query)[-1][1]
            if requested_pmcids is None
            else query,
            "seeds_matched": total_from_api,
            "type_filters_removed": type_counts,
            "seed_samples": [europepmc_sample(s) for s in seeds[:SAMPLE_SIZE]],
            "seeds_found": len(seeds),
            "seeds_with_pmcid": len(seeds_with_pmcid),
            "invalid_seed_pmcids": len(seeds_with_pmcid) - len(valid_seed_pmcids),
            "missing_seed_pmcids": missing_seed_pmcids,
            "no_id_count": len(expansion_result.id_issues.get("no_id", [])),
            "expansion_stats": expansion_result.expansion_stats,
            "seed_coverage": expansion_result.seed_coverage,
            "layers": expansion_result.layers,
            "pmcid_lookup": {
                "downloadable": len(resolution.pmcids),
                "already_listed": resolution.already_listed,
                "without_pmcid": resolution.total_without_pmcid,
                "downloadable_by_direction": {
                    direction: len(ids)
                    for direction, ids in resolution.by_direction.items()
                },
                "without_pmcid_by_direction": resolution.without_pmcid,
                "lookup_failed": resolution.lookup_failed,
            },
        },
    )


def _load_matching_plan(
    path: Path, query: str, expansion_config: dict[str, Any]
) -> ExpansionPlan | None:
    """Load the saved plan if it was made for this search and settings.

    Returns:
        The plan, or None if there is none, it can't be read, it was made
        for another query or other expansion settings, or it was already
        fetched in full.
    """
    if not path.is_file():
        return None
    try:
        plan = ExpansionPlan.from_json(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Can't read expansion plan %s, expanding again: %s", path, exc)
        return None
    if (
        plan.query != query
        or plan.sources != ["europepmc"]
        or plan.expansion_config != expansion_config
    ):
        logger.warning(
            "Expansion plan %s was made for another search or other "
            "settings; expanding again",
            path,
        )
        return None
    if plan.fetched_at:
        logger.info(
            "Expansion plan %s was fetched in full on %s; expanding again",
            path,
            plan.fetched_at,
        )
        return None
    return plan


def _mark_plan_fetched(plan: ExpansionPlan) -> None:
    """Record in the plan's file that every paper in it was fetched.

    A later ``--resume`` then searches and expands again, as it would for
    any finished fetch. Nothing is written for a plan that has no file, or
    whose file now holds another plan.
    """
    path = plan.path
    if path is None:
        return
    try:
        saved = ExpansionPlan.from_json(path)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if saved.created_at != plan.created_at:
        return
    saved.fetched_at = datetime.now(UTC).isoformat()
    with staged_file(path) as staged:
        staged.write_text(saved.to_json(), encoding="utf-8")


def _dict(value: Any) -> dict[str, Any]:
    """The value if it is a dict (a hand-edited plan may hold anything)."""
    return value if isinstance(value, dict) else {}


def _count(value: Any) -> int:
    """The value if it is a nonnegative count, otherwise 0."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _plan_preview(plan: ExpansionPlan) -> dict[str, Any]:
    """Summarize a plan for the dry-run report and the fetch stats."""
    stats = _dict(plan.stats)
    seeds_with_pmcid = _count(stats.get("seeds_with_pmcid"))
    layers = stats.get("layers")
    return {
        "seed_stats": {
            **(
                {"author_matches": stats["author_matches"]}
                if "author_matches" in stats
                else {}
            ),
            "query": stats.get("seed_query", plan.query),
            "articles_found": _count(stats.get("seeds_found")),
            # The search's hit count and first papers, for a dry run's
            # preview (plans saved by text-fetch 0.3.4 and earlier lack them)
            "matched": stats.get("seeds_matched"),
            "samples": stats.get("seed_samples"),
            "type_filters_removed": stats.get("type_filters_removed", {}),
            "with_pmcid": seeds_with_pmcid,
            "invalid_pmcid": _count(stats.get("invalid_seed_pmcids")),
            "missing_pmcid": _count(stats.get("missing_seed_pmcids")),
            # Distinct valid PMCIDs: what the seed fetch will request
            "downloadable": len(plan.seed_pmcids),
        },
        "expansion_config": plan.expansion_config,
        "seed_coverage": _dict(stats.get("seed_coverage")),
        "expansion_stats": _dict(stats.get("expansion_stats")),
        "layers": layers if isinstance(layers, list) else [],
        "pmcid_lookup": {
            **_dict(stats.get("pmcid_lookup")),
            "downloadable": len(plan.expanded_pmcids),
        },
    }


def _fetch_plan_papers(
    plan: ExpansionPlan,
    output_dir: Path,
    workspace: Workspace | None,
    email: str | None,
    api_key: str | None,
    verbose: bool,
    progress_callback: Callable[[str, str, int, int], None] | None,
    resume: bool = False,
    max_expansion: int | None = None,
    confirm_expansion: Callable[[ExpansionPlan], bool] | None = None,
) -> dict[str, Any]:
    """Fetch a plan's seed papers, then its expanded papers.

    Each step has its own checkpoint. Both are kept until every paper in
    the plan is done, so ``resume`` skips the papers already saved in
    either step and retries the rest. Finishing an explicit list leaves the
    workspace's search dates alone. The caller records dates for searches.

    Args:
        plan: Expansion plan to fetch.
        output_dir: Output directory (used if workspace is None).
        workspace: Optional workspace for deduplication.
        email: NCBI email for PMC downloads.
        api_key: NCBI API key.
        verbose: Verbose logging.
        progress_callback: Progress callback.
        resume: Resume each step from its checkpoint.
        max_expansion: Fetch at most this many of the expanded papers.
        confirm_expansion: Optional confirmation after fetching the seeds. A
            declined expansion leaves the plan and checkpoints available to resume.

    Returns:
        ``seeds_*`` and ``expanded_*`` counts, ``total_unique``, and
        ``complete``: whether every paper was done.
    """
    from .checkpoint import clear_checkpoint
    from .europepmc import fetch_europepmc

    expanded_pmcids = plan.expanded_pmcids
    if max_expansion and len(expanded_pmcids) > max_expansion:
        if verbose:
            logger.info(
                "Limiting expanded papers from %d to %d (--max-expansion)",
                len(expanded_pmcids),
                max_expansion,
            )
        expanded_pmcids = expanded_pmcids[:max_expansion]

    def fetch(
        pmcids: list[str],
        checkpoint_name: str,
        checkpoint_pmcids: list[str] | None = None,
    ) -> dict[str, Any]:
        # An explicit list has no date filter. Reuse workspace files by PMCID
        # when the search window or a retry includes DOI-less papers again.
        return fetch_europepmc(
            pmcids=pmcids,
            output_dir=output_dir,
            workspace=workspace,
            verbose=verbose,
            progress_callback=_wrap_callback(progress_callback, "europepmc"),
            resume=resume,
            email=email,
            api_key=api_key,
            checkpoint_name=checkpoint_name,
            update=workspace is not None,
            checkpoint_pmcids=checkpoint_pmcids,
            keep_checkpoint=True,
        )

    if verbose:
        logger.info("Fetching %d seed papers...", len(plan.seed_pmcids))
    seed_stats = fetch(plan.seed_pmcids, _SEEDS_CHECKPOINT)

    if verbose:
        logger.info("Fetching %d expanded papers...", len(expanded_pmcids))
    expanded_stats: dict[str, Any] = {"fetched": 0, "valid": 0}
    confirmed = confirm_expansion is None or confirm_expansion(plan)
    if expanded_pmcids and confirmed:
        expanded_stats = fetch(
            expanded_pmcids, _EXPANDED_CHECKPOINT, plan.expanded_pmcids
        )

    # Both checkpoints go once every paper is done. An error (such as a
    # failed lookup, which leaves the paper out of the step's checkpoint)
    # means a paper isn't.
    complete = (
        confirmed
        and len(expanded_pmcids) == len(plan.expanded_pmcids)
        and not any(
            step.get("unfinished") or step.get("errors")
            for step in (seed_stats, expanded_stats)
        )
    )
    if complete:
        checkpoint_dir = workspace.path if workspace else output_dir
        clear_checkpoint(checkpoint_dir, _SEEDS_CHECKPOINT)
        clear_checkpoint(checkpoint_dir, _EXPANDED_CHECKPOINT)
    # Seeds whose PMCID was malformed were left out of the plan; each one
    # is a paper that couldn't be fetched
    invalid_seeds = _count(_dict(plan.stats).get("invalid_seed_pmcids"))

    result: dict[str, Any] = {
        "total_unique": len(plan.seed_pmcids) + len(expanded_pmcids),
        "complete": complete,
    }
    for group, group_stats in (("seeds", seed_stats), ("expanded", expanded_stats)):
        for key in (*_FETCH_COUNTS, "skipped", "unfinished"):
            result[f"{group}_{key}"] = group_stats.get(key, 0)
    result["seeds_errors"] += invalid_seeds + _count(
        _dict(plan.stats).get("missing_seed_pmcids")
    )
    return result


def _fetch_from_expansion_plan(
    plan: ExpansionPlan,
    output_dir: Path,
    workspace: Workspace | None,
    email: str | None,
    api_key: str | None,
    verbose: bool,
    progress_callback: Callable[[str, str, int, int], None] | None,
    max_expansion: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Fetch papers using pre-computed expansion plan.

    Skips the expansion analysis phase, directly fetches papers
    from the saved plan.

    Args:
        plan: Pre-computed expansion plan.
        output_dir: Output directory.
        workspace: Optional workspace for deduplication.
        email: NCBI email for PMC downloads.
        api_key: NCBI API key.
        verbose: Verbose logging.
        progress_callback: Progress callback.
        max_expansion: Override max expansion limit (truncates expanded list).
        resume: Resume from the checkpoints of an interrupted fetch.

    Returns:
        Statistics dictionary.
    """
    result = _fetch_plan_papers(
        plan=plan,
        output_dir=output_dir,
        workspace=workspace,
        email=email,
        api_key=api_key,
        verbose=verbose,
        progress_callback=progress_callback,
        resume=resume,
        max_expansion=max_expansion,
    )
    if result.pop("complete"):
        _mark_plan_fetched(plan)
    source_stats = _expansion_source_stats(result)

    return {
        "sources": ["europepmc"],
        "per_source": {"europepmc": source_stats},
        "total_fetched": source_stats["fetched"],
        "total_valid": source_stats["valid"],
        "total_incomplete": source_stats["incomplete"],
        "total_errors": source_stats["errors"],
        "duplicates_removed": 0,
        "duplicates_skipped": source_stats["duplicates_skipped"],
        "from_plan": True,
        "plan_file": plan.config_file,
    }


def _wrap_callback(
    callback: Callable[[str, str, int, int], None] | None,
    source: str,
) -> Callable[[str, int, int], None] | None:
    """Wrap progress callback to add source parameter."""
    if callback is None:
        return None

    def wrapped(article_id: str, current: int, total: int) -> None:
        callback(source, article_id, current, total)

    return wrapped


def deduplicate_by_doi(output_dir: Path) -> dict[str, Any]:
    """Remove duplicate articles by DOI across sources.

    Keeps the first occurrence (usually from "better" sources like PMC).

    Args:
        output_dir: Directory with source subdirectories.

    Returns:
        Stats dict with removed count and unique DOIs.
    """
    import json
    from xml.etree import ElementTree as ET

    seen_dois: dict[str, str] = {}  # DOI -> first source/path
    duplicates: list[tuple[str, str]] = []  # (path, duplicate_of)

    # Priority order: native JATS sources first
    source_priority = [
        "pmc",
        "europepmc",
        "biorxiv",
        "medrxiv",
        "arxiv",
        "chemrxiv",
        "osti",
    ]

    for source in source_priority:
        source_dir = output_dir / source
        if not source_dir.exists():
            continue

        for xml_file in source_dir.rglob("*.xml"):
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()

                # Extract DOI
                doi = None
                for article_id in root.iter("article-id"):
                    if article_id.get("pub-id-type") == "doi":
                        doi = article_id.text
                        break

                if doi:
                    doi = doi.strip().lower()
                    if doi in seen_dois:
                        duplicates.append((str(xml_file), seen_dois[doi]))
                    else:
                        seen_dois[doi] = str(xml_file)

            except ET.ParseError:
                continue

    # Remove duplicates (move to duplicates folder)
    duplicates_dir = output_dir / "_duplicates"
    removed_count = 0

    for dup_path, _original_path in duplicates:
        try:
            dup_file = Path(dup_path)
            duplicates_dir.mkdir(parents=True, exist_ok=True)
            # Prefix with source and subdir to avoid filename collisions
            rel_parts = dup_file.relative_to(output_dir).parts
            source = rel_parts[0] if rel_parts else "unknown"
            subdir = rel_parts[1] if len(rel_parts) > 1 else "unknown"
            dest_name = f"{source}_{subdir}_{dup_file.name}"
            # replace() overwrites a copy left by an earlier run, on Windows too
            dup_file.replace(duplicates_dir / dest_name)
            removed_count += 1
        except OSError:
            pass

    # Write deduplication log
    if duplicates:
        log_path = output_dir / "duplicates.json"
        log_data = {
            "removed": removed_count,
            "duplicates": [{"removed": dup, "kept": orig} for dup, orig in duplicates],
        }
        log_path.write_text(json.dumps(log_data, indent=2))

    return {
        "removed": removed_count,
        "unique_dois": list(seen_dois.keys()),
    }


def _write_unified_manifest(
    output_dir: Path,
    stats: dict[str, Any],
    config: SearchConfig,
) -> None:
    """Write unified manifest.json."""
    import json
    from datetime import datetime

    manifest = {
        "version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "statistics": {
            "sources": stats["sources"],
            "total_fetched": stats["total_fetched"],
            "total_valid": stats["total_valid"],
            "total_incomplete": stats["total_incomplete"],
            "total_errors": stats["total_errors"],
            "duplicates_removed": stats["duplicates_removed"],
        },
        "per_source": stats["per_source"],
    }
    if stats.get("expansion"):
        manifest["expansion"] = stats["expansion"]

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
