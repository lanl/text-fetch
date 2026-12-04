"""Europe PMC commands."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ._agent import (
    RESULT_LIMIT,
    agent_command,
    command_error,
    confirm,
    given,
    is_json,
    max_results_option,
    offline_option,
    require_cap,
    require_online,
)
from ._common import (
    NCBI_EMAIL_HINT,
    UPDATE_NOTE,
    dry_run_result,
    expansion_preview,
    handle_tarball_creation,
    orcid_option,
    output_location,
    preview_error,
    search_dates,
    show_previews,
    source_result,
)
from ._publication_types import selected_types, type_options

if TYPE_CHECKING:
    from ..fetch import ExpansionPlan


def _validate_pmcids(
    ctx: click.Context, param: click.Parameter, value: tuple[str, ...]
) -> tuple[str, ...]:
    """Reject --pmcid values that aren't PMC IDs.

    The values are passed on as given (the fetcher normalizes them), so a
    checkpoint written for the same command still matches on --resume.
    """
    from ..common import normalize_pmcid

    try:
        for v in value:
            normalize_pmcid(v)
    except ValueError as e:
        raise click.BadParameter(str(e)) from e
    return value


@click.group()
@click.pass_context
def europepmc(ctx: click.Context) -> None:
    """Europe PMC commands."""
    pass


@europepmc.command(name="fetch")
@agent_command
@type_options
@orcid_option
@click.option(
    "--expansion-date-from",
    help="Earliest publication date for linked papers (YYYY-MM-DD)",
)
@click.option(
    "--expansion-date-to", help="Latest publication date for linked papers (YYYY-MM-DD)"
)
@click.option("--query", help="Raw Lucene query string")
@click.option("--author", help="Author name")
@click.option("--keyword", multiple=True, help="Keywords to search")
@click.option("--date-from", help="Start date (YYYY-MM-DD)")
@click.option("--date-to", help="End date (YYYY-MM-DD)")
@click.option(
    "--pmcid",
    multiple=True,
    callback=_validate_pmcids,
    help="Specific PMC IDs to fetch",
)
@max_results_option(None, "search results", default_text="no limit")
@click.option("--include-non-oa", is_flag=True, help="Include non-open-access")
@click.option("--out", required=True, help="Output directory")
@click.option(
    "--workspace",
    type=click.Path(),
    help="Add results to workspace (enables cross-search deduplication)",
)
@click.option(
    "--resume",
    is_flag=True,
    help="Resume from checkpoint if interrupted",
)
@click.option(
    "--update",
    is_flag=True,
    help="Update this search by full-text availability date, with a seven-day overlap "
    "(requires workspace)",
)
# NCBI options (full text is downloaded from NCBI)
@click.option(
    "--email",
    type=str,
    default=None,
    envvar="NCBI_EMAIL",
    help="Email for NCBI API (required: full text is downloaded from NCBI). "
    "Can also be set via NCBI_EMAIL env var.",
)
@click.option(
    "--api-key",
    type=str,
    default=None,
    envvar="NCBI_API_KEY",
    help="NCBI API key for higher rate limits (optional). "
    "Can also be set via NCBI_API_KEY env var.",
)
# Expansion options
@click.option(
    "--expand-references",
    is_flag=True,
    help="Expand by following references (papers seeds cite)",
)
@click.option(
    "--expand-citations",
    is_flag=True,
    help="Expand by following citations (papers citing seeds)",
)
@click.option(
    "--expand",
    is_flag=True,
    help="Expand both directions (shorthand for --expand-references --expand-citations)",
)
@click.option(
    "--expansion-depth",
    type=click.IntRange(min=1),
    default=1,
    help="Expansion depth / hops (default: 1)",
)
@click.option(
    "--max-expansion",
    type=RESULT_LIMIT,
    default=0,
    help="Max expanded papers: a number, or 'all' or 0 for unlimited "
    "(default: unlimited)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Search, and expand if asked, then show how many papers match, with "
    "samples, and ask before downloading anything. An expansion's plan is "
    "saved and fetched as shown. With --json, only preview.",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Don't ask before fetching after --dry-run",
)
@click.option("--tarball", is_flag=True, help="Create tarball of results")
@click.option("--tarball-name", default=None, help="Custom tarball filename")
@offline_option
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def europepmc_fetch(
    ctx: click.Context,
    query: str | None,
    orcid: str | None,
    author: str | None,
    keyword: tuple[str, ...],
    date_from: str | None,
    date_to: str | None,
    pmcid: tuple[str, ...],
    max_results: int | None,
    include_types: tuple[str, ...],
    exclude_types: tuple[str, ...],
    prefer_types: tuple[str, ...],
    include_non_oa: bool,
    out: str,
    workspace: str | None,
    resume: bool,
    update: bool,
    email: str | None,
    api_key: str | None,
    expand_references: bool,
    expand_citations: bool,
    expand: bool,
    expansion_date_from: str | None,
    expansion_date_to: str | None,
    expansion_depth: int,
    max_expansion: int,
    dry_run: bool,
    yes: bool,
    tarball: bool,
    tarball_name: str | None,
    offline: bool,
    verbose: bool,
) -> dict[str, Any] | None:
    """Fetch articles from Europe PMC with optional citation expansion.

    Downloads native JATS XML (no GROBID required).

    NOTE: An NCBI email is required. text-fetch downloads the full text of
    each article with a PMC ID from NCBI. Set it with --email, NCBI_EMAIL,
    or ncbi.email in text-fetch.toml.

    \b
    Examples:
        # Search by author
        text-fetch europepmc fetch --author "hlavacek ws" \\
            --email your@email.com --out ./output

        # Search PMC-source articles
        text-fetch europepmc fetch --query "ebolavirus AND SRC:PMC" \\
            --email your@email.com --out ./output

        # Expand by following references (papers seeds cite)
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --expand-references --email your@email.com --out ./output

        # Expand by following citations (papers citing seeds)
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --expand-citations --email your@email.com --out ./output

        # Both directions
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --expand --email your@email.com --out ./output

        # Preview the search and expansion, then ask before fetching
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --expand --dry-run --email your@email.com --out ./output

        # Preview as JSON for a script or agent; nothing is downloaded
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --dry-run --json --email your@email.com --out ./output

        # Custom expansion options
        text-fetch europepmc fetch --keyword "ebolavirus vaccine" \\
            --expand --expansion-depth 2 --max-expansion 10000 \\
            --email your@email.com --out ./output

        # Add to workspace for deduplication
        text-fetch europepmc fetch --author "hlavacek ws" \\
            --email your@email.com --workspace ./my-corpus --out ./output
    """
    import logging
    import sys
    from contextlib import ExitStack

    import requests

    from ..common import normalize_pmcid
    from ..config import get_ncbi_api_key, get_setting, load_config
    from ..europepmc import EuropePMCClient, fetch_europepmc
    from ..fetch import _handle_europepmc_expansion
    from ..preview import preview_europepmc
    from ..query import SearchConfig
    from ..workspace import Workspace

    require_online(offline)
    types = selected_types(include_types, exclude_types, prefer_types)

    if orcid:
        if pmcid:
            raise click.UsageError(
                "--orcid cannot be combined with an explicit --pmcid list"
            )
        native = query or EuropePMCClient.build_query(
            author=author,
            keywords=list(keyword),
            date_from=date_from,
            date_to=date_to,
            open_access_only=not include_non_oa,
        )
        query = f'({native}) AND AUTHORID:"{orcid}"'

    # Validate update flag
    if update and not workspace:
        raise click.UsageError("--update requires --workspace")

    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    # Load config from text-fetch.toml and resolve email/api_key
    config = load_config()
    resolved_email = get_setting("ncbi.email", cli_value=email, config=config)
    # Without an email every article would be skipped
    if not resolved_email:
        raise click.UsageError(
            "NCBI email required: Europe PMC full text is downloaded from "
            f"NCBI. {NCBI_EMAIL_HINT}"
        )
    resolved_api_key = get_ncbi_api_key(cli_value=api_key, config=config)

    # Resolve expansion flags
    do_expand_refs = expand_references or expand
    do_expand_cites = expand_citations or expand
    has_expansion = do_expand_refs or do_expand_cites

    expansion_dates = search_dates(expansion_date_from, expansion_date_to)
    if expansion_dates and not has_expansion:
        raise click.UsageError(
            "Expansion dates require --expand, --expand-references, or --expand-citations"
        )

    # Resolve max_expansion (0 means unlimited)
    effective_max_expansion = max_expansion if max_expansion > 0 else None
    seed_ids = list(dict.fromkeys(normalize_pmcid(i) for i in pmcid)) or None
    caps = {
        "max_results": max_results or None,
        "max_expansion": effective_max_expansion if has_expansion else None,
    }

    # A script or agent must ask for an unlimited fetch by name
    if not dry_run:
        uncapped = []
        if not seed_ids and not max_results and not given(ctx, "max_results"):
            uncapped.append("europepmc")
        if (
            has_expansion
            and effective_max_expansion is None
            and not given(ctx, "max_expansion")
        ):
            uncapped.append("expansion")
        require_cap(
            ctx,
            uncapped,
            options=("--max-results", "--max-expansion")
            if has_expansion
            else ("--max-results",),
        )

    # The expansion's seed search
    seed_query = "" if seed_ids else query
    if seed_query is None:
        seed_query = EuropePMCClient.build_query(
            author=author,
            keywords=list(keyword),
            date_from=date_from,
            date_to=date_to,
            open_access_only=not include_non_oa,
        )

    # Load or create workspace if specified. A dry run without expansion
    # loads it only to fetch.
    ws: Workspace | None = None

    def open_workspace() -> Workspace | None:
        nonlocal ws
        if workspace and ws is None:
            ws_path = Path(workspace)
            ws = Workspace.load_or_init(ws_path)
            if verbose:
                click.echo(f"Using workspace: {ws_path}")
        return ws

    start = time.monotonic()
    expansion: dict[str, Any] = {}
    expanded = False
    download_label = "Downloading seeds"
    plan: ExpansionPlan | None = None  # An expansion previewed by --dry-run
    with ExitStack() as bars:
        progress_bar = None
        phase = ""

        def progress(label: str, current: int, total: int) -> None:
            nonlocal progress_bar, phase
            if label != phase or progress_bar is None:
                bars.close()
                phase = label
                progress_bar = bars.enter_context(
                    click.progressbar(length=total, label=label, show_pos=True)
                )
            progress_bar.update(max(0, current - progress_bar.pos))

        def download_progress(article: str, current: int, total: int) -> None:
            progress(download_label, current + 1, total)

        def plan_progress(source: str, article: str, current: int, total: int) -> None:
            if article.startswith("search:"):
                progress("Retrieving seed metadata", current, total)
            elif article.startswith("expand:"):
                progress("Expanding citations and references", current, total)
            else:
                download_progress(article, current, total)

        def report(plan: ExpansionPlan) -> bool:
            nonlocal expanded, download_label
            bars.close()
            download_label = "Downloading expanded papers"
            if not plan.seed_pmcids:
                click.echo("No seed papers with a PMCID available for expansion.")
                return True
            expanded = True
            _report_expansion(plan, Path(out))
            return True

        def expand_and_fetch(
            dry: bool, expansion_plan: ExpansionPlan | None = None
        ) -> dict[str, Any]:
            return _handle_europepmc_expansion(
                config=SearchConfig.from_dict(
                    {
                        "max_results_per_source": max_results or 0,
                        "expansion_date_range": expansion_dates.to_dict()
                        if expansion_dates
                        else None,
                        **types.to_dict(),
                    }
                ),
                seed_query=seed_query,
                seed_pmcids=seed_ids,
                output_dir=Path(out),
                plan_dir=ws.path if ws else Path(out),
                workspace=ws,
                email=resolved_email,
                api_key=resolved_api_key,
                expand_references=do_expand_refs,
                expand_citations=do_expand_cites,
                expansion_depth=expansion_depth,
                max_expansion=effective_max_expansion,
                dry_run=dry,
                verbose=verbose,
                progress_callback=plan_progress,
                resume=resume,
                update=update,
                expansion_plan=expansion_plan,
                confirm_expansion=None if dry else report,
            )

        # Dry run: search, and expand in full, saving the plan. Nothing is
        # downloaded.
        if dry_run:
            if has_expansion:
                open_workspace()
                try:
                    preview_stats = expand_and_fetch(dry=True)
                    bars.close()
                    plan = preview_stats["expansion_plan"]
                    preview = expansion_preview(preview_stats, max_results)
                except (requests.RequestException, ValueError) as exc:
                    preview = preview_error("europepmc", exc)
            else:
                try:
                    preview = preview_europepmc(
                        None
                        if seed_ids
                        else _search_query(
                            query,
                            author,
                            list(keyword),
                            date_from,
                            date_to,
                            include_non_oa,
                        ),
                        pmcids=seed_ids,
                        types=types,
                        max_results=max_results,
                    )
                    if update:
                        preview["notes"].append(UPDATE_NOTE)
                except (requests.RequestException, ValueError) as exc:
                    preview = preview_error("europepmc", exc)
            previews = {"europepmc": preview}
            if is_json(ctx):
                return {
                    **dry_run_result(previews),
                    "caps": caps,
                    "output": output_location(out, ws),
                }
            show_previews(previews)
            if plan is not None:
                _display_expansion_report(plan)
            if preview.get("error"):
                raise command_error(
                    preview["error"]["code"],
                    f"Search failed: {preview['error']['message']}",
                )
            if not confirm("\nContinue with fetch?", yes=yes):
                click.echo("Fetch cancelled.")
                return None
            click.echo("\nProceeding with fetch...")

        open_workspace()
        if has_expansion:
            try:
                expansion = expand_and_fetch(dry=False, expansion_plan=plan)
            except requests.RequestException as exc:
                raise click.ClickException(str(exc)) from exc
            if expansion.get("plan_reused"):
                click.echo(f"Resumed expansion plan: {expansion['plan_reused']}")
            stats = {
                "source": "europepmc",
                "articles_found": expansion["seed_stats"]["articles_found"],
                "full_text_available": expansion["seed_stats"]["with_pmcid"],
            }
            if seed_ids:
                matched = expansion["seed_stats"]["matched"]
                if matched is None:  # Older saved plans lack a seed hit count.
                    matched = len(seed_ids)
                stats["ids_matched"] = matched
                stats["ids_selected"] = min(matched, max_results or matched)
            for key in (
                "fetched",
                "valid",
                "incomplete",
                "skipped",
                "errors",
                "duplicates_skipped",
                "resumed_from",
                "unfinished",
            ):
                stats[key] = expansion.get(f"seeds_{key}", 0)
            for key in ("fetched", "valid", "errors"):
                stats[f"expanded_{key}"] = expansion.get(f"expanded_{key}", 0)
            stats["expanded_duplicates"] = expansion.get(
                "expanded_duplicates_skipped", 0
            )
        else:
            stats = fetch_europepmc(
                types=types,
                query=query,
                author=author,
                keywords=list(keyword) if keyword else None,
                date_from=date_from,
                date_to=date_to,
                pmcids=list(pmcid) if pmcid else None,
                output_dir=out,
                workspace=ws,
                max_results=max_results,
                open_access_only=not include_non_oa,
                verbose=verbose,
                progress_callback=download_progress,
                resume=resume,
                update=update,
                email=resolved_email,
                api_key=resolved_api_key,
            )
        if stats.get("search_error"):
            raise command_error(
                stats.get("search_error_code") or "network_error", stats["search_error"]
            )

    click.echo("\nSEED PAPERS")
    click.echo(f"Query matched: {stats['articles_found']} articles")
    click.echo(f"  With PMCIDs: {stats['full_text_available']}")
    without_pmcid = stats["articles_found"] - stats["full_text_available"]
    if without_pmcid:
        click.echo(f"  Without PMCIDs (skipped): {without_pmcid}")
    click.echo(f"Downloaded: {stats['fetched']}")
    click.echo(f"  Valid:      {stats['valid']}")
    click.echo(f"  Incomplete: {stats['incomplete']}")
    for key, label in (
        ("skipped", "Skipped"),
        ("errors", "Errors"),
        ("duplicates_skipped", "Duplicates"),
    ):
        if stats.get(key):
            click.echo(f"  {label}: {stats[key]}")

    # RECORD SEARCH IN WORKSPACE
    # ==========================================================================
    if ws:
        cmd = " ".join(sys.argv)
        search_config = {
            "source": "europepmc",
            **types.to_dict(),
            "query": query,
            "author": author,
            "keywords": list(keyword) if keyword else None,
            "date_from": date_from,
            "date_to": date_to,
            "pmcids": list(pmcid) if pmcid else None,
            "max_results": max_results,
            "open_access_only": not include_non_oa,
            "expand_references": do_expand_refs,
            "expand_citations": do_expand_cites,
            "expansion_depth": expansion_depth,
            "max_expansion": max_expansion,
            **(
                {"expansion_date_range": expansion_dates.to_dict()}
                if expansion_dates
                else {}
            ),
        }
        ws.record_search(
            config=search_config,
            command=cmd,
            stats=stats,
        )

    # ==========================================================================
    # FINAL SUMMARY
    # ==========================================================================
    click.echo("\n" + "=" * 50)
    click.echo("CORPUS SUMMARY")
    click.echo("=" * 50)

    click.echo(f"Seeds:      {stats['valid']:,} valid papers")
    if expanded:
        click.echo(f"Expanded:   {stats['expanded_valid']:,} valid papers")
        if stats["expanded_errors"]:
            click.echo(f"  Errors: {stats['expanded_errors']:,}")
    total = stats["valid"] + stats.get("expanded_valid", 0)
    click.echo(f"TOTAL:      {total:,} papers")
    click.echo(f"Time: {_format_duration(time.monotonic() - start)}")

    if ws:
        click.echo(f"\nWorkspace: {ws.path}")
    else:
        click.echo(f"\nOutput: {out}/valid/")

    result: dict[str, Any] = {
        "dry_run": False,
        "sources": {
            "europepmc": source_result("europepmc", stats, caps["max_results"])
        },
        "expansion": None,
        "caps": caps,
        "output": output_location(out, ws),
        "tarball": None,
    }
    if has_expansion:
        result["expansion"] = {
            "expanded": expanded,
            **(
                {
                    "excluded_by_date": expansion.get("expansion_stats", {}).get(
                        "excluded_by_date", 0
                    )
                }
                if expansion_dates
                else {}
            ),
            "fetched": stats["expanded_fetched"],
            "valid": stats["expanded_valid"],
            "errors": stats["expanded_errors"],
            "duplicates_skipped": stats["expanded_duplicates"],
            "plan_reused": expansion.get("plan_reused"),
        }

    # Create tarball if requested
    if not ws:
        auth = author or ""
        cmd = f"text-fetch europepmc fetch --author '{auth}' --out {out}"
        result["tarball"] = handle_tarball_creation(
            output_dir=out,
            tarball=tarball,
            tarball_name=tarball_name,
            stats=stats,
            search_config_dict=None,
            command=cmd,
            source="europepmc",
            verbose=verbose,
        )
    elif tarball:
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )
    return result


def _search_query(
    query: str | None,
    author: str | None,
    keywords: list[str],
    date_from: str | None,
    date_to: str | None,
    include_non_oa: bool,
) -> str:
    """The query ``fetch_europepmc`` searches, without an update's filter."""
    from ..europepmc import EuropePMCClient

    if query is not None:
        return query
    return EuropePMCClient.build_query(
        author=author,
        keywords=keywords or None,
        date_from=date_from,
        date_to=date_to,
        open_access_only=not include_non_oa,
        has_full_text=True,
    )


def _format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    if minutes < 60:
        return f"{minutes}:{secs:02d}"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}:{mins:02d}:{secs:02d}"


def _report_expansion(plan: ExpansionPlan, output_dir: Path) -> None:
    """Report the citation graph and save its metadata for unattended runs."""
    stats = plan.stats
    graph = stats.get("expansion_stats", {})
    lookup = stats.get("pmcid_lookup", {})
    failed = graph.get("lookup_failed", 0)
    if failed:
        click.echo(
            f"  ⚠ {failed:,} citation/reference lists failed to load in full; some papers may be missing"
        )
    if lookup.get("lookup_failed"):
        click.echo(
            f"  ⚠ {lookup['lookup_failed']:,} papers left out because their PMID lookup failed"
        )
    for direction in ("references", "citations"):
        if plan.expansion_config.get(f"expand_{direction}"):
            available = lookup.get("downloadable_by_direction", {}).get(direction, 0)
            unavailable = lookup.get("without_pmcid_by_direction", {}).get(direction, 0)
            click.echo(
                f"{direction.title()}: {graph.get(f'{direction}_found', 0):,} discovered, "
                f"{available:,} downloadable, {unavailable:,} without full-text"
            )
    manifest = {
        "expansion_config": {
            key: plan.expansion_config.get(key)
            for key in (
                "expand_references",
                "expand_citations",
                "depth",
                "max_expansion",
            )
        },
        "seed_coverage": stats.get("seed_coverage", {}),
        "expansion_stats": graph,
        "id_issues": {
            "no_id_count": stats.get("no_id_count", 0),
            "lookup_failed_count": failed,
        },
        "layers": stats.get("layers", []),
    }
    if "expansion_date_range" in plan.expansion_config:
        manifest["expansion_config"]["expansion_date_range"] = plan.expansion_config[
            "expansion_date_range"
        ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "expansion_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def _display_expansion_report(plan: ExpansionPlan) -> None:
    """Display dry-run expansion report."""

    click.echo("\n" + "=" * 60)
    click.echo("EXPANSION DRY-RUN REPORT")
    click.echo("=" * 60)

    # Seed coverage
    sc = plan.stats.get("seed_coverage", {})
    click.echo("\nSEED COVERAGE:")
    click.echo(f"  Total seeds found:        {sc.get('total_seeds', 0):>6}")
    click.echo(
        f"  Seeds with citations:     {sc.get('seeds_with_citations', 0):>6} "
        f"({sc.get('citation_coverage_pct', 0):.0f}%)"
    )
    click.echo(
        f"  Seeds with references:    {sc.get('seeds_with_references', 0):>6} "
        f"({sc.get('reference_coverage_pct', 0):.0f}%)"
    )
    click.echo(f"  Seeds with both:          {sc.get('seeds_with_both', 0):>6}")
    click.echo(
        f"  Seeds with neither:       {sc.get('seeds_with_neither', 0):>6} "
        "← may be too new or non-PMC"
    )

    # Expansion stats
    es = plan.stats.get("expansion_stats", {})
    click.echo("\nEXPANSION RESULTS:")
    click.echo(f"  References found:         {es.get('references_found', 0):>6}")
    click.echo(f"  Citations found:          {es.get('citations_found', 0):>6}")
    click.echo(f"  Total unique expanded:    {es.get('total_unique', 0):>6}")
    click.echo(f"  Duplicates skipped:       {es.get('duplicates_skipped', 0):>6}")
    if es.get("truncated_by_max"):
        click.echo(f"  Left out by max:          {es['truncated_by_max']:>6}")
    if es.get("max_reached"):
        click.echo(
            "  ⚠ --max-expansion was reached; papers in lists not yet read are left out"
        )

    # ID issues
    no_id_count = plan.stats.get("no_id_count", 0)
    lookup_failed = es.get("lookup_failed", 0)
    if no_id_count > 0 or lookup_failed > 0:
        click.echo("\nID ISSUES:")
        if no_id_count > 0:
            click.echo(f"  ⚠ {no_id_count} papers missing usable ID")
        if lookup_failed > 0:
            click.echo(f"  ⚠ {lookup_failed} API lookups failed")

    # Layers
    click.echo("\nLAYERS:")
    for layer in plan.stats.get("layers", []):
        depth = layer.get("depth", 0)
        ltype = layer.get("type", "")
        count = layer.get("count", 0)
        click.echo(f"  Depth {depth} ({ltype}): {count:,} papers")

    click.echo("=" * 60)
