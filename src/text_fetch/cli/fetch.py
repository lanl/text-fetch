"""Unified fetch command."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..config import get_grobid_url, get_ncbi_api_key, get_ncbi_email
from ._agent import (
    RESULT_LIMIT,
    agent_command,
    confirm,
    failure,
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
    from click._termui_impl import ProgressBar

    from ..query import SearchConfig
    from ..workspace import Workspace


@click.command(name="fetch")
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
@click.option("--date-from", help="Earliest search date (YYYY-MM-DD)")
@click.option("--date-to", help="Latest search date (YYYY-MM-DD)")
@click.option(
    "--config-file",
    type=click.Path(exists=True),
    help="JSON search configuration file",
)
@click.option(
    "--candidates",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Write metadata-only JSONL on a dry run.",
)
@click.option(
    "--candidate-limit",
    type=click.IntRange(min=1),
    default=5000,
    show_default=True,
    help="Maximum search records to inspect per source for candidate export.",
)
@click.option(
    "--rank-by",
    help="Rank exported candidates by title and abstract similarity to this topic.",
)
@click.option(
    "--rank-by-seed-links",
    is_flag=True,
    help="Order exported candidates by distinct direct seed links.",
)
@click.option(
    "--from-candidates",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Fetch just the source and ID pairs in a selected JSONL file.",
)
@click.option(
    "--from-tarball",
    type=click.Path(exists=True),
    help="Re-run fetch using config from existing tarball",
)
@click.option("--out", required=True, help="Output directory")
@click.option(
    "--workspace",
    type=click.Path(),
    help="Add results to workspace (enables cross-search deduplication)",
)
@click.option("--email", envvar="NCBI_EMAIL", help="Email for NCBI requests")
@click.option("--api-key", envvar="NCBI_API_KEY", help="NCBI API key")
@click.option("--grobid-url", help="GROBID service URL")
@click.option(
    "--sources",
    help="Comma-separated sources to use (overrides config)",
)
@click.option("--no-dedupe", is_flag=True, help="Disable DOI deduplication")
@max_results_option(None, "results per source; overrides the config's limits")
@click.option(
    "--resume",
    is_flag=True,
    help="Resume from checkpoints if interrupted. With expansion, fetch the saved "
    "expansion plan if it matches, instead of expanding again.",
)
@click.option(
    "--update",
    is_flag=True,
    help="Repeat each search with a seven-day overlap for late indexing "
    "(requires workspace). PMC repeats the full search and skips saved IDs.",
)
@click.option(
    "--expand-references",
    is_flag=True,
    help="Expand Europe PMC results by following references (papers seeds "
    "cite). Also turned on by expand_references in the config.",
)
@click.option(
    "--expand-citations",
    is_flag=True,
    help="Expand Europe PMC results by following citations (papers citing "
    "seeds). Also turned on by expand_citations in the config.",
)
@click.option(
    "--expand",
    is_flag=True,
    help="Expand both directions (--expand-references + --expand-citations)",
)
@click.option(
    "--no-expand",
    is_flag=True,
    help="Don't expand, even if the config turns expansion on",
)
@click.option(
    "--expansion-depth",
    type=click.IntRange(min=1),
    default=None,
    help="Expansion depth / hops. Overrides expansion_depth in the config "
    "(default: 1).",
)
@click.option(
    "--max-expansion",
    type=RESULT_LIMIT,
    default=None,
    help="Max expanded papers (number, or 'all' or 0 for unlimited). Overrides "
    "max_expansion in the config (default: unlimited).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Search each source and show how many papers match, with samples, "
    "before anything is downloaded; then ask before fetching. A Europe PMC "
    "expansion is previewed in full and its plan saved. With --json, only "
    "preview.",
)
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Don't ask before fetching (after --dry-run or with --from-plan)",
)
@click.option(
    "--from-plan",
    type=click.Path(exists=True),
    help="Resume from saved expansion plan (skip expansion analysis)",
)
@click.option("--tarball", is_flag=True, help="Create tarball of results")
@click.option(
    "--tarball-only",
    is_flag=True,
    help="Archive valid and incomplete articles, then remove verified raw XML files",
)
@click.option("--tarball-name", default=None, help="Custom tarball filename")
@offline_option
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def unified_fetch_cmd(
    ctx: click.Context,
    config_file: str | None,
    candidates: Path | None,
    candidate_limit: int,
    rank_by: str | None,
    rank_by_seed_links: bool,
    from_candidates: Path | None,
    orcid: str | None,
    date_from: str | None,
    date_to: str | None,
    from_tarball: str | None,
    out: str,
    workspace: str | None,
    email: str | None,
    api_key: str | None,
    grobid_url: str | None,
    sources: str | None,
    no_dedupe: bool,
    max_results: int | None,
    include_types: tuple[str, ...],
    exclude_types: tuple[str, ...],
    prefer_types: tuple[str, ...],
    resume: bool,
    update: bool,
    expand_references: bool,
    expand_citations: bool,
    expand: bool,
    no_expand: bool,
    expansion_date_from: str | None,
    expansion_date_to: str | None,
    expansion_depth: int | None,
    max_expansion: int | None,
    dry_run: bool,
    yes: bool,
    from_plan: str | None,
    tarball: bool,
    tarball_only: bool,
    tarball_name: str | None,
    offline: bool,
    verbose: bool,
) -> dict[str, Any] | None:
    """Fetch articles from multiple sources using unified config.

    \b
    Examples:
        # Fetch from all sources in config
        text-fetch fetch --config-file input/hlavacek.json --out ./output

        # Override sources
        text-fetch fetch --config-file input/search.json \\
            --sources pmc,europepmc --out ./output

        # Disable deduplication
        text-fetch fetch --config-file input/search.json \\
            --no-dedupe --out ./output

        # Add to workspace for deduplication
        text-fetch fetch --config-file input/search.json \\
            --workspace ./my-corpus --out ./output

        # Re-run fetch from existing tarball (reproducibility)
        text-fetch fetch --from-tarball corpus.tar.gz --out ./updated --tarball

        # Resume interrupted fetch
        text-fetch fetch --config-file search.json --out ./output --resume

        # Update mode: fetch only new papers since last fetch
        text-fetch fetch --config-file search.json --workspace ./corpus --update

        # Preview how many papers each source would fetch (dry-run)
        text-fetch fetch --config-file search.json --dry-run --out ./output

        # Preview as JSON for a script or agent; nothing is downloaded
        text-fetch fetch --config-file search.json --dry-run --json \\
            --out ./output

        # Fetch with citation expansion (europepmc only)
        text-fetch fetch --config-file ebola.json --sources europepmc \\
            --expand --out ./output

        # Expand references only with depth 2
        text-fetch fetch --config-file search.json --sources europepmc \\
            --expand-references --expansion-depth 2 --out ./output
    """
    import contextlib
    import copy
    import logging
    import sys
    from xml.etree import ElementTree

    import requests

    from ..common import extract_search_config_from_tarball
    from ..fetch import unified_fetch
    from ..ncbi import NCBIError
    from ..query import SearchConfig, SearchConfigError
    from ..workspace import Workspace

    if candidates and not dry_run:
        raise click.UsageError("--candidates requires --dry-run")
    if (
        rank_by is not None or rank_by_seed_links or given(ctx, "candidate_limit")
    ) and not candidates:
        raise click.UsageError(
            "--rank-by, --rank-by-seed-links and --candidate-limit require --candidates"
        )
    if rank_by is not None and rank_by_seed_links:
        raise click.UsageError("Choose either --rank-by or --rank-by-seed-links")
    if from_candidates:
        forbidden = (
            "config_file",
            "orcid",
            "include_types",
            "exclude_types",
            "prefer_types",
            "from_tarball",
            "from_plan",
            "date_from",
            "date_to",
            "expansion_date_from",
            "expansion_date_to",
            "sources",
            "max_results",
            "expand",
            "no_expand",
            "expand_references",
            "expand_citations",
            "expansion_depth",
            "max_expansion",
            "update",
            "no_dedupe",
        )
        conflicts = [name for name in forbidden if given(ctx, name)]
        if conflicts:
            flags = {
                p.name: p.opts[0]
                for p in ctx.command.params
                if isinstance(p, click.Option)
            }
            raise click.UsageError(
                "--from-candidates already selects exact papers; remove "
                + ", ".join(flags[name] for name in conflicts)
            )
        if given(ctx, "candidate_limit"):
            raise click.UsageError("--candidate-limit only limits source discovery")
        if not dry_run:
            require_online(offline)
        from .candidates import from_candidates_file

        return from_candidates_file(
            ctx,
            from_candidates,
            candidates,
            dry_run,
            rank_by,
            rank_by_seed_links,
            Path(out),
            workspace,
            email,
            api_key,
            grobid_url,
            resume,
            tarball,
            tarball_only,
            tarball_name,
            verbose,
        )
    require_online(offline)
    if candidates and (from_plan or update):
        raise click.UsageError(
            "--candidates exports a search; remove --from-plan and --update"
        )

    # Handle --from-plan mode (different validation)
    if from_plan:
        if include_types or exclude_types or prefer_types:
            raise click.UsageError(
                "A saved plan already fixes the selection of publication types"
            )
        if orcid:
            raise click.UsageError("--orcid cannot be combined with --from-plan")
        if any((date_from, date_to, expansion_date_from, expansion_date_to)):
            raise click.UsageError(
                "Dates must be supplied when creating the expansion plan"
            )
        if dry_run:
            raise click.UsageError(
                "--dry-run can't be used with --from-plan. The plan is shown "
                "before fetching; leave out --yes to be asked before it starts."
            )
        # Load plan and run fetch directly
        return _handle_from_plan(
            from_plan=from_plan,
            out=out,
            workspace=workspace,
            email=email,
            api_key=api_key,
            max_expansion=max_expansion,
            resume=resume,
            tarball=tarball,
            tarball_only=tarball_only,
            tarball_name=tarball_name,
            verbose=verbose,
            yes=yes,
            ctx=ctx,
        )

    # Validate options for normal mode
    if not config_file and not from_tarball and not orcid:
        raise click.UsageError(
            "Either --config-file, --from-tarball, or --from-plan is required"
        )
    if config_file and from_tarball:
        raise click.UsageError("Cannot use both --config-file and --from-tarball")
    if update and not workspace:
        raise click.UsageError("--update requires --workspace")

    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    app_config = ctx.obj["config"]

    # Resolve settings
    resolved_email = None
    with contextlib.suppress(ValueError):
        # Email only required if the pmc or europepmc source is used
        resolved_email = get_ncbi_email(cli_value=email, config=app_config)

    resolved_api_key = get_ncbi_api_key(cli_value=api_key, config=app_config)
    resolved_grobid = get_grobid_url(cli_value=grobid_url, config=app_config)

    # Load search config from file or tarball
    config_source = config_file  # For display purposes
    if from_tarball:
        config_source = f"tarball:{from_tarball}"
        config_data = extract_search_config_from_tarball(Path(from_tarball))
        if not config_data:
            raise click.ClickException(
                f"No search config found in tarball: {from_tarball}"
            )
        try:
            search_config = SearchConfig.from_dict(config_data)
        except SearchConfigError as e:
            raise click.ClickException(f"Invalid config in tarball: {e}") from e
        if verbose:
            click.echo(f"Loaded config from tarball: {from_tarball}")
    elif config_file is None:
        search_config = SearchConfig(orcid=orcid)
        config_source = "ORCID"
    else:
        try:
            search_config = SearchConfig.from_json(config_file)
        except SearchConfigError as e:
            raise click.UsageError(f"Invalid config: {e}") from e

    selected_types(include_types, exclude_types, prefer_types, search_config)
    if orcid:
        search_config.orcid = orcid
    search_config.date_range = search_dates(
        date_from, date_to, search_config.date_range
    )
    search_config.expansion_date_range = search_dates(
        expansion_date_from, expansion_date_to, search_config.expansion_date_range
    )

    # Override sources if specified
    if sources:
        search_config.sources = [s.strip() for s in sources.split(",")]

    # Override max_results if specified (0 means unlimited)
    if max_results is not None:
        search_config.max_results_per_source = max_results
        for options in search_config.source_options.values():
            options.max_results = None

    # Override deduplication (when using workspace, deduplication is automatic)
    if no_dedupe and not workspace:
        search_config.deduplicate_by_doi = False

    effective_sources = search_config.sources or ["pmc"]

    # Expansion: a flag overrides the config. The effective settings are
    # written back, so the manifest and archive record what was run.
    if no_expand and (expand_references or expand_citations or expand):
        raise click.UsageError(
            "--no-expand can't be used with --expand, --expand-references or "
            "--expand-citations"
        )
    if no_expand:
        search_config.expand_references = False
        search_config.expand_citations = False
    if expand_references or expand:
        search_config.expand_references = True
    if expand_citations or expand:
        search_config.expand_citations = True
    if expansion_depth is not None:
        search_config.expansion_depth = expansion_depth
    if max_expansion is not None:
        search_config.max_expansion = max_expansion or None
    do_expand_refs = search_config.expand_references
    do_expand_cites = search_config.expand_citations
    has_expansion = do_expand_refs or do_expand_cites
    expands = has_expansion and "europepmc" in effective_sources

    if (expansion_date_from or expansion_date_to) and not expands:
        raise click.UsageError(
            "Expansion dates require a Europe PMC citation or reference expansion"
        )

    try:
        for source in effective_sources:
            search_config.author_matcher(source)
    except SearchConfigError as exc:
        raise click.UsageError(str(exc)) from exc

    if candidates:
        from ..candidates import discover
        from .candidates import export_candidates

        if (
            config_source
            and candidates.resolve() == Path(from_tarball or config_source).resolve()
        ):
            raise click.UsageError(
                "--candidates must name a different file from the search input"
            )
        try:
            existing_ws = None
            if (
                search_config.author_disambiguation
                and workspace
                and (Path(workspace) / Workspace.META_DIR).is_dir()
            ):
                existing_ws = Workspace.load(workspace)
            expansion_counts: dict[str, int] = {}
            type_counts: dict[str, dict[str, int]] = {}
            rows, capped = discover(
                search_config,
                candidate_limit,
                resolved_email,
                resolved_api_key,
                existing_ws,
                expansion_counts=expansion_counts,
                type_counts=type_counts,
            )
            candidate_result = export_candidates(
                candidates, rows, rank_by, rank_by_seed_links, search_config
            )
        except (
            requests.RequestException,
            NCBIError,
            ElementTree.ParseError,
            OSError,
            ValueError,
        ) as exc:
            raise click.ClickException(str(exc)) from exc
        candidate_result.update(
            {"candidate_limit_per_source": candidate_limit, "truncated_sources": capped}
        )
        if type_counts:
            candidate_result["type_filters_removed"] = type_counts
        if expands and search_config.expansion_date_range:
            candidate_result["expansion"] = {
                "date_range": search_config.expansion_date_range.to_dict(),
                "excluded_by_date": expansion_counts.get("excluded_by_date", 0),
                "unknown_publication_date": expansion_counts.get(
                    "unknown_publication_date", 0
                ),
            }
        return candidate_result

    # PMC and Europe PMC both download full text from NCBI
    if {"pmc", "europepmc"} & set(effective_sources) and not resolved_email:
        raise click.UsageError(
            "NCBI email required for the pmc and europepmc sources, which "
            f"download full text from NCBI. {NCBI_EMAIL_HINT}"
        )

    # A script or agent must ask for an unlimited fetch by name
    caps = _caps(search_config, effective_sources, expands)
    if not dry_run:
        uncapped = []
        if not given(ctx, "max_results"):
            uncapped += [s for s, cap in caps["max_results"].items() if cap is None]
        if (
            expands
            and caps["max_expansion"] is None
            and not given(ctx, "max_expansion")
        ):
            uncapped.append("expansion")
        require_cap(ctx, uncapped, options=("--max-results", "--max-expansion"))

    # Load or create workspace if specified (after the checks above, so a
    # rejected command doesn't create one)
    ws = None
    if workspace:
        ws_path = Path(workspace)
        ws = Workspace.load_or_init(ws_path)
        if verbose:
            click.echo(f"Using workspace: {ws_path}")

    # Show config summary
    click.echo(f"Config: {config_source}")
    click.echo(f"Sources: {', '.join(effective_sources)}")
    limits = {
        source: search_config.result_limit(source) or "unlimited"
        for source in effective_sources
    }
    max_display = ", ".join(f"{source}={limit}" for source, limit in limits.items())
    if len(set(limits.values())) == 1:
        max_display = str(next(iter(limits.values())))
    click.echo(f"Max per source: {max_display}")
    if ws:
        click.echo(f"Workspace: {ws.path} (auto-deduplication)")
    else:
        click.echo(f"Deduplicate: {search_config.deduplicate_by_doi}")

    # Show expansion settings if enabled
    if has_expansion:
        exp_dirs = []
        if do_expand_refs:
            exp_dirs.append("references")
        if do_expand_cites:
            exp_dirs.append("citations")
        click.echo(
            f"Expansion: {' + '.join(exp_dirs)} (depth {search_config.expansion_depth})"
        )
        max_exp_display = search_config.max_expansion or "all"
        click.echo(f"Max expansion: {max_exp_display}")
    if dry_run:
        click.echo("Mode: DRY-RUN (preview only)")
    click.echo()

    # Progress tracking
    current_source: list[str | None] = [None]
    progress_bar: list[ProgressBar[int] | None] = [None]

    # Track current phase for label changes
    current_phase: list[str] = [""]
    last_search_count: list[int] = [0]

    def progress_callback(
        source: str, article_id: str, current: int, total: int
    ) -> None:
        # Determine current phase from article_id prefix
        if article_id.startswith("search:"):
            phase = "search"
        elif article_id.startswith("expand:"):
            phase = "expand"
        else:
            phase = "fetch"

        # For search phase, use simple text output with clear labeling
        if phase == "search":
            # Only update if count changed
            if current != last_search_count[0]:
                last_search_count[0] = current
                # Overwrite the same line with \r
                click.echo(
                    f"\rRetrieving {source} metadata: {current:,} / {total:,}",
                    nl=False,
                )
            return

        # Create new progress bar if source or phase changed
        phase_key = f"{source}:{phase}"
        if phase_key != current_phase[0]:
            # End search line if we were searching
            if current_phase[0].endswith(":search"):
                click.echo()  # newline after search status
            if progress_bar[0] is not None:
                progress_bar[0].__exit__(None, None, None)
            current_phase[0] = phase_key
            current_source[0] = source

            # Set appropriate label
            if phase == "expand":
                label = f"Expanding {source} (ETA shown)"
            else:
                label = f"Fetching {source} (ETA shown)"

            bar: ProgressBar[int] = click.progressbar(
                length=total,
                label=label,
                show_pos=True,
                show_percent=True,
            )
            progress_bar[0] = bar.__enter__()

        if progress_bar[0] is not None:
            # Update length if total changed
            if (progress_bar[0].length or 0) < total:
                progress_bar[0].length = total
            progress_bar[0].update(1)

    def close_progress() -> None:
        if progress_bar[0] is not None:
            progress_bar[0].__exit__(None, None, None)
            progress_bar[0] = None
        current_phase[0] = ""

    # Dry run: search each source, and expand a Europe PMC expansion in
    # full, saving its plan. Nothing is downloaded.
    expansion_plan = None
    if dry_run:
        previews: dict[str, dict[str, Any]] = {}
        expansion_stats = None
        for source in effective_sources:
            try:
                if source == "europepmc" and has_expansion:
                    epmc_config = copy.copy(search_config)
                    epmc_config.sources = ["europepmc"]
                    try:
                        expansion_stats = unified_fetch(
                            config=epmc_config,
                            output_dir=out,
                            workspace=ws,
                            email=resolved_email,
                            api_key=resolved_api_key,
                            grobid_url=resolved_grobid,
                            verbose=verbose,
                            progress_callback=progress_callback,
                            resume=resume,
                            update=update,
                            dry_run=True,
                        )
                    finally:
                        close_progress()
                    previews[source] = expansion_preview(
                        expansion_stats["expansion_result"],
                        search_config.result_limit(source),
                    )
                else:
                    previews[source] = _preview_source(
                        source,
                        search_config,
                        resolved_email,
                        resolved_api_key,
                        **(
                            {"workspace": ws}
                            if ws and search_config.author_disambiguation
                            else {}
                        ),
                    )
                    if update:
                        previews[source]["notes"].append(UPDATE_NOTE)
            except (
                requests.RequestException,
                NCBIError,
                ElementTree.ParseError,
                ValueError,
                OSError,
            ) as exc:
                previews[source] = preview_error(source, exc)

        if is_json(ctx):
            return {
                **dry_run_result(previews),
                "caps": caps,
                "output": output_location(out, ws),
            }

        show_previews(previews)
        if expansion_stats is not None:
            _display_dry_run_report(
                expansion_stats,
                output_dir=out,
                email_configured=bool(resolved_email),
                api_key_configured=bool(resolved_api_key),
            )
        failed = {s: p["error"] for s, p in previews.items() if p.get("error")}
        if failed:
            message = "; ".join(f"{s}: {e['message']}" for s, e in failed.items())
            raise click.ClickException(f"Search failed for {message}")
        if not confirm("\nContinue with fetch?", yes=yes):
            click.echo("Fetch cancelled.")
            return None
        # Fetch the plan just shown, without searching and expanding again
        click.echo("\nProceeding with fetch...")
        if expansion_stats is not None:
            expansion_plan = expansion_stats["expansion_result"]["expansion_plan"]

    try:
        stats = unified_fetch(
            config=search_config,
            output_dir=out,
            workspace=ws,
            email=resolved_email,
            api_key=resolved_api_key,
            grobid_url=resolved_grobid,
            verbose=verbose,
            progress_callback=progress_callback,
            resume=resume,
            update=update,
            expansion_plan=expansion_plan,
        )
    finally:
        close_progress()

    # Record search in workspace
    if ws:
        cmd = " ".join(sys.argv)
        ws_search_config = {
            "source": "unified",
            "config_file": config_file,
            "sources": search_config.sources,
            # The search as run, after the command's options, so
            # `workspace update` can repeat it without the file
            "search_config": search_config.to_dict(),
        }
        ws.record_search(config=ws_search_config, command=cmd, stats=stats)

    # Summary
    source_results = stats["per_source"]
    # A failed search or any other error that stopped a source fails the run
    source_failed = any(
        s.get("search_error") or s.get("error") for s in source_results.values()
    )
    click.echo("\n" + "=" * 60)
    click.echo("A source failed." if source_failed else "Unified fetch complete!")
    click.echo()
    click.echo("Per-source statistics:")
    for source, source_stats in source_results.items():
        error = source_stats.get("search_error") or source_stats.get("error")
        if error:
            click.echo(f"  {source}: ERROR - {error}")
        else:
            click.echo(
                f"  {source}: {source_stats.get('fetched', 0)} fetched, "
                f"{source_stats.get('valid', 0)} valid"
            )
            if "pmids_matched" in source_stats:
                click.echo(
                    f"    PubMed: {source_stats['pmids_found']:,} of "
                    f"{source_stats['pmids_matched']:,} matching PMIDs selected"
                )
    click.echo()
    click.echo(f"Total fetched: {stats['total_fetched']:,}")
    click.echo(f"Total valid: {stats['total_valid']:,}")
    click.echo(f"Total incomplete: {stats['total_incomplete']:,}")
    click.echo(f"Total errors: {stats.get('total_errors', 0):,}")
    expansion = stats.get("expansion") or {}
    lookup_failed = expansion.get("lookup_failed", 0)
    if lookup_failed > 0:
        click.echo(
            f"⚠ {lookup_failed:,} citation/reference lists failed to load in "
            "full; some expanded papers may be missing"
        )
    without_pmcid = expansion.get("without_pmcid", 0)
    if without_pmcid > 0:
        click.echo(
            f"Expanded papers without a PMCID (not downloadable): {without_pmcid:,}"
        )
    pmid_lookup_failed = expansion.get("pmid_lookup_failed", 0)
    if pmid_lookup_failed > 0:
        click.echo(
            f"⚠ {pmid_lookup_failed:,} expanded papers were left out because "
            "their PMID lookup failed"
        )
    if expansion.get("plan_reused"):
        click.echo(f"Used the saved expansion plan: {expansion['plan_reused']}")
    if ws:
        dupe_cnt = stats.get("duplicates_skipped", 0)
        click.echo(f"Duplicates skipped: {dupe_cnt:,}")
    else:
        click.echo(f"Duplicates removed: {stats['duplicates_removed']:,}")
    if ws:
        click.echo(f"\nWorkspace: {ws.path}")
    else:
        click.echo(f"\nOutput: {out}/")

    result: dict[str, Any] = {
        "dry_run": False,
        "sources": {
            source: source_result(
                source, source_stats, search_config.result_limit(source)
            )
            for source, source_stats in source_results.items()
        },
        "totals": {
            "fetched": stats["total_fetched"],
            "valid": stats["total_valid"],
            "incomplete": stats["total_incomplete"],
            "errors": stats.get("total_errors", 0),
            "duplicates_removed": stats.get("duplicates_removed", 0),
            "duplicates_skipped": stats.get("duplicates_skipped", 0),
        },
        "expansion": stats.get("expansion"),
        "caps": caps,
        "output": output_location(out, ws),
        "tarball": None,
    }
    failed_sources = [
        s
        for s, st in source_results.items()
        if st.get("search_error") or st.get("error")
    ]
    failed_message = f"Sources failed: {', '.join(failed_sources)}"

    # Create tarball if requested (only if not using workspace)
    effective_tarball = tarball or tarball_only
    if not ws and effective_tarball:
        if source_failed and all(
            s.get("search_error") or s.get("error") for s in source_results.values()
        ):
            click.echo("Skipping archive creation because all sources failed.")
            if is_json(ctx):
                return {**result, **failure("error", failed_message)}
            ctx.exit(1)

        # Older expansion runs stored articles in top-level valid/ and incomplete/.
        cleanup_sources = (
            [*effective_sources, "."]
            if has_expansion and "europepmc" in effective_sources
            else effective_sources
        )
        cmd = f"text-fetch fetch --config-file {config_source} --out {out}"
        result["tarball"] = handle_tarball_creation(
            output_dir=out,
            tarball=True,
            tarball_name=tarball_name,
            stats=stats,
            search_config_dict=search_config.to_dict(),
            command=cmd,
            source="unified",
            verbose=verbose,
            cleanup_sources=cleanup_sources if tarball_only else None,
        )
    elif ws and (tarball or tarball_only):
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )

    if source_failed:
        if is_json(ctx):
            return {**result, **failure("error", failed_message)}
        ctx.exit(1)
    return result


def _caps(config: SearchConfig, sources: list[str], expands: bool) -> dict[str, Any]:
    """The caps a fetch runs with, None meaning no cap."""
    return {
        "max_results": {s: config.result_limit(s) or None for s in sources},
        "max_expansion": (config.max_expansion or None) if expands else None,
    }


def _preview_source(
    source: str,
    config: SearchConfig,
    email: str | None,
    api_key: str | None,
    *,
    workspace: Workspace | None = None,
) -> dict[str, Any]:
    from ..preview import preview_source

    return preview_source(
        source, config, email=email, api_key=api_key, workspace=workspace
    )


def _display_dry_run_report(
    stats: dict,
    output_dir: str,
    email_configured: bool,
    api_key_configured: bool,
) -> None:
    """Display dry-run expansion report."""
    click.echo("\n" + "=" * 60)
    click.echo("EXPANSION DRY-RUN PREVIEW")
    click.echo("=" * 60)

    # Output configuration
    click.echo("\nOUTPUT")
    click.echo(f"  Directory: {output_dir}")
    email_status = "configured ✓" if email_configured else "NOT SET ✗"
    api_status = "configured ✓" if api_key_configured else "not set"
    click.echo(f"  NCBI Email: {email_status}")
    click.echo(f"  NCBI API Key: {api_status}")

    expansion = stats.get("expansion_result", {})
    seed_stats = expansion.get("seed_stats", {})
    seed_coverage = expansion.get("seed_coverage", {})
    exp_stats = expansion.get("expansion_stats", {})
    exp_config = expansion.get("expansion_config", {})

    # Seed paper summary
    click.echo("\nSEED PAPERS")
    click.echo(f"  Query matched: {seed_stats.get('articles_found', 0):,}")
    click.echo(f"  With PMCIDs (downloadable): {seed_stats.get('with_pmcid', 0):,}")
    invalid_pmcid = seed_stats.get("invalid_pmcid", 0)
    if invalid_pmcid:
        click.echo(f"  - Invalid PMCIDs (skipped): {invalid_pmcid:,}")

    # Expansion configuration
    click.echo("\nEXPANSION CONFIG")
    if exp_config.get("expand_references"):
        click.echo("  References: YES")
    if exp_config.get("expand_citations"):
        click.echo("  Citations: YES")
    click.echo(f"  Depth: {exp_config.get('depth', 1)}")
    max_exp = exp_config.get("max_expansion")
    click.echo(f"  Max expansion: {max_exp if max_exp else 'unlimited'}")

    # Seed coverage stats
    click.echo("\nSEED COVERAGE")
    total = seed_coverage.get("total_seeds", 0)
    with_refs = seed_coverage.get("seeds_with_references", 0)
    with_cites = seed_coverage.get("seeds_with_citations", 0)
    ref_pct = seed_coverage.get("reference_coverage_pct", 0)
    cite_pct = seed_coverage.get("citation_coverage_pct", 0)

    click.echo(f"  Seeds with references: {with_refs}/{total} ({ref_pct}%)")
    click.echo(f"  Seeds with citations: {with_cites}/{total} ({cite_pct}%)")

    # Expansion results
    click.echo("\nEXPANSION RESULTS")
    refs_found = exp_stats.get("references_found", 0)
    cites_found = exp_stats.get("citations_found", 0)
    total_unique = exp_stats.get("total_unique", 0)
    dupes = exp_stats.get("duplicates_skipped", 0)
    truncated = exp_stats.get("truncated_by_max", 0)
    no_usable_id = exp_stats.get("no_usable_id", 0)

    total_raw = refs_found + cites_found

    click.echo(f"  References discovered: {refs_found:,}")
    click.echo(f"  Citations discovered: {cites_found:,}")
    click.echo(f"  Total discovered: {total_raw:,}")
    click.echo(f"  - Duplicates (same paper): {dupes:,}")
    if no_usable_id > 0:
        click.echo(f"  - No usable ID: {no_usable_id:,}")
    if truncated > 0:
        click.echo(f"  - Truncated by max_expansion: {truncated:,}")
    if exp_stats.get("max_reached"):
        click.echo(
            "  max_expansion was reached; papers in lists not yet read are left out"
        )
    click.echo(f"  = Unique expanded: {total_unique:,}")
    lookup_failed = exp_stats.get("lookup_failed", 0)
    if lookup_failed > 0:
        click.echo(
            f"  ⚠ {lookup_failed:,} citation/reference lists failed to load "
            "in full; counts above are incomplete"
        )

    # Citation records carry PMIDs; only papers with a PMCID can be fetched
    pmcid_lookup = expansion.get("pmcid_lookup", {})
    expanded_downloadable = pmcid_lookup.get("downloadable", 0)
    click.echo("\nEXPANDED PAPERS BY PMCID")
    click.echo(f"  With a PMCID (downloadable): {expanded_downloadable:,}")
    already_listed = pmcid_lookup.get("already_listed", 0)
    if already_listed > 0:
        click.echo(f"  Same PMCID as a seed or another paper: {already_listed:,}")
    click.echo(f"  Without a PMCID (skipped): {pmcid_lookup.get('without_pmcid', 0):,}")
    pmid_lookup_failed = pmcid_lookup.get("lookup_failed", 0)
    if pmid_lookup_failed > 0:
        click.echo(
            f"  ⚠ PMID lookup failed (skipped): {pmid_lookup_failed:,}; "
            "run the dry run again to retry"
        )

    # Layer breakdown
    layers = expansion.get("layers", [])
    if layers:
        click.echo("\nLAYERS")
        for layer in layers:
            depth = layer.get("depth", 0)
            ltype = layer.get("type", "unknown")
            count = layer.get("count", 0)
            if depth == 0:
                click.echo(f"  Depth {depth} (seeds): {count:,}")
            else:
                click.echo(f"  Depth {depth} ({ltype}): {count:,}")

    # Resource estimates
    seeds_with_pmcid = seed_stats.get("with_pmcid", 0)
    downloadable_seeds = seed_stats.get(
        "downloadable", seeds_with_pmcid - seed_stats.get("invalid_pmcid", 0)
    )
    total_papers = downloadable_seeds + expanded_downloadable

    # Average JATS XML size: ~150 KB, compression ratio: ~10:1
    avg_xml_size_kb = 150
    compression_ratio = 10
    storage_mb = (total_papers * avg_xml_size_kb) / 1024
    compressed_mb = storage_mb / compression_ratio

    # Download time estimate: depends on API key
    # Without API key: ~3 req/sec, with key: ~9 req/sec
    # Add overhead for network latency: effective ~2 req/sec without, ~6 with
    if api_key_configured:
        req_per_sec = 6
        rate_note = "with API key"
    else:
        req_per_sec = 2
        rate_note = "without API key"

    download_minutes = total_papers / req_per_sec / 60

    click.echo("\nRESOURCE ESTIMATE")
    click.echo(f"  Papers to download: {total_papers:,}")
    click.echo(f"  Estimated storage (raw XML): ~{storage_mb:.0f} MB")
    click.echo(f"  Estimated storage (tarball): ~{compressed_mb:.0f} MB")
    click.echo(f"  Estimated download time: ~{download_minutes:.0f} min ({rate_note})")

    # API key recommendation
    if not api_key_configured:
        click.echo()
        click.echo("  ⚠ TIP: Configure an NCBI API key for 3x faster downloads")
        click.echo("    Get one at: https://www.ncbi.nlm.nih.gov/account/settings/")

    # Show plan save info
    plan_path = expansion.get("plan_saved")
    if plan_path:
        if expansion.get("plan_reused"):
            click.echo("\nSAVED EXPANSION PLAN USED (--resume)")
        else:
            click.echo("\nEXPANSION PLAN SAVED")
        click.echo(f"  Location: {plan_path}")
        click.echo("  To resume later without re-running expansion:")
        click.echo(f"    text-fetch fetch --from-plan {plan_path} --out <dir>")

    click.echo("\n" + "=" * 60)


def _handle_from_plan(
    from_plan: str,
    out: str,
    workspace: str | None,
    email: str | None,
    api_key: str | None,
    max_expansion: int | None,
    resume: bool,
    tarball: bool,
    tarball_only: bool,
    tarball_name: str | None,
    verbose: bool,
    yes: bool,
    ctx: click.Context,
) -> dict[str, Any] | None:
    """Handle fetch from saved expansion plan."""
    import contextlib
    import logging

    from ..config import get_ncbi_api_key, get_ncbi_email
    from ..fetch import ExpansionPlan, unified_fetch
    from ..workspace import Workspace

    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    app_config = ctx.obj["config"]

    # Load expansion plan
    plan_path = Path(from_plan)
    plan = ExpansionPlan.from_json(plan_path)
    if not plan.seed_pmcids and not plan.expanded_pmcids:
        raise click.ClickException(
            f"Expansion plan {from_plan} lists no valid PMC IDs; nothing to fetch"
        )

    # Every paper in a plan is downloaded from NCBI; check before the prompt
    resolved_email = None
    with contextlib.suppress(ValueError):
        resolved_email = get_ncbi_email(cli_value=email, config=app_config)
    if not resolved_email:
        raise click.UsageError(
            "NCBI email required: the papers in an expansion plan are "
            f"downloaded from NCBI. {NCBI_EMAIL_HINT}"
        )

    # Display plan summary
    click.echo("=" * 60)
    click.echo("LOADING EXPANSION PLAN")
    click.echo("=" * 60)
    click.echo(f"\nPlan file: {from_plan}")
    click.echo(f"Created: {plan.created_at}")
    click.echo(f"text-fetch version: {plan.text_fetch_version}")
    click.echo(f"Config file: {plan.config_file}")
    click.echo(f"Query: {plan.query}")
    click.echo()
    click.echo(f"Seed papers: {len(plan.seed_pmcids):,}")
    click.echo(f"Expanded papers: {len(plan.expanded_pmcids):,}")
    click.echo(f"Total unique: {plan.total_papers:,}")
    # Hand-edited or damaged plans may hold anything here; only warn on an
    # actual count
    exp_stats = (
        plan.stats.get("expansion_stats") if isinstance(plan.stats, dict) else None
    )
    plan_lookup_failed = (
        exp_stats.get("lookup_failed") if isinstance(exp_stats, dict) else None
    )
    if isinstance(plan_lookup_failed, int) and plan_lookup_failed > 0:
        click.echo(
            f"⚠ {plan_lookup_failed:,} citation/reference lists failed to load in "
            "full when this plan was made; some papers may be missing from it"
        )

    # Show expansion config
    exp_cfg = plan.expansion_config
    click.echo("\nOriginal expansion config:")
    if exp_cfg.get("expand_references"):
        click.echo("  References: YES")
    if exp_cfg.get("expand_citations"):
        click.echo("  Citations: YES")
    click.echo(f"  Depth: {exp_cfg.get('depth', 1)}")
    orig_max = exp_cfg.get("max_expansion")
    click.echo(f"  Max expansion: {orig_max if orig_max else 'all'}")

    effective_max = max_expansion or None

    # Show override if specified
    if effective_max and effective_max < len(plan.expanded_pmcids):
        click.echo()
        click.echo(
            f"Note: --max-expansion {effective_max} will limit "
            f"expanded papers from {len(plan.expanded_pmcids):,} "
            f"to {effective_max:,}"
        )

    click.echo()
    click.echo(f"Output directory: {out}")

    # Confirm unless --yes
    if not confirm("Proceed with fetch?", yes=yes):
        click.echo("Cancelled.")
        return None

    resolved_api_key = get_ncbi_api_key(cli_value=api_key, config=app_config)

    # Load or create workspace if specified
    ws = None
    if workspace:
        ws_path = Path(workspace)
        ws = Workspace.load_or_init(ws_path)
        if verbose:
            click.echo(f"Using workspace: {ws_path}")

    # Progress tracking
    progress_bar: list[ProgressBar[int] | None] = [None]
    current_phase: list[str] = [""]

    def progress_callback(
        source: str, article_id: str, current: int, total: int
    ) -> None:
        phase = "fetch"
        phase_key = f"{source}:{phase}"

        if phase_key != current_phase[0]:
            if progress_bar[0] is not None:
                progress_bar[0].__exit__(None, None, None)
            current_phase[0] = phase_key

            bar: ProgressBar[int] = click.progressbar(
                length=total,
                label=f"Fetching {source} (ETA shown)",
                show_pos=True,
                show_percent=True,
            )
            progress_bar[0] = bar.__enter__()

        if progress_bar[0] is not None:
            if (progress_bar[0].length or 0) < total:
                progress_bar[0].length = total
            progress_bar[0].update(1)

    click.echo()
    try:
        stats = unified_fetch(
            output_dir=out,
            workspace=ws,
            email=resolved_email,
            api_key=resolved_api_key,
            verbose=verbose,
            progress_callback=progress_callback,
            max_expansion=effective_max,
            resume=resume,
            expansion_plan=plan,
        )
    finally:
        if progress_bar[0] is not None:
            progress_bar[0].__exit__(None, None, None)

    # Summary
    click.echo("\n" + "=" * 60)
    click.echo("Fetch from plan complete!")
    click.echo()
    click.echo(f"Total fetched: {stats['total_fetched']:,}")
    click.echo(f"Total valid: {stats['total_valid']:,}")
    click.echo(f"Total incomplete: {stats.get('total_incomplete', 0):,}")
    click.echo(f"Total errors: {stats.get('total_errors', 0):,}")
    if ws:
        click.echo(f"Duplicates skipped: {stats.get('duplicates_skipped', 0):,}")
        click.echo(f"\nWorkspace: {ws.path}")
    else:
        click.echo(f"\nOutput: {out}/")

    result: dict[str, Any] = {
        "dry_run": False,
        "plan": {
            "path": str(plan_path),
            "seed_papers": len(plan.seed_pmcids),
            "expanded_papers": len(plan.expanded_pmcids),
            "max_expansion": effective_max,
        },
        "sources": {"europepmc": source_result("europepmc", stats, None)},
        "totals": {
            "fetched": stats["total_fetched"],
            "valid": stats["total_valid"],
            "incomplete": stats.get("total_incomplete", 0),
            "errors": stats.get("total_errors", 0),
            "duplicates_skipped": stats.get("duplicates_skipped", 0),
        },
        "output": output_location(out, ws),
        "tarball": None,
    }

    # Create tarball if requested (only if not using workspace)
    if not ws and (tarball or tarball_only):
        result["tarball"] = handle_tarball_creation(
            output_dir=out,
            tarball=True,
            tarball_name=tarball_name,
            stats=stats,
            search_config_dict={"from_plan": from_plan},
            command=f"text-fetch fetch --from-plan {from_plan} --out {out}",
            source="europepmc",
            verbose=verbose,
            cleanup_sources=["europepmc", "."] if tarball_only else None,
        )
    elif ws and (tarball or tarball_only):
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )
    return result
