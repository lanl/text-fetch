"""arXiv preprint commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from ..config import get_grobid_url
from ._agent import (
    agent_command,
    command_error,
    max_results_option,
    offline_option,
    require_online,
)
from ._common import (
    fetch_result,
    handle_tarball_creation,
    output_location,
    preview_first,
    search_dates,
)


@click.group()
@click.pass_context
def arxiv(ctx: click.Context) -> None:
    """arXiv preprint commands."""
    pass


@arxiv.command(name="fetch")
@agent_command
@click.option("--date-from", help="Earliest search date (YYYY-MM-DD)")
@click.option("--date-to", help="Latest search date (YYYY-MM-DD)")
@click.option(
    "--config-file",
    type=click.Path(exists=True),
    help="JSON search config",
)
@click.option("--query", help="Raw arXiv query string")
@click.option(
    "--categories",
    multiple=True,
    help="arXiv categories (e.g., q-bio.MN, cs.AI)",
)
@max_results_option(100, "preprints")
@click.option("--out", required=True, help="Output directory")
@click.option(
    "--workspace",
    type=click.Path(),
    help="Add results to workspace (enables cross-search deduplication)",
)
@click.option("--grobid-url", help="GROBID service URL")
@click.option(
    "--resume",
    is_flag=True,
    help="Resume from checkpoint if interrupted",
)
@click.option(
    "--update",
    is_flag=True,
    help="Update this search by submission date, with a seven-day overlap "
    "(requires workspace)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show how many preprints match, with samples, and ask before "
    "downloading anything. With --json, only preview.",
)
@click.option(
    "--yes", "-y", is_flag=True, help="Don't ask before fetching after --dry-run"
)
@click.option("--tarball", is_flag=True, help="Create tarball of results")
@click.option("--tarball-name", default=None, help="Custom tarball filename")
@offline_option
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def arxiv_fetch(
    ctx: click.Context,
    config_file: str | None,
    date_from: str | None,
    date_to: str | None,
    query: str | None,
    categories: tuple[str, ...],
    max_results: int,
    out: str,
    workspace: str | None,
    grobid_url: str | None,
    resume: bool,
    update: bool,
    dry_run: bool,
    yes: bool,
    tarball: bool,
    tarball_name: str | None,
    offline: bool,
    verbose: bool,
) -> dict[str, Any] | None:
    """Fetch preprints from arXiv.

    Downloads PDFs and converts to JATS via GROBID.

    \b
    Examples:
        # Search by author
        text-fetch arxiv fetch --query 'au:"hlavacek ws"' --out ./output

        # Search by category
        text-fetch arxiv fetch --categories q-bio.MN --out ./output

        # Using JSON config
        text-fetch arxiv fetch --config-file input/search.json --out ./output

        # Add to workspace for deduplication
        text-fetch arxiv fetch --categories q-bio.MN \\
            --workspace ./my-corpus --out ./output

        # Preview the count and samples as JSON; nothing is downloaded
        text-fetch arxiv fetch --categories q-bio.MN --dry-run --json \\
            --out ./output

        # Resume interrupted fetch
        text-fetch arxiv fetch --categories q-bio.MN --out ./output --resume

        # Update mode: fetch only new papers since last fetch
        text-fetch arxiv fetch --categories q-bio.MN \\
            --workspace ./my-corpus --update
    """
    import logging
    import sys

    from ..arxiv import fetch_arxiv, search_query
    from ..query import SearchConfig, SearchConfigError
    from ..workspace import Workspace

    require_online(offline)

    if (
        not config_file
        and not query
        and not categories
        and not date_from
        and not date_to
    ):
        raise click.UsageError(
            "Either --config-file, --query, or --categories required"
        )

    # Validate update flag
    if update and not workspace:
        raise click.UsageError("--update requires --workspace")

    config = ctx.obj["config"]

    # Resolve GROBID URL
    resolved_grobid = get_grobid_url(cli_value=grobid_url, config=config)

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
        click.echo(f"GROBID URL: {resolved_grobid}")

    # Build search config
    search_config = None
    if config_file:
        try:
            search_config = SearchConfig.from_json(config_file)
        except SearchConfigError as e:
            raise click.UsageError(f"Invalid config: {e}") from e
    if categories:
        search_config = search_config or SearchConfig()
        search_config.arxiv_categories = list(categories)

    if date_from or date_to:
        dates = search_dates(
            date_from, date_to, search_config.date_range if search_config else None
        )
        if search_config:
            search_config.date_range = dates
        elif dates:
            clause = dates.to_arxiv_filter()
            query = f"({query}) AND {clause}" if query else clause

    # Show query
    arxiv_query = search_query(search_config, query)
    click.echo(f"Query: {arxiv_query}")

    caps = {"max_results": max_results or None}
    if dry_run:
        from ..preview import preview_arxiv

        ended = preview_first(
            ctx,
            "arxiv",
            lambda: preview_arxiv(arxiv_query or "", max_results=max_results),
            yes=yes,
            caps=caps,
            output=output_location(out, workspace),
            update=update,
        )
        if ended is not None:
            return ended

    # Load or create workspace if specified
    ws = None
    if workspace:
        ws_path = Path(workspace)
        ws = Workspace.load_or_init(ws_path)
        if verbose:
            click.echo(f"Using workspace: {ws_path}")

    # Progress bar
    progress_bar = None

    def progress_callback(arxiv_id: str, current: int, total: int) -> None:
        nonlocal progress_bar
        if progress_bar is None:
            progress_bar = click.progressbar(
                length=total,
                label="Fetching articles",
                show_pos=True,
                show_percent=True,
            )
            progress_bar.__enter__()
        progress_bar.update(1)

    try:
        stats = fetch_arxiv(
            config=search_config,
            query=query,
            output_dir=out,
            workspace=ws,
            grobid_url=resolved_grobid,
            max_results=max_results,
            verbose=verbose,
            progress_callback=progress_callback,
            resume=resume,
            update=update,
        )
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    finally:
        if progress_bar is not None:
            progress_bar.__exit__(None, None, None)

    # Record search in workspace
    if ws:
        cmd = " ".join(sys.argv)
        ws_search_config: dict[str, Any] = {
            "source": "arxiv",
            "query": query,
            "categories": list(categories) if categories else None,
            "max_results": max_results,
        }
        if search_config:
            # So `workspace update` can repeat the search without the file
            ws_search_config["search_config"] = search_config.to_dict()
        ws.record_search(config=ws_search_config, command=cmd, stats=stats)

    if "search_error" in stats:
        raise command_error(
            stats.get("search_error_code") or "network_error", stats["search_error"]
        )

    # Summary
    click.echo("\n" + "=" * 50)
    click.echo("Fetch complete!")
    click.echo(f"  Articles found: {stats['articles_found']:,}")
    click.echo(f"  PDFs downloaded: {stats['pdfs_downloaded']:,}")
    click.echo(f"  Converted: {stats['converted']:,}")
    click.echo(f"    Valid: {stats['valid']:,}")
    click.echo(f"    Incomplete: {stats['incomplete']:,}")
    if stats.get("resumed_from"):
        click.echo(f"  Resumed from: {stats['resumed_from']:,} completed")
    if stats.get("duplicates_skipped"):
        click.echo(f"  Duplicates skipped: {stats['duplicates_skipped']:,}")
    click.echo(f"  Errors: {stats['errors']:,}")
    if ws:
        click.echo(f"\nWorkspace: {ws.path}")
    else:
        click.echo(f"\nOutput: {out}/")

    # Create tarball if requested (only if not using workspace)
    tarball_info = None
    if not ws:
        search_config_dict = search_config.to_dict() if search_config else None
        q = query or arxiv_query
        cmd = f"text-fetch arxiv fetch --query '{q}' --out {out}"
        tarball_info = handle_tarball_creation(
            output_dir=out,
            tarball=tarball,
            tarball_name=tarball_name,
            stats=stats,
            search_config_dict=search_config_dict,
            command=cmd,
            source="arxiv",
            verbose=verbose,
        )
    elif tarball:
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )
    return fetch_result("arxiv", stats, caps, output_location(out, ws), tarball_info)
