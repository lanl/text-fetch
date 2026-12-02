"""OSTI.GOV commands."""

from __future__ import annotations

from pathlib import Path

import click

from ..config import get_grobid_url
from ._common import handle_tarball_creation


@click.group()
@click.pass_context
def osti(ctx: click.Context) -> None:
    """OSTI.GOV commands (DOE reports, articles, theses and patents)."""
    pass


@osti.command(name="fetch")
@click.option(
    "--query",
    help="Search terms; AND, OR, quotes and parentheses work",
)
@click.option(
    "--author",
    help='Author written "Last, First", e.g. "Hlavacek, William", or a surname',
)
@click.option(
    "--product-type",
    multiple=True,
    help='Product type, e.g. "Technical Report", "Journal Article", '
    '"Conference", "Thesis/Dissertation" or "Patent" (repeatable)',
)
@click.option("--date-from", help="Earliest publication date (YYYY-MM-DD)")
@click.option("--date-to", help="Latest publication date (YYYY-MM-DD)")
@click.option(
    "--osti-id",
    multiple=True,
    help="OSTI ID or OSTI.GOV record URL (repeatable)",
)
@click.option(
    "--max-results",
    default=100,
    type=click.IntRange(min=0),
    help="Maximum results (0 means unlimited)",
)
@click.option("--out", required=True, help="Output directory")
@click.option(
    "--workspace",
    type=click.Path(),
    help="Add results to workspace (enables cross-search deduplication)",
)
@click.option("--grobid-url", help="GROBID service URL (required)")
@click.option(
    "--resume",
    is_flag=True,
    help="Resume from checkpoint if interrupted",
)
@click.option(
    "--update",
    is_flag=True,
    help="Fetch records OSTI added or changed since this search's last "
    "complete run, with a seven-day overlap (requires workspace)",
)
@click.option("--tarball", is_flag=True, help="Create tarball of results")
@click.option("--tarball-name", default=None, help="Custom tarball filename")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def osti_fetch(
    ctx: click.Context,
    query: str | None,
    author: str | None,
    product_type: tuple[str, ...],
    date_from: str | None,
    date_to: str | None,
    osti_id: tuple[str, ...],
    max_results: int,
    out: str,
    workspace: str | None,
    grobid_url: str | None,
    resume: bool,
    update: bool,
    tarball: bool,
    tarball_name: str | None,
    verbose: bool,
) -> None:
    """Fetch full-text records from OSTI.GOV.

    Searches only records with public full text and converts each PDF to
    JATS with GROBID.

    \b
    Examples:
        # Search by terms
        text-fetch osti fetch --query "ebola AND vaccine" --out ./output

    \b
        # Technical reports by an author in a date range
        text-fetch osti fetch --author "Hlavacek, William" \\
            --product-type "Technical Report" --date-from 2020-01-01 --out ./output

    \b
        # Specific records
        text-fetch osti fetch --osti-id 3019978 --out ./output

    \b
        # Add to workspace, then fetch only new records later
        text-fetch osti fetch --query "plutonium aging" \\
            --workspace ./my-corpus --out ./output
        text-fetch osti fetch --query "plutonium aging" \\
            --workspace ./my-corpus --out ./output --update
    """
    import logging
    import sys

    from ..osti import OstiClient, fetch_osti
    from ..workspace import Workspace

    if update and not workspace:
        raise click.UsageError("--update requires --workspace")
    if osti_id and (query or author or product_type or date_from or date_to):
        raise click.UsageError("--osti-id can't be combined with search options")
    if not osti_id and not (query or author or product_type or date_from or date_to):
        raise click.UsageError(
            "Give --query, --author, --product-type or a date range, or --osti-id"
        )
    try:
        OstiClient.search_params(author=author, date_from=date_from, date_to=date_to)
        for value in osti_id:
            OstiClient.normalize_id(value)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    config = ctx.obj["config"]
    resolved_grobid = get_grobid_url(cli_value=grobid_url, config=config)

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
        click.echo(f"GROBID URL: {resolved_grobid}")

    ws = None
    if workspace:
        ws_path = Path(workspace)
        ws = Workspace.load_or_init(ws_path)
        if verbose:
            click.echo(f"Using workspace: {ws_path}")

    progress_bar = None

    def progress_callback(record_id: str, current: int, total: int) -> None:
        nonlocal progress_bar
        if progress_bar is None:
            progress_bar = click.progressbar(
                length=total,
                label="Fetching records",
                show_pos=True,
                show_percent=True,
            )
            progress_bar.__enter__()
        progress_bar.update(1)

    try:
        stats = fetch_osti(
            query=query,
            author=author,
            product_types=list(product_type) or None,
            date_from=date_from,
            date_to=date_to,
            osti_ids=list(osti_id) or None,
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

    if stats.get("search_error"):
        raise click.ClickException(stats["search_error"])

    search_config = {
        "source": "osti",
        "query": query,
        "author": author,
        "product_types": list(product_type) or None,
        "date_from": date_from,
        "date_to": date_to,
        "osti_ids": list(osti_id) or None,
        "max_results": max_results,
    }
    if ws:
        ws.record_search(config=search_config, command=" ".join(sys.argv), stats=stats)

    click.echo("\n" + "=" * 50)
    click.echo("Fetch complete!")
    click.echo(f"  Records found: {stats['articles_found']:,}")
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

    if not ws:
        handle_tarball_creation(
            output_dir=out,
            tarball=tarball,
            tarball_name=tarball_name,
            stats=stats,
            search_config_dict=None,
            command=" ".join(sys.argv),
            source="osti",
            verbose=verbose,
        )
    elif tarball:
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )

    if stats["errors"]:
        raise click.ClickException(f"{stats['errors']} OSTI record(s) failed")
