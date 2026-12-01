"""Workspace management commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..config import get_grobid_url, get_ncbi_api_key, get_ncbi_email

if TYPE_CHECKING:
    from ..query import SearchConfig
    from ..workspace import SearchRecord


@click.group()
@click.pass_context
def workspace(ctx: click.Context) -> None:
    """Manage corpus workspaces for cross-search deduplication."""
    pass


@workspace.command(name="init")
@click.argument("path", type=click.Path())
@click.option("--name", help="Workspace name (defaults to directory name)")
def workspace_init(path: str, name: str | None) -> None:
    """Initialize a new workspace directory.

    Creates a workspace with the following structure:
    - .text-fetch/ (metadata directory)
    - valid/ (complete JATS files)
    - incomplete/ (incomplete JATS files)

    \b
    Examples:
        text-fetch workspace init ./my-corpus
        text-fetch workspace init ./my-corpus --name "Systems Biology"
    """
    from ..workspace import Workspace, WorkspaceError

    try:
        ws = Workspace.init(path, name=name)
        click.echo(f"Initialized workspace: {ws.path}")
        click.echo(f"  Name: {ws.manifest.name}")
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e


@workspace.command(name="status")
@click.argument("path", type=click.Path(exists=True))
def workspace_status(path: str) -> None:
    """Show workspace statistics and status.

    \b
    Examples:
        text-fetch workspace status ./my-corpus
    """
    from ..workspace import Workspace, WorkspaceError

    try:
        ws = Workspace.load(path)
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e

    stats = ws.get_statistics()

    click.echo(f"Workspace: {stats['name']}")
    click.echo(f"Path: {stats['path']}")
    if stats["created"]:
        click.echo(f"Created: {stats['created'][:19].replace('T', ' ')}")
    if stats["updated"]:
        click.echo(f"Updated: {stats['updated'][:19].replace('T', ' ')}")
    click.echo()
    click.echo("Statistics:")
    click.echo(f"  Searches: {stats['total_searches']}")
    click.echo(f"  Valid articles: {stats['total_valid']}")
    click.echo(f"  Incomplete articles: {stats['total_incomplete']}")
    click.echo(f"  Unique DOIs: {stats['unique_dois']}")
    click.echo(f"  Duplicates skipped: {stats['duplicates_skipped']}")

    # Show recent searches
    searches = ws.get_searches()
    if searches:
        click.echo()
        click.echo("Recent searches:")
        for search in searches[:5]:
            timestamp = search.timestamp[:19].replace("T", " ")
            fetched = search.statistics.get("fetched", "?")
            cmd = search.command
            if len(cmd) > 50:
                cmd = cmd[:47] + "..."
            click.echo(f"  {search.id} ({timestamp}): {fetched} articles")
            click.echo(f"    {cmd}")


@workspace.command(name="build")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--tarball",
    "tarball_name",
    default=None,
    help="Output tarball filename (default: workspace_corpus.tar.gz)",
)
@click.option(
    "--out",
    type=click.Path(),
    help="Output directory for tarball (default: workspace directory)",
)
@click.option(
    "--include-incomplete",
    is_flag=True,
    help="Include incomplete files in tarball",
)
@click.option(
    "--compression",
    type=click.Choice(["gz", "bz2", "none"]),
    default="gz",
    help="Compression type (default: gz)",
)
def workspace_build(
    path: str,
    tarball_name: str | None,
    out: str | None,
    include_incomplete: bool,
    compression: str,
) -> None:
    """Build tarball from workspace contents.

    Creates a tarball containing all JATS XML files from the workspace,
    with provenance metadata embedded.

    \b
    Examples:
        text-fetch workspace build ./my-corpus
        text-fetch workspace build ./my-corpus --tarball corpus.tar.gz
        text-fetch workspace build ./my-corpus --out ./final \\
            --include-incomplete
    """
    from ..common import build_provenance, embed_provenance, staged_tarball
    from ..workspace import Workspace, WorkspaceError

    try:
        ws = Workspace.load(path)
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e

    # Determine output path
    output_dir = Path(out) if out else ws.path
    default_name = f"{ws.manifest.name}_corpus.tar.gz"
    tarball_path = output_dir / (tarball_name or default_name)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"Building tarball from workspace: {ws.path}")

    # Embed provenance
    workspace_stats = ws.get_statistics()
    provenance = build_provenance(
        stats=workspace_stats,
        command=f"text-fetch workspace build {path}",
        sources_queried=None,
    )

    # Build config summary from all searches
    search_records = ws.get_searches()
    search_config = {
        "workspace": ws.manifest.name,
        "searches": len(search_records),
        "search_ids": [s.id for s in search_records],
    }

    try:
        with staged_tarball(tarball_path) as staged:
            stats = ws.build_tarball(
                output_path=staged,
                include_incomplete=include_incomplete,
                compression=compression,
                publish_path=tarball_path,
            )
            embed_provenance(staged, search_config, provenance)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Created tarball: {tarball_path}")
    click.echo(f"  Files included: {stats['files_included']}")
    click.echo(f"  Valid: {stats['valid_count']}")
    click.echo(f"  Incomplete: {stats['incomplete_count']}")
    click.echo(f"  Size: {tarball_path.stat().st_size:,} bytes")


@workspace.command(name="list-searches")
@click.argument("path", type=click.Path(exists=True))
def workspace_list_searches(path: str) -> None:
    """List all searches recorded in workspace.

    \b
    Examples:
        text-fetch workspace list-searches ./my-corpus
    """
    from ..workspace import Workspace, WorkspaceError

    try:
        ws = Workspace.load(path)
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e

    searches = ws.get_searches()

    if not searches:
        click.echo("No searches recorded in this workspace.")
        return

    # Header
    click.echo(f"{'ID':<12} {'Timestamp':<20} {'Articles':>10}  Command")
    click.echo("-" * 80)

    for search in searches:
        timestamp = search.timestamp[:19].replace("T", " ")
        fetched = search.statistics.get("fetched", 0)
        valid = search.statistics.get("valid", 0)
        cmd = search.command
        if len(cmd) > 40:
            cmd = cmd[:37] + "..."
        click.echo(f"{search.id:<12} {timestamp:<20} {fetched:>5}/{valid:<4} {cmd}")


@workspace.command(name="update")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--source",
    type=click.Choice(["europepmc", "biorxiv", "medrxiv", "arxiv", "chemrxiv", "pmc"]),
    help="Only update specific source (default: all sources)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be fetched without downloading",
)
@click.option("--grobid-url", help="GROBID service URL (for arxiv, chemrxiv)")
@click.option(
    "--email",
    envvar="NCBI_EMAIL",
    help="NCBI email (required for pmc and europepmc)",
)
@click.option(
    "--api-key",
    envvar="NCBI_API_KEY",
    help="NCBI API key",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def workspace_update_cmd(
    ctx: click.Context,
    path: str,
    source: str | None,
    dry_run: bool,
    grobid_url: str | None,
    email: str | None,
    api_key: str | None,
    verbose: bool,
) -> None:
    """Re-run workspace searches to fetch new papers.

    For each source, re-runs its most recent search, by `text-fetch fetch`
    or the source's own command, with --update: Europe PMC fetches the
    papers whose full text it received since the source's last complete
    fetch, the preprint servers the papers posted since then, and PMC
    repeats the whole search and skips the papers already in the workspace.
    A source with no complete fetch, such as after `workspace clear`, gets
    its whole search again. Fails if any source fails or if no source is
    updated.

    \b
    Examples:
        # Update all sources
        text-fetch workspace update ./my-corpus

        # Update specific source
        text-fetch workspace update ./my-corpus --source europepmc

        # Show what would be fetched
        text-fetch workspace update ./my-corpus --dry-run
    """
    import contextlib
    import logging

    from ..workspace import Workspace, WorkspaceError

    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    try:
        ws = Workspace.load(path)
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e

    config = ctx.obj["config"]

    # Resolve settings
    resolved_grobid = get_grobid_url(cli_value=grobid_url, config=config)

    resolved_email = None
    with contextlib.suppress(ValueError):
        resolved_email = get_ncbi_email(cli_value=email, config=config)

    resolved_api_key = get_ncbi_api_key(cli_value=api_key, config=config)

    click.echo(f"Workspace: {ws.manifest.name}")
    click.echo(f"Path: {ws.path}")

    # The sources searched or fetched before
    source_records = ws.manifest.source_records
    searches = ws.get_searches()
    sources_to_update = [source] if source else _known_sources(ws, searches)

    if not sources_to_update:
        click.echo("\nNo searches recorded. Nothing to update.")
        click.echo("Run a fetch command with --workspace first.")
        ctx.exit(1)

    click.echo(f"\nSources to update: {', '.join(sources_to_update)}")

    if dry_run:
        click.echo("\n[DRY RUN] Would check for updates from:")
        for src in sources_to_update:
            record = source_records.get(src)
            if not _last_search(searches, src):
                click.echo(f"  {src}: no repeatable search recorded (skipped)")
            elif record and record.last_fetch:
                click.echo(f"  {src}: {_update_scope(src, record.last_fetch[:10])}")
            else:
                click.echo(f"  {src}: no complete fetch (whole search)")
        click.echo("\nRun without --dry-run to fetch updates.")
        return

    # Actually perform updates - per-source tracking
    update_results: dict[str, dict[str, Any]] = {}
    total_new = 0

    for src in sources_to_update:
        record = source_records.get(src)
        if record and record.last_fetch:
            scope = _update_scope(src, record.last_fetch[:10])
            click.echo(f"\n{src}: Checking for {scope}...")
        else:
            click.echo(f"\n{src}: No complete fetch recorded, repeating the search")

        # The most recent search for this source
        search_config = _last_search(searches, src)
        if not search_config:
            click.echo("  No repeatable search recorded, skipping")
            update_results[src] = {"status": "skipped", "reason": "no search config"}
            continue

        try:
            stats = _run_source_update(
                src=src,
                search_config=search_config,
                workspace=ws,
                grobid_url=resolved_grobid,
                email=resolved_email,
                api_key=resolved_api_key,
                verbose=verbose,
            )
            error = stats.get("search_error") or stats.get("error")
            if error:
                raise RuntimeError(error)

            new_papers = stats.get("fetched", 0) + stats.get("converted", 0)
            total_new += new_papers
            update_results[src] = {
                "status": "success",
                "fetched": new_papers,
                "valid": stats.get("valid", 0),
                "incomplete": stats.get("incomplete", 0),
                "errors": stats.get("errors", 0),
            }
            click.echo(f"  Fetched {new_papers} new papers")

        except Exception as e:
            click.echo(f"  Error: {e}")
            update_results[src] = {"status": "error", "error": str(e)}

    # Summary
    updated = [r for r in update_results.values() if r["status"] == "success"]
    failed = [r for r in update_results.values() if r["status"] == "error"]
    click.echo(f"\n{'=' * 50}")
    if failed:
        click.echo("A source failed.")
    elif not updated:
        click.echo("No source was updated.")
    else:
        click.echo("Update complete!")
    click.echo()
    click.echo("Per-source results:")
    for src, result in update_results.items():
        if result.get("status") == "success":
            fetched = result.get("fetched", 0)
            valid = result.get("valid", 0)
            click.echo(f"  {src}: {fetched} new ({valid} valid)")
        elif result.get("status") == "skipped":
            click.echo(f"  {src}: skipped - {result.get('reason')}")
        else:
            click.echo(f"  {src}: error - {result.get('error')}")
    click.echo()
    click.echo(f"Sources updated: {len(updated)} of {len(update_results)}")
    click.echo(f"Total new papers: {total_new}")
    if failed or not updated:
        ctx.exit(1)


def _update_scope(src: str, date: str) -> str:
    """Describe the papers an update of the source looks for."""
    if src == "pmc":
        return "papers not yet in the workspace"
    if src == "europepmc":
        return f"papers with full text since {date}"
    return f"papers posted since {date}"


def _known_sources(ws: Any, searches: list[SearchRecord]) -> list[str]:
    """Sources with an update date or a recorded search, in that order."""
    sources = list(ws.manifest.source_records)
    for search in searches:
        config = search.config
        if not _repeatable(config):
            continue
        if config.get("source") == "unified":
            sources += config.get("sources") or ["pmc"]
        elif config.get("source") in _UPDATABLE:
            sources.append(config["source"])
    return list(dict.fromkeys(sources))


_UPDATABLE = ("europepmc", "biorxiv", "medrxiv", "arxiv", "chemrxiv", "pmc")

# Fields of a source's search record that list papers by ID. A fetch of a
# list isn't a search, so it can't be repeated to find new papers.
_ID_LISTS = {
    "europepmc": "pmcids",
    "biorxiv": "dois",
    "medrxiv": "dois",
    "chemrxiv": "item_ids",
}


def _last_search(searches: list[SearchRecord], src: str) -> dict[str, Any] | None:
    """The config of the most recent search that fetched from a source.

    Searches by `text-fetch fetch` cover each of their sources; fetches of
    a list of IDs are passed over.
    """
    for search in searches:  # newest first
        config = search.config
        if not _repeatable(config):
            continue
        if config.get("source") == "unified":
            if src in (config.get("sources") or ["pmc"]):
                return config
        elif config.get("source") == src:
            return config
    return None


def _repeatable(config: dict[str, Any]) -> bool:
    """Whether a search record holds a search that can be repeated.

    A fetch of a list of IDs isn't a search. A `text-fetch fetch` record
    written by an older version names only the config file, and one made
    with --from-tarball names none.
    """
    if config.get("source") == "unified":
        return "search_config" in config or bool(config.get("config_file"))
    return not config.get(_ID_LISTS.get(config.get("source", ""), ""))


def _recorded_search_config(record: dict[str, Any]) -> SearchConfig | None:
    """The search config a search record holds or names, or None.

    Records hold the search itself; older ones name the config file, as it
    was typed.
    """
    from ..query import SearchConfig, SearchConfigError

    try:
        if "search_config" in record:
            return SearchConfig.from_dict(record["search_config"])
        if record.get("config_file"):
            return SearchConfig.from_json(record["config_file"])
    except SearchConfigError as e:
        raise ValueError(f"Can't repeat the search: {e}") from e
    return None


def _run_unified_update(
    src: str,
    search_config: dict[str, Any],
    workspace: Any,
    grobid_url: str | None,
    email: str | None,
    api_key: str | None,
    verbose: bool,
) -> dict[str, Any]:
    """Repeat one source of a `text-fetch fetch` search with --update."""
    from ..fetch import unified_fetch

    config = _recorded_search_config(search_config)
    if config is None:  # _last_search passes over such records
        raise ValueError("Can't repeat the search: no config file recorded")
    config.sources = [src]

    stats = unified_fetch(
        config=config,
        workspace=workspace,
        email=email,
        api_key=api_key,
        grobid_url=grobid_url,
        verbose=verbose,
        update=True,
    )
    source_stats: dict[str, Any] = stats["per_source"][src]
    return source_stats


def _run_source_update(
    src: str,
    search_config: dict[str, Any],
    workspace: Any,
    grobid_url: str | None,
    email: str | None,
    api_key: str | None,
    verbose: bool,
) -> dict[str, Any]:
    """Run update for a specific source."""
    if search_config.get("source") == "unified":
        return _run_unified_update(
            src=src,
            search_config=search_config,
            workspace=workspace,
            grobid_url=grobid_url,
            email=email,
            api_key=api_key,
            verbose=verbose,
        )

    if src == "europepmc":
        from ..europepmc import fetch_europepmc

        # Full text is downloaded from NCBI
        if not email:
            raise ValueError("NCBI email required for Europe PMC update")

        # The expansion isn't repeated here. The update date stays, so a
        # later `europepmc fetch --expand --update` expands the new seeds.
        expanded = bool(
            search_config.get("expand_references")
            or search_config.get("expand_citations")
        )
        if expanded:
            click.echo(
                "  Citation expansion isn't repeated; the update date stays. "
                "Run `text-fetch europepmc fetch --expand --update` to expand."
            )

        return fetch_europepmc(
            query=search_config.get("query"),
            author=search_config.get("author"),
            keywords=search_config.get("keywords"),
            date_from=search_config.get("date_from"),
            date_to=search_config.get("date_to"),
            output_dir=str(workspace.path),
            workspace=workspace,
            max_results=search_config.get("max_results", 100),
            open_access_only=search_config.get("open_access_only", True),
            verbose=verbose,
            update=True,
            email=email,
            api_key=api_key,
            set_update_date=not expanded,
        )

    elif src == "biorxiv":
        from ..biorxiv import fetch_biorxiv

        return fetch_biorxiv(
            start_date=search_config.get("start_date"),
            end_date=search_config.get("end_date"),
            days=search_config.get("days"),
            category=search_config.get("category"),
            dois=search_config.get("dois"),
            output_dir=str(workspace.path),
            workspace=workspace,
            grobid_url=grobid_url,
            max_results=search_config.get("max_results", 100),
            verbose=verbose,
            update=True,
        )

    elif src == "medrxiv":
        from ..biorxiv import fetch_medrxiv

        return fetch_medrxiv(
            start_date=search_config.get("start_date"),
            end_date=search_config.get("end_date"),
            days=search_config.get("days"),
            category=search_config.get("category"),
            dois=search_config.get("dois"),
            output_dir=str(workspace.path),
            workspace=workspace,
            grobid_url=grobid_url,
            max_results=search_config.get("max_results", 100),
            verbose=verbose,
            update=True,
        )

    elif src == "arxiv":
        from ..arxiv import fetch_arxiv
        from ..query import SearchConfig

        if not grobid_url:
            raise ValueError("GROBID URL required for arXiv update")

        # As `text-fetch arxiv fetch` ran it: a config file, then
        # categories, then a query
        arxiv_config = _recorded_search_config(search_config)
        categories = search_config.get("categories")
        if arxiv_config is None and categories:
            arxiv_config = SearchConfig(arxiv_categories=list(categories))

        return fetch_arxiv(
            config=arxiv_config,
            query=search_config.get("query"),
            output_dir=str(workspace.path),
            workspace=workspace,
            grobid_url=grobid_url,
            max_results=search_config.get("max_results", 100),
            verbose=verbose,
            update=True,
        )

    elif src == "chemrxiv":
        from ..chemrxiv import fetch_chemrxiv

        if not grobid_url:
            raise ValueError("GROBID URL required for ChemRxiv update")

        return fetch_chemrxiv(
            term=search_config.get("term"),
            category_ids=search_config.get("category_ids"),
            date_from=search_config.get("date_from"),
            date_to=search_config.get("date_to"),
            output_dir=str(workspace.path),
            workspace=workspace,
            grobid_url=grobid_url,
            max_results=search_config.get("max_results", 100),
            verbose=verbose,
            update=True,
        )

    elif src == "pmc":
        from ..pmc import fetch_pmc

        if not email:
            raise ValueError("NCBI email required for PMC update")

        # As `text-fetch pmc fetch` ran it: a config file, then a query
        pmc_config = _recorded_search_config(search_config)

        return fetch_pmc(
            config=pmc_config,
            query=search_config.get("query"),
            email=email,
            api_key=api_key,
            output_dir=str(workspace.path),
            workspace=workspace,
            verbose=verbose,
            update=True,
        )

    else:
        raise ValueError(f"Unknown source: {src}")


@workspace.command(name="clear")
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--keep-history",
    is_flag=True,
    help="Keep search history but clear files",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Skip confirmation prompt",
)
def workspace_clear(path: str, keep_history: bool, force: bool) -> None:
    """Clear workspace contents.

    Removes all JATS files and resets the DOI index. Also forgets each
    source's last fetch date and any unfinished fetch (its checkpoints and
    expansion plan), so a later --update or --resume fetches everything
    again. Optionally keeps search history with --keep-history.

    \b
    Examples:
        text-fetch workspace clear ./my-corpus --keep-history
        text-fetch workspace clear ./my-corpus --force
    """
    from ..workspace import Workspace, WorkspaceError

    try:
        ws = Workspace.load(path)
    except WorkspaceError as e:
        raise click.ClickException(str(e)) from e

    stats = ws.get_statistics()

    if not force:
        click.echo(f"Workspace: {stats['name']}")
        click.echo(f"  Valid articles: {stats['total_valid']}")
        click.echo(f"  Incomplete articles: {stats['total_incomplete']}")
        click.echo(f"  Searches: {stats['total_searches']}")
        if keep_history:
            click.echo("\nThis will clear all files but keep search history.")
        else:
            msg = "\nThis will clear ALL contents including search history."
            click.echo(msg)

        if not click.confirm("Proceed?"):
            click.echo("Aborted.")
            return

    ws.clear(keep_history=keep_history)

    click.echo(f"Cleared workspace: {ws.path}")
    if keep_history:
        click.echo("  Search history preserved.")
    else:
        click.echo("  All contents removed.")
