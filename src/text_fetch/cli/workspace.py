"""Workspace management commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..config import get_grobid_url, get_ncbi_api_key, get_ncbi_email
from ..publication_types import TypeSelection
from ._agent import (
    agent_command,
    confirm,
    failure,
    is_json,
    offline_option,
    require_online,
)

if TYPE_CHECKING:
    from ..query import SearchConfig
    from ..workspace import SearchRecord


@click.group()
@click.pass_context
def workspace(ctx: click.Context) -> None:
    """Manage corpus workspaces for cross-search deduplication."""
    pass


@workspace.command(name="init")
@agent_command
@click.argument("path", type=click.Path())
@click.option("--name", help="Workspace name (defaults to directory name)")
def workspace_init(path: str, name: str | None) -> dict[str, Any]:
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
    return {"path": str(ws.path), "name": ws.manifest.name}


@workspace.command(name="status")
@agent_command
@click.argument("path", type=click.Path(exists=True))
def workspace_status(path: str) -> dict[str, Any]:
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
    return {**stats, "recent_searches": [_search_summary(s) for s in searches[:5]]}


def _search_summary(search: SearchRecord) -> dict[str, Any]:
    """A recorded search, for a JSON result."""
    from ._common import scalar_details

    return {
        "id": search.id,
        "timestamp": search.timestamp,
        "source": search.config.get("source"),
        "command": search.command,
        "statistics": scalar_details(search.statistics),
    }


@workspace.command(name="build")
@agent_command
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
) -> dict[str, Any]:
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
    size = tarball_path.stat().st_size
    click.echo(f"  Size: {size:,} bytes")
    return {
        "tarball": str(tarball_path),
        "files_included": stats["files_included"],
        "valid": stats["valid_count"],
        "incomplete": stats["incomplete_count"],
        "size_bytes": size,
    }


@workspace.command(name="list-searches")
@agent_command
@click.argument("path", type=click.Path(exists=True))
def workspace_list_searches(path: str) -> dict[str, Any]:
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

    result = {"searches": [_search_summary(s) for s in searches]}
    if not searches:
        click.echo("No searches recorded in this workspace.")
        return result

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
    return result


@workspace.command(name="update")
@agent_command
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--source",
    type=click.Choice(
        ["europepmc", "biorxiv", "medrxiv", "arxiv", "chemrxiv", "osti", "pmc"]
    ),
    help="Only update specific source (default: all sources)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="List the searches that would be repeated, without searching or downloading",
)
@click.option("--grobid-url", help="GROBID service URL (for arxiv, chemrxiv, osti)")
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
@offline_option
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
    offline: bool,
    verbose: bool,
) -> dict[str, Any] | None:
    """Re-run workspace searches to fetch new papers.

    Replay each distinct recorded search. Europe PMC and preprint sources
    overlap the last complete search by seven days for late indexing. PMC
    repeats the whole search and skips papers already in the workspace.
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

    # A dry run only reads the workspace
    if not dry_run:
        require_online(offline)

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
    searches = ws.get_searches()
    sources_to_update = [source] if source else _known_sources(ws, searches)

    if not sources_to_update:
        click.echo("\nNo searches recorded. Nothing to update.")
        click.echo("Run a fetch command with --workspace first.")
        message = "No searches recorded; run a fetch command with --workspace first"
        if is_json(ctx):
            return {"dry_run": dry_run, "sources": {}, **failure("error", message)}
        ctx.exit(1)

    click.echo(f"\nSources to update: {', '.join(sources_to_update)}")

    if dry_run:
        click.echo("\n[DRY RUN] Would repeat these workspace searches:")
    update_results: dict[str, dict[str, Any]] = {}
    planned: dict[str, list[dict[str, Any]]] = {}
    total_new = 0
    for src in sources_to_update:
        recorded = _searches_for_source(searches, src)
        if not recorded:
            click.echo(f"  {src}: no repeatable search recorded (skipped)")
            update_results[src] = {"status": "skipped", "reason": "no search config"}
            continue

        planned[src] = [_search_summary(search) for search in recorded]
        result: dict[str, Any] = {"status": "success", "fetched": 0, "valid": 0}
        failures = []
        for search in recorded:
            click.echo(f"  {src}: {search.id}")
            if dry_run:
                continue
            try:
                stats = _run_source_update(
                    src=src,
                    search_config=search.config,
                    workspace=ws,
                    grobid_url=resolved_grobid,
                    email=resolved_email,
                    api_key=resolved_api_key,
                    verbose=verbose,
                )
                fetched = stats.get(
                    "fetched", stats.get("valid", 0) + stats.get("incomplete", 0)
                )
                result["fetched"] += fetched
                result["valid"] += stats.get("valid", 0)
                total_new += fetched
                error = stats.get("search_error") or stats.get("error")
                if error or stats.get("errors"):
                    raise RuntimeError(error or f"{stats['errors']} article errors")
            except Exception as exc:
                failures.append(f"{search.id}: {exc}")
                click.echo(f"  Error: {exc}")
        if failures:
            result.update(status="error", error=", ".join(failures))
        update_results[src] = result

    if dry_run:
        click.echo("\nRun without --dry-run to fetch updates.")
        return {
            "dry_run": True,
            "sources": {
                src: {"searches": planned.get(src, []), **update_results.get(src, {})}
                for src in sources_to_update
            },
        }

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
    summary = {
        "dry_run": False,
        "sources": update_results,
        "updated": len(updated),
        "total_new": total_new,
    }
    if failed or not updated:
        if is_json(ctx):
            message = "A source failed" if failed else "No source was updated"
            return {**summary, **failure("error", message)}
        ctx.exit(1)
    return summary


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


_UPDATABLE = ("europepmc", "biorxiv", "medrxiv", "arxiv", "chemrxiv", "osti", "pmc")

# Fields of a source's search record that list papers by ID. A fetch of a
# list isn't a search, so it can't be repeated to find new papers.
_ID_LISTS = {
    "europepmc": "pmcids",
    "biorxiv": "dois",
    "medrxiv": "dois",
    "chemrxiv": "item_ids",
    "osti": "osti_ids",
}


def _searches_for_source(searches: list[SearchRecord], src: str) -> list[SearchRecord]:
    """Return the newest record of each distinct, repeatable search."""
    from ..checkpoint import compute_config_hash

    seen = set()
    records = []
    for search in searches:
        config = search.config
        sources = (
            (config.get("sources") or ["pmc"])
            if config.get("source") == "unified"
            else [config.get("source")]
        )
        if src not in sources or not _repeatable(config):
            continue
        identity = dict(config)
        if "search_config" in identity:
            identity.pop("config_file", None)
        identity.pop("sources", None)
        key = compute_config_hash(identity)
        if key not in seen:
            seen.add(key)
            records.append(search)
    return records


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
    if config is None:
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

        expanded = bool(
            search_config.get("expand_references")
            or search_config.get("expand_citations")
        )
        if expanded:
            from ..europepmc import EuropePMCClient
            from ..fetch import _expansion_source_stats, _handle_europepmc_expansion
            from ..query import SearchConfig

            query = search_config.get("query") or EuropePMCClient.build_query(
                author=search_config.get("author"),
                keywords=search_config.get("keywords"),
                date_from=search_config.get("date_from"),
                date_to=search_config.get("date_to"),
                open_access_only=search_config.get("open_access_only", True),
            )
            result = _handle_europepmc_expansion(
                config=SearchConfig.from_dict(
                    {
                        "max_results_per_source": search_config.get("max_results") or 0,
                        **TypeSelection.from_dict(search_config).to_dict(),
                        "expansion_date_range": search_config.get(
                            "expansion_date_range"
                        ),
                    }
                ),
                output_dir=workspace.path,
                plan_dir=workspace.path,
                workspace=workspace,
                email=email,
                api_key=api_key,
                verbose=verbose,
                progress_callback=None,
                expand_references=bool(search_config.get("expand_references")),
                expand_citations=bool(search_config.get("expand_citations")),
                expansion_depth=search_config.get("expansion_depth", 1),
                max_expansion=search_config.get("max_expansion") or None,
                dry_run=False,
                update=True,
                seed_query=query,
            )
            return _expansion_source_stats(result)

        return fetch_europepmc(
            types=TypeSelection.from_dict(search_config),
            query=search_config.get("query"),
            author=search_config.get("author"),
            keywords=search_config.get("keywords"),
            date_from=search_config.get("date_from"),
            date_to=search_config.get("date_to"),
            output_dir=str(workspace.path),
            workspace=workspace,
            max_results=search_config.get("max_results"),
            open_access_only=search_config.get("open_access_only", True),
            verbose=verbose,
            update=True,
            email=email,
            api_key=api_key,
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

    elif src == "osti":
        from ..osti import fetch_osti

        if not grobid_url:
            raise ValueError("GROBID URL required for OSTI update")

        return fetch_osti(
            query=search_config.get("query"),
            keep_pdfs=search_config.get("keep_pdfs", False),
            author=search_config.get("author"),
            product_types=search_config.get("product_types"),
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
            types=pmc_config.type_selection
            if pmc_config
            else TypeSelection.from_dict(search_config),
            query=search_config.get("query"),
            email=email,
            api_key=api_key,
            output_dir=str(workspace.path),
            workspace=workspace,
            verbose=verbose,
            update=True,
            max_results=search_config.get("max_results"),
        )

    else:
        raise ValueError(f"Unknown source: {src}")


@workspace.command(name="clear")
@agent_command
@click.argument("path", type=click.Path(exists=True))
@click.option(
    "--keep-history",
    is_flag=True,
    help="Keep search history but clear files",
)
@click.option(
    "--force",
    "-f",
    "--yes",
    "-y",
    "force",
    is_flag=True,
    help="Don't ask before clearing",
)
def workspace_clear(path: str, keep_history: bool, force: bool) -> dict[str, Any]:
    """Clear workspace contents.

    Removes all JATS files and retained OSTI originals, and resets the DOI index. Also forgets each
    source's last fetch date and any unfinished fetch (its checkpoints and
    expansion plan), so a later --update or --resume fetches everything
    again. Optionally keeps search history with --keep-history.

    \b
    Examples:
        text-fetch workspace clear ./my-corpus --keep-history
        text-fetch workspace clear ./my-corpus --yes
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

    # The listing above explains the prompt; JSON mode names the workspace
    question = f"Clear workspace {ws.path}?" if is_json() else "Proceed?"
    if not confirm(question, yes=force):
        click.echo("Aborted.")
        return {"path": str(ws.path), "cleared": False}

    ws.clear(keep_history=keep_history)

    click.echo(f"Cleared workspace: {ws.path}")
    if keep_history:
        click.echo("  Search history preserved.")
    else:
        click.echo("  All contents removed.")
    return {"path": str(ws.path), "cleared": True, "keep_history": keep_history}
