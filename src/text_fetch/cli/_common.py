"""Shared utilities for CLI commands."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..common import (
    build_provenance,
    create_jats_tarball,
    embed_provenance,
    existing_archive_articles,
    remove_verified_articles,
    staged_tarball,
    verify_tarball_articles,
)

if TYPE_CHECKING:
    from ..query import DateRange
    from ..workspace import Workspace

# How to supply an NCBI email, for "email required" errors
NCBI_EMAIL_HINT = (
    "Set it with --email, the NCBI_EMAIL environment variable, "
    "or ncbi.email in text-fetch.toml."
)

# A dry run's previews count the whole search, not just what --update adds
UPDATE_NOTE = (
    "With --update, only papers new since the last fetch are downloaded; "
    "the counts are for the whole search."
)


def search_dates(
    start: str | None, end: str | None, original: DateRange | None = None
) -> DateRange | None:
    """Override the specified config bounds with inclusive CLI dates."""
    from ..query import DateRange

    if start is None and end is None:
        return original
    bounds = original.to_dict() if original else {}
    for name, value in (("start", start), ("end", end)):
        if value is not None:
            if "/" in value or not value:
                raise click.UsageError(f"Invalid {name} date (expected YYYY-MM-DD)")
            bounds[name] = value.replace("-", "/")
    result = DateRange(**bounds)
    if errors := result.validate():
        raise click.UsageError(", ".join(errors).replace("YYYY/MM/DD", "YYYY-MM-DD"))
    return result


def handle_tarball_creation(
    output_dir: str,
    tarball: bool,
    tarball_name: str | None,
    stats: dict[str, Any],
    search_config_dict: dict[str, Any] | None,
    command: str,
    source: str,
    verbose: bool = False,
    cleanup_sources: list[str] | None = None,
) -> dict[str, Any] | None:
    """Handle tarball creation after a fetch completes.

    Args:
        output_dir: Output directory path.
        tarball: Whether to create tarball.
        tarball_name: Custom tarball name or None for default.
        stats: Fetch statistics dict.
        search_config_dict: Search config as dict (for embedding).
        command: Original command line.
        source: Source name (pmc, europepmc, etc).
        verbose: Whether to show verbose output.
        cleanup_sources: For --tarball-only, source folders eligible for XML removal.

    Returns:
        The archive's path, number of files and size, and the number of raw
        XML files removed (None if none were to be removed), or None
        without ``tarball``.
    """
    if not tarball:
        return None

    out_path = Path(output_dir).resolve()
    default_name = f"{source}_corpus.tar.gz" if source else "corpus.tar.gz"
    tarball_path = out_path / (tarball_name or default_name)

    if verbose:
        click.echo(f"Creating tarball: {tarball_path}")

    source_dirs = [out_path / name for name in cleanup_sources or ()]
    # Checkpoints skip XML already fetched. Leave those files available for --resume.
    keep_raw = (
        stats.get("total_errors")
        or any(
            s.get("error") or s.get("search_error")
            for s in stats.get("per_source", {}).values()
        )
        or any(
            any((source / ".text-fetch").glob("checkpoint-*.json"))
            for source in source_dirs
        )
    )
    verified = {}
    try:
        with staged_tarball(tarball_path) as staged:
            previous_articles = existing_archive_articles(tarball_path)
            tarball_stats = create_jats_tarball(
                out_path,
                staged,
                include_incomplete=cleanup_sources is not None,
                publish_path=tarball_path,
            )
            if not tarball_stats["files_included"] and tarball_path.exists():
                raise ValueError(
                    f"No XML files to archive. Kept the existing output at {tarball_path}"
                )
            provenance = build_provenance(
                stats=tarball_stats,
                command=command,
                sources_queried=[source] if source else None,
            )
            embed_provenance(staged, search_config_dict, provenance)
            if cleanup_sources is not None or previous_articles:
                verified = verify_tarball_articles(
                    staged,
                    out_path,
                    source_dirs,
                    tarball_stats["files_included"],
                    previous_articles,
                )
    except Exception as exc:
        raise click.ClickException(f"Failed to create tarball: {exc}") from exc

    size = tarball_path.stat().st_size
    click.echo(f"Created tarball: {tarball_path}")
    click.echo(f"  Files included: {tarball_stats['files_included']}")
    click.echo(f"  Size: {size:,} bytes")
    created: dict[str, Any] = {
        "path": str(tarball_path),
        "files_included": tarball_stats["files_included"],
        "size_bytes": size,
        "raw_removed": None,
    }
    if cleanup_sources is not None:
        if keep_raw:
            click.echo("Keeping raw output because the fetch was incomplete.")
        else:
            try:
                removed = remove_verified_articles(verified, out_path, source_dirs)
            except OSError as exc:
                raise click.ClickException(
                    f"Created the archive, but could not finish XML cleanup: {exc}"
                ) from exc
            click.echo(f"Removed {removed} archived XML files")
            created["raw_removed"] = removed
    return created


# Stats a fetch result reports for every source, with 0 when missing
_COUNTS = ("fetched", "valid", "incomplete", "skipped", "duplicates_skipped", "errors")


def scalar_details(stats: dict[str, Any]) -> dict[str, Any]:
    """The plain values of a stats dict, without lists and nested dicts.

    Keeps a JSON result small: a fetch's stats may list every DOI.
    """
    return {
        key: value
        for key, value in stats.items()
        if value is None or isinstance(value, str | int | float | bool)
    }


def orcid_option(function: Callable) -> Callable:
    """Accept the standard iD and URL forms on each supported search command."""
    from ..authors import normalize_orcid

    def validate(
        ctx: click.Context, param: click.Parameter, value: str | None
    ) -> str | None:
        try:
            return normalize_orcid(value) if value is not None else None
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc

    decorated: Callable = click.option(
        "--orcid", callback=validate, help="Search by the author's ORCID iD."
    )(function)
    return decorated


def source_result(
    source: str, stats: dict[str, Any], max_results: int | None
) -> dict[str, Any]:
    """One source's part of a fetch command's JSON result.

    ``selected`` is how many papers the search returned; ``matched`` is
    how many the source said match, where the source reports it. Without
    ``matched``, ``truncated`` says whether the search reached its cap, so
    matches may have been left out.
    """
    error = stats.get("search_error") or stats.get("error")
    selected = stats.get(
        "ids_selected", stats.get("pmids_found", stats.get("articles_found"))
    )
    matched = stats.get("ids_matched", stats.get("pmids_matched"))
    cap = max_results or None
    if matched is not None and selected is not None:
        truncated = selected < matched
    else:
        truncated = bool(cap and selected is not None and selected >= cap)
    result: dict[str, Any] = {
        "source": source,
        "ok": not error,
        "error": error,
        "matched": matched,
        "selected": selected,
        "max_results": cap,
        "truncated": truncated,
    }
    if "author_matches" in stats:
        rows = stats["author_matches"]
        result["author_matches"] = rows
        result["selected"] = sum(row["accepted"] for row in rows)
        result["truncated"] = (
            len(rows) < matched
            if matched is not None
            else bool(cap and len(rows) >= cap)
        )
    for key in _COUNTS:
        result[key] = stats.get(key, 0)
    if "fetched" not in stats:
        result["fetched"] = stats.get("valid", 0) + stats.get("incomplete", 0)
    result["details"] = scalar_details(stats)
    return result


def expansion_summary(expansion: dict[str, Any]) -> dict[str, Any]:
    """The numbers of a citation expansion dry run, for a JSON result.

    ``papers_to_download`` counts the seeds and expanded papers that have a
    PMC ID. ``truncated`` says whether ``max_expansion`` stopped the
    expansion, and ``truncated_by_max`` how many papers it is known to have
    left out; there may be more, in lists it didn't fetch.
    """
    seeds = expansion.get("seed_stats") or {}
    config = expansion.get("expansion_config") or {}
    stats = expansion.get("expansion_stats") or {}
    lookup = expansion.get("pmcid_lookup") or {}
    seeds_downloadable = seeds.get("downloadable", 0)
    downloadable = lookup.get("downloadable", 0)
    truncated_by_max = stats.get("truncated_by_max", 0)
    truncated = bool(stats.get("max_reached")) or truncated_by_max > 0
    return {
        "expand_references": bool(config.get("expand_references")),
        "expand_citations": bool(config.get("expand_citations")),
        "depth": config.get("depth", 1),
        "max_expansion": config.get("max_expansion") or None,
        "seeds": {
            "selected": seeds.get("articles_found", 0),
            "with_pmcid": seeds.get("with_pmcid", 0),
            "downloadable": seeds_downloadable,
        },
        "references_found": stats.get("references_found", 0),
        "citations_found": stats.get("citations_found", 0),
        "unique_expanded": stats.get("total_unique", 0),
        **(
            {"type_filters_removed": stats["type_filters_removed"]}
            if stats.get("type_filters_removed")
            else {}
        ),
        "truncated_by_max": truncated_by_max,
        **(
            {
                "date_range": config["expansion_date_range"],
                "excluded_by_date": stats.get("excluded_by_date", 0),
                "unknown_publication_date": stats.get("unknown_publication_date", 0),
            }
            if "expansion_date_range" in config
            else {}
        ),
        "truncated": truncated,
        "downloadable": downloadable,
        "without_pmcid": lookup.get("without_pmcid", 0),
        "lookup_failed": stats.get("lookup_failed", 0),
        "pmid_lookup_failed": lookup.get("lookup_failed", 0),
        "papers_to_download": seeds_downloadable + downloadable,
        "plan": expansion.get("plan_saved"),
        "plan_reused": expansion.get("plan_reused"),
    }


def output_location(out: str, ws: Workspace | str | None) -> dict[str, str | None]:
    """Where a fetch command saves papers: a workspace, or its path."""
    if ws is None:
        return {"dir": str(out), "workspace": None}
    return {"dir": None, "workspace": str(ws if isinstance(ws, str) else ws.path)}


def expansion_preview(
    expansion: dict[str, Any], max_results: int | None
) -> dict[str, Any]:
    """The Europe PMC preview of an expansion dry run: seeds and expansion.

    The seeds' hit count and samples come from the plan.
    """
    from ..preview import preview_europepmc, preview_expansion_seeds

    seed_stats = expansion.get("seed_stats", {})
    preview = preview_expansion_seeds(seed_stats, max_results)
    if preview is None:
        # A plan saved by an older version: search again for the samples
        plan = expansion.get("expansion_plan")
        if seed_stats.get("query"):
            preview = preview_europepmc(seed_stats["query"], max_results=max_results)
        else:
            preview = preview_europepmc(pmcids=list(plan.seed_pmcids) if plan else [])
    if "author_matches" in seed_stats:
        rows = seed_stats["author_matches"]
        preview["author_matches"] = rows
        preview["selected"] = sum(row["accepted"] for row in rows)
    preview["expansion"] = expansion_summary(expansion)
    return preview


def preview_totals(previews: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Totals across the sources of a dry run."""
    good = [p for p in previews.values() if not p.get("error")]
    matched = [p.get("matched") for p in good]
    selected = [p.get("selected") for p in good]
    expanded = sum((p.get("expansion") or {}).get("downloadable", 0) for p in good)
    return {
        "matched": None if None in matched else sum(matched),
        "selected": None if None in selected else sum(selected),
        "expanded": expanded,
        "truncated": any(
            p.get("truncated") or (p.get("expansion") or {}).get("truncated")
            for p in good
        ),
        "failed_sources": [s for s, p in previews.items() if p.get("error")],
    }


def dry_run_result(previews: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A dry run's JSON result. It fails if any source's search failed."""
    from ._agent import failure

    result: dict[str, Any] = {
        "dry_run": True,
        "sources": previews,
        "totals": preview_totals(previews),
    }
    errors = [(s, p["error"]) for s, p in previews.items() if p.get("error")]
    if errors:
        source, error = errors[0]
        message = "; ".join(f"{s}: {e['message']}" for s, e in errors)
        result.update(failure(error["code"], f"Search failed for {message}"))
    return result


def preview_error(source: str, exc: BaseException) -> dict[str, Any]:
    """A source whose preview search failed."""
    from ._agent import to_agent_error

    error = to_agent_error(exc)
    return {
        "source": source,
        "error": {"code": error.code, "message": error.format_message()},
    }


def preview_first(
    ctx: click.Context,
    source: str,
    make_preview: Callable[[], dict[str, Any]],
    *,
    yes: bool,
    caps: dict[str, Any],
    output: dict[str, str | None],
    update: bool = False,
) -> dict[str, Any] | None:
    """The ``--dry-run`` of a one-source fetch command.

    Searches for a count and samples. In JSON mode, returns the preview as
    the command's result. Otherwise shows it and asks before fetching.

    Returns:
        None to go on and fetch, or the result to end the command with.

    Raises:
        click.ClickException: If the search failed (not in JSON mode).
    """
    from xml.etree import ElementTree

    import requests

    from ..ncbi import NCBIError
    from ._agent import command_error, confirm, is_json

    try:
        preview = make_preview()
        if update:
            preview["notes"].append(UPDATE_NOTE)
    except (
        requests.RequestException,
        NCBIError,
        ElementTree.ParseError,
        ValueError,
        OSError,
    ) as exc:
        preview = preview_error(source, exc)
    previews = {source: preview}
    if is_json(ctx):
        return {**dry_run_result(previews), "caps": caps, "output": output}
    show_previews(previews)
    if preview.get("error"):
        error = preview["error"]
        raise command_error(error["code"], f"Search failed: {error['message']}")
    if not confirm("\nContinue with fetch?", yes=yes):
        click.echo("Fetch cancelled.")
        return {"dry_run": True, "cancelled": True}
    click.echo("\nProceeding with fetch...")
    return None


def fetch_result(
    source: str,
    stats: dict[str, Any],
    caps: dict[str, Any],
    output: dict[str, str | None],
    tarball: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The JSON result of a one-source fetch command."""
    return {
        "dry_run": False,
        "sources": {source: source_result(source, stats, caps.get("max_results"))},
        "caps": caps,
        "output": output,
        "tarball": tarball,
    }


def show_previews(previews: dict[str, dict[str, Any]], samples: int = 5) -> None:
    """Print a dry run's previews for people."""
    click.echo("\n" + "=" * 60)
    click.echo("DRY-RUN PREVIEW (nothing downloaded)")
    click.echo("=" * 60)
    for source, preview in previews.items():
        error = preview.get("error")
        if error:
            click.echo(f"\n{source}: SEARCH FAILED - {error['message']}")
            continue
        matched = preview["matched"]
        matched_text = "an unknown number" if matched is None else f"{matched:,}"
        if preview["matched_is_estimate"]:
            matched_text = f"about {matched_text}"
        cap = preview["max_results"]
        cap_text = "no limit" if cap is None else f"limit {cap:,}"
        selected = preview["selected"]
        selected_text = "?" if selected is None else f"{selected:,}"
        click.echo(
            f"\n{source}: {matched_text} matched, {selected_text} selected ({cap_text})"
        )
        if preview["truncated"]:
            click.echo("  The limit leaves out matches.")
        for note in preview["notes"]:
            click.echo(f"  {note}")
        for paper in preview["samples"][:samples]:
            ids = [f"doi:{paper['doi']}"] if paper["doi"] else []
            if paper["pmcid"]:
                ids.append(paper["pmcid"])
            label = paper["title"] or paper["id"]
            click.echo(f"  - {label}" + (f" ({', '.join(ids)})" if ids else ""))
    click.echo("\n" + "=" * 60)
