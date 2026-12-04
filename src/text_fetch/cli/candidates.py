"""Candidate export, offline ranking and selected downloads for the unified CLI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ..config import get_grobid_url, get_ncbi_api_key, get_ncbi_email
from ._agent import failure, is_json
from ._common import (
    NCBI_EMAIL_HINT,
    handle_tarball_creation,
    output_location,
    source_result,
)

if TYPE_CHECKING:
    from ..candidates import Candidate
    from ..query import SearchConfig


def export_candidates(
    path: Path,
    rows: list[Candidate],
    topic: str | None,
    by_seed_links: bool,
    config: SearchConfig | None = None,
) -> dict[str, Any]:
    """Rank and save an inspected list without downloading papers."""
    from ..candidates import apply_budgets, rank_candidates, write_candidates

    if topic is not None:
        rank_candidates(rows, topic)
    if by_seed_links:
        for row in rows:
            row.score, row.model = float(row.seed_links), "direct-seed-links"
            row.model_revision = None
        rows.sort(key=lambda row: row.seed_links, reverse=True)
    if config is not None:
        if config.prefer_types:
            from ..publication_types import normalized_type

            preferred = set(config.type_selection.prefer)
            rows.sort(
                key=lambda row: not preferred.intersection(
                    normalized_type(t) for t in row.publication_types
                )
            )
        apply_budgets(rows, config)
    write_candidates(path, rows)
    click.echo(f"Wrote {len(rows)} candidates to {path}")
    return {
        "dry_run": True,
        "candidates": str(path),
        "count": len(rows),
        "selected": sum(r.selected for r in rows),
    }


def from_candidates_file(
    ctx: click.Context,
    path: Path,
    export: Path | None,
    dry_run: bool,
    topic: str | None,
    by_seed_links: bool,
    out: Path,
    workspace: str | None,
    email: str | None,
    api_key: str | None,
    grobid_url: str | None,
    resume: bool,
    tarball: bool,
    tarball_only: bool,
    tarball_name: str | None,
    verbose: bool,
) -> dict[str, Any]:
    """Preview a saved list offline or fetch its exact identifiers."""
    from ..candidates import fetch_selection, read_candidates, selected_ids
    from ..workspace import Workspace

    try:
        rows, digest = read_candidates(path)
        if export is not None:
            return export_candidates(export, rows, topic, by_seed_links)
        groups = selected_ids(rows, workspace=workspace is not None)
    except (OSError, ValueError) as exc:
        raise click.UsageError(str(exc)) from exc
    provenance = {
        "from_candidates": str(path.resolve()),
        "sha256": digest,
        "ids": groups,
    }
    if dry_run:
        count = sum(map(len, groups.values()))
        click.echo(f"Selected {count} papers from {path}")
        return {"dry_run": True, "selection": provenance, "count": count}
    config = ctx.obj["config"]
    if {"pmc", "europepmc"}.intersection(groups):
        try:
            email = get_ncbi_email(cli_value=email, config=config)
        except ValueError as exc:
            raise click.UsageError(NCBI_EMAIL_HINT) from exc
    ws = Workspace.load_or_init(Path(workspace)) if workspace else None
    result = fetch_selection(
        groups,
        out,
        ws,
        email,
        get_ncbi_api_key(cli_value=api_key, config=config),
        get_grobid_url(cli_value=grobid_url, config=config),
        resume,
    )
    sources = {
        s: source_result(s, stats, len(groups[s])) for s, stats in result.items()
    }
    for source, summary in sources.items():
        summary.update(
            matched=len(groups[source]), selected=len(groups[source]), truncated=False
        )
    totals = {
        k: sum(r[k] for r in sources.values())
        for k in ("fetched", "valid", "incomplete", "errors", "duplicates_skipped")
    }
    if ws:
        ws.record_search(
            {"source": "candidates", **provenance},
            f"text-fetch fetch --from-candidates {path}",
            totals,
        )
    report: dict[str, Any] = {
        "dry_run": False,
        "selection": provenance,
        "sources": sources,
        "totals": totals,
        "output": output_location(str(out), ws),
        "tarball": None,
    }
    failed = [
        s
        for s, stats in result.items()
        if any(stats.get(k) for k in ("errors", "missing", "unfinished", "unavailable"))
    ]
    click.echo(f"Fetched {totals['fetched']} papers from {path}")
    if failed:
        message = "Could not fetch the complete selection for " + ", ".join(failed)
        if is_json(ctx):
            return {**report, **failure("error", message)}
        raise click.ClickException(message)
    if (tarball or tarball_only) and not ws:
        report["tarball"] = handle_tarball_creation(
            output_dir=str(out),
            tarball=True,
            tarball_name=tarball_name,
            stats=totals,
            search_config_dict=provenance,
            command=f"text-fetch fetch --from-candidates {path}",
            source="unified",
            verbose=verbose,
            cleanup_sources=list(groups) if tarball_only else None,
        )
    return report
