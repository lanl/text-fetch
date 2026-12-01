"""Shared utilities for CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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

# How to supply an NCBI email, for "email required" errors
NCBI_EMAIL_HINT = (
    "Set it with --email, the NCBI_EMAIL environment variable, "
    "or ncbi.email in text-fetch.toml."
)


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
) -> None:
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
    """
    if not tarball:
        return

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
            previous_articles = existing_archive_articles(
                tarball_path,
                check_members=cleanup_sources is not None or bool(keep_raw),
            )
            tarball_stats = create_jats_tarball(
                out_path, staged, include_incomplete=cleanup_sources is not None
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
                if tarball_path.resolve() in verified:
                    raise ValueError(
                        f"Archive destination is an input article: {tarball_path}"
                    )
    except Exception as exc:
        raise click.ClickException(f"Failed to create tarball: {exc}") from exc

    click.echo(f"Created tarball: {tarball_path}")
    click.echo(f"  Files included: {tarball_stats['files_included']}")
    click.echo(f"  Size: {tarball_path.stat().st_size:,} bytes")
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
