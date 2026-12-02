"""Local corpus import commands."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
def corpus() -> None:
    """Import local documents for retrieval."""


@corpus.command("import")
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--out",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Output archive (.tar, .tar.gz, or .tgz), or .xml for a single input file. "
        "Mutually exclusive with --out-dir."
    ),
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Output directory for sharded archives (defaults to uncompressed .tar). "
        "Mutually exclusive with --out."
    ),
)
@click.option(
    "--format",
    "archive_format",
    type=click.Choice(["tar", "tar.gz", "tgz"], case_sensitive=False),
    default=None,
    help="Archive format for --out-dir shards (default: tar).",
)
@click.option(
    "--shard-size",
    type=int,
    default=None,
    help="Maximum number of documents per shard (requires --out-dir).",
)
@click.option(
    "--shard-bytes",
    type=str,
    default=None,
    help=(
        "Maximum target byte size per shard, e.g. 512M, 1G, or 1048576 "
        "(requires --out-dir)."
    ),
)
@click.option(
    "--shard-prefix",
    type=str,
    default="corpus",
    show_default=True,
    help="Filename prefix for emitted shards in --out-dir.",
)
@click.option(
    "--manifest",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write a shard manifest file compatible with litkit --tar-manifest.",
)
@click.option(
    "--rank",
    type=int,
    default=None,
    help="0-based worker rank for deterministic partitioning (pair with --world-size).",
)
@click.option(
    "--world-size",
    type=int,
    default=None,
    help="Total number of parallel partitions (pair with --rank).",
)
@click.option(
    "--slurm-array",
    is_flag=True,
    default=False,
    help=(
        "Derive --rank and --world-size automatically from SLURM_ARRAY_TASK_ID "
        "and SLURM_ARRAY_TASK_COUNT."
    ),
)
@click.option(
    "--tmp-dir",
    type=str,
    default=None,
    help=(
        "Node-local staging directory for building archives before atomic publish "
        "(defaults to $LOCAL_SSD, then $TMPDIR, then the output directory)."
    ),
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Abort on the first corrupt, encrypted, or unreadable file instead of skipping it.",
)
def corpus_import(
    source: Path,
    out: Path | None,
    out_dir: Path | None,
    archive_format: str | None,
    shard_size: int | None,
    shard_bytes: str | None,
    shard_prefix: str,
    manifest: Path | None,
    rank: int | None,
    world_size: int | None,
    slurm_array: bool,
    tmp_dir: str | None,
    strict: bool,
) -> None:
    """Convert a Markdown, TXT, or PDF file or recursively import a directory."""
    from ..corpus import CorpusFileOutcome, import_corpus, parse_byte_size

    def report_issue(outcome: CorpusFileOutcome) -> None:
        if outcome.status == "skipped":
            reason = outcome.reason or "skipped"
            click.echo(f"Skipped {outcome.relative.as_posix()}: {reason}", err=True)
        elif outcome.status == "failed":
            reason = outcome.reason or "failed"
            click.echo(f"Failed {outcome.relative.as_posix()}: {reason}", err=True)

    resolved_tmp_dir = Path(tmp_dir.strip()) if tmp_dir and tmp_dir.strip() else None

    try:
        parsed_shard_bytes = (
            parse_byte_size(shard_bytes) if shard_bytes is not None else None
        )
        result = import_corpus(
            source,
            out,
            out_dir=out_dir,
            archive_format=archive_format,
            shard_size=shard_size,
            shard_bytes=parsed_shard_bytes,
            shard_prefix=shard_prefix,
            manifest=manifest,
            rank=rank,
            world_size=world_size,
            slurm_array=slurm_array,
            tmp_dir=resolved_tmp_dir,
            strict=strict,
            on_outcome=report_issue,
        )
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc

    target = out if out is not None else out_dir
    click.echo(result.format_summary(target=target))
