"""Local corpus import commands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from ._agent import agent_command

if TYPE_CHECKING:
    from ..corpus import CorpusImportResult

# Skipped and failed files listed in a JSON result, at most
_MAX_ISSUES = 100


@click.group()
def corpus() -> None:
    """Import local documents for retrieval."""


@corpus.command("import")
@agent_command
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
    "--pdf-backend",
    type=click.Choice(["auto", "docling", "fast", "grobid"], case_sensitive=False),
    default=None,
    help=(
        "PDF conversion backend: auto (Granite-Docling when installed and cached, "
        "else fast + OCR), docling (IBM Granite-Docling for equations, tables, and scans), "
        "fast (pdfminer + per-page OCR), or grobid. Default: auto."
    ),
)
@click.option(
    "--docling-model",
    type=str,
    default=None,
    help=(
        "Hugging Face model ID or local path for --pdf-backend docling "
        "(default: ibm-granite/granite-docling-258M, or -mlx on Apple Silicon)."
    ),
)
@click.option(
    "--ocr",
    "ocr_mode",
    type=click.Choice(["auto", "force", "off"], case_sensitive=False),
    default=None,
    help=(
        "Per-page OCR mode for PDFs: auto (OCR only scanned/image-only pages), "
        "force (OCR every page), or off (digital text only). Default: auto."
    ),
)
@click.option(
    "--ocr-engine",
    type=click.Choice(["auto", "vision", "tesseract", "off"], case_sensitive=False),
    default=None,
    help=(
        "Local OCR backend: auto (Apple Vision on macOS 14+, Tesseract on "
        "Linux/Windows), vision, tesseract, or off. Default: auto."
    ),
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Abort on the first corrupt, encrypted, or unreadable file instead of skipping it.",
)
@click.pass_context
def corpus_import(
    ctx: click.Context,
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
    pdf_backend: str | None,
    docling_model: str | None,
    ocr_mode: str | None,
    ocr_engine: str | None,
    strict: bool,
) -> dict[str, Any]:
    """Convert a Markdown, TXT, or PDF file or recursively import a directory.

    Works offline: nothing is fetched from the network, except from a
    GROBID service with --pdf-backend grobid.
    """
    from ..config import (
        get_docling_device,
        get_docling_model,
        get_docling_revision,
        get_docling_runtime,
        get_grobid_url,
        get_ocr_engine,
        get_ocr_lang,
        get_ocr_mode,
        get_pdf_backend,
        get_setting,
    )
    from ..corpus import CorpusFileOutcome, import_corpus, parse_byte_size
    from ..corpus_docling import DoclingError
    from ..corpus_ocr import CorpusOCRError

    config = ctx.obj.get("config") if isinstance(ctx.obj, dict) else None
    resolved_pdf_backend = get_pdf_backend(cli_value=pdf_backend, config=config)
    resolved_docling_model = get_docling_model(cli_value=docling_model, config=config)
    resolved_docling_revision = get_docling_revision(config=config)
    resolved_docling_device = get_docling_device(config=config)
    resolved_docling_runtime = get_docling_runtime(config=config)
    resolved_grobid_url = get_grobid_url(config=config)
    resolved_ocr = get_ocr_mode(cli_value=ocr_mode, config=config)
    resolved_engine = get_ocr_engine(cli_value=ocr_engine, config=config)
    resolved_lang = get_ocr_lang(config=config)
    resolved_tesseract_cmd = get_setting("ocr.tesseract_cmd", config=config)
    resolved_tessdata_dir = get_setting("ocr.tessdata_dir", config=config)

    def report_issue(outcome: CorpusFileOutcome) -> None:
        if outcome.status == "skipped":
            reason = outcome.reason or "skipped"
            click.echo(f"Skipped {outcome.relative.as_posix()}: {reason}", err=True)
        elif outcome.status == "failed":
            reason = outcome.reason or "failed"
            click.echo(f"Failed {outcome.relative.as_posix()}: {reason}", err=True)
        elif outcome.status == "imported" and outcome.skipped_ocr_pages:
            pages = ", ".join(str(p) for p in outcome.skipped_ocr_pages)
            click.echo(
                f"Warning {outcome.relative.as_posix()}: skipped OCR on scanned "
                f"page(s) {pages} (no local OCR backend available)",
                err=True,
            )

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
            pdf_backend=resolved_pdf_backend,
            docling_model=resolved_docling_model,
            docling_revision=resolved_docling_revision,
            docling_device=resolved_docling_device,
            docling_runtime=resolved_docling_runtime,
            grobid_url=resolved_grobid_url,
            ocr=resolved_ocr,
            ocr_engine=resolved_engine,
            ocr_lang=resolved_lang,
            tesseract_cmd=resolved_tesseract_cmd,
            tessdata_dir=resolved_tessdata_dir,
            on_outcome=report_issue,
        )
    except (ValueError, OSError, CorpusOCRError, DoclingError) as exc:
        raise click.ClickException(str(exc)) from exc

    target = out if out is not None else out_dir
    click.echo(result.format_summary(target=target))
    return _json_result(source, result)


def _json_result(source: Path, result: CorpusImportResult) -> dict[str, Any]:
    """The JSON result of an import, with at most _MAX_ISSUES files listed."""
    issues = [
        {
            "path": o.relative.as_posix(),
            "status": o.status,
            "reason": o.reason,
            "detail": o.detail,
        }
        for o in result.outcomes
        if o.status in ("skipped", "failed")
    ]
    skipped_ocr = [
        {"path": o.relative.as_posix(), "pages": list(o.skipped_ocr_pages)}
        for o in result.outcomes
        if o.status == "imported" and o.skipped_ocr_pages
    ]
    return {
        "source": str(source),
        "imported": result.imported,
        "skipped": result.skipped,
        "failed": result.failed,
        "outputs": [str(path) for path in result.outputs],
        "manifest": str(result.manifest) if result.manifest else None,
        "rank": result.rank,
        "world_size": result.world_size,
        "discovered": result.total_discovered,
        "assigned": result.assigned,
        "pdf": {
            "imported": result.pdf_imported,
            "digital": result.pdf_digital,
            "with_ocr": result.pdf_with_ocr,
            "docling": result.pdf_docling,
            "grobid": result.pdf_grobid,
            "ocr_pages": result.ocrd_pages,
            "ocr_engines": list(result.ocr_engines_used),
        },
        "issues": issues[:_MAX_ISSUES],
        "issues_omitted": max(0, len(issues) - _MAX_ISSUES),
        "skipped_ocr_pages": skipped_ocr[:_MAX_ISSUES],
    }
