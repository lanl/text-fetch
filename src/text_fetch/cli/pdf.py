"""PDF processing commands."""

from __future__ import annotations

from typing import Any

import click

from ..config import get_grobid_url, get_ncbi_api_key, get_ncbi_email
from ._agent import agent_command, failure, offline_option, require_online
from ._common import handle_tarball_creation


@click.group()
@click.pass_context
def pdf(ctx: click.Context) -> None:
    """Process local PDF files via GROBID."""
    pass


@pdf.command("batch")
@agent_command
@offline_option
@click.option(
    "--dir",
    "-d",
    "pdf_dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Directory containing PDF files (scanned recursively)",
)
@click.option(
    "--out",
    "-o",
    "output_dir",
    required=True,
    type=click.Path(),
    help="Output directory for JATS files",
)
@click.option(
    "--workspace",
    type=click.Path(),
    help="Add results to workspace (enables cross-search deduplication)",
)
@click.option(
    "--grobid-url",
    default=None,
    help="GROBID service URL (default: from config or localhost:8070)",
)
@click.option(
    "--xslt-path",
    default=None,
    type=click.Path(exists=True),
    help="Path to TEI→JATS XSLT stylesheet (default: bundled)",
)
@click.option(
    "--prefer-fulltext/--header-only",
    default=True,
    help="Use fulltext processing (default) vs header-only",
)
@click.option(
    "--save-tei/--no-tei",
    default=True,
    help="Cache TEI XML files",
)
@click.option(
    "--legacy-tei-mode",
    type=click.Choice(["fulltext", "fulltext-ocr", "header", "header-ocr"]),
    help="Reuse older unmarked TEI caches created with this extraction mode. "
    "Earlier versions never did OCR, so fulltext-ocr and header-ocr are read "
    "as fulltext and header.",
)
@click.option(
    "--resolve-ncbi",
    is_flag=True,
    help="Resolve DOIs to PMID/PMCID via NCBI",
)
@click.option(
    "--email",
    default=None,
    help="Email for NCBI API (required with --resolve-ncbi)",
)
@click.option(
    "--api-key",
    default=None,
    help="NCBI API key for faster rate limits",
)
@click.option(
    "--csv",
    "csv_path",
    default=None,
    type=click.Path(),
    help="Output CSV metadata file",
)
@click.option(
    "--normalize-unicode",
    is_flag=True,
    help="Convert Unicode characters to ASCII",
)
@click.option(
    "--ocr",
    is_flag=True,
    help="OCR pages that have no text layer (scans) with OCRmyPDF before GROBID. "
    "Needs ocrmypdf on PATH.",
)
@click.option(
    "--corpus-source",
    is_flag=True,
    default=False,
    help=(
        "Attach each PDF's path relative to --dir as "
        "<article-id pub-id-type='publisher-id' specific-use='corpus-source'> "
        "in generated JATS XML."
    ),
)
@click.option("--tarball", is_flag=True, help="Create tarball of results")
@click.option("--tarball-name", default=None, help="Custom tarball filename")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.pass_context
def pdf_batch(
    ctx: click.Context,
    pdf_dir: str,
    output_dir: str,
    workspace: str | None,
    grobid_url: str | None,
    xslt_path: str | None,
    prefer_fulltext: bool,
    save_tei: bool,
    legacy_tei_mode: str | None,
    resolve_ncbi: bool,
    offline: bool,
    email: str | None,
    api_key: str | None,
    csv_path: str | None,
    normalize_unicode: bool,
    ocr: bool,
    corpus_source: bool,
    tarball: bool,
    tarball_name: str | None,
    verbose: bool,
) -> dict[str, Any]:
    """Process PDF files in a directory via GROBID.

    \b
    Examples:
        # Basic batch processing
        text-fetch pdf batch --dir ./PDFs --out ./output

        # Add to workspace for deduplication
        text-fetch pdf batch --dir ./PDFs --workspace ./my-corpus --out ./output

        # Scanned PDFs: OCR pages without text first (needs OCRmyPDF)
        text-fetch pdf batch --dir ./PDFs --out ./output --ocr
    """
    import csv
    import sys
    from pathlib import Path

    from text_fetch.grobid import get_default_xslt_path
    from text_fetch.ocr import OCRUnavailableError, require_ocrmypdf
    from text_fetch.pdf import find_pdfs, process_pdf_batch
    from text_fetch.workspace import Workspace

    if resolve_ncbi:
        require_online(offline)

    # Check for OCRmyPDF before anything is created.
    if ocr:
        try:
            require_ocrmypdf()
        except OCRUnavailableError as exc:
            raise click.ClickException(str(exc)) from exc

    # Resolve XSLT path
    resolved_xslt = Path(xslt_path) if xslt_path else get_default_xslt_path()

    config = ctx.obj["config"]

    # Resolve settings from config
    grobid = grobid_url or get_grobid_url(config=config)

    if resolve_ncbi:
        email_val = email or get_ncbi_email(config=config)
        api_key_val = api_key or get_ncbi_api_key(config=config)
        if not email_val:
            raise click.UsageError(
                "--email or config email required with --resolve-ncbi"
            )
        email = email_val
        api_key = api_key_val

    # Load or create workspace if specified
    ws = None
    if workspace:
        ws_path = Path(workspace)
        ws = Workspace.load_or_init(ws_path)
        if verbose:
            click.echo(f"Using workspace: {ws_path}")

    # Count PDFs
    pdfs = find_pdfs(pdf_dir)
    if not pdfs:
        click.echo("No PDF files found.")
        return {
            "total": 0,
            "valid": 0,
            "incomplete": 0,
            "errors": 0,
            "duplicates_skipped": 0,
            "tarball": None,
        }

    click.echo(f"Found {len(pdfs)} PDF files in {pdf_dir}")
    if ws:
        click.echo(f"Workspace: {ws.path}")
    else:
        click.echo(f"Output directory: {output_dir}")
    click.echo(f"GROBID URL: {grobid}")
    if ocr:
        click.echo("OCR: OCRmyPDF, for pages without a text layer")

    def progress_callback(name: str, current: int, total: int) -> None:
        if verbose:
            click.echo(f"[{current}/{total}] Processing {name}")

    try:
        result = process_pdf_batch(
            pdf_dir=Path(pdf_dir),
            output_dir=Path(output_dir),
            workspace=ws,
            grobid_url=grobid,
            xslt_path=resolved_xslt,
            prefer_fulltext=prefer_fulltext,
            save_tei=save_tei,
            legacy_tei_mode=legacy_tei_mode,
            resolve_ncbi=resolve_ncbi,
            email=email,
            api_key=api_key,
            normalize_unicode=normalize_unicode,
            ocr=ocr,
            progress_callback=progress_callback,
            include_corpus_source=corpus_source,
        )
    except OCRUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc

    # Record search in workspace
    if ws:
        cmd = " ".join(sys.argv)
        search_config = {
            "source": "pdf",
            "pdf_dir": pdf_dir,
        }
        ws.record_search(config=search_config, command=cmd, stats=result)

    # Summary
    click.echo("\nProcessing complete:")
    click.echo(f"  Total: {result['total']}")
    click.echo(f"  Valid: {result['valid']}")
    click.echo(f"  Incomplete: {result['incomplete']}")
    if result.get("duplicates_skipped"):
        click.echo(f"  Duplicates skipped: {result['duplicates_skipped']}")
    click.echo(f"  Errors: {result['errors']}")

    def count_notes(prefix: str) -> int:
        return sum(
            any(note.startswith(prefix) for note in r.get("notes", []))
            for r in result["results"]
        )

    ocr_failed = count_notes("ocr_failed:")
    if ocr_failed:
        click.echo(
            f"  OCR failed: {ocr_failed} (extracted from the original PDF; "
            "see ocr_failed in the notes)"
        )

    def count_articles(prefix: str) -> int:
        return sum(
            note.startswith(prefix)
            for r in result["results"]
            for note in r.get("notes", [])
        )

    removed = count_articles("removed_earlier_article:")
    if removed:
        click.echo(
            f"  Earlier articles removed: {removed} (their PDF's new extraction "
            "has a DOI another article owns; see removed_earlier_article in the "
            "notes)"
        )
    kept = count_articles("kept_earlier_article:")
    if kept:
        click.echo(
            f"  Earlier articles kept: {kept} (their PDF's new extraction has a "
            "DOI whose article is missing or another PDF's that this run didn't "
            "confirm as current; see kept_earlier_article in the notes)"
        )
    if ws:
        click.echo(f"\nWorkspace: {ws.path}")

    # CSV output
    if csv_path:
        fieldnames = [
            "first_author",
            "year",
            "title",
            "journal",
            "DOI",
            "PMID",
            "PMCID",
            "pdf_path",
            "tei_path",
            "jats_path",
            "source",
            "notes",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in result["results"]:
                row = {**r.get("metadata", {})}
                row["pdf_path"] = r["pdf_path"]
                row["tei_path"] = r.get("tei_path", "")
                row["jats_path"] = r.get("jats_path", "")
                row["source"] = r["source"]
                row["notes"] = ";".join(r.get("notes", []))
                writer.writerow(row)
        click.echo(f"Wrote metadata to {csv_path}")

    # Create tarball if requested (only if not using workspace)
    archive = None
    if not ws:
        cmd = f"text-fetch pdf batch --dir {pdf_dir} --out {output_dir}"
        archive = handle_tarball_creation(
            output_dir=output_dir,
            tarball=tarball,
            tarball_name=tarball_name,
            stats=result,
            search_config_dict=None,
            command=cmd,
            source="pdf",
            verbose=verbose,
        )
    elif tarball:
        click.echo(
            "Note: Use 'text-fetch workspace build' to create tarball from workspace"
        )

    summary = {
        key: result[key] for key in ("total", "valid", "incomplete", "errors")
    } | {
        "duplicates_skipped": result.get("duplicates_skipped", 0),
        "tarball": archive,
    }
    if result["errors"]:
        summary.update(failure("error", f"Failed to process {result['errors']} PDFs"))
    return summary
