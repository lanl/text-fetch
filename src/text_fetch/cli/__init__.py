#!/usr/bin/env python3
"""text-fetch CLI entry point.

This module is the main entry point for the CLI.
Command groups are organized in submodules for maintainability.
"""

from __future__ import annotations

from typing import Any

import click

from .. import __version__
from ..config import load_config
from ..workspace import WorkspaceError
from ._agent import AgentError, command_name, json_requested, to_agent_error

_ARGS_KEY = "text_fetch.args"


class _TextFetchGroup(click.Group):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # Kept to tell whether an error must be shown as JSON
        ctx.meta[_ARGS_KEY] = list(args)
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except (click.exceptions.Exit, click.Abort):
            raise
        except AgentError as e:
            if e.json_mode or not json_requested(ctx.meta.get(_ARGS_KEY, [])):
                raise
            e.json_mode = True
            raise
        except Exception as e:
            if json_requested(ctx.meta.get(_ARGS_KEY, [])):
                # An error before the command ran, such as a bad option
                error = to_agent_error(e)
                error.json_mode = True
                error.command = error.command or command_name(getattr(e, "ctx", None))
                raise error from e
            if isinstance(e, WorkspaceError):
                raise click.ClickException(str(e)) from e
            raise


@click.group(cls=_TextFetchGroup)
@click.version_option(version=__version__, prog_name="text-fetch")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Acquire scientific literature and import local documents for RAG pipelines."""
    # Load config once and store in context for subcommands
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config()


@cli.command(name="config")
@click.option("--show", is_flag=True, help="Show resolved configuration")
@click.pass_context
def config_cmd(ctx: click.Context, show: bool) -> None:
    """Show or manage configuration."""
    config = ctx.obj["config"]

    if True:  # Default behavior is to show
        click.echo("Configuration:")
        path = config.config_path or "Not found"
        click.echo(f"  Config file: {path}")
        click.echo("")
        click.echo("  [ncbi]")
        click.echo(f"    email: {config.ncbi.email or '(not set)'}")
        api_status = "[configured]" if config.ncbi.api_key else "(not set)"
        click.echo(f"    api_key: {api_status}")
        click.echo("")
        click.echo("  [grobid]")
        click.echo(f"    url: {config.grobid.url}")
        click.echo("")
        click.echo("  [ocr]")
        click.echo(f"    mode: {config.ocr.mode or 'auto (default)'}")
        click.echo(f"    engine: {config.ocr.engine or 'auto (default)'}")
        click.echo(f"    lang: {config.ocr.lang or 'eng (default)'}")
        if config.ocr.tesseract_cmd:
            click.echo(f"    tesseract_cmd: {config.ocr.tesseract_cmd}")
        if config.ocr.tessdata_dir:
            click.echo(f"    tessdata_dir: {config.ocr.tessdata_dir}")
        click.echo("")
        click.echo("  [pdf]")
        click.echo(f"    backend: {config.pdf.backend or 'auto (default)'}")
        if config.pdf.docling_model:
            click.echo(f"    docling_model: {config.pdf.docling_model}")
        if config.pdf.docling_revision:
            click.echo(f"    docling_revision: {config.pdf.docling_revision}")
        if config.pdf.docling_device:
            click.echo(f"    docling_device: {config.pdf.docling_device}")
        if config.pdf.docling_runtime:
            click.echo(f"    docling_runtime: {config.pdf.docling_runtime}")
        click.echo("")
        click.echo("Search paths:")
        click.echo("  1. ./text-fetch.toml")
        click.echo("  2. ~/.config/text-fetch/config.toml")


def _register_commands() -> None:
    """Register all command groups."""
    from . import (
        arxiv,
        biorxiv,
        chemrxiv,
        compare,
        corpus,
        europepmc,
        fetch,
        medrxiv,
        osti,
        pdf,
        pmc,
        tarball,
        workspace,
    )

    cli.add_command(pdf.pdf)
    cli.add_command(corpus.corpus)
    cli.add_command(pmc.pmc)
    cli.add_command(arxiv.arxiv)
    cli.add_command(biorxiv.biorxiv)
    cli.add_command(medrxiv.medrxiv)
    cli.add_command(chemrxiv.chemrxiv)
    cli.add_command(osti.osti)
    cli.add_command(europepmc.europepmc)
    cli.add_command(fetch.unified_fetch_cmd, name="fetch")
    cli.add_command(workspace.workspace)
    cli.add_command(tarball.tarball)
    cli.add_command(compare.compare_cmd, name="compare")


_register_commands()


if __name__ == "__main__":
    cli()
