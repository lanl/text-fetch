"""Stable, portable article filenames for preprint fetches."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workspace import Workspace

NAME_DATABASE = ".preprint-filenames.sqlite3"


def article_filename(stem: str) -> str:
    """Make an XML basename from a source-qualified identifier."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem) + ".xml"


def doi_suffix(doi: str) -> str:
    """Remove the registrant prefix from a DOI, retaining its complete suffix."""
    return re.sub(r"^10\.[0-9]{4,9}/", "", doi)


def _file_exists(output_dir: Path, name: str) -> bool:
    return any(
        (output_dir / status / name).is_file() for status in ("valid", "incomplete")
    )


@contextmanager
def _name_database(directory: Path) -> Iterator[sqlite3.Connection]:
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / NAME_DATABASE)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS filenames "
            "(identity TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE)"
        )
        yield db


def owns_legacy_pdf_name(
    directory: Path, name: str, identity: str, *, claim: bool = True
) -> bool:
    """Record the full input identity for an older eight-digit filename."""
    with _name_database(directory) as db:
        if claim:
            db.execute(
                "INSERT OR IGNORE INTO filenames VALUES (?, ?)", (identity, name)
            )
        owner: tuple[str] | None = db.execute(
            "SELECT identity FROM filenames WHERE name = ?", (name,)
        ).fetchone()
        return owner == (identity,)


def pdf_filename(
    output: Path,
    stem: str,
    digest: str,
    workspace: Workspace | None,
    *,
    ambiguous_legacy: bool = False,
    doi: str | None = None,
) -> str:
    """Keep a legacy JATS filename when its short digest has a single owner."""
    full_name = f"{digest}.jats.xml"
    legacy = f"{stem}.{digest[:8]}.jats.xml"
    if len(os.fsencode(legacy)) > 255 or not _file_exists(output, legacy):
        return full_name
    # The DOI index can identify a legacy extraction even when two input
    # PDFs have the very same stem and eight-digit digest prefix.
    if workspace:
        from .workspace import _stored_article_name

        owners = {
            key: entry
            for key, entry in workspace.doi_index._records().items()
            if Path(_stored_article_name(entry.get("file", ""))).name == legacy
        }
        if owners:
            if any(
                entry.get("source") != "pdf" or entry.get("pdf_sha1", digest) != digest
                for entry in owners.values()
            ):
                return full_name
            if (doi or "").strip().lower() in owners or any(
                entry.get("pdf_sha1") == digest for entry in owners.values()
            ):
                ambiguous_legacy = False
    directory = workspace.meta_dir if workspace else output
    if owns_legacy_pdf_name(
        directory, legacy, f"pdf:{digest}", claim=not ambiguous_legacy
    ):
        return legacy
    return full_name


def preprint_filename(
    output_dir: Path,
    source: str,
    identifier: str,
    workspace: Workspace | None = None,
) -> str:
    """Reserve a filename by full source identity before writing the XML.

    Different DOI registrants can assign the same suffix. The downloaded XML
    need not contain its DOI, so the identity must survive outside the XML.
    """
    is_rxiv = source in ("biorxiv", "medrxiv")
    short_id = doi_suffix(identifier) if is_rxiv else identifier
    identity = f"{source}:{identifier.casefold() if is_rxiv else identifier}"
    preferred = article_filename(f"{source}:{short_id}")

    # Reuse old plain-output files in place where that spelling was legal.
    # Only 10.1101 lost its prefix in those releases.
    if workspace is None and os.name != "nt":
        old_id = identifier.removeprefix("10.1101/") if is_rxiv else identifier
        old_name = f"PMC{source}:{old_id}.xml"
        if (
            "/" not in old_name
            and len(os.fsencode(old_name)) <= 255
            and _file_exists(output_dir, old_name)
        ):
            return old_name

    directory = workspace.meta_dir if workspace else output_dir
    with _name_database(directory) as db:
        row = db.execute(
            "SELECT name FROM filenames WHERE identity = ?", (identity,)
        ).fetchone()
        if row:
            return str(row[0])

        taken = db.execute(
            "SELECT 1 FROM filenames WHERE name = ?", (preferred,)
        ).fetchone()
        # Legacy workspaces already named arXiv and ChemRxiv files by source
        # ID. bioRxiv and medRxiv short names alone cannot identify a DOI.
        legacy_workspace_name = (
            workspace is not None
            and not is_rxiv
            and (preferred == f"{source}_{short_id.replace('/', '_')}.xml")
        )
        if (
            taken
            or len(os.fsencode(preferred)) > 255
            or (not legacy_workspace_name and _file_exists(output_dir, preferred))
        ):
            # The double hyphen also distinguishes this name from any source_ID.
            digest = hashlib.sha256(identity.encode()).hexdigest()
            preferred = article_filename(f"{source}--{digest}")
            if _file_exists(output_dir, preferred):
                raise FileExistsError(
                    f"Unclaimed preprint filename already exists: {preferred}"
                )

        db.execute("INSERT INTO filenames VALUES (?, ?)", (identity, preferred))
        return preferred
