"""Shared utilities for text-fetch."""

from __future__ import annotations

__all__ = [
    "RateLimiter",
    "MAX_RETRY_WAIT",
    "build_provenance",
    "clean",
    "create_jats_tarball",
    "create_tarball",
    "create_tarball_from_files",
    "embed_provenance",
    "embed_validation_summary",
    "extract_doi_from_text",
    "extract_search_config_from_tarball",
    "find_jats_files",
    "iter_saved_articles",
    "normalize_pmcid",
    "read_tarball_provenance",
    "retry_after_seconds",
    "sha1_of_bytes",
    "sha1_of_file",
    "validate_and_collect_stats",
]

import hashlib
import io
import json
import re
import tarfile
import tempfile
import time
import unicodedata
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from unidecode import unidecode

# Give the caller the HTTP error when the service asks for more than six hours.
MAX_RETRY_WAIT = 6 * 60 * 60


def clean(text: str, normalize_unicode: bool = False) -> str:
    """Clean and normalize text.

    Args:
        text: Input text string.
        normalize_unicode: If True, convert Unicode to ASCII via unidecode.

    Returns:
        Cleaned text with normalized whitespace.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"\s+", " ", text).strip()
    if normalize_unicode:
        text = unidecode(text)
    return text


def sha1_of_file(path: str) -> str:
    """Compute SHA1 hash of a file.

    Args:
        path: Path to the file.

    Returns:
        Hexadecimal SHA1 hash string.
    """
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_of_bytes(data: bytes) -> str:
    """Compute SHA1 hash of bytes.

    Args:
        data: Bytes to hash.

    Returns:
        Hexadecimal SHA1 hash string.
    """
    return hashlib.sha1(data).hexdigest()


def create_tarball(directory: str, output_file: str) -> None:
    """Create a tar.gz archive of a directory.

    Args:
        directory: Path to the directory to archive.
        output_file: Path for the output tar.gz file.
    """
    with tarfile.open(output_file, "w:gz") as tar:
        tar.add(directory, arcname=Path(directory).name)


class RateLimiter:
    """Simple rate limiter for API requests.

    Args:
        max_per_sec: Maximum requests per second. If <= 0, no limiting.
    """

    def __init__(self, max_per_sec: float) -> None:
        self.min_interval = 1.0 / max_per_sec if max_per_sec > 0 else 0.0
        self.last: float = 0.0

    def wait(self) -> None:
        """Block until enough time has passed since last request."""
        if self.min_interval <= 0:
            return
        now = time.time()
        delta = now - self.last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self.last = time.time()


def retry_after_seconds(header: str | None, fallback: float) -> float:
    """Read a Retry-After delay or HTTP date, falling back on invalid headers."""
    if not header:
        return fallback
    value = header.strip()
    if re.fullmatch(r"[0-9]+", value):
        return float(value)
    try:
        retry_at = parsedate_to_datetime(value)
        # The obsolete asctime HTTP-date format has no explicit time zone.
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
    except (ValueError, OverflowError):
        return fallback


_PMCID_RE = re.compile(r"(?:pmc)?([0-9]+)", re.IGNORECASE)


def normalize_pmcid(pmcid: str | int) -> str:
    """Return a PMC ID in canonical form: ``PMC`` followed by digits.

    Accepts ``PMC123``, ``pmc123``, ``Pmc123`` and ``123``, with or without
    surrounding whitespace.

    Raises:
        ValueError: If the value is not an optional ``PMC`` prefix (any case)
            followed by digits, for example ``PMCPMC1`` or ``arxiv:2301.1``.
    """
    match = _PMCID_RE.fullmatch(str(pmcid).strip())
    if not match:
        raise ValueError(f"Invalid PMC ID: {pmcid!r}")
    return f"PMC{match.group(1)}"


def extract_doi_from_text(text: str) -> str | None:
    """Extract DOI from text using regex.

    Args:
        text: Text to search for DOI.

    Returns:
        DOI string if found, None otherwise.
    """
    if not text:
        return None
    m = re.search(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, flags=re.IGNORECASE)
    if m:
        return m.group(0).rstrip(" .;,)\n\r")
    return None


def iter_saved_articles(directory: Path) -> Iterator[Path]:
    """Yield flat XML files and preprints saved under older DOI-derived folders."""
    from .workspace import DOIIndex, Workspace

    index: DOIIndex | None = None
    for path in directory.glob("*"):
        if path.match("*.xml") and path.is_file():
            yield path
            continue
        if (
            not path.name.startswith(("biorxiv_", "medrxiv_"))
            or not path.is_dir()
            or path.is_symlink()
        ):
            continue
        # Before short IDs supported arbitrary prefixes, the slash in the
        # DOI created a directory named after the registrant.
        if re.fullmatch(r"(?:bio|med)rxiv_10\.[0-9]{4,9}", path.name):
            yield from (file for file in path.rglob("*.xml") if file.is_file())
            continue
        # A slash within a 10.1101 suffix could also create a directory.
        # Use the index to distinguish these files from user-created folders.
        if index is None:
            index = DOIIndex(
                directory.parent / Workspace.META_DIR / Workspace.DOI_INDEX_FILE
            )
        source, _, suffix_head = path.name.partition("_")
        for file in path.rglob("*.xml"):
            suffix = file.relative_to(path).with_suffix("").as_posix()
            record = index.get(f"10.1101/{suffix_head}/{suffix}")
            relative = file.relative_to(directory.parent).as_posix()
            if (
                record
                and record.get("source") == source
                and str(record.get("file")).replace("\\", "/") == relative
                and file.is_file()
            ):
                yield file


def create_jats_tarball(
    output_dir: str | Path,
    tarball_path: str | Path,
    include_incomplete: bool = False,
    compression: str = "gz",
) -> dict[str, Any]:
    """Create tarball from JATS output directory.

    Creates a tarball containing XML files from the valid/ subdirectory
    (and optionally incomplete/), along with manifest.json if present.

    Args:
        output_dir: Directory containing valid/ and incomplete/ subdirs.
        tarball_path: Output tarball path.
        include_incomplete: If True, include incomplete/ directory.
        compression: Compression type - "gz", "bz2", or "none".

    Returns:
        Statistics dict with keys:
            - files_included: Number of XML files added
            - bytes: Total tarball size in bytes
            - sources: List of source directories found
            - valid_count: Number of files from valid/
            - incomplete_count: Number of files from incomplete/ (if included)
    """
    output_dir = Path(output_dir)
    tarball_path = Path(tarball_path)

    # Determine compression mode
    if compression == "gz":
        mode = "w:gz"
    elif compression == "bz2":
        mode = "w:bz2"
    else:
        mode = "w"

    stats: dict[str, Any] = {
        "files_included": 0,
        "bytes": 0,
        "sources": [],
        "valid_count": 0,
        "incomplete_count": 0,
    }

    with tarfile.open(tarball_path, mode) as tar:
        # Add manifest.json if it exists at root
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            tar.add(manifest_path, arcname="manifest.json")

        # A single-source output or workspace stores articles at the root.
        # A unified fetch stores them under one directory per source.
        sources = [output_dir]
        sources.extend(
            path
            for path in output_dir.iterdir()
            if path.is_dir() and path.name not in ("valid", "incomplete", "_duplicates")
        )
        statuses = ("valid", "incomplete") if include_incomplete else ("valid",)
        for source in sources:
            if (source / "valid").is_dir():
                stats["sources"].append("root" if source == output_dir else source.name)
            for status in statuses:
                for xml_file in iter_saved_articles(source / status):
                    tar.add(
                        xml_file, arcname=xml_file.relative_to(output_dir).as_posix()
                    )
                    stats["files_included"] += 1
                    stats[f"{status}_count"] += 1

    # Get final tarball size
    stats["bytes"] = tarball_path.stat().st_size

    return stats


def embed_provenance(
    tarball_path: Path | str,
    search_config: dict[str, Any] | None,
    provenance: dict[str, Any],
    fetch_log: list[str] | None = None,
) -> None:
    """Embed provenance data in existing tarball.

    Creates a .text-fetch/ directory inside the tarball containing:
    - search_config.json (if provided)
    - provenance.json
    - fetch_log.txt (if provided)

    Args:
        tarball_path: Path to the tarball to modify.
        search_config: Search configuration dict (optional).
        provenance: Provenance metadata dict.
        fetch_log: List of log lines (optional).
    """
    tarball_path = Path(tarball_path)

    # Determine compression from filename
    name_str = str(tarball_path)
    is_gz = tarball_path.suffix == ".gz" or name_str.endswith(".tar.gz")
    is_bz2 = tarball_path.suffix == ".bz2" or name_str.endswith(".tar.bz2")
    if is_gz:
        read_mode = "r:gz"
        write_mode = "w:gz"
    elif is_bz2:
        read_mode = "r:bz2"
        write_mode = "w:bz2"
    else:
        read_mode = "r"
        write_mode = "w"

    # Create a temporary file for the new tarball
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tar") as tmp:
        tmp_path = Path(tmp.name)

    try:
        # Copy existing content and add provenance
        with (
            tarfile.open(tarball_path, read_mode) as old_tar,
            tarfile.open(tmp_path, write_mode) as new_tar,
        ):
            # Copy all existing members
            for member in old_tar.getmembers():
                # Skip any existing .text-fetch/ content
                if member.name.startswith(".text-fetch/"):
                    continue
                if member.isfile():
                    f = old_tar.extractfile(member)
                    if f:
                        new_tar.addfile(member, f)
                else:
                    new_tar.addfile(member)

            # Add provenance.json
            prov_json = json.dumps(provenance, indent=2).encode("utf-8")
            prov_info = tarfile.TarInfo(name=".text-fetch/provenance.json")
            prov_info.size = len(prov_json)
            prov_info.mtime = int(time.time())
            new_tar.addfile(prov_info, io.BytesIO(prov_json))

            # Add search_config.json if provided
            if search_config is not None:
                cfg_json = json.dumps(search_config, indent=2).encode("utf-8")
                cfg_info = tarfile.TarInfo(name=".text-fetch/search_config.json")
                cfg_info.size = len(cfg_json)
                cfg_info.mtime = int(time.time())
                new_tar.addfile(cfg_info, io.BytesIO(cfg_json))

            # Add fetch_log.txt if provided
            if fetch_log:
                log_content = "\n".join(fetch_log).encode("utf-8")
                log_info = tarfile.TarInfo(name=".text-fetch/fetch_log.txt")
                log_info.size = len(log_content)
                log_info.mtime = int(time.time())
                new_tar.addfile(log_info, io.BytesIO(log_content))

        # Replace original with new tarball
        tmp_path.replace(tarball_path)
    except Exception:
        # Clean up temp file on error
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def read_tarball_provenance(
    tarball_path: Path | str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Read embedded provenance from tarball.

    Args:
        tarball_path: Path to the tarball.

    Returns:
        Tuple of (search_config, provenance), either may be None.
    """
    tarball_path = Path(tarball_path)

    # Determine compression from filename
    name_str = str(tarball_path)
    if tarball_path.suffix == ".gz" or name_str.endswith(".tar.gz"):
        mode = "r:gz"
    elif tarball_path.suffix == ".bz2" or name_str.endswith(".tar.bz2"):
        mode = "r:bz2"
    else:
        mode = "r"

    search_config: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None

    with tarfile.open(tarball_path, mode) as tar:
        # Try to read search_config.json
        try:
            cfg_member = tar.getmember(".text-fetch/search_config.json")
            f = tar.extractfile(cfg_member)
            if f:
                search_config = json.loads(f.read().decode("utf-8"))
        except KeyError:
            pass  # File doesn't exist

        # Try to read provenance.json
        try:
            prov_member = tar.getmember(".text-fetch/provenance.json")
            f = tar.extractfile(prov_member)
            if f:
                provenance = json.loads(f.read().decode("utf-8"))
        except KeyError:
            pass  # File doesn't exist

    return search_config, provenance


def extract_search_config_from_tarball(
    tarball_path: Path | str,
) -> dict[str, Any] | None:
    """Extract search configuration from tarball's embedded provenance.

    This is a convenience wrapper around read_tarball_provenance()
    that returns just the search_config dict.

    Args:
        tarball_path: Path to the tarball.

    Returns:
        Search config dict if found, None otherwise.
    """
    search_config, _ = read_tarball_provenance(tarball_path)
    return search_config


def build_provenance(
    stats: dict[str, Any],
    command: str | None = None,
    sources_queried: list[str] | None = None,
) -> dict[str, Any]:
    """Build provenance dict for embedding in tarball.

    Args:
        stats: Statistics from fetch operation.
        command: Original command line (optional).
        sources_queried: List of sources that were queried (optional).

    Returns:
        Provenance dict suitable for embedding.
    """
    # Import here to avoid circular import
    from . import __version__

    return {
        "text_fetch_version": __version__,
        "fetch_timestamp": datetime.now(UTC).isoformat(),
        "command": command,
        "sources_queried": sources_queried or stats.get("sources", []),
        "statistics": stats,
    }


# =============================================================================
# Standalone Tarball Creation Functions (v0.2.5)
# =============================================================================


def find_jats_files(
    directories: list[Path],
    pattern: str = "*.xml",
    recursive: bool = False,
    include_incomplete: bool = False,
) -> list[Path]:
    """Find JATS/XML files in specified directories.

    Args:
        directories: List of directories to search.
        pattern: Glob pattern for XML files (default: *.xml).
        recursive: Search recursively if True.
        include_incomplete: Include files in 'incomplete/' subdirs if True.

    Returns:
        Sorted list of unique XML file paths.
    """
    files: list[Path] = []

    for directory in directories:
        dir_path = Path(directory)

        if not dir_path.is_dir():
            continue

        if recursive:
            xml_files = list(dir_path.rglob(pattern))
        else:
            xml_files = list(dir_path.glob(pattern))

        for f in xml_files:
            # Skip incomplete/ directories unless explicitly included
            if not include_incomplete and "incomplete" in f.parts:
                continue
            # Only include actual files
            if f.is_file():
                files.append(f)

    # Dedupe and sort
    return sorted(set(files))


def validate_and_collect_stats(
    files: list[Path],
    validate: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Validate JATS files and collect statistics.

    Args:
        files: List of XML file paths to validate.
        validate: If True, validate files using JATSValidator.
        verbose: If True, print validation details.

    Returns:
        Statistics dict with keys:
            - valid_files: List of valid file paths
            - invalid_files: List of invalid file paths
            - total_files: Total number of files checked
            - valid_count: Number of valid files
            - invalid_count: Number of invalid files
            - total_bytes: Total size of all files in bytes
    """
    from .pmc import JATSValidator, ValidationStatus

    valid_files: list[Path] = []
    invalid_files: list[Path] = []
    total_bytes = 0

    validator = JATSValidator()

    for f in files:
        try:
            file_size = f.stat().st_size
            total_bytes += file_size

            if validate:
                content = f.read_text(encoding="utf-8")
                result = validator.validate(content)
                if result.status == ValidationStatus.VALID:
                    valid_files.append(f)
                else:
                    invalid_files.append(f)
                    if verbose:
                        # Import click only when needed for verbose output
                        import click

                        issues = (
                            ", ".join(result.errors) if result.errors else "unknown"
                        )
                        click.echo(f"  Invalid: {f.name} - {issues}")
            else:
                # Skip validation - include all files
                valid_files.append(f)
        except Exception as e:
            invalid_files.append(f)
            if verbose:
                import click

                click.echo(f"  Error reading {f.name}: {e}")

    return {
        "valid_files": valid_files,
        "invalid_files": invalid_files,
        "total_files": len(files),
        "valid_count": len(valid_files),
        "invalid_count": len(invalid_files),
        "total_bytes": total_bytes,
    }


def create_tarball_from_files(
    files: list[Path],
    output_path: Path,
    csv_path: Path | None = None,
    compression: str = "gz",
) -> dict[str, Any]:
    """Create tarball from a list of XML files.

    Creates a flat tarball structure with all XML files at the root level.

    Args:
        files: List of XML file paths to include.
        output_path: Output tarball path.
        csv_path: Optional CSV file to include as metadata.csv.
        compression: Compression type - "gz", "bz2", or "none".

    Returns:
        Statistics dict with keys:
            - files_included: Number of files added
            - bytes: Tarball size in bytes
            - uncompressed_bytes: Total uncompressed size
    """
    # Determine compression mode
    mode_map = {
        "gz": "w:gz",
        "bz2": "w:bz2",
        "none": "w",
    }
    mode = mode_map.get(compression, "w:gz")

    total_uncompressed = 0

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(output_path, mode) as tar:
        for f in files:
            # Use flat structure (filename only, no directory)
            tar.add(f, arcname=f.name)
            total_uncompressed += f.stat().st_size

        # Include CSV if provided
        if csv_path and csv_path.exists():
            tar.add(csv_path, arcname="metadata.csv")
            total_uncompressed += csv_path.stat().st_size

    return {
        "files_included": len(files),
        "bytes": output_path.stat().st_size,
        "uncompressed_bytes": total_uncompressed,
    }


def embed_validation_summary(
    tarball_path: Path,
    summary: dict[str, Any],
) -> None:
    """Add validation_summary.json to tarball's .text-fetch/ directory.

    Args:
        tarball_path: Path to the tarball to modify.
        summary: Validation summary dict to embed.
    """
    tarball_path = Path(tarball_path)

    # Determine compression from filename
    name_str = str(tarball_path)
    is_gz = tarball_path.suffix == ".gz" or name_str.endswith(".tar.gz")
    is_bz2 = tarball_path.suffix == ".bz2" or name_str.endswith(".tar.bz2")
    if is_gz:
        read_mode = "r:gz"
        write_mode = "w:gz"
    elif is_bz2:
        read_mode = "r:bz2"
        write_mode = "w:bz2"
    else:
        read_mode = "r"
        write_mode = "w"

    # Create a temporary file for the new tarball
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tar") as tmp:
        tmp_path = Path(tmp.name)

    try:
        with (
            tarfile.open(tarball_path, read_mode) as old_tar,
            tarfile.open(tmp_path, write_mode) as new_tar,
        ):
            # Copy all existing members
            for member in old_tar.getmembers():
                # Skip existing validation_summary.json
                if member.name == ".text-fetch/validation_summary.json":
                    continue
                if member.isfile():
                    f = old_tar.extractfile(member)
                    if f:
                        new_tar.addfile(member, f)
                else:
                    new_tar.addfile(member)

            # Add validation_summary.json
            summary_json = json.dumps(summary, indent=2).encode("utf-8")
            summary_info = tarfile.TarInfo(name=".text-fetch/validation_summary.json")
            summary_info.size = len(summary_json)
            summary_info.mtime = int(time.time())
            new_tar.addfile(summary_info, io.BytesIO(summary_json))

        # Replace original with new tarball
        tmp_path.replace(tarball_path)
    except Exception:
        # Clean up temp file on error
        if tmp_path.exists():
            tmp_path.unlink()
        raise
