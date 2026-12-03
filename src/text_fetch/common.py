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

import bz2
import errno
import gzip
import hashlib
import io
import json
import lzma
import os
import re
import stat
import tarfile
import tempfile
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from shutil import copymode
from typing import Any, Literal

from filelock import FileLock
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


def file_identity(path: Path) -> tuple[int, int] | None:
    """The device and inode of the regular file at `path`, or None.

    Two paths with one identity name the same file, whatever their spelling
    on a case-insensitive volume. Unlike `Path.samefile`, a missing file
    gives None instead of raising.
    """
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_dev, info.st_ino) if stat.S_ISREG(info.st_mode) else None


def sha1_of_bytes(data: bytes) -> str:
    """Compute SHA1 hash of bytes.

    Args:
        data: Bytes to hash.

    Returns:
        Hexadecimal SHA1 hash string.
    """
    return hashlib.sha1(data).hexdigest()


@contextmanager
def staged_file(path: Path) -> Iterator[Path]:
    """Replace a writable file only after its staged output is complete."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / "pending"
        yield staged
        with suppress(FileNotFoundError):
            # On POSIX, rename alone would let us overwrite a read-only file.
            os.close(os.open(path, os.O_WRONLY))
            copymode(path, staged)
        staged.replace(path)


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


def error_code(exc: BaseException | None) -> str | None:
    """The agent error code for a network or file error, or None.

    ``rate_limited`` (HTTP 429 or NCBI's rate limit), ``auth_required``
    (401, 403, 407), ``not_found`` (404 or a missing file) or
    ``network_error`` (any other request failure). An exception raised
    because of another is classified by its cause when it can be.
    """
    import requests

    from .ncbi import NCBIRateLimitError
    from .workspace import WorkspaceError

    if exc is None:
        return None
    if isinstance(exc, NCBIRateLimitError):
        return "rate_limited"
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    if status == 429:
        return "rate_limited"
    if status in (401, 403, 407):
        return "auth_required"
    if status == 404:
        return "not_found"
    # A wrapped failure, such as an invalid listing caused by a 429, is
    # classified by its cause
    cause = error_code(exc.__cause__) if exc.__cause__ else None
    if isinstance(exc, requests.RequestException):
        return cause or "network_error"
    if isinstance(exc, FileNotFoundError):
        return "not_found"
    if isinstance(exc, WorkspaceError):
        return None
    return cause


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


def _check_archive_members(
    members: list[tuple[Path, str]], output: Path, publish_path: Path | None
) -> None:
    """Check member names and both write destinations before opening the archive."""
    destinations = {}
    for path in (output, publish_path):
        if path is not None:
            with suppress(FileNotFoundError):
                destinations[path] = path.stat()
    names: dict[str, Path] = {}
    for source, name in members:
        # Flat archives can be extracted on case-insensitive and
        # Unicode-normalizing filesystems, regardless of the writer's OS.
        key = unicodedata.normalize("NFC", name.casefold())
        if key in names:
            raise ValueError(
                f"Archive member {name!r} has conflicting inputs: {names[key]} and {source}"
            )
        names[key] = source
        if destinations:
            source_stat = source.stat()
            for path, dest_stat in destinations.items():
                if os.path.samestat(source_stat, dest_stat):
                    raise ValueError(
                        f"Archive destination {path} is an input: {source}"
                    )


def create_jats_tarball(
    output_dir: str | Path,
    tarball_path: str | Path,
    include_incomplete: bool = False,
    compression: str = "gz",
    *,
    publish_path: Path | None = None,
) -> dict[str, Any]:
    """Create tarball from JATS output directory.

    Creates a tarball containing XML files from the valid/ subdirectory
    (and optionally incomplete/), along with manifest.json if present.

    Args:
        output_dir: Directory containing valid/ and incomplete/ subdirs.
        tarball_path: Output tarball path.
        include_incomplete: If True, include incomplete/ directory.
        compression: Compression type - "gz", "bz2", or "none".
        publish_path: Final destination when writing to a staged file.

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

    mode: Literal["w:gz", "w:bz2", "w"]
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

    members: list[tuple[Path, str]] = []
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        members.append((manifest_path, "manifest.json"))

    # Single-source output stores articles at the root; unified output uses
    # one subdirectory per source.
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
                members.append((xml_file, xml_file.relative_to(output_dir).as_posix()))
                stats["files_included"] += 1
                stats[f"{status}_count"] += 1

    _check_archive_members(members, tarball_path, publish_path)
    with tarfile.open(tarball_path, mode, dereference=True) as tar:
        for path, name in members:
            tar.add(path, arcname=name)

    # Get final tarball size
    stats["bytes"] = tarball_path.stat().st_size

    return stats


def verify_tarball_articles(
    archive_path: Path,
    output_dir: Path,
    source_dirs: list[Path],
    expected_count: int,
    previous_articles: set[str],
) -> dict[Path, os.stat_result]:
    """Verify the finished archive against the raw XML eligible for removal."""
    pending = {
        path.relative_to(output_dir).as_posix(): path
        for source in source_dirs
        for status in ("valid", "incomplete")
        for path in iter_saved_articles(source / status)
        if path.resolve() == path  # Never clean through a file or directory link.
    }
    verified = {}
    count = 0
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            if member.isfile() and member.name.lower().endswith(".xml"):
                count += 1
                previous_articles.discard(member.name)
            path = pending.pop(member.name, None)
            if path is None:
                continue
            if not member.isfile():
                raise ValueError(f"Archive member is not a regular file: {member.name}")
            archived = archive.extractfile(member)
            assert archived is not None
            with archived, path.open("rb") as raw:
                stat = os.fstat(raw.fileno())
                if stat.st_size != member.size or any(
                    raw.read(len(block)) != block
                    for block in iter(partial(archived.read, 1024 * 1024), b"")
                ):
                    raise ValueError(f"Archived XML differs from {path}")
            verified[path] = stat
        if pending or count != expected_count:
            raise ValueError(
                f"Archive verification failed: expected {expected_count} XML files, found {count}; "
                f"{len(pending)} raw files missing from the archive"
            )
        if previous_articles:
            raise ValueError(
                f"The existing archive would lose {len(previous_articles)} XML files "
                f"(including {min(previous_articles)}). Choose a different --tarball-name."
            )
        _read_tar_trailer(archive)
    return verified


def _same_file_version(current: os.stat_result, original: os.stat_result) -> bool:
    return (
        os.path.samestat(current, original)
        and current.st_size == original.st_size
        and current.st_mtime_ns == original.st_mtime_ns
    )


def remove_verified_articles(
    verified: dict[Path, os.stat_result],
    output_dir: Path,
    source_dirs: list[Path],
) -> int:
    """Remove only verified XML and prune the empty output directories it used."""
    directories = {
        directory
        for source in source_dirs
        for directory in (
            source,
            source / "valid",
            source / "incomplete",
            source / ".text-fetch",
        )
    }
    removed = 0
    for path, original in verified.items():
        current = path.lstat()
        if path.resolve() != path or not _same_file_version(current, original):
            raise OSError(f"Raw XML changed after archive verification: {path}")
        path.unlink()
        removed += 1
        directories.update(
            parent for parent in path.parents if parent.is_relative_to(output_dir)
        )
    for directory in sorted(directories, key=lambda d: len(d.parts), reverse=True):
        if output_dir in directory.parents and directory.resolve() == directory:
            try:
                directory.rmdir()
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                    raise
    return removed


def existing_archive_articles(destination: Path) -> set[str]:
    """Find XML that an earlier fetch may have removed after archiving it."""
    if not destination.exists():
        return set()
    try:
        with tarfile.open(destination, "r:*") as archive:
            return {
                m.name
                for m in archive
                if not m.isdir() and m.name.lower().endswith(".xml")
            }
    except tarfile.ReadError as exc:
        raise ValueError(
            f"Destination is not a readable tarball: {destination}"
        ) from exc


def _read_tar_trailer(archive: tarfile.TarFile) -> None:
    # tarfile stops at the tar end marker. Finish decoding to check for a
    # truncated stream or a bad compression checksum before replacing anything.
    assert archive.fileobj is not None
    while archive.fileobj.read(1024 * 1024):
        pass


@contextmanager
def staged_tarball(destination: Path) -> Iterator[Path]:
    """Publish a finished archive with one rename on the destination filesystem."""
    lock_path = destination.parent / ".text-fetch-archive-publish.lock"
    if destination.name.casefold() == lock_path.name:
        raise ValueError(
            f"Archive destination is reserved for the publication lock: {destination}"
        )
    original = destination.stat() if destination.exists() else None
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
        # The check and rename must agree on which version is being replaced.
        # Different names can alias the same destination on case-insensitive volumes.
        with FileLock(lock_path, mode=0o666):
            if original is None:
                if destination.exists():
                    raise FileExistsError(
                        f"Archive destination appeared while writing: {destination}"
                    )
            else:
                current = destination.stat()
                if not _same_file_version(current, original):
                    raise OSError(
                        f"Archive destination changed while writing: {destination}"
                    )
                staged.chmod(current.st_mode & 0o777)
            staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def _replace_tarball_metadata(
    tarball_path: Path, entries: dict[str, bytes | None]
) -> None:
    """Replace the named entries, removing any whose new value is None."""
    with (
        staged_tarball(tarball_path) as staged,
        tarfile.open(tarball_path, "r:*") as old,
    ):
        # tarfile wraps its input in the decoder it selected. Reuse that format
        # even when an existing archive has a misleading or absent extension.
        mode: Literal["w:gz", "w:bz2", "w:xz", "w:"]
        if isinstance(old.fileobj, gzip.GzipFile):
            mode = "w:gz"
        elif isinstance(old.fileobj, bz2.BZ2File):
            mode = "w:bz2"
        elif isinstance(old.fileobj, lzma.LZMAFile):
            mode = "w:xz"
        elif isinstance(old.fileobj, io.BufferedReader):
            mode = "w:"
        else:
            raise tarfile.CompressionError("Unsupported tarball compression")
        with tarfile.open(staged, mode) as new:
            for member in old:
                if member.name not in entries:
                    new.addfile(
                        member, old.extractfile(member) if member.isfile() else None
                    )
            _read_tar_trailer(old)
            for name, data in entries.items():
                if data is not None:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mtime = int(time.time())
                    new.addfile(info, io.BytesIO(data))


def embed_provenance(
    tarball_path: Path | str,
    search_config: dict[str, Any] | None,
    provenance: dict[str, Any],
    fetch_log: list[str] | None = None,
    *,
    validation_summary: dict[str, Any] | None = None,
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
        validation_summary: Optional summary to write in the same archive pass.
    """
    entries = {
        ".text-fetch/provenance.json": json.dumps(provenance, indent=2).encode(),
        ".text-fetch/search_config.json": (
            json.dumps(search_config, indent=2).encode()
            if search_config is not None
            else None
        ),
        ".text-fetch/fetch_log.txt": "\n".join(fetch_log).encode()
        if fetch_log
        else None,
    }
    if validation_summary is not None:
        entries[".text-fetch/validation_summary.json"] = json.dumps(
            validation_summary, indent=2
        ).encode()
    _replace_tarball_metadata(Path(tarball_path), entries)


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

    search_config: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None

    with tarfile.open(tarball_path, "r:*") as tar:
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
            - valid_files, incomplete_files, invalid_files: Paths in each class
            - valid_count, incomplete_count, invalid_count: Size of each class
            - total_files: Number of files checked
            - total_bytes: Total size of all files in bytes

        With validation disabled, valid_files contains all paths whose size
        could be read. Filesystem errors are counted as invalid.
    """
    from .pmc import JATSValidator, ValidationStatus

    if verbose:
        import click

    by_status: dict[ValidationStatus, list[Path]] = {
        status: [] for status in ValidationStatus
    }
    total_bytes = 0
    validator = JATSValidator()

    for path in files:
        try:
            total_bytes += path.stat().st_size
        except OSError as e:
            by_status[ValidationStatus.INVALID].append(path)
            if verbose:
                click.echo(f"  Error reading {path.name}: {e}")
            continue

        if not validate:
            by_status[ValidationStatus.VALID].append(path)
            continue

        result = validator.validate_file(path)
        by_status[result.status].append(path)
        if verbose and result.status != ValidationStatus.VALID:
            issues = ", ".join(result.errors)
            click.echo(f"  {result.status.value.capitalize()}: {path.name} - {issues}")

    stats: dict[str, Any] = {"total_files": len(files), "total_bytes": total_bytes}
    for status, paths in by_status.items():
        stats[f"{status.value}_files"] = paths
        stats[f"{status.value}_count"] = len(paths)
    return stats


def create_tarball_from_files(
    files: list[Path],
    output_path: Path,
    csv_path: Path | None = None,
    compression: str = "gz",
    *,
    publish_path: Path | None = None,
) -> dict[str, Any]:
    """Create tarball from a list of XML files.

    Creates a flat tarball structure with all XML files at the root level.

    Args:
        files: List of XML file paths to include.
        output_path: Output tarball path.
        csv_path: Optional CSV file to include as metadata.csv.
        compression: Compression type - "gz", "bz2", or "none".
        publish_path: Final destination when writing to a staged file.

    Returns:
        Statistics dict with keys:
            - files_included: Number of files added
            - bytes: Tarball size in bytes
            - uncompressed_bytes: Total uncompressed size
    """
    # Determine compression mode
    mode_map: dict[str, Literal["w:gz", "w:bz2", "w"]] = {
        "gz": "w:gz",
        "bz2": "w:bz2",
        "none": "w",
    }
    mode = mode_map.get(compression, "w:gz")

    total_uncompressed = 0
    members = [(path, path.name) for path in files]
    if csv_path and csv_path.exists():
        members.append((csv_path, "metadata.csv"))
    _check_archive_members(members, output_path, publish_path)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(output_path, mode, dereference=True) as tar:
        for path, name in members:
            tar.add(path, arcname=name)
            total_uncompressed += path.stat().st_size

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
    _replace_tarball_metadata(
        Path(tarball_path),
        {".text-fetch/validation_summary.json": json.dumps(summary, indent=2).encode()},
    )
