"""Workspace management for cross-search deduplication."""

from __future__ import annotations

__all__ = [
    "DOIIndex",
    "DOIPlan",
    "SearchRecord",
    "SourceFetchRecord",
    "Workspace",
    "WorkspaceError",
    "WorkspaceManifest",
]

import errno
import json
import logging
import os
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from itertools import chain
from pathlib import Path
from shutil import copymode, rmtree
from stat import S_ISDIR, S_ISREG
from tempfile import mkdtemp
from threading import RLock
from typing import TYPE_CHECKING, Any
from unicodedata import normalize

from filelock import FileLock, Timeout

from .common import file_identity, iter_saved_articles, staged_file

if TYPE_CHECKING:
    from .authors import AuthorMatcher, AuthorPaper

logger = logging.getLogger(__name__)


# Hidden names in an article folder: the next version of an article, and the
# article a move to the other folder sets aside until the move is finished.
_STAGE_NAME = ".text-fetch-article.stage"
_SET_ASIDE_NAME = ".text-fetch-article.old"


def _same_name(a: str, b: str) -> bool:
    """Whether two article names name one file on a case-insensitive volume."""
    return normalize("NFC", a).casefold() == normalize("NFC", b).casefold()


def _stored_article_name(name: str) -> str:
    """Read relative coordinates written by older Windows workspaces."""
    if name.startswith(("valid\\", "incomplete\\")):
        return name.replace("\\", "/")
    return name


class WorkspaceError(Exception):
    """Workspace-related errors."""


def _write_json_atomically(path: Path, data: dict[str, Any]) -> None:
    """Publish a complete JSON file on the destination filesystem."""
    with staged_file(path) as staged, staged.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


@dataclass
class DOIPlan:
    """Where a `pdf batch` run puts each DOI that its PDFs' articles hold.

    `Workspace.plan_pdf_batch` makes it once every PDF is extracted, so a PDF
    can take a DOI that another PDF's earlier article holds, and the DOIs an
    article gives up go to the article of the PDF that will claim them.

    Attributes:
        owners: Normalized DOI -> article name of the PDF that claims it in
            this run. A DOI held by one of the batch's articles and not in
            `owners` is claimed by no PDF of the batch.
        sha1s: Article name -> PDF digest, for every PDF extracted.
        articles: Names of the articles that may give up their DOIs: those of
            PDFs extracted whose earlier articles aren't kept.
        search_id: Search that the DOI entries are recorded under.
    """

    owners: dict[str, str]
    sha1s: dict[str, str]
    articles: set[str]
    search_id: str


@dataclass
class SourceFetchRecord:
    """Record of the last complete fetch from a specific source.

    Each search has its own completion date. The source-wide date is a
    summary for status displays and older readers.

    Attributes:
        source: Source name (e.g., "europepmc", "biorxiv").
        last_fetch: ISO timestamp of when the search of the last complete
            fetch ran. A fetch is complete when its search succeeded and
            every paper it found was saved or already in the workspace.
        last_config_hash: Hash of config used for change detection.
        papers_fetched: Total papers fetched from this source.
    """

    source: str
    last_fetch: str
    last_config_hash: str
    papers_fetched: int
    search_dates: dict[str, str] = field(default_factory=dict)
    expansion_retries: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "source": self.source,
            "last_fetch": self.last_fetch,
            "last_config_hash": self.last_config_hash,
            "papers_fetched": self.papers_fetched,
            "search_dates": self.search_dates,
            "expansion_retries": self.expansion_retries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceFetchRecord:
        """Create from dictionary."""
        return cls(
            source=data["source"],
            last_fetch=data.get("last_fetch", ""),
            last_config_hash=data.get("last_config_hash", ""),
            papers_fetched=data.get("papers_fetched", 0),
            search_dates=dict(data.get("search_dates", {})),
            expansion_retries=dict(data.get("expansion_retries", {})),
        )


@dataclass
class WorkspaceManifest:
    """Workspace metadata stored in .text-fetch/workspace.json."""

    version: str = "1.0"
    created: str = ""
    updated: str = ""
    name: str = ""
    statistics: dict[str, int] = field(default_factory=dict)
    source_records: dict[str, SourceFetchRecord] = field(default_factory=dict)

    articles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "articles": self.articles,
            "version": self.version,
            "created": self.created,
            "updated": self.updated,
            "name": self.name,
            "statistics": self.statistics,
            "source_records": {k: v.to_dict() for k, v in self.source_records.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkspaceManifest:
        """Create from dictionary."""
        source_records_data = data.get("source_records", {})
        source_records = {
            k: SourceFetchRecord.from_dict(v) for k, v in source_records_data.items()
        }
        return cls(
            version=data.get("version", "1.0"),
            created=data.get("created", ""),
            updated=data.get("updated", ""),
            name=data.get("name", ""),
            statistics=data.get("statistics", {}),
            source_records=source_records,
            articles=data.get("articles", {}),
        )


@dataclass
class SearchRecord:
    """Record of a search execution."""

    id: str
    timestamp: str
    config: dict[str, Any]
    command: str
    statistics: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "config": self.config,
            "command": self.command,
            "statistics": self.statistics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchRecord:
        """Create from dictionary."""
        return cls(
            id=data["id"],
            timestamp=data.get("timestamp", ""),
            config=data.get("config", {}),
            command=data.get("command", ""),
            statistics=data.get("statistics", {}),
        )


class DOIIndex:
    """Fast DOI lookup for deduplication.

    Stores DOI -> metadata mapping in a JSON file for persistent
    cross-search deduplication.
    """

    def __init__(self, path: Path, *, workspace: Workspace | None = None) -> None:
        """Initialize DOI index.

        Args:
            path: Path to the doi_index.json file.
        """
        self.path = path
        self._index: dict[str, dict[str, Any]]
        if (
            workspace is None
            and path.name == Workspace.DOI_INDEX_FILE
            and path.parent.name == Workspace.META_DIR
            and (path.parent / Workspace.MANIFEST_FILE).is_file()
        ):
            # Opening the documented workspace index path directly must also
            # see additions made since the last full snapshot.
            workspace = Workspace.load(path.parent.parent)
            self._index = workspace.doi_index._index
        else:
            self._index = self._load()
        self._workspace = workspace

    def _records(self) -> dict[str, dict[str, Any]]:
        if self._workspace is not None:
            return self._workspace.doi_index._index
        return self._index

    def _load(self) -> dict[str, dict[str, Any]]:
        """Load index from disk."""
        try:
            with self.path.open(encoding="utf-8") as stream:
                index = json.load(stream)
            if not isinstance(index, dict) or not all(
                isinstance(record, dict) for record in index.values()
            ):
                raise ValueError("expected an object mapping DOIs to metadata objects")
            return index
        except (OSError, ValueError, RecursionError) as e:
            if isinstance(e, FileNotFoundError) and not self.path.is_symlink():
                return {}
            raise WorkspaceError(
                f"Cannot load DOI index {self.path}: {e}. "
                "Restore the index from a backup before retrying."
            ) from e

    def _save(self, index: dict[str, dict[str, Any]]) -> None:
        """Publish the new index before making it visible to lookups."""
        _write_json_atomically(self.path, index)
        self._index = index

    @contextmanager
    def _writing(self) -> Iterator[DOIIndex]:
        if self._workspace is None:
            yield self
        else:
            with self._workspace._writing():
                self._workspace._flush_articles()
                yield self._workspace.doi_index

    def _normalize_doi(self, doi: str) -> str:
        """Normalize DOI for case-insensitive comparison.

        Args:
            doi: DOI string.

        Returns:
            Normalized (lowercase, stripped) DOI.
        """
        return doi.lower().strip()

    def contains(self, doi: str) -> bool:
        """Check if DOI exists in index.

        Args:
            doi: DOI to check.

        Returns:
            True if DOI exists (case-insensitive).
        """
        return self._normalize_doi(doi) in self._records()

    def add(
        self,
        doi: str,
        file_path: str,
        source: str,
        search_id: str,
    ) -> None:
        """Add DOI to index.

        Args:
            doi: DOI string.
            file_path: Relative path to the file in workspace.
            source: Source that provided the DOI (e.g., "pmc", "biorxiv").
            search_id: ID of the search that fetched this DOI.
        """
        entry = self._entry(file_path, source, search_id)
        with self._writing() as index:
            index._save(index._index | {self._normalize_doi(doi): entry})

    @staticmethod
    def _entry(file_path: str, source: str, search_id: str) -> dict[str, str]:
        return {
            "file": file_path,
            "source": source,
            "search_id": search_id,
            "added": datetime.now(UTC).isoformat(),
        }

    def get(self, doi: str) -> dict[str, Any] | None:
        """Get metadata for a DOI.

        Args:
            doi: DOI to look up.

        Returns:
            Metadata dict or None if not found.
        """
        return self._records().get(self._normalize_doi(doi))

    def remove(self, doi: str) -> bool:
        """Remove DOI from index.

        Args:
            doi: DOI to remove.

        Returns:
            True if DOI was removed, False if not found.
        """
        normalized = self._normalize_doi(doi)
        with self._writing() as index:
            if normalized in index._index:
                updated = index._index.copy()
                del updated[normalized]
                index._save(updated)
                return True
        return False

    def clear(self) -> None:
        """Clear all DOIs from index."""
        with self._writing() as index:
            index._save({})

    def __len__(self) -> int:
        """Return number of DOIs in index."""
        return len(self._records())

    def __iter__(self):
        """Iterate over DOIs."""
        return iter(self._records())


def _lexists(path: Path) -> bool:
    """Whether anything, even a broken link, is at the path.

    Unlike os.path.lexists, only a missing path counts as nothing there. Any
    other error (an I/O error, a folder that can't be searched) is raised:
    taking it for a missing article could finish a move without deleting the
    article's old copy.
    """
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _is_regular_file(path: Path) -> bool:
    """Whether the path leads to a regular file, raising errors as _lexists does."""
    try:
        return S_ISREG(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        if e.errno == errno.ELOOP:
            return False
        raise


def _exists(path: Path) -> bool:
    """Whether the path leads to something, raising errors as _lexists does."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        if e.errno == errno.ELOOP:
            return False
        raise
    return True


def _search_files(searches_dir: Path) -> list[Path]:
    """The search records in `searches_dir`; an error listing it is raised."""
    try:
        names = os.listdir(searches_dir)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [
        searches_dir / name
        for name in names
        if name.startswith("search_") and name.endswith(".json")
    ]


def _check_movable(path: Path) -> None:
    """Refuse to set aside an article that the move couldn't delete afterwards.

    As for replacing an article, moving one needs write access to it, so a
    read-only article stays where it is. (On Windows it could be set aside,
    but the copy couldn't be deleted.) Nor can a folder be deleted. Anything
    else, such as a link to nothing, is deleted as earlier versions did;
    opening a FIFO to check it would wait for a reader.
    """
    if S_ISDIR(os.lstat(path).st_mode):
        raise IsADirectoryError(errno.EISDIR, "Not a workspace article", str(path))
    if _is_regular_file(path):
        os.close(os.open(path, os.O_WRONLY))


def _workspace_write(method):
    """Serialize workspace mutations and refresh snapshots left by other writers."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._writing():
            return method(self, *args, **kwargs)

    return locked


class Workspace:
    """Manages a corpus workspace directory.

    A workspace is a directory that tracks all fetched DOIs across
    multiple searches, enabling cross-search deduplication and
    unified tarball creation.

    Directory structure:
        workspace/
        ├── .text-fetch/
        │   ├── workspace.json     # Workspace manifest
        │   ├── searches/          # Search history
        │   │   ├── search_001.json
        │   │   └── ...
        │   ├── doi_index.json     # DOI → location mapping
        │   └── checkpoint-<source>.json  # Resume point of an unfinished fetch
        ├── valid/                 # Complete JATS files
        │   └── *.xml
        ├── incomplete/            # Incomplete JATS files
        │   └── *.xml
        └── manifest.json          # Standard text-fetch manifest
    """

    META_DIR = ".text-fetch"
    MANIFEST_FILE = "workspace.json"
    DOI_INDEX_FILE = "doi_index.json"
    SEARCHES_DIR = "searches"
    BATCH_SIZE = 32

    def __init__(self, path: Path | str) -> None:
        """Initialize workspace instance.

        Args:
            path: Path to workspace directory.
        """
        self.path = Path(path).resolve()
        self.meta_dir = self.path / self.META_DIR
        self.valid_dir = self.path / "valid"
        self.incomplete_dir = self.path / "incomplete"

        self._manifest: WorkspaceManifest | None = None
        self._doi_index: DOIIndex | None = None
        self._state_lock = RLock()
        self._write_lock = FileLock(self.meta_dir / "workspace.lock", mode=0o666)
        self._pending_path = self.meta_dir / "pending-articles.json"
        self._publication_path = self.meta_dir / "publishing-article.json"
        self._pending_dois: dict[str, dict[str, Any] | None] = {}
        self._pending_articles: dict[str, dict[str, Any] | None] = {}
        self._pending_count = 0
        self._batch_depth = 0
        self._versions: tuple | None = None
        self._refresh_metadata()

    @contextmanager
    def _writing(self) -> Iterator[None]:
        with self._state_lock, self._write_lock:
            try:
                self._refresh_metadata()
                yield
                self._versions = self._metadata_versions()
            except BaseException:
                self._versions = None
                self._manifest = None
                raise

    def _metadata_versions(self) -> tuple:
        versions: list[tuple[int, int, int] | None] = []
        for path in (
            self.meta_dir / self.DOI_INDEX_FILE,
            self.meta_dir / self.MANIFEST_FILE,
            self._pending_path,
            self._publication_path,
        ):
            try:
                stat = path.stat()
                versions.append((stat.st_ino, stat.st_mtime_ns, stat.st_size))
            except FileNotFoundError:
                versions.append(None)
        return tuple(versions)

    def _read_pending(self, path: Path) -> dict[str, Any]:
        try:
            with path.open(encoding="utf-8") as stream:
                pending = json.load(stream)
            if not (
                isinstance(pending, dict)
                and isinstance(pending.get("count"), int)
                and pending["count"] > 0
                and isinstance(pending.get("dois"), dict)
                and all(
                    record is None or isinstance(record, dict)
                    for record in pending["dois"].values()
                )
                and isinstance(pending.get("articles", {}), dict)
                and all(
                    record is None or isinstance(record, dict)
                    for record in pending.get("articles", {}).values()
                )
                and isinstance(pending.get("statistics"), dict)
                and all(isinstance(n, int) for n in pending["statistics"].values())
                and isinstance(pending.get("updated"), str)
            ):
                raise ValueError("invalid pending article metadata")
            return pending
        except FileNotFoundError:
            raise
        except (OSError, ValueError, RecursionError) as exc:
            raise WorkspaceError(
                f"Cannot load pending article changes {path}: {exc}"
            ) from exc

    def _article_path(self, relative: str, *, follow_leaf: bool = True) -> Path:
        parts = Path(_stored_article_name(relative)).parts
        if len(parts) < 2 or parts[0] not in ("valid", "incomplete") or ".." in parts:
            raise WorkspaceError(f"Invalid workspace article path: {relative}")
        path = self.path.joinpath(*parts)
        checked = path if follow_leaf else path.parent
        root = (self.path / parts[0]).resolve()
        if not checked.resolve().is_relative_to(root) or not root.is_relative_to(
            self.path
        ):
            raise WorkspaceError(f"Article path leaves the workspace: {relative}")
        if any(
            part.rstrip(" .").casefold() in (_STAGE_NAME, _SET_ASIDE_NAME)
            for part in parts[1:]
        ):
            raise WorkspaceError(f"Reserved workspace article name: {relative}")
        return path

    def _existing_spelling(self, path: Path) -> Path:
        """Resolve actual directory entries on case/Unicode-insensitive volumes."""
        folder, *parts = path.relative_to(self.path).parts
        current = self.path / folder
        for part in parts:
            candidate = current / part
            if _exists(candidate):
                names = os.listdir(current)
                if part not in names:
                    folded = normalize("NFC", part).casefold()
                    for name in names:
                        if normalize(
                            "NFC", name
                        ).casefold() == folded and candidate.samefile(current / name):
                            candidate = current / name
                            break
            current = candidate
        return current

    def _finish_publication(
        self, pending: dict[str, Any], *, recovering: bool = False
    ) -> None:
        # The write lock covers the stage, article rename, old class, and journal.
        # Each step can run again after the process stops at any rename.
        name = pending.get("article")
        if not isinstance(name, str) or not (
            pending.get("removed") is True
            if "removed" in pending
            else isinstance(pending.get("reclassified"), bool)
        ):
            raise WorkspaceError(
                f"Invalid article publication in {self._publication_path}"
            )
        target = self._article_path(name, follow_leaf=not recovering)
        if recovering and _lexists(target) and not S_ISREG(target.lstat().st_mode):
            # Preserve the directory entry itself without following a link or
            # opening a device/FIFO. A stop after the rename leaves the same
            # journal and a missing target, both handled by the steps below.
            self._preserve_displaced_entry(target)
        if pending.get("removed"):
            try:
                target.unlink(missing_ok=True)
            except OSError:
                if not os.path.lexists(target):
                    raise
                # The article can't be removed (a locked file, a read-only
                # folder). Drop the removal: the last snapshot still lists it,
                # so the workspace keeps the article and stays usable.
                self._publication_path.unlink()
                raise
            self._publication_path.replace(self._pending_path)
            return
        staged = target.with_name(_STAGE_NAME)
        old = set_aside = None
        linked_out: WorkspaceError | None = None
        if pending.get("reclassified"):
            other = (
                self.incomplete_dir
                if target.is_relative_to(self.valid_dir)
                else self.valid_dir
            )
            relative = Path(other.name, *target.relative_to(self.path).parts[1:])
            stored = pending.get("previous_article", relative.as_posix())
            if not isinstance(stored, str) or not _same_name(
                stored, relative.as_posix()
            ):
                raise WorkspaceError(f"Invalid previous article for {target}: {stored}")
            relative = Path(stored)
            # Both the backup and the old name are manipulated through this
            # parent, even when the leaf itself is missing after a stop.
            old = self._article_path(str(relative), follow_leaf=False)
            set_aside = old.with_name(_SET_ASIDE_NAME)
            try:
                old = self._article_path(str(relative))
            except WorkspaceError as e:
                # Linked out of its folder: linked after a stop, or by an
                # earlier version, which didn't check.
                linked_out = e
            else:
                with suppress(OSError):  # A folder that can't be listed.
                    old = self._existing_spelling(old)
            if _lexists(old) and _lexists(set_aside):
                # add_file deletes any earlier copy before journaling a move,
                # so a copy set aside is this article, and something else has
                # taken its place since; or an earlier version journaled the
                # move. Moving or deleting either could lose the article.
                raise WorkspaceError(
                    f"Cannot tell which is the workspace article to move: "
                    f"{old} or {set_aside}"
                )
        if _is_regular_file(staged):
            # Nothing is published yet. Setting the other folder's article
            # aside, unlike deleting it, can be undone if publishing the new
            # version is refused (a locked file, a read-only folder).
            try:
                if old is not None and set_aside is not None:
                    if _lexists(set_aside):
                        # Set aside before a stop: check the copy instead.
                        _check_movable(set_aside)
                    elif linked_out is not None and _lexists(old):
                        raise linked_out  # As for a new move, it stays.
                    elif _lexists(old):
                        _check_movable(old)
                        old.replace(set_aside)
                staged.replace(target)
            except (OSError, WorkspaceError):
                if not _lexists(staged):
                    raise  # Published despite the error: finish on the next open.
                self._undo_publication(staged, old, set_aside)
                raise
        elif recovering and not _lexists(target):
            self._settle_lost_article(pending, target, old, set_aside)
            return
        elif not _is_regular_file(target):
            raise WorkspaceError(f"Cannot recover missing workspace article: {target}")
        elif (
            old is not None
            and _is_regular_file(old)
            and not os.path.samefile(old, target)
        ):
            # Earlier versions published the new version before deleting the
            # other folder's article, and may have stopped in between.
            try:
                if linked_out is not None:
                    raise linked_out  # As for a new move, it stays.
                old.unlink()
            except (OSError, WorkspaceError):
                if not _lexists(old):
                    raise  # Deleted despite the error: finish on the next open.
                # Take the new version back to the stage, so that a stop
                # leaves a move that the next open can publish or undo. A
                # read-only new version stays: as a stage, it couldn't be
                # deleted or replaced, and would block the folder.
                os.close(os.open(target, os.O_WRONLY))
                target.replace(staged)
                self._undo_publication(staged, None, None)
                raise
        elif old is not None and _lexists(old):
            # Not the other folder's article: something took its place after
            # it was deleted. Delete it, as earlier versions did (a link to
            # nothing or to the new version, a FIFO); a folder stays.
            try:
                old.unlink()
            except OSError as e:
                logger.warning("Cannot delete %s: %s", old, e)
        if set_aside is not None:
            try:
                set_aside.unlink(missing_ok=True)
            except OSError as e:
                # Not an article: the next move from this folder deletes it
                # before it starts.
                logger.warning("Cannot delete %s: %s", set_aside, e)
        self._publication_path.replace(self._pending_path)

    def _preserve_displaced_entry(self, path: Path) -> None:
        saved = (
            Path(mkdtemp(prefix="displaced-article-", dir=self.meta_dir)) / path.name
        )
        path.replace(saved)
        logger.warning("Preserved displaced entry %s at %s", path, saved)

    def _legacy_backup_spelling(
        self, old: Path, backup: Path, prior_names: Collection[str]
    ) -> Path:
        # Older journals omitted the former spelling. Only a case-insensitive
        # filesystem can use a differently spelled name for this same article.
        alias = backup.with_name(_SET_ASIDE_NAME.upper())
        if not _lexists(alias) or not os.path.samestat(alias.lstat(), backup.lstat()):
            return old
        expected = old.relative_to(self.path).as_posix()
        matches = [name for name in prior_names if _same_name(name, expected)]
        if len(matches) == 1:
            return self._article_path(matches[0], follow_leaf=False)
        return old

    def _settle_lost_article(
        self,
        publication: dict[str, Any],
        target: Path,
        old: Path | None,
        set_aside: Path | None,
    ) -> None:
        """Restore the previous DOI owners that still have an article on disk."""
        # The base snapshot and pending batch still describe the state before
        # this single publication. Keep unrelated, unflushed DOI changes.
        previous = (
            self._read_pending(self._pending_path)
            if _lexists(self._pending_path)
            else {}
        )
        changes = dict(previous.get("dois", {}))
        records = (
            DOIIndex(self.meta_dir / self.DOI_INDEX_FILE, workspace=self)._index
            | changes
        )
        articles = dict(previous.get("articles", {}))
        prior_names = self._read_manifest().articles.keys() | articles.keys()
        if old is not None and set_aside is not None:
            if _lexists(set_aside):
                if "previous_article" not in publication:
                    names = prior_names | {
                        _stored_article_name(r["file"])
                        for r in records.values()
                        if r and r.get("file")
                    }
                    old = self._legacy_backup_spelling(old, set_aside, names)
                set_aside.replace(old)
            # A displaced old entry, or a displaced backup just restored under
            # its old name, cannot back the old DOI or its publication labels.
            old_root = (
                self.valid_dir
                if old.is_relative_to(self.valid_dir)
                else self.incomplete_dir
            )
            if _lexists(old) and (
                not _is_regular_file(old)
                or not old.resolve().is_relative_to(old_root.resolve())
            ):
                self._preserve_displaced_entry(old)
        affected = {
            p.relative_to(self.path).as_posix() for p in (target, old) if p is not None
        }
        lost = {
            doi
            for doi, entry in publication["dois"].items()
            if entry and entry.get("file") == publication["article"]
        }
        for doi, record in records.items():
            if not record:
                continue
            name = _stored_article_name(record.get("file", ""))
            if any(
                _same_name(name, path) for path in affected
            ) and not _is_regular_file(self.path / name):
                changes[doi] = None
                lost.add(doi)
        stats = dict(publication["statistics"])
        target_valid = target.is_relative_to(self.valid_dir)
        target_count = "total_valid" if target_valid else "total_incomplete"
        stats[target_count] = max(0, stats.get(target_count, 0) - 1)
        if old is not None and _is_regular_file(old):
            other_count = "total_incomplete" if target_valid else "total_valid"
            stats[other_count] = stats.get(other_count, 0) + 1
        records.update(changes)
        stats["unique_dois"] = sum(record is not None for record in records.values())
        # Article metadata follows the same rollback. Keep previously pending
        # labels for a restored backup and drop labels for a missing file.
        for name in prior_names:
            if any(
                _same_name(name, path) for path in affected
            ) and not _is_regular_file(self.path / name):
                articles[name] = None
        repaired = {
            **publication,
            "statistics": stats,
            "dois": changes,
            "articles": articles,
        }
        # Keep the intent until the repaired batch is durable. Reapplying it
        # after an interruption computes the same owners and absolute counts.
        _write_json_atomically(self._pending_path, repaired)
        self._publication_path.unlink()
        logger.warning(
            "Lost published article %s; unavailable DOIs: %s",
            target,
            ", ".join(sorted(doi for doi in lost if not records.get(doi))) or "(none)",
        )

    def _undo_publication(
        self, staged: Path, old: Path | None, set_aside: Path | None
    ) -> None:
        """Put back what a refused publication changed, then drop its record.

        The last snapshot still describes the article as it was. If the
        article set aside can't be put back, the record stays, and the next
        write or open tries the publication again.
        """
        if (
            old is not None
            and set_aside is not None
            and _lexists(set_aside)
            and not _lexists(old)
        ):
            set_aside.replace(old)
        self._publication_path.unlink()
        with suppress(OSError):
            staged.unlink(missing_ok=True)

    def _refresh_metadata(self) -> None:
        versions = self._metadata_versions()
        while versions != self._versions:
            if versions[3] is not None:
                with self._write_lock:
                    if _lexists(self._publication_path):
                        try:
                            self._finish_publication(
                                self._read_pending(self._publication_path),
                                recovering=True,
                            )
                        except (OSError, WorkspaceError) as e:
                            if _lexists(self._publication_path):
                                raise
                            logger.warning(
                                "A workspace article change met an error and "
                                "was settled (finished or undone): %s",
                                e,
                            )
                versions = self._metadata_versions()
                continue
            # The pending file changes on every add. Retain the much larger
            # base index until a writer publishes a new snapshot.
            index = self._doi_index
            if index is None:
                index = DOIIndex(self.meta_dir / self.DOI_INDEX_FILE, workspace=self)
            elif self._versions is None or versions[0] != self._versions[0]:
                index._index = index._load()
            manifest = self._read_manifest()
            try:
                pending = (
                    self._read_pending(self._pending_path)
                    if versions[2] is not None
                    else {}
                )
            except FileNotFoundError:
                # A writer finished publishing this batch after the stat.
                versions = self._metadata_versions()
                continue
            current = self._metadata_versions()
            if current != versions:
                versions = current
                continue

            self._pending_dois = pending.get("dois", {})
            self._pending_articles = pending.get("articles", {})
            for path, metadata in self._pending_articles.items():
                if metadata is None:
                    manifest.articles.pop(path, None)
                else:
                    manifest.articles[path] = metadata
            self._pending_count = pending.get("count", 0)
            if pending:
                for doi, record in self._pending_dois.items():
                    if record is None:
                        index._index.pop(doi, None)
                    else:
                        index._index[doi] = record
                manifest.statistics.update(pending["statistics"])
                manifest.updated = pending["updated"]
            self._doi_index = index
            self._manifest = manifest
            self._versions = versions

    @contextmanager
    def pdf_batch_stage(self) -> Iterator[Path]:
        """Stage a batch until it is saved and reclaim interrupted batches.

        The workspace lock serializes directory creation, lease acquisition
        and removal. Each batch holds only its own lease during extraction.
        The distinct prefix leaves earlier versions' unleased live runs alone.
        """
        prefix = "pdf-batch-run-"
        with self._write_lock:
            for stage in self.meta_dir.glob(f"{prefix}*"):
                try:
                    if not S_ISDIR(stage.lstat().st_mode):
                        continue
                    marker = stage / "active.lock"
                    try:
                        info = marker.lstat()
                    except FileNotFoundError:
                        pass  # Killed before acquiring the lease or during cleanup.
                    else:
                        if not S_ISREG(info.st_mode) or info.st_nlink != 1:
                            continue
                    # Release before deletion for Windows. Other runs cannot
                    # acquire this directory while we hold the workspace lock.
                    with FileLock(marker, timeout=0):
                        pass
                    rmtree(stage)
                except Timeout:
                    continue
                except OSError as exc:
                    logger.warning(
                        "Cannot remove abandoned PDF batch %s: %s", stage, exc
                    )
            stage = Path(mkdtemp(prefix=prefix, dir=self.meta_dir))
            lease = FileLock(stage / "active.lock")
            lease.acquire()
        try:
            yield stage
        finally:
            with self._write_lock:
                lease.release()
                rmtree(stage)

    @contextmanager
    def batch_articles(self) -> Iterator[None]:
        """Publish full metadata every BATCH_SIZE changes and when the fetch exits."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if not self._batch_depth:
                self.flush()

    @_workspace_write
    def flush(self) -> None:
        """Fold the durable article changes into both JSON snapshots."""
        self._flush_articles()

    def _flush_articles(self) -> None:
        if self._pending_count:
            if self._pending_dois:
                self.doi_index._save(self.doi_index._index)
            self._save_manifest()
            self._pending_path.unlink(missing_ok=True)
            self._pending_dois = {}
            self._pending_articles = {}
            self._pending_count = 0

    def _save_article_change(
        self,
        target: Path | None = None,
        old: Path | None = None,
        *,
        removed: bool = False,
    ) -> None:
        self._pending_count += 1
        # Keep only this batch's DOI entries and absolute counters. Replay
        # is safe even after a stop between publishing the two snapshots.
        pending = {
            "count": self._pending_count,
            "dois": self._pending_dois,
            "articles": self._pending_articles,
            "statistics": self.manifest.statistics,
            "updated": self.manifest.updated,
        }
        if target is None:
            _write_json_atomically(self._pending_path, pending)
        else:
            pending["article"] = target.relative_to(self.path).as_posix()
            if removed:
                # Versions that don't know "removed" require "reclassified",
                # so they refuse this record instead of keeping the file.
                pending["removed"] = True
            else:
                pending["reclassified"] = old is not None
                if old is not None:
                    pending["previous_article"] = old.relative_to(self.path).as_posix()
            _write_json_atomically(self._publication_path, pending)
            self._finish_publication(pending)
        if self._batch_depth and self._pending_count < self.BATCH_SIZE:
            return
        self._flush_articles()

    @property
    def manifest(self) -> WorkspaceManifest:
        """Get workspace manifest, loading if needed."""
        self._refresh_for_read()
        assert self._manifest is not None
        return self._manifest

    @property
    def doi_index(self) -> DOIIndex:
        """Get DOI index, loading if needed."""
        self._refresh_for_read()
        assert self._doi_index is not None
        return self._doi_index

    def _refresh_for_read(self) -> None:
        with self._state_lock:
            if not self._write_lock.is_locked:
                self._refresh_metadata()

    def _read_manifest(self) -> WorkspaceManifest:
        """Load manifest from disk."""
        manifest_path = self.meta_dir / self.MANIFEST_FILE
        try:
            with open(manifest_path, encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, NotADirectoryError):
            return WorkspaceManifest()
        return WorkspaceManifest.from_dict(data)

    def _save_manifest(self) -> None:
        """Save manifest to disk."""
        manifest_path = self.meta_dir / self.MANIFEST_FILE
        try:
            _write_json_atomically(manifest_path, self.manifest.to_dict())
        except BaseException:
            # Discard unsaved counters and update dates, including on Ctrl-C.
            self._manifest = None
            raise

    def _get_next_search_id(self) -> str:
        """Get next search ID."""
        searches_dir = self.meta_dir / self.SEARCHES_DIR
        # Find highest existing search number
        max_num = 0
        for search_file in _search_files(searches_dir):
            try:
                num = int(search_file.stem.split("_")[1])
                max_num = max(max_num, num)
            except (IndexError, ValueError):
                continue

        return f"search_{max_num + 1:03d}"

    @classmethod
    def init(
        cls,
        path: Path | str,
        name: str | None = None,
    ) -> Workspace:
        """Initialize a new workspace directory.

        Creates the workspace directory structure and manifest.

        Args:
            path: Path for the new workspace.
            name: Optional workspace name (defaults to directory name).

        Returns:
            Initialized Workspace instance.

        Raises:
            WorkspaceError: If workspace already exists.
        """
        path = Path(path).resolve()
        meta_dir = path / cls.META_DIR

        if meta_dir.exists():
            raise WorkspaceError(f"Workspace already exists: {path}")

        # Create directory structure
        path.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir()
        (meta_dir / cls.SEARCHES_DIR).mkdir()
        (path / "valid").mkdir()
        (path / "incomplete").mkdir()

        # Create manifest
        now = datetime.now(UTC).isoformat()
        ws = cls(path)
        ws._manifest = WorkspaceManifest(
            version="1.0",
            created=now,
            updated=now,
            name=name or path.name,
            statistics={
                "total_searches": 0,
                "total_valid": 0,
                "total_incomplete": 0,
                "unique_dois": 0,
                "duplicates_skipped": 0,
            },
        )
        ws._save_manifest()

        logger.info("Initialized workspace: %s", path)
        return ws

    @classmethod
    def load(cls, path: Path | str) -> Workspace:
        """Load an existing workspace.

        Args:
            path: Path to workspace directory.

        Returns:
            Loaded Workspace instance.

        Raises:
            WorkspaceError: If path is not a valid workspace.
        """
        path = Path(path).resolve()
        meta_dir = path / cls.META_DIR

        if not meta_dir.exists():
            raise WorkspaceError(f"Not a workspace: {path}")

        return cls(path)

    @classmethod
    def load_or_init(
        cls,
        path: Path | str,
        name: str | None = None,
    ) -> Workspace:
        """Load existing workspace or initialize new one.

        Args:
            path: Path to workspace directory.
            name: Optional workspace name (for new workspaces).

        Returns:
            Workspace instance.
        """
        path = Path(path).resolve()
        if (path / cls.META_DIR).exists():
            return cls.load(path)
        return cls.init(path, name)

    def is_workspace(self) -> bool:
        """Check if this path is a valid workspace.

        Returns:
            True if path contains workspace metadata.
        """
        return self.meta_dir.exists() and (self.meta_dir / self.MANIFEST_FILE).exists()

    def has_doi(self, doi: str) -> bool:
        """Check if DOI already exists in workspace.

        Args:
            doi: DOI to check.

        Returns:
            True if DOI exists (case-insensitive).
        """
        return self.doi_index.contains(doi)

    def has_other_pdf_source(self, doi: str, filename: str, pdf_sha1: str) -> bool:
        """Check whether a DOI belongs to an article other than this local PDF."""
        entry = self.doi_index.get(doi)
        if entry is None:
            return False
        return (
            entry.get("source") != "pdf"
            or Path(_stored_article_name(entry.get("file", ""))).name != filename
            # Older entries identify a PDF by its stem and eight hash digits.
            or entry.get("pdf_sha1", pdf_sha1) != pdf_sha1
        )

    def _batch_holder(self, entry: dict[str, Any], plan: DOIPlan) -> str | None:
        """The article name, if a DOI entry is an article `plan` may take from.

        The run replaces or removes every article named in `plan.articles`,
        whichever PDF the entry says saved it.
        """
        if entry.get("source") != "pdf":
            return None
        name = Path(_stored_article_name(entry.get("file", ""))).name
        # The plan's spelling: the file may be spelled otherwise on disk.
        return next((a for a in plan.articles if _same_name(a, name)), None)

    def may_take(self, doi: str, filename: str, plan: DOIPlan) -> bool:
        """Whether a batch PDF's article `filename` may take `doi` from its holder.

        The holder must be an article of the batch that `plan` lets give up
        its DOIs, and the plan must give the DOI to `filename`.
        """
        entry = self.doi_index.get(doi)
        key = self.doi_index._normalize_doi(doi)
        return (
            entry is not None
            and self._batch_holder(entry, plan) is not None
            and plan.owners.get(key) == filename
        )

    def plan_pdf_batch(
        self,
        claims: Sequence[tuple[str, str, str | None]],
        search_id: str,
    ) -> tuple[DOIPlan, list[bool]]:
        """Decide which of a `pdf batch` run's extractions are saved (#71).

        Each DOI goes to the first PDF in input order that claims it, as in
        a fresh run, except that an article keeps a DOI its PDF still claims,
        and a DOI held by an article this run can't change stays there:
        another source's article, the article of a PDF that isn't in the run
        or wasn't extracted, or an article kept for one of these reasons. A
        PDF whose DOI is held that way isn't saved, and its earlier article
        is kept, so the DOIs that article holds stay too; the plan is made
        again until nothing more is kept.

        Args:
            claims: For each PDF extracted, in input order: article name, PDF
                digest, and the DOI of the new extraction or None.
            search_id: As for `DOIPlan`.

        Returns:
            The plan, and for each claim whether its extraction is saved. One
            that isn't is a duplicate of its DOI's article.
        """
        index = self.doi_index
        sha1s: dict[str, str] = {}
        for name, sha1, _ in claims:
            sha1s.setdefault(name, sha1)
        keys = [index._normalize_doi(doi) if doi else None for _, _, doi in claims]
        claiming = {
            (name, key)
            for (name, _, _), key in zip(claims, keys, strict=True)
            if key is not None
        }
        kept: set[str] = set()
        while True:
            plan = DOIPlan({}, sha1s, set(sha1s) - kept, search_id)
            saves = []
            newly_kept = set()
            for (name, _, _), key in zip(claims, keys, strict=True):
                if name in kept:
                    saves.append(False)
                    continue
                if key is None:
                    saves.append(True)
                    continue
                if key in plan.owners:
                    # A later claimant, or an identical copy of the PDF.
                    saves.append(False)
                    continue
                entry = index.get(key)
                holder = self._batch_holder(entry, plan) if entry else None
                if (
                    entry is None
                    or holder == name
                    or (holder is not None and (holder, key) not in claiming)
                ):
                    plan.owners[key] = name
                    saves.append(True)
                    continue
                saves.append(False)
                if holder is None and (
                    entry.get("source") == "pdf" or self.doi_owner_file(key) is None
                ):
                    # The DOI's article may be this paper's: keep this one.
                    newly_kept.add(name)
            if not newly_kept:
                return plan, saves
            kept |= newly_kept

    def _planned_file(self, name: str) -> Path | None:
        """The existing article named `name`."""
        for class_dir in (self.valid_dir, self.incomplete_dir):
            path = class_dir / name
            if _is_regular_file(path):
                return self._existing_spelling(path)
        return None

    def _forget_articles(self, paths: set[Path], plan: DOIPlan | None = None) -> None:
        """Drop the DOI entries of articles, given by their on-disk spelling.

        With a `plan`, a DOI that a batch PDF claims moves to that PDF's
        existing article instead, which holds the same paper: the DOI stays
        indexed until the PDF's new extraction is saved.
        """
        aliases = {
            normalize("NFC", path.relative_to(self.path).as_posix()).casefold()
            for path in paths
        }
        for replaced in paths:
            name = replaced.relative_to(self.path).as_posix()
            self.manifest.articles.pop(name, None)
            self._pending_articles[name] = None
        index = self.doi_index._index
        removed = []
        for key, record in index.items():
            stored = _stored_article_name(record.get("file", ""))
            if (
                normalize("NFC", stored).casefold() in aliases
                and self._existing_spelling(self.path / stored) in paths
            ):
                removed.append(key)
        for key in removed:
            owner = plan.owners.get(key) if plan is not None else None
            # An article being replaced isn't planned to hold any DOI but the
            # one its replacement then takes.
            path = self._planned_file(owner) if owner is not None else None
            if path is None:
                del index[key]
                self._pending_dois[key] = None
                continue
            assert plan is not None and owner is not None
            entry = self.doi_index._entry(
                path.relative_to(self.path).as_posix(), "pdf", plan.search_id
            )
            entry["pdf_sha1"] = plan.sha1s[owner]
            self._pending_dois[key] = index[key] = entry

    def doi_owner_file(self, doi: str) -> Path | None:
        """The saved file of the article that owns `doi`, if it exists.

        Returns:
            The file as the DOI index names it, or None when no article owns
            `doi` or the owner's file is missing.
        """
        entry = self.doi_index.get(doi)
        if entry is None:
            return None
        try:
            owner = self._article_path(str(entry.get("file", "")))
        except WorkspaceError:
            return None
        return owner if owner.is_file() else None

    def _owns(self, doi: str, owner: Path) -> bool:
        """Whether `owner` is the file of the article that owns `doi`."""
        current = self.doi_owner_file(doi)
        identity = file_identity(owner)
        return (
            current is not None
            and identity is not None
            and file_identity(current) == identity
        )

    def earlier_pdf_articles(
        self,
        doi: str,
        filename: str,
        current: Collection[tuple[int, int]] = (),
    ) -> list[Path]:
        """Articles named `filename` other than the article that owns `doi`.

        `filename` is a local PDF's article name. When the PDF's new
        extraction has a DOI that another article owns, these are what an
        earlier extraction of the PDF saved under another DOI or none.
        Articles whose `file_identity` is in `current` hold an extraction
        from this run, such as an identical copy's, so they aren't earlier.
        """
        owner = self.doi_owner_file(doi)
        owner_identity = file_identity(owner) if owner is not None else None
        earlier = []
        for class_dir in (self.valid_dir, self.incomplete_dir):
            path = class_dir / filename
            identity = file_identity(path)
            # On a case-insensitive volume the owner may be this file by
            # another spelling.
            if identity is None or identity == owner_identity or identity in current:
                continue
            earlier.append(self._existing_spelling(path))
        return earlier

    @_workspace_write
    def remove_earlier_pdf_articles(
        self,
        doi: str,
        filename: str,
        owner: Path,
        current: Collection[tuple[int, int]] = (),
        plan: DOIPlan | None = None,
    ) -> list[Path]:
        """Remove what an earlier extraction of a local PDF saved.

        A PDF's new extraction isn't saved when its DOI belongs to another
        article, so the articles its earlier extraction saved under another
        DOI or none are ones a fresh run wouldn't have. They are removed,
        with their DOI entries and counts, only while `owner` is still the
        article that owns `doi` and its file exists. The caller decides that
        `owner` is current; another process may have changed it since.

        Args:
            doi: DOI of the PDF's new extraction.
            filename: The PDF's article name.
            owner: The article the caller found owning `doi`.
            current: As for `earlier_pdf_articles`.
            plan: The run's plan: DOIs the removed articles hold that another
                PDF claims move to its article (see `_forget_articles`).

        Returns:
            The removed articles.

        Raises:
            WorkspaceError: An article is a link out of its folder. Nothing
                is removed.
        """
        if not self._owns(doi, owner):
            return []
        removed = self.earlier_pdf_articles(doi, filename, current)
        for path in removed:
            # Check before journaling: a record naming a path that leaves
            # its folder can't be finished, so the workspace wouldn't open.
            self._article_path(path.relative_to(self.path).as_posix())
        stats = self.manifest.statistics
        for path in removed:
            self._forget_articles({path}, plan)
            count = (
                "total_valid" if path.parent == self.valid_dir else "total_incomplete"
            )
            stats[count] = max(0, stats.get(count, 0) - 1)
            stats["unique_dois"] = len(self.doi_index)
            self.manifest.updated = datetime.now(UTC).isoformat()
            self._save_article_change(path, removed=True)
            logger.debug("Removed earlier PDF article from workspace: %s", path)
        return removed

    @_workspace_write
    def record_duplicate_skip(self, doi: str) -> None:
        """Record that a duplicate DOI was skipped.

        Call this when a fetcher skips an article because has_doi() returned True.
        This ensures workspace statistics accurately reflect all skipped duplicates.

        Args:
            doi: The DOI that was skipped.
        """
        self._record_duplicate_skip(doi)

    def _record_duplicate_skip(self, doi: str) -> None:
        self.manifest.statistics["duplicates_skipped"] = (
            self.manifest.statistics.get("duplicates_skipped", 0) + 1
        )
        self._save_article_change()
        logger.debug("Recorded duplicate skip for DOI: %s", doi)

    @_workspace_write
    def add_file(
        self,
        jats_content: str,
        doi: str | None,
        source: str,
        search_id: str,
        is_valid: bool,
        filename: str | None = None,
        *,
        publication_types: list[str] | None = None,
        publisher_jats: bool | None = None,
        pdf_sha1: str | None = None,
        plan: DOIPlan | None = None,
    ) -> Path | None:
        """Add a JATS file to the workspace.

        Args:
            jats_content: JATS XML content.
            doi: DOI of the article (optional).
            source: Source that provided the file (e.g., "pmc", "biorxiv").
            search_id: ID of the search that fetched this file.
            is_valid: True if file passes validation.
            filename: Optional filename (auto-generated if not provided).
            publication_types: Source-provided publication type labels.
            publisher_jats: Read publisher-provided article type and subject headings.
                Defaults to true for PMC and Europe PMC.
            pdf_sha1: Full input digest when updating the extraction of a local PDF.
            plan: For a `pdf batch` run, its plan: the article may take its DOI
                from another of the batch's articles, and DOIs the replaced
                article holds move as `_forget_articles` describes.

        Returns:
            Path to written file, or None if skipped (duplicate DOI).
        """
        # Check for duplicate DOI
        if (
            doi
            and self.has_doi(doi)
            and (
                pdf_sha1 is None
                or filename is None
                or (
                    self.has_other_pdf_source(doi, filename, pdf_sha1)
                    and not (plan is not None and self.may_take(doi, filename, plan))
                )
            )
        ):
            logger.debug("Skipping duplicate DOI: %s", doi)
            self._record_duplicate_skip(doi)
            return None

        # Determine target directory
        target_dir = self.valid_dir if is_valid else self.incomplete_dir

        # Generate filename if not provided
        if filename is None:
            if doi:
                # Create filename from DOI
                safe_doi = doi.replace("/", "_").replace(":", "_")
                filename = f"{source}_{safe_doi}.xml"
            else:
                # Generate timestamp-based filename
                ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{source}_{ts}.xml"

        target_path = self._existing_spelling(
            self._article_path((Path(target_dir.name) / filename).as_posix())
        )
        target_exists = _is_regular_file(target_path)
        if not target_exists and _lexists(target_path):
            if S_ISDIR(target_path.lstat().st_mode):
                raise IsADirectoryError(
                    errno.EISDIR, "Not a workspace article", str(target_path)
                )
            raise WorkspaceError(f"Not a regular workspace article: {target_path}")
        opposite = self.incomplete_dir if is_valid else self.valid_dir
        reclassified = pdf_sha1 is not None and _is_regular_file(opposite / filename)
        # Looked up before staging, so that an error here leaves nothing behind.
        old_path = (
            self._existing_spelling(opposite / filename) if reclassified else None
        )
        if (
            doi
            and pdf_sha1
            and self.has_doi(doi)
            and target_exists
            and not reclassified
            # The DOI may still be another of the batch's articles' (see `plan`).
            and not self.has_other_pdf_source(doi, filename, pdf_sha1)
            and target_path.read_bytes()
            == jats_content.replace("\n", os.linesep).encode("utf-8")
        ):
            self._record_duplicate_skip(doi)
            return None

        # Stage the bytes fully before publishing the recovery record. The old
        # target remains visible until we can finish both XML and metadata.
        target_path.parent.mkdir(parents=True, exist_ok=True)
        staged = target_path.with_name(_STAGE_NAME)
        staged.unlink(missing_ok=True)
        try:
            staged.write_text(jats_content, encoding="utf-8")
            if target_exists:
                os.close(os.open(target_path, os.O_WRONLY))
                copymode(target_path, staged)
            if reclassified:
                # Delete a copy an earlier move couldn't, so that any copy
                # set aside once this move is journaled is this article's.
                (opposite / filename).with_name(_SET_ASIDE_NAME).unlink(missing_ok=True)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

        rel_path = target_path.relative_to(self.path).as_posix()
        if target_exists or reclassified:
            replaced = {target_path}
            if old_path is not None:
                replaced.add(old_path)
            self._forget_articles(replaced, plan)
        if doi:
            key = self.doi_index._normalize_doi(doi)
            entry = self.doi_index._entry(rel_path, source, search_id)
            if pdf_sha1 is not None:
                entry["pdf_sha1"] = pdf_sha1
            self._pending_dois[key] = self.doi_index._index[key] = entry

        from .publication_types import jats_labels, type_metadata

        labels = list(publication_types or [])
        if not labels and source in ("arxiv", "biorxiv", "medrxiv", "chemrxiv"):
            labels = ["Preprint"]
        evidence = {source: labels}
        if publisher_jats is None:
            publisher_jats = source in ("pmc", "europepmc")
        if publisher_jats:
            evidence["jats"] = jats_labels(jats_content)
        info = type_metadata(evidence)
        self._pending_articles[rel_path] = self.manifest.articles[rel_path] = info
        stats = self.manifest.statistics
        if not target_exists:
            count = "total_valid" if is_valid else "total_incomplete"
            stats[count] = stats.get(count, 0) + 1
        if reclassified:
            old_count = "total_incomplete" if is_valid else "total_valid"
            stats[old_count] = max(0, stats.get(old_count, 0) - 1)
        stats["unique_dois"] = len(self.doi_index)
        self.manifest.updated = datetime.now(UTC).isoformat()
        try:
            self._save_article_change(target_path, old_path)
        except BaseException:
            if not _lexists(self._publication_path):
                staged.unlink(missing_ok=True)
            raise

        logger.debug("Added file to workspace: %s", target_path)
        return target_path

    def saved_pmc_articles(self) -> dict[str, list[str]]:
        """Index saved PMC IDs by their actual paths, including older workspaces."""
        from .common import normalize_pmcid

        articles: dict[str, list[str]] = {}
        metadata = self.manifest.articles
        for folder in (self.valid_dir, self.incomplete_dir):
            for path in folder.glob("*.xml"):
                if not path.stem.upper().startswith("PMC") or not _is_regular_file(
                    path
                ):
                    continue
                name = path.relative_to(self.path).as_posix()
                evidence = metadata.get(name, {}).get("source_types", {})
                if evidence and not ({"pmc", "europepmc"} & evidence.keys()):
                    continue
                with suppress(ValueError):
                    articles.setdefault(normalize_pmcid(path.stem), []).append(name)
        return articles

    @_workspace_write
    def refresh_types(self, name: str, source: str, labels: list[str] | None) -> bool:
        """Return False if incomplete source evidence would erase known labels."""
        from .publication_types import jats_labels, type_metadata

        path = self._article_path(name)
        if not _is_regular_file(path):
            return True
        old = self.manifest.articles.get(name, {})
        evidence = dict(old.get("source_types", {}))
        if evidence and not ({"pmc", "europepmc"} & evidence.keys()):
            return True
        if labels is None and evidence.get(source):
            return False
        if "jats" not in evidence:
            evidence["jats"] = jats_labels(path.read_text(encoding="utf-8"))
        evidence[source] = labels or []
        info = type_metadata(evidence)
        if old != info:
            self._pending_articles[name] = self.manifest.articles[name] = info
            self.manifest.updated = datetime.now(UTC).isoformat()
            self._save_article_change()
        return True

    def _author_decision_path(self, key: str) -> Path:
        if len(key) != 16 or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError("Invalid author profile key")
        return self.meta_dir / "author-decisions" / f"{key}.json"

    def get_author_decisions(self, key: str) -> dict[str, Any]:
        """Load a consistent snapshot of a saved author's decisions."""
        try:
            with self._author_decision_path(key).open(encoding="utf-8") as stream:
                history: dict[str, Any] = json.load(stream)
                return history
        except FileNotFoundError:
            return {}

    def record_author_decisions(
        self, key: str, matcher: AuthorMatcher, papers: Sequence[AuthorPaper]
    ) -> list[dict[str, Any]]:
        """Score new name matches and atomically extend this profile's history."""
        with self._writing():
            history = self.get_author_decisions(key)
            history["profile"] = asdict(matcher)
            rows = matcher.decide(papers, history)
            _write_json_atomically(self._author_decision_path(key), history)
            return rows

    @_workspace_write
    def remember_planned_author_matches(
        self, matcher: AuthorMatcher, rows: list[dict[str, Any]]
    ) -> None:
        """Save the seed decisions that were made before a citation plan was fetched."""
        history = self.get_author_decisions(matcher.key)
        history["profile"] = asdict(matcher)
        previous = history.setdefault("decisions", {})
        for row in rows:
            previous.setdefault(row["id"], row)
        _write_json_atomically(self._author_decision_path(matcher.key), history)

    @_workspace_write
    def record_search(
        self,
        config: dict[str, Any],
        command: str,
        stats: dict[str, int],
    ) -> str:
        """Record a search execution.

        Args:
            config: Search configuration dict.
            command: Original command line.
            stats: Search statistics.

        Returns:
            Search ID for this search.
        """
        self._flush_articles()
        search_id = self._get_next_search_id()

        record = SearchRecord(
            id=search_id,
            timestamp=datetime.now(UTC).isoformat(),
            config=config,
            command=command,
            statistics=stats,
        )

        # Save search record
        searches_dir = self.meta_dir / self.SEARCHES_DIR
        searches_dir.mkdir(parents=True, exist_ok=True)
        search_file = searches_dir / f"{search_id}.json"
        with open(search_file, "w", encoding="utf-8") as f:
            json.dump(record.to_dict(), f, indent=2)

        # Update manifest
        self.manifest.statistics["total_searches"] = (
            self.manifest.statistics.get("total_searches", 0) + 1
        )
        self.manifest.updated = datetime.now(UTC).isoformat()
        self._save_manifest()

        logger.info("Recorded search %s in workspace", search_id)
        return search_id

    def get_searches(self) -> list[SearchRecord]:
        """Get all search records.

        Returns:
            List of SearchRecord objects, ordered by timestamp (newest first).
        """
        searches: list[SearchRecord] = []
        searches_dir = self.meta_dir / self.SEARCHES_DIR

        for search_file in _search_files(searches_dir):
            try:
                with open(search_file, encoding="utf-8") as f:
                    data = json.load(f)
                    searches.append(SearchRecord.from_dict(data))
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Failed to load search record %s: %s", search_file, e)

        # Sort by timestamp (newest first)
        searches.sort(key=lambda s: s.timestamp, reverse=True)
        return searches

    def get_statistics(self) -> dict[str, Any]:
        """Get workspace statistics.

        Returns:
            Statistics dict including:
            - name: Workspace name
            - path: Workspace path
            - created: Creation timestamp
            - updated: Last update timestamp
            - total_searches: Number of searches
            - total_valid: Number of valid files
            - total_incomplete: Number of incomplete files
            - unique_dois: Number of unique DOIs
            - duplicates_skipped: Number of duplicates skipped
        """
        # Recount files to ensure accuracy
        self._refresh_for_read()
        valid_count = sum(1 for _ in iter_saved_articles(self.valid_dir))
        incomplete_count = sum(1 for _ in iter_saved_articles(self.incomplete_dir))

        return {
            "name": self.manifest.name,
            "path": str(self.path),
            "created": self.manifest.created,
            "updated": self.manifest.updated,
            "total_searches": self.manifest.statistics.get("total_searches", 0),
            "total_valid": valid_count,
            "total_incomplete": incomplete_count,
            "unique_dois": len(self.doi_index),
            "duplicates_skipped": self.manifest.statistics.get("duplicates_skipped", 0),
        }

    def has_file(self, filename: str) -> bool:
        """Check if a file of this name is in ``valid/`` or ``incomplete/``.

        Args:
            filename: File name, such as ``PMC123.xml``.

        Returns:
            True if either folder has the file.
        """
        self._refresh_for_read()
        return (self.valid_dir / filename).is_file() or (
            self.incomplete_dir / filename
        ).is_file()

    @_workspace_write
    def clear(self, keep_history: bool = False) -> None:
        """Clear workspace contents.

        Removes the files, the DOI index and everything that describes
        them: the update dates of ``--update``, the checkpoints of
        unfinished fetches, and the saved expansion plan. A later
        ``--update`` or ``--resume`` then fetches everything again.

        Args:
            keep_history: If True, keep search history but clear files.
        """
        import shutil

        from .fetch import _PLAN_FILENAME

        self._flush_articles()
        # Clear files
        if self.valid_dir.exists():
            shutil.rmtree(self.valid_dir)
        if self.incomplete_dir.exists():
            shutil.rmtree(self.incomplete_dir)

        originals = self.path / "pdfs" / "osti"
        if (
            not originals.parent.is_symlink()
            and not originals.is_symlink()
            and originals.is_dir()
        ):
            for pdf in originals.glob("*.pdf"):
                if (
                    pdf.stem.isascii()
                    and pdf.stem.isdecimal()
                    and (pdf.is_symlink() or pdf.is_file())
                ):
                    pdf.unlink()

        # Recreate directories
        self.valid_dir.mkdir()
        self.incomplete_dir.mkdir()

        # Clear filename reservations along with the files they refer to.
        from .preprint_files import NAME_DATABASE

        (self.meta_dir / NAME_DATABASE).unlink(missing_ok=True)
        self.doi_index._save({})

        # Each source's checkpoint, and the one file older versions shared
        for checkpoint in self.meta_dir.glob("checkpoint*.json"):
            checkpoint.unlink(missing_ok=True)
        (self.path / _PLAN_FILENAME).unlink(missing_ok=True)
        # The update dates describe the files just removed
        self.manifest.source_records = {}
        self.manifest.articles = {}

        if not keep_history:
            # Clear the saved author decisions along with their search history.
            decisions = self.meta_dir / "author-decisions"
            if decisions.is_dir():
                shutil.rmtree(decisions)
            # Clear search history
            searches_dir = self.meta_dir / self.SEARCHES_DIR
            if searches_dir.exists():
                shutil.rmtree(searches_dir)
                searches_dir.mkdir()

            # Reset statistics
            self.manifest.statistics = {
                "total_searches": 0,
                "total_valid": 0,
                "total_incomplete": 0,
                "unique_dois": 0,
                "duplicates_skipped": 0,
            }
        else:
            # Keep search count, reset file counts
            self.manifest.statistics["total_valid"] = 0
            self.manifest.statistics["total_incomplete"] = 0
            self.manifest.statistics["unique_dois"] = 0
            self.manifest.statistics["duplicates_skipped"] = 0

        self.manifest.updated = datetime.now(UTC).isoformat()
        self._save_manifest()

        logger.info("Cleared workspace: %s (keep_history=%s)", self.path, keep_history)

    @_workspace_write
    def update_source_record(
        self,
        source: str,
        papers_fetched: int,
        config_hash: str | None = None,
        searched_at: str | None = None,
        *,
        retry_pmcids: tuple[list[str], list[str]] | None = None,
    ) -> None:
        """Update or create a source fetch record.

        Call this after a complete fetch from a source: its search
        succeeded and every paper it found was saved or already in the
        workspace. Each query's update window overlaps its last search by a week.

        Args:
            source: Source name (e.g., "europepmc", "biorxiv").
            papers_fetched: Number of papers fetched in this operation.
            config_hash: Hash of the original search, before adding update dates.
            retry_pmcids: Previously pending and still failing expansion seeds.
            searched_at: ISO timestamp of when the fetch's search ran.
                Defaults to now.
        """
        self._flush_articles()
        now = datetime.now(UTC).isoformat()
        last_fetch = searched_at or now

        record = self.manifest.source_records.setdefault(
            source, SourceFetchRecord(source, "", "", 0)
        )
        if last_fetch >= record.last_fetch:
            record.last_fetch = last_fetch
            record.last_config_hash = config_hash or ""
        record.papers_fetched += papers_fetched
        if config_hash:
            previous = record.search_dates.get(config_hash, "")
            record.search_dates[config_hash] = max(last_fetch, previous)
            if retry_pmcids is not None:
                attempted, failed = retry_pmcids
                pending = set(record.expansion_retries.get(config_hash, []))
                if last_fetch >= previous:
                    pending.difference_update(attempted)
                pending.update(failed)
                if pending:
                    record.expansion_retries[config_hash] = sorted(pending)
                else:
                    record.expansion_retries.pop(config_hash, None)

        self.manifest.updated = now
        self._save_manifest()
        logger.debug(
            "Updated source record for %s: %d papers",
            source,
            papers_fetched,
        )

    def get_source_record(self, source: str) -> SourceFetchRecord | None:
        """Get the fetch record for a source.

        Args:
            source: Source name (e.g., "europepmc", "biorxiv").

        Returns:
            SourceFetchRecord if source has been fetched, None otherwise.
        """
        return self.manifest.source_records.get(source)

    def get_last_fetch_date(self, source: str) -> str | None:
        """Get the last fetch date for a source.

        Args:
            source: Source name (e.g., "europepmc", "biorxiv").

        Returns:
            ISO date string (YYYY-MM-DD) or None if no previous fetch.
        """
        record = self.get_source_record(source)
        if record and record.last_fetch:
            # Extract date portion from ISO timestamp
            return record.last_fetch[:10]
        return None

    def get_update_since(self, source: str, config_hash: str) -> str | None:
        """Overlap the previous complete search by a week for indexing delays.

        Older workspaces only kept a source-wide date. Replaying each search
        once establishes its own date without skipping another search's papers.
        """
        record = self.get_source_record(source)
        last = record.search_dates.get(config_hash) if record else None
        if last:
            return (date.fromisoformat(last[:10]) - timedelta(days=7)).isoformat()
        return None

    def build_tarball(
        self,
        output_path: Path | str,
        include_incomplete: bool = False,
        compression: str = "gz",
        *,
        publish_path: Path | None = None,
    ) -> dict[str, Any]:
        """Build tarball from workspace contents.

        Args:
            output_path: Output tarball path.
            include_incomplete: If True, include incomplete files.
            compression: Compression type - "gz", "bz2", or "none".
            publish_path: Final destination when writing to a staged file.

        Returns:
            Statistics dict with keys:
            - files_included: Number of files added
            - bytes: Tarball size in bytes
            - valid_count: Number of valid files
            - incomplete_count: Number of incomplete files
        """
        from .common import create_jats_tarball

        self._refresh_for_read()
        output_path = Path(output_path)
        self._check_tarball_destinations(
            (publish_path, output_path), include_incomplete
        )

        stats = create_jats_tarball(
            self.path,
            output_path,
            include_incomplete=include_incomplete,
            compression=compression,
            publish_path=publish_path,
        )

        logger.info(
            "Built tarball: %s (%d files, %d bytes)",
            output_path,
            stats["files_included"],
            stats["bytes"],
        )

        return stats

    def _check_tarball_destinations(
        self, destinations: tuple[Path | None, Path], include_incomplete: bool
    ) -> None:
        """Protect workspace state and papers omitted from the archive."""
        from .fetch import _PLAN_FILENAME

        plan_path = self.path / _PLAN_FILENAME
        identities = {}
        for destination in destinations:
            if destination is None:
                continue
            resolved = destination.resolve()
            if resolved == plan_path:
                raise ValueError(
                    f"Archive destination is the workspace expansion plan: {destination}"
                )
            parent = destination.parent.resolve()
            ancestors = {parent, *parent.parents, resolved, *resolved.parents}
            # samefile also recognizes alternate case on macOS and Windows.
            if any(p.is_dir() and p.samefile(self.meta_dir) for p in ancestors):
                raise ValueError(
                    f"Archive destination is inside workspace metadata: {destination}"
                )
            if destination.exists():
                st = destination.stat()
                identities[st.st_dev, st.st_ino] = destination
        if not identities:
            return
        excluded = (
            () if include_incomplete else iter_saved_articles(self.incomplete_dir)
        )
        for source in chain((plan_path,), self.meta_dir.rglob("*"), excluded):
            try:
                st = source.stat()
            except FileNotFoundError:
                continue  # A temporary metadata file may have been published.
            if (destination := identities.get((st.st_dev, st.st_ino))) is not None:
                raise ValueError(
                    f"Archive destination {destination} aliases a workspace input: {source}"
                )
