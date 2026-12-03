"""Checkpoint system for resuming interrupted fetches."""

from __future__ import annotations

__all__ = [
    "CheckpointError",
    "compute_config_hash",
    "FetchCheckpoint",
]

import hashlib
import json
import logging
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CheckpointError(Exception):
    """Checkpoint-related errors."""


def compute_config_hash(config: dict[str, Any]) -> str:
    """Compute SHA256 hash of config for change detection.

    Args:
        config: Configuration dictionary.

    Returns:
        Hex string of SHA256 hash.
    """
    # Sort keys for deterministic ordering
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


def trim_search_results(articles: list, limit: int | None) -> bool:
    """Drop the lookahead record and report whether the search was capped."""
    if limit and len(articles) > limit:
        del articles[limit:]
        logger.warning(
            "Search exceeded its limit of %d results. The workspace update date "
            "will stay unchanged. Raise or remove the limit to cover all matches.",
            limit,
        )
        return True
    return False


@dataclass
class _CheckpointFields:
    """Constructor and serialized checkpoint fields shared with older callers."""

    checkpoint_id: str
    config_hash: str
    source: str
    total_expected: int
    completed: list[str]
    failed: list[dict[str, str]]  # [{"id": "...", "error": "..."}]
    started: str
    last_update: str
    config: dict[str, Any]
    output_path: str = ""

    # Internal tracking (not serialized)
    _save_counter: int = field(default=0, repr=False, compare=False)
    _last_save_time: float = field(default=0.0, repr=False, compare=False)

    # Save every N completions or M seconds
    SAVE_INTERVAL_COUNT: int = 10
    SAVE_INTERVAL_SECONDS: float = 30.0


class FetchCheckpoint(_CheckpointFields):
    """Checkpoint for resuming interrupted fetches.

    Tracks progress of a fetch operation, allowing resumption after
    interruption. Stores completed/failed paper IDs and the original
    config for change detection.

    Attributes:
        checkpoint_id: UUID for this fetch operation.
        config_hash: SHA256 hash of search config (for change detection).
        source: Current source being fetched (e.g., "europepmc").
        total_expected: Total papers expected from this source.
        completed: List of completed paper IDs (DOIs/PMCIDs).
        failed: List of failed paper IDs with error messages.
        started: ISO timestamp when fetch started.
        last_update: ISO timestamp of last progress update.
        config: Full search config snapshot for reproducibility.
        output_path: Output directory path (for validation).
    """

    # Fetches own their progress and use insertion-ordered dictionaries. A
    # Python caller can also supply or edit public lists. Once a list escapes,
    # keep using that very list, including edits to individual failure records.
    _completed: list[str] | dict[str, None]
    _failed: list[dict[str, str]] | dict[str, dict[str, str]]

    @property
    def completed(self) -> list[str]:
        if isinstance(self._completed, dict):
            self._completed = list(self._completed)
        return self._completed

    @completed.setter
    def completed(self, ids: list[str]) -> None:
        self._completed = ids

    @property
    def failed(self) -> list[dict[str, str]]:
        if isinstance(self._failed, dict):
            self._failed = list(self._failed.values())
        return self._failed

    @failed.setter
    def failed(self, failures: list[dict[str, str]]) -> None:
        self._failed = failures

    def _index_progress(self) -> FetchCheckpoint:
        completed = dict.fromkeys(self.completed)
        failed = {row["id"]: row for row in self.failed}
        # Older callers could save duplicates. Preserve those lists verbatim.
        if len(completed) == len(self._completed):
            self._completed = completed
        if len(failed) == len(self._failed):
            self._failed = failed
        return self

    @property
    def completed_count(self) -> int:
        return len(self._completed)

    @classmethod
    def create(
        cls,
        config: dict[str, Any],
        source: str,
        total_expected: int,
        output_path: Path | str | None = None,
    ) -> FetchCheckpoint:
        """Create a new checkpoint for a fetch operation.

        Args:
            config: Search configuration dictionary.
            source: Source being fetched (e.g., "europepmc").
            total_expected: Total number of papers expected.
            output_path: Output directory path.

        Returns:
            New FetchCheckpoint instance.
        """
        now = datetime.now(UTC).isoformat()
        return cls(
            checkpoint_id=str(uuid.uuid4()),
            config_hash=compute_config_hash(config),
            source=source,
            total_expected=total_expected,
            completed=[],
            failed=[],
            started=now,
            last_update=now,
            config=config,
            output_path=str(output_path) if output_path else "",
        )._index_progress()

    @classmethod
    def load(cls, path: Path) -> FetchCheckpoint:
        """Load checkpoint from disk.

        Args:
            path: Path to checkpoint JSON file.

        Returns:
            Loaded FetchCheckpoint instance.

        Raises:
            CheckpointError: If checkpoint file is invalid or corrupted.
        """
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise CheckpointError(f"Failed to load checkpoint: {e}") from e

        # Validate required fields
        required_fields = [
            "checkpoint_id",
            "config_hash",
            "source",
            "total_expected",
            "completed",
            "failed",
            "started",
            "last_update",
            "config",
        ]
        for field_name in required_fields:
            if field_name not in data:
                msg = f"Checkpoint missing required field: {field_name}"
                raise CheckpointError(msg)

        if not isinstance(data["completed"], list) or not all(
            isinstance(key, str) for key in data["completed"]
        ):
            raise CheckpointError("Checkpoint completed IDs must be a list of strings")
        if not isinstance(data["failed"], list) or not all(
            isinstance(row, dict) and isinstance(row.get("id"), str)
            for row in data["failed"]
        ):
            raise CheckpointError("Checkpoint failures must contain string IDs")

        return cls(
            checkpoint_id=data["checkpoint_id"],
            config_hash=data["config_hash"],
            source=data["source"],
            total_expected=data["total_expected"],
            completed=data["completed"],
            failed=data["failed"],
            started=data["started"],
            last_update=data["last_update"],
            config=data["config"],
            output_path=data.get("output_path", ""),
        )._index_progress()

    def save(self, path: Path) -> None:
        """Save checkpoint to disk.

        Args:
            path: Path to checkpoint JSON file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "checkpoint_id": self.checkpoint_id,
            "config_hash": self.config_hash,
            "source": self.source,
            "total_expected": self.total_expected,
            "completed": list(self._completed),
            "failed": list(self._failed.values())
            if isinstance(self._failed, dict)
            else self._failed,
            "started": self.started,
            "last_update": self.last_update,
            "config": self.config,
            "output_path": self.output_path,
        }

        # Write atomically via temp file. replace() overwrites an earlier
        # save on every platform; rename() fails on Windows if it exists.
        temp_path = path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        temp_path.replace(path)

        logger.debug(
            "Saved checkpoint: %d/%d completed",
            len(self._completed),
            self.total_expected,
        )

    def mark_complete(self, paper_id: str) -> None:
        """Mark a paper as successfully completed.

        A paper that failed on an earlier run and now succeeds is no longer
        listed as failed.

        Args:
            paper_id: Paper identifier (DOI, PMCID, etc.).
        """
        if isinstance(self._failed, dict):
            self._failed.pop(paper_id, None)
        else:
            self._failed = [row for row in self._failed if row["id"] != paper_id]
        if paper_id not in self._completed:
            if isinstance(self._completed, dict):
                self._completed[paper_id] = None
            else:
                self._completed.append(paper_id)
            self.last_update = datetime.now(UTC).isoformat()
            self._save_counter += 1

    def mark_failed(self, paper_id: str, error: str) -> None:
        """Mark a paper as failed.

        Args:
            paper_id: Paper identifier.
            error: Error message describing the failure.
        """
        # A completed artifact can disappear between runs. A failed repair
        # must keep the checkpoint pending until the record succeeds again.
        if isinstance(self._completed, dict):
            self._completed.pop(paper_id, None)
        elif paper_id in self._completed:
            self._completed.remove(paper_id)
        row = {"id": paper_id, "error": error}
        if isinstance(self._failed, dict):
            existing = self._failed.get(paper_id)
            if existing is not None:
                existing["error"] = error
                return
            self._failed[paper_id] = row
        else:
            for entry in self._failed:
                if entry["id"] == paper_id:
                    entry["error"] = error
                    return
            self._failed.append(row)
        self.last_update = datetime.now(UTC).isoformat()
        self._save_counter += 1

    def is_complete(self, paper_id: str) -> bool:
        """Check if a paper has been completed.

        Args:
            paper_id: Paper identifier to check.

        Returns:
            True if paper was successfully completed.
        """
        return paper_id in self._completed

    def is_failed(self, paper_id: str) -> bool:
        """Check if a paper has failed.

        Args:
            paper_id: Paper identifier to check.

        Returns:
            True if paper failed previously.
        """
        if isinstance(self._failed, dict):
            return paper_id in self._failed
        return any(row["id"] == paper_id for row in self._failed)

    def should_skip(self, paper_id: str) -> bool:
        """Check if a paper should be skipped on resume.

        Only skips completed papers. Failed papers will be retried,
        which is the intended behavior for transient errors.

        Args:
            paper_id: Paper identifier to check.

        Returns:
            True if paper was successfully completed and should be skipped.
        """
        return self.is_complete(paper_id)

    def should_save(self) -> bool:
        """Check if checkpoint should be saved based on interval.

        Returns:
            True if checkpoint should be saved now.
        """
        import time

        # Check count interval
        if self._save_counter >= self.SAVE_INTERVAL_COUNT:
            return True

        # Check time interval
        current_time = time.time()
        return current_time - self._last_save_time >= self.SAVE_INTERVAL_SECONDS

    def save_if_needed(self, path: Path) -> bool:
        """Save checkpoint if interval has been reached.

        Args:
            path: Path to checkpoint file.

        Returns:
            True if checkpoint was saved.
        """
        import time

        if self.should_save():
            self.save(path)
            self._save_counter = 0
            self._last_save_time = time.time()
            return True
        return False

    def reset_save_tracking(self) -> None:
        """Reset save interval tracking after manual save."""
        import time

        self._save_counter = 0
        self._last_save_time = time.time()

    @contextmanager
    def save_on_interrupt(self, path: Path) -> Iterator[None]:
        """Flush completions since the last periodic save on Ctrl-C."""
        try:
            yield
        except KeyboardInterrupt:
            self.save(path)
            raise

    def validate_config(self, config: dict[str, Any]) -> bool:
        """Check if config matches checkpoint config.

        Args:
            config: Configuration to compare against.

        Returns:
            True if configs match.
        """
        new_hash = compute_config_hash(config)
        return new_hash == self.config_hash

    def get_progress(self) -> dict[str, Any]:
        """Get progress statistics.

        Returns:
            Dict with progress info:
            - completed: Number completed
            - failed: Number failed
            - remaining: Number remaining
            - total: Total expected
            - percent: Completion percentage
        """
        completed = len(self._completed)
        failed = len(self._failed)
        remaining = max(0, self.total_expected - completed - failed)
        if self.total_expected > 0:
            percent = completed / self.total_expected * 100
        else:
            percent = 0

        return {
            "completed": completed,
            "failed": failed,
            "remaining": remaining,
            "total": self.total_expected,
            "percent": round(percent, 1),
        }

    def __str__(self) -> str:
        """Human-readable progress string."""
        progress = self.get_progress()
        return (
            f"Checkpoint {self.checkpoint_id[:8]}: "
            f"{progress['completed']}/{progress['total']} completed "
            f"({progress['percent']}%), {progress['failed']} failed"
        )


def get_checkpoint_path(output_dir: Path, source: str) -> Path:
    """Get the checkpoint file path for one source in an output directory.

    Each source has its own file, so sources that share a directory, such
    as a workspace, never overwrite or clear each other's checkpoint.

    Args:
        output_dir: Output directory path.
        source: Source the checkpoint belongs to (e.g., "pmc").

    Returns:
        Path to checkpoint file (.text-fetch/checkpoint-<source>.json).
    """
    return output_dir / ".text-fetch" / f"checkpoint-{source}.json"


def load_checkpoint_if_exists(output_dir: Path, source: str) -> FetchCheckpoint | None:
    """Load a source's checkpoint from an output directory if it exists.

    Args:
        output_dir: Output directory to check.
        source: Source to resume.

    Returns:
        FetchCheckpoint if found and valid, None otherwise. A checkpoint
        whose recorded source is a different one is not used.
    """
    checkpoint_path = get_checkpoint_path(output_dir, source)
    if not checkpoint_path.exists():
        return None

    try:
        checkpoint = FetchCheckpoint.load(checkpoint_path)
    except CheckpointError as e:
        logger.warning("Failed to load checkpoint: %s", e)
        return None

    if checkpoint.source != source:
        logger.warning(
            "Ignoring checkpoint %s: it was written for %s, not %s",
            checkpoint_path,
            checkpoint.source,
            source,
        )
        return None
    return checkpoint


def clear_checkpoint(output_dir: Path, source: str) -> bool:
    """Remove a source's checkpoint file from an output directory.

    Args:
        output_dir: Output directory.
        source: Source whose checkpoint to remove.

    Returns:
        True if checkpoint was removed, False if not found.
    """
    checkpoint_path = get_checkpoint_path(output_dir, source)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        logger.info("Cleared checkpoint: %s", checkpoint_path)
        return True
    return False


def finish_checkpoint(
    checkpoint: FetchCheckpoint, output_dir: Path, paper_ids: Iterable[str]
) -> bool:
    """Save or remove a checkpoint at the end of a fetch.

    The checkpoint is removed only when every paper in ``paper_ids`` is
    complete. Otherwise it is saved, so ``--resume`` skips the completed
    papers and retries the failed and unfinished ones.

    Args:
        checkpoint: The fetch's checkpoint.
        output_dir: Output directory the checkpoint belongs to.
        paper_ids: IDs of every paper the fetch set out to download.

    Returns:
        True if the checkpoint was removed, False if it was saved.
    """
    if all(checkpoint.is_complete(paper_id) for paper_id in paper_ids):
        clear_checkpoint(output_dir, checkpoint.source)
        return True
    checkpoint.save(get_checkpoint_path(output_dir, checkpoint.source))
    return False
