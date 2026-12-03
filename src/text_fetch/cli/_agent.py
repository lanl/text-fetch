"""Support for scripts and AI agents (ADR 0006).

- ``--json`` prints one JSON object on stdout when a command finishes, and
  one JSON error object as the last line of stderr when it fails. Progress
  and other text for people are left out, and warnings the command logs are
  listed in the result. A command in JSON mode never prompts.
- Each error has a stable code, and each code a stable exit status
  (:data:`EXIT_CODES`), with or without ``--json``.
- :func:`confirm` answers yes for ``--yes`` and refuses to prompt in JSON
  mode.
- :func:`require_online` stops a command that needs the network when
  offline mode is on (``--offline``, ``TEXT_FETCH_OFFLINE``,
  ``HF_HUB_OFFLINE`` or ``TRANSFORMERS_OFFLINE``).
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import sys
from collections.abc import Callable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any

import click
from click.core import ParameterSource

SCHEMA_VERSION = 1

# Error codes and the exit status of each. Both are part of the interface:
# add codes, but don't renumber them.
EXIT_CODES: dict[str, int] = {
    "error": 1,
    "usage_error": 2,
    "cap_required": 2,
    "not_found": 3,
    "offline_mode": 4,
    "rate_limited": 5,
    "auth_required": 6,
    "network_error": 7,
    "confirmation_required": 8,
    "interrupted": 130,
}

# Environment variables that turn offline mode on, with Hugging Face's
# spelling of true
OFFLINE_ENV_VARS = ("TEXT_FETCH_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
_TRUE = {"1", "ON", "YES", "TRUE"}

# Warnings kept for a JSON result; the rest are counted
MAX_WARNINGS = 50

_JSON_KEY = "text_fetch.json"

JSON_HELP = (
    "Print the result as one JSON object on stdout, and an error as a JSON "
    "object on the last line of stderr. Never prompts; with --dry-run, only "
    "previews."
)


class AgentError(click.ClickException):
    """A command error with a stable code and exit status.

    Without ``--json`` it is shown as ``Error: <message>``. In JSON mode it
    is shown as a JSON object on stderr.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.exit_code = EXIT_CODES[code]
        self.details = details or {}
        self.json_mode = False
        self.command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "command": self.command,
            "ok": False,
            "error": {
                "code": self.code,
                "message": self.format_message(),
                "exit_code": self.exit_code,
                **self.details,
            },
        }

    def show(self, file: Any = None) -> None:
        if not self.json_mode:
            super().show(file)
            return
        click.echo(dumps(self.to_dict()), file=file, err=file is None)


def is_json(ctx: click.Context | None = None) -> bool:
    """Whether the running command was given ``--json``."""
    ctx = ctx or click.get_current_context(silent=True)
    return bool(ctx and ctx.meta.get(_JSON_KEY))


def given(ctx: click.Context, name: str) -> bool:
    """Whether a parameter was given on the command line or by environment."""
    return ctx.get_parameter_source(name) in (
        ParameterSource.COMMANDLINE,
        ParameterSource.ENVIRONMENT,
    )


def command_name(ctx: click.Context | None) -> str | None:
    """The command's name without the program name, such as ``pmc fetch``."""
    if ctx is None:
        return None
    return " ".join(ctx.command_path.split()[1:]) or None


def dumps(document: Any) -> str:
    """Serialize a result on one line."""
    return json.dumps(document, default=_json_default, ensure_ascii=False)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, set | frozenset | tuple):
        return list(value)
    return str(value)


def json_requested(args: list[str]) -> bool:
    """Whether raw command-line arguments ask for JSON, before any ``--``."""
    if "--" in args:
        args = args[: args.index("--")]
    return "--json" in args


def to_agent_error(exc: BaseException) -> AgentError:
    """Classify an exception that ended a command."""
    if isinstance(exc, AgentError):
        return exc
    if isinstance(exc, click.UsageError):
        error = AgentError("usage_error", exc.format_message())
    elif isinstance(exc, click.ClickException):
        code = _classify(exc.__cause__) if exc.__cause__ else None
        error = AgentError(code or "error", exc.format_message())
    elif isinstance(exc, click.Abort | KeyboardInterrupt):
        error = AgentError("interrupted", "Interrupted")
    else:
        message = str(exc) or type(exc).__name__
        error = AgentError(_classify(exc) or "error", message)
        error.details["type"] = type(exc).__name__
    error.command = getattr(exc, "command", None)
    return error


def _classify(exc: BaseException | None) -> str | None:
    """The error code for a network or file error, or None."""
    import requests

    from ..ncbi import NCBIRateLimitError
    from ..workspace import WorkspaceError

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
    if isinstance(exc, requests.RequestException):
        return "network_error"
    if isinstance(exc, FileNotFoundError):
        return "not_found"
    if isinstance(exc, WorkspaceError):
        return None
    return _classify(exc.__cause__) if exc.__cause__ else None


class _WarningCollector(logging.Handler):
    """Keep the warnings text-fetch logs, for the JSON result."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []
        self.dropped = 0

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.messages) < MAX_WARNINGS:
            try:
                self.messages.append(record.getMessage())
            except Exception:  # a bad log call mustn't fail the command
                self.messages.append(str(record.msg))
        else:
            self.dropped += 1


@contextlib.contextmanager
def _collect_warnings() -> Iterator[_WarningCollector]:
    collector = _WarningCollector()
    logger = logging.getLogger("text_fetch")
    logger.addHandler(collector)
    try:
        yield collector
    finally:
        logger.removeHandler(collector)


def agent_command[F: Callable[..., Any]](f: F) -> F:
    """Add ``--json`` to a command.

    The command returns its result as a dict, or None. In JSON mode the
    result is printed as one JSON object on stdout, with ``"ok": true``
    unless the result says otherwise. A result with ``"ok": false`` names
    its error code and message in ``"error"``; the command then exits with
    that code's status, after printing the error on stderr too. Without
    ``--json`` the result is ignored.

    Text the command prints for people is discarded in JSON mode, or sent
    to stderr with ``--verbose``.
    """

    @click.option("--json", "json_output", is_flag=True, help=JSON_HELP)
    @functools.wraps(f)
    def wrapper(*args: Any, json_output: bool = False, **kwargs: Any) -> Any:
        ctx = click.get_current_context()
        if not json_output:
            return f(*args, **kwargs)
        ctx.meta[_JSON_KEY] = True
        name = command_name(ctx)
        stdout = sys.stdout
        try:
            with (
                _collect_warnings() as collector,
                open(os.devnull, "w", encoding="utf-8") as devnull,
                contextlib.redirect_stdout(
                    sys.stderr if kwargs.get("verbose") else devnull
                ),
            ):
                result = f(*args, **kwargs)
        except click.exceptions.Exit as exc:
            if exc.exit_code:
                raise _json_error(
                    AgentError("error", "The command failed"), name
                ) from exc
            result = None
        except Exception as exc:
            raise _json_error(to_agent_error(exc), name) from exc
        except (click.Abort, KeyboardInterrupt) as exc:
            raise _json_error(to_agent_error(exc), name) from exc

        document: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "command": name,
            "ok": True,
        }
        document.update(result or {})
        document["warnings"] = collector.messages
        if collector.dropped:
            document["warnings_dropped"] = collector.dropped
        click.echo(dumps(document), file=stdout)
        if not document["ok"]:
            failure = document.get("error") or {}
            error = AgentError(
                failure.get("code", "error"),
                failure.get("message", "The command failed"),
            )
            raise _json_error(error, name)
        return None

    return wrapper  # type: ignore[return-value]


def _json_error(error: AgentError, command: str | None) -> AgentError:
    error.json_mode = True
    error.command = error.command or command
    return error


def command_error(code: str, message: str) -> click.ClickException:
    """An error to raise: coded in JSON mode, ``Error: ...`` (status 1) without.

    Keeps the exit status people's scripts know, while JSON mode reports
    the error's code.
    """
    if is_json():
        return AgentError(code, message)
    return click.ClickException(message)


def failure(code: str, message: str) -> dict[str, Any]:
    """The ``ok`` and ``error`` fields of a result that failed."""
    return {
        "ok": False,
        "error": {"code": code, "message": message, "exit_code": EXIT_CODES[code]},
    }


def confirm(message: str, *, yes: bool, option: str = "--yes") -> bool:
    """Ask before going on, unless ``yes``. JSON mode never asks."""
    if yes:
        return True
    if is_json():
        raise AgentError(
            "confirmation_required",
            f"{message.strip()} Add {option} to go on without a prompt.",
        )
    return click.confirm(message)


def offline_reason(flag: bool = False) -> str | None:
    """Why offline mode is on, or None if it is off."""
    if flag:
        return "--offline"
    for name in OFFLINE_ENV_VARS:
        value = os.environ.get(name, "")
        if value.strip().upper() in _TRUE:
            return f"{name}={value}"
    return None


def require_online(flag: bool = False) -> None:
    """Stop a command that needs the network when offline mode is on.

    Raises:
        AgentError: ``offline_mode``, before any request is made.
    """
    reason = offline_reason(flag)
    if reason is None:
        return
    ctx = click.get_current_context(silent=True)
    name = command_name(ctx) or "This command"
    hint = (
        "Remove --offline" if reason == "--offline" else f"Unset {reason.split('=')[0]}"
    )
    raise AgentError(
        "offline_mode",
        f"text-fetch {name} needs the network, and offline mode is on "
        f"({reason}). {hint} to go online. Local commands such as "
        "corpus import and tarball still work offline.",
        details={"reason": reason},
    )


offline_option = click.option(
    "--offline",
    is_flag=True,
    help="Fail at once instead of using the network (offline_mode error). "
    "Also turned on by TEXT_FETCH_OFFLINE, HF_HUB_OFFLINE or "
    "TRANSFORMERS_OFFLINE set to 1.",
)

yes_option = click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Answer yes to every confirmation prompt, so the command never "
    "waits for input",
)


class ResultLimit(click.ParamType):
    """A nonnegative number of papers, or ``all`` for no limit (0)."""

    name = "N|all"

    def convert(
        self, value: Any, param: click.Parameter | None, ctx: click.Context | None
    ) -> int:
        if isinstance(value, int) and not isinstance(value, bool):
            number = value
        else:
            text = str(value).strip().lower()
            if text == "all":
                return 0
            try:
                number = int(text)
            except ValueError:
                self.fail(f"{value!r} is not a number of papers or 'all'", param, ctx)
        if number < 0:
            self.fail("use a nonnegative number, or 'all' for no limit", param, ctx)
        return number


RESULT_LIMIT = ResultLimit()


def max_results_option(
    default: int | None,
    what: str = "search results",
    default_text: str | None = None,
) -> Any:
    """``--max-results`` (alias ``--max-papers``): a cap on the search."""
    if default_text is not None:
        default_text = f"default: {default_text}"
    elif default:
        default_text = f"default: {default}"
    elif default is None:
        default_text = "default: the config's limit, or no limit"
    else:
        default_text = "default: no limit"
    return click.option(
        "--max-results",
        "--max-papers",
        "max_results",
        type=RESULT_LIMIT,
        default=default,
        help=f"Most {what} to fetch: a number, or 'all' (or 0) for every "
        f"match ({default_text}). With --json, a fetch with no limit needs "
        "it spelled out.",
    )


def require_cap(
    ctx: click.Context,
    uncapped: list[str],
    *,
    options: tuple[str, ...] = ("--max-results",),
) -> None:
    """In JSON mode, refuse a fetch without a cap unless it was asked for.

    Args:
        uncapped: What has no limit, such as source names; empty if every
            part of the fetch is capped or the caps were given explicitly.
        options: The options that set the missing caps.

    Raises:
        AgentError: ``cap_required``, in JSON mode.
    """
    if not uncapped or not is_json(ctx):
        return
    flags = " and ".join(options)
    raise AgentError(
        "cap_required",
        f"No limit on how many papers to fetch ({', '.join(uncapped)}). "
        f"With --json, set {flags} to a number, or to 'all' to fetch every "
        "match. Preview first with --dry-run.",
        details={"uncapped": uncapped},
    )
