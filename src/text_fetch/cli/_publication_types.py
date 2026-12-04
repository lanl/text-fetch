"""Publication-type options shared by the search commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import click

from ..publication_types import TypeSelection

if TYPE_CHECKING:
    from ..query import SearchConfig


def type_options(command: Callable[..., Any]) -> Callable[..., Any]:
    for action, help_text in (
        ("prefer", "Fetch records of this type before other matches."),
        ("exclude", "Omit records with this publication type."),
        ("include", "Keep records matching any included publication type."),
    ):
        command = click.option(
            f"--{action}-type",
            f"{action}_types",
            multiple=True,
            help=help_text + " Repeatable.",
        )(command)
    return command


def selected_types(
    include: tuple[str, ...],
    exclude: tuple[str, ...],
    prefer: tuple[str, ...],
    config: SearchConfig | None = None,
) -> TypeSelection:
    values = config.type_selection.to_dict() if config else {}
    for group, labels in (
        ("include_types", include),
        ("exclude_types", exclude),
        ("prefer_types", prefer),
    ):
        if labels:
            values[group] = list(labels)
    try:
        selection = TypeSelection.from_dict(values)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if config:
        for group, normalized in selection.to_dict().items():
            setattr(config, group, normalized)
    return selection
