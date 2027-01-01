"""General-purpose utilities shared across the LangGraph CLI."""

import re
from collections.abc import Callable

import click

_APT_RUN_RE = re.compile(r"^\s*RUN\b.*\b(?:apt-get|apt)\b", re.IGNORECASE | re.DOTALL)


def clean_empty_lines(input_str: str):
    return "\n".join(filter(None, input_str.splitlines()))


def _has_apt_dockerfile_lines(config_json: dict) -> bool:
    dockerfile_lines = config_json.get("dockerfile_lines") or []
    return any(
        isinstance(line, str) and bool(_APT_RUN_RE.match(line))
        for line in dockerfile_lines
    )


def warn_non_wolfi_distro(
    config_json: dict,
    *,
    emit: Callable[[str], None] | None = None,
) -> None:
    """Show distro warnings for non-Wolfi images or apt usage on Wolfi.

    When ``emit`` is provided, each warning line is sent through it (used by
    callers that need JSON-aware output). Otherwise falls back to colored
    ``click.secho`` output.
    """
    image_distro = config_json.get("image_distro") or "wolfi"
    if image_distro == "wolfi":
        if not config_json.get("base_image") and _has_apt_dockerfile_lines(config_json):
            lines = (
                "⚠️  Migration Notice: Default image_distro changed from 'debian' to 'wolfi' (which uses 'apk', not 'apt-get').",
                "   Your dockerfile_lines reference apt/apt-get, which will fail on Wolfi.",
                "   Switch to 'apk add' or opt into Debian by setting '\"image_distro\": \"debian\"' in your langgraph.json.",
            )
            if emit is not None:
                for line in lines:
                    emit(line)
                return
            click.secho(lines[0], fg="yellow", bold=True)
            click.secho(lines[1], fg="yellow")
            click.secho(lines[2], fg="yellow")
            click.secho("")
        return
    if emit is not None:
        emit(
            "⚠️  Security Recommendation: Consider switching to Wolfi Linux for enhanced security."
        )
        emit(
            "   Wolfi is a security-oriented, minimal Linux distribution designed for containers."
        )
        emit(
            '   To switch, add \'"image_distro": "wolfi"\' to your langgraph.json config file.'
        )
        return
    click.secho(
        "⚠️  Security Recommendation: Consider switching to Wolfi Linux for enhanced security.",
        fg="yellow",
        bold=True,
    )
    click.secho(
        "   Wolfi is a security-oriented, minimal Linux distribution designed for containers.",
        fg="yellow",
    )
    click.secho(
        '   To switch, add \'"image_distro": "wolfi"\' to your langgraph.json config file.',
        fg="yellow",
    )
    click.secho("")  # Empty line for better readability
