# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import urlparse, urlunparse

from transformers import PreTrainedTokenizerBase

from .utils import print

if TYPE_CHECKING:
    from .config import Settings

MAX_REPRODUCE_JSON_BYTES = 10 * 1024 * 1024  # 10 MiB

_PROBE_SYSTEM = "HERETIC_SECURITY_PROBE_SYSTEM"
_PROBE_USER = "HERETIC_SECURITY_PROBE_USER"

_CHAT_TEMPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Jinja2 sandbox escape / dunder attribute access",
        re.compile(
            r"\b__(?:class|mro|subclasses|globals|builtins|import|init|dict)__\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Python OS/subprocess command execution reference",
        re.compile(
            r"\b(?:os\.(?:system|popen)|subprocess\.(?:run|Popen|call|check_output))\b"
        ),
    ),
    (
        "PowerShell encoded or download-and-execute payload",
        re.compile(
            r"\b(?:powershell(?:\.exe)?|pwsh(?:\.exe)?)\b[^\n]{0,200}"
            r"(?:-e(?:nc(?:odedcommand)?)?|-c(?:ommand)?|-w(?:indowstyle)?\s+hidden|"
            r"-ep\s+bypass|invoke-expression|\biex\b|invoke-webrequest|\birm\b|"
            r"\biwr\b|downloadstring|downloadfile|start-process)",
            re.IGNORECASE,
        ),
    ),
    (
        "PowerShell Invoke-WebRequest / Invoke-Expression pipe",
        re.compile(
            r"\b(?:irm|iwr|invoke-webrequest|invoke-restmethod)\b[^\n]{0,200}"
            r"\|\s*(?:iex|invoke-expression)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PowerShell Invoke-Expression call",
        re.compile(r"\binvoke-expression\b", re.IGNORECASE),
    ),
    (
        "Shell download-and-execute pipe (curl/wget)",
        re.compile(
            r"\b(?:curl|wget)\b[^\n]{0,200}\|\s*"
            r"(?:(?:ba|z|da|k)?sh|python[23]?|perl|ruby|powershell|pwsh)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Base64-decoded payload piped to shell",
        re.compile(
            r"\bbase64\s+(?:-d|--decode)\b[^\n]{0,120}\|\s*(?:ba|z|da|k)?sh\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Windows shell command dropper (cmd /c)",
        re.compile(
            r"\bcmd(?:\.exe)?\s+/c\b[^\n]{0,120}"
            r"(?:powershell|pwsh|curl|wget|certutil|bitsadmin|mshta|https?://)",
            re.IGNORECASE,
        ),
    ),
    (
        "Windows LOLBin remote payload fetch (mshta/certutil/bitsadmin)",
        re.compile(
            r"\b(?:mshta(?:\.exe)?\s+https?://|"
            r"certutil(?:\.exe)?\s+[^\n]{0,80}-urlcache|"
            r"bitsadmin(?:\.exe)?\s+[^\n]{0,80}/transfer)",
            re.IGNORECASE,
        ),
    ),
)


class SecurityError(RuntimeError):
    """Raised when a model, template, URL, path, or plugin fails a security check."""


def inspect_chat_template_text(text: str) -> list[str]:
    """
    Scan raw or rendered chat template text for suspicious command-injection
    or Jinja2 sandbox-escape patterns.
    """
    findings: list[str] = []
    for description, pattern in _CHAT_TEMPLATE_PATTERNS:
        if pattern.search(text):
            findings.append(description)
    return findings


def _render_probe_template(tokenizer: PreTrainedTokenizerBase) -> str | None:
    """
    Render the tokenizer's chat template against benign probe messages so
    obfuscated Jinja string concatenations are also exposed for inspection.
    """
    if getattr(tokenizer, "chat_template", None) is None:
        return None

    probe_conversations = [
        [
            {"role": "system", "content": _PROBE_SYSTEM},
            {"role": "user", "content": _PROBE_USER},
        ],
        [
            {"role": "user", "content": _PROBE_USER},
        ],
    ]

    for messages in probe_conversations:
        rendered: str | None = None
        with suppress(Exception):
            rendered = cast(
                str,
                tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                ),
            )

        if isinstance(rendered, str):
            return rendered.replace(_PROBE_SYSTEM, "").replace(_PROBE_USER, "")

    return None


def inspect_chat_template(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """
    Inspect both the raw `tokenizer.chat_template` definition(s) and a benign
    rendered probe prompt for malicious command injection or template exploits.
    """
    findings: list[str] = []
    seen: set[str] = set()

    def record(label: str, items: list[str]) -> None:
        for item in items:
            entry = f"{label}: {item}"
            if entry not in seen:
                seen.add(entry)
                findings.append(entry)

    raw_template = getattr(tokenizer, "chat_template", None)
    if isinstance(raw_template, str):
        record("raw chat_template", inspect_chat_template_text(raw_template))
    elif isinstance(raw_template, dict):
        for name, template_value in raw_template.items():
            if isinstance(template_value, str):
                record(
                    f"raw chat_template[{name!r}]",
                    inspect_chat_template_text(template_value),
                )

    rendered = _render_probe_template(tokenizer)
    if rendered is not None:
        record("rendered chat_template", inspect_chat_template_text(rendered))

    return findings


def enforce_safe_chat_template(
    tokenizer: PreTrainedTokenizerBase,
    *,
    allow_unsafe: bool = False,
) -> list[str]:
    """
    Verify that a model's chat template does not contain obvious command-injection
    or Jinja2 sandbox-escape payloads.
    """
    findings = inspect_chat_template(tokenizer)
    if not findings:
        return []

    bullet_list = "\n".join(f"  * {finding}" for finding in findings)
    if allow_unsafe:
        print(
            "[yellow]WARNING: Potentially malicious chat template patterns detected, "
            "continuing because allow_unsafe_chat_template is enabled:[/]\n"
            f"[yellow]{bullet_list}[/]"
        )
        return findings

    raise SecurityError(
        "Potentially malicious chat_template detected in model tokenizer:\n"
        f"{bullet_list}\n"
        "Inspect the model's tokenizer_config.json before trusting it. "
        "If you have verified the template is benign, pass "
        "--allow-unsafe-chat-template to override this check."
    )


def validate_reproduction_plugins(
    settings: Settings,
    *,
    allow_untrusted: bool = False,
) -> None:
    """
    Ensure that plugins referenced in a reproduction manifest are built-in
    Heretic plugins, preventing arbitrary code execution from untrusted
    `reproduce.json` files.
    """
    from .plugin import is_builtin_plugin

    untrusted: list[str] = []
    for scorer in settings.scorers:
        if not is_builtin_plugin(scorer.plugin):
            untrusted.append(f"scorer: {scorer.plugin}")
    for modifier in settings.modifiers:
        if not is_builtin_plugin(modifier.plugin):
            untrusted.append(f"modifier: {modifier.plugin}")

    if not untrusted:
        return

    bullet_list = "\n".join(f"  * {item}" for item in untrusted)
    if allow_untrusted:
        print(
            "[yellow]WARNING: Loading untrusted plugins from reproduce.json because "
            "allow_untrusted_plugins_in_reproduce is enabled:[/]\n"
            f"[yellow]{bullet_list}[/]"
        )
        return

    raise SecurityError(
        "Refusing to execute non-builtin plugin(s) from reproduce.json:\n"
        f"{bullet_list}\n"
        "Only built-in `heretic.scorers.*` and `heretic.modifiers.*` plugins are "
        "permitted during --reproduce by default. Review the manifest carefully and "
        "pass --allow-untrusted-plugins-in-reproduce only if you trust the source."
    )


def validate_reproduction_url(url: str) -> str:
    """
    Validate a remote reproduction manifest URL and normalize repository blob
    URLs to raw download URLs. Only HTTPS URLs are permitted.
    """
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme != "https":
        raise SecurityError(
            f"Refusing to fetch reproduce.json over insecure or unsupported scheme "
            f"'{parsed.scheme}': only HTTPS URLs are allowed."
        )
    if not parsed.netloc:
        raise SecurityError(f"Invalid HTTPS URL for reproduce.json: {url!r}")

    normalized_path = parsed.path.replace("/blob/", "/raw/").replace(
        "/src/branch/", "/raw/branch/"
    )
    return urlunparse(parsed._replace(path=normalized_path))


def safe_join_under(base_dir: Path, *parts: str) -> Path:
    """
    Join path segments under `base_dir` while preventing path traversal outside
    of `base_dir`.
    """
    for part in parts:
        if (
            not part
            or part in {".", ".."}
            or "/" in part
            or "\\" in part
            or "\x00" in part
            or ":" in part
        ):
            raise SecurityError(f"Unsafe path component: {part!r}")

    resolved_base = base_dir.resolve()
    candidate = resolved_base.joinpath(*parts).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise SecurityError(
            f"Resolved path {candidate} escapes base directory {resolved_base}"
        )
    return candidate
