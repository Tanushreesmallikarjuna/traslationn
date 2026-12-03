"""Step 5.5 - Postprocessing for translated English text.

Just as Step 2 cleans the raw manuscript image before OCR, this module cleans
the raw English translation output before display, evaluation, or downstream Q&A:

  1. Unicode / whitespace normalization
  2. Punctuation spacing cleanup
  3. Sentence capitalization & standalone 'I'
  4. Optional merging of mid-sentence line wraps
  5. Consistent formatting of [unclear] / [?] markers
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass
class PostprocessOptions:
    """Knobs for English translation postprocessing."""

    fix_whitespace: bool = True
    fix_punctuation_spacing: bool = True
    fix_capitalization: bool = True
    merge_broken_lines: bool = False
    normalize_markers: bool = True


@dataclass
class PostprocessResult:
    """Output of postprocess_english()."""

    text: str
    raw_text: str
    changes_applied: list[str] = field(default_factory=list)


def _fix_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _merge_broken_lines(text: str) -> str:
    """Join single line breaks inside a paragraph while keeping blank-line paragraph breaks."""
    paragraphs = re.split(r"\n{2,}", text)
    merged: list[str] = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        merged.append(" ".join(lines))
    return "\n\n".join(merged).strip()


def _fix_punctuation_spacing(text: str) -> str:
    # Remove spaces before closing punctuation
    text = re.sub(r"[ \t]+([.,!?;:])", r"\1", text)
    # Ensure a space after punctuation when followed directly by a letter/digit (skip decimals like 3.5)
    text = re.sub(r"([,!?;:])([A-Za-z0-9])", r"\1 \2", text)
    text = re.sub(r"(\.)([A-Za-z])", r"\1 \2", text)
    # Collapse repeated periods/spaces (preserve ellipsis ...)
    text = re.sub(r"\.{4,}", "...", text)
    return text


def _fix_capitalization(text: str) -> str:
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"(^|[.?!]\s+|\n+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


def _normalize_markers(text: str) -> str:
    # Standardize [?] or [unclear ...] variants to [unclear]
    text = re.sub(r"\[\s*\?\s*\]", "[unclear]", text)
    text = re.sub(r"\[\s*unclear\s*\]", "[unclear]", text, flags=re.IGNORECASE)
    return text


def postprocess_english(
    text: str,
    options: PostprocessOptions | None = None,
) -> PostprocessResult:
    """Clean and normalize translated English text."""
    opts = options or PostprocessOptions()
    raw = text or ""
    current = raw
    changes: list[str] = []

    if opts.fix_whitespace:
        updated = _fix_whitespace(current)
        if updated != current:
            changes.append("Normalized whitespace")
            current = updated

    if opts.merge_broken_lines:
        updated = _merge_broken_lines(current)
        if updated != current:
            changes.append("Merged wrapped lines")
            current = updated

    if opts.fix_punctuation_spacing:
        updated = _fix_punctuation_spacing(current)
        if updated != current:
            changes.append("Fixed punctuation spacing")
            current = updated

    if opts.normalize_markers:
        updated = _normalize_markers(current)
        if updated != current:
            changes.append("Standardized [unclear] markers")
            current = updated

    if opts.fix_capitalization:
        updated = _fix_capitalization(current)
        if updated != current:
            changes.append("Fixed sentence capitalization")
            current = updated

    return PostprocessResult(text=current, raw_text=raw, changes_applied=changes)
