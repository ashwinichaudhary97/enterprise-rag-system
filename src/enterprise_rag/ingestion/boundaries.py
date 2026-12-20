"""Structural boundary detection for enterprise documents."""

import re
from bisect import bisect_left, bisect_right
from math import ceil

PARAGRAPH = re.compile(r"\n[ \t]*\n[ \t]*")

SECTION = re.compile(
    r"(?m)^(?:"
    r"#{1,6}[ \t]+\S[^\n]*"
    r"|[^\n]{1,100}\n[=-]{3,}[ \t]*$"
    r"|[A-Za-z][A-Za-z0-9 _()/&-]{0,79}:[ \t]*$"
    r")"
)

EMAIL = re.compile(
    r"(?m)^From:[^\n]+\n"
    r"(?:[^\n]*\n){0,12}?"
    r"Subject:[^\n]+"
)

SLACK = re.compile(r"(?m)^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}:[ \t]+")

TRANSCRIPT = re.compile(
    r"(?m)^\[\d{1,2}:\d{2}(?::\d{2})?\][ \t]+"
    r"[^:\n]{1,100}:[ \t]*"
)

SOURCE_PATTERNS = {
    "gmail": EMAIL,
    "slack": SLACK,
    "fireflies": TRANSCRIPT,
}


FENCE = re.compile(
    r"(?m)^[ \t]*(?:[A-Za-z0-9_.-]+:[ \t]+)?"
    r"(?P<fence>`{3,}|~{3,})(?P<tail>[^\n]*)"
)


def fenced_ranges(text: str) -> list[tuple[int, int]]:
    """Locate fenced code blocks, including unclosed blocks."""
    ranges = []
    opening = None
    delimiter = ""

    for match in FENCE.finditer(text):
        fence = match.group("fence")

        if opening is None:
            opening = match.start()
            delimiter = fence
        elif (
            fence[0] == delimiter[0]
            and len(fence) >= len(delimiter)
            and not match.group("tail").strip()
        ):
            ranges.append((opening, match.end()))
            opening = None
            delimiter = ""

    if opening is not None:
        ranges.append((opening, len(text)))

    return ranges


def structural_boundaries(
    text: str,
    source_type: str,
    offsets: list[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Map structural character boundaries to token positions."""
    pattern = SOURCE_PATTERNS.get(source_type, SECTION)

    primary = {match.start() for match in pattern.finditer(text)}

    secondary = {match.end() for match in PARAGRAPH.finditer(text)}

    protected = fenced_ranges(text)

    def outside_fences(position: int) -> bool:
        return not any(start < position < end for start, end in protected)

    primary = {position for position in primary if outside_fences(position)}

    secondary = {position for position in secondary if outside_fences(position)}

    token_starts = [start for start, _ in offsets]

    def to_token_positions(positions: set[int]) -> list[int]:
        return sorted(
            {
                index
                for position in positions
                if 0 < (index := bisect_left(token_starts, position)) < len(token_starts)
            }
        )

    return (
        to_token_positions(primary),
        to_token_positions(secondary),
    )


def choose_window_end(
    start: int,
    limit: int,
    total_tokens: int,
    chunk_size: int,
    overlap: int,
    boundaries: tuple[list[int], list[int]],
    min_boundary_fraction: float = 0.75,
) -> int:
    """Prefer nearby structural boundaries without tiny windows."""
    if not 0 < min_boundary_fraction <= 1:
        raise ValueError("Invalid minimum boundary fraction")

    if limit == total_tokens:
        return limit

    minimum = start + max(
        ceil(chunk_size * min_boundary_fraction),
        overlap + 1,
    )

    for positions in boundaries:
        index = bisect_right(positions, limit) - 1

        if index >= 0 and positions[index] >= minimum:
            return positions[index]

    return limit
