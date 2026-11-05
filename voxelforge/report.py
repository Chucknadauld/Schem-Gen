"""Block report: what to gather, in full shulker boxes, full stacks and loose blocks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .blockgrid import BlockGrid
from .constants import FALLABLE_BLOCKS, SHULKER_BLOCKS, STACK_BLOCKS

SHULKER_SLOTS = 27
# Stack sizes other than 64. Everything the atlas can place is a full block (stack 64); the table
# exists so items like ender pearls (16) or totems (1) are handled if a palette ever includes them.
STACK_SIZES: dict[str, int] = {}


def stack_size(name: str) -> int:
    return STACK_SIZES.get(name, STACK_BLOCKS)


def breakdown(count: int, name: str = "") -> tuple[int, int, int]:
    """(full shulkers, full stacks beyond those, loose blocks) for `count` blocks of `name`."""
    stack = stack_size(name)
    per_shulker = SHULKER_SLOTS * stack
    shulkers, rest = divmod(count, per_shulker)
    stacks, blocks = divmod(rest, stack)
    return shulkers, stacks, blocks


def format_count(count: int, name: str = "") -> str:
    """`2000` → "1 shulker, 4 stacks, 16 blocks"; zero parts are left out; "0 blocks" when empty."""
    shulkers, stacks, blocks = breakdown(count, name)
    parts = []
    if shulkers:
        parts.append(f"{shulkers} shulker" + ("s" if shulkers != 1 else ""))
    if stacks:
        parts.append(f"{stacks} stack" + ("s" if stacks != 1 else ""))
    if blocks or not parts:
        parts.append(f"{blocks} block" + ("s" if blocks != 1 else ""))
    return ", ".join(parts)


@dataclass
class ReportRow:
    name: str
    count: int
    shulkers: float
    stacks: float


@dataclass
class Report:
    name: str
    dims: list[int]
    total_blocks: int
    volume: int
    unique_blocks: int
    falling_blocks: int
    rows: list[ReportRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["blocks"] = {r.name: r.count for r in self.rows}
        return d


def count_falling(bg: BlockGrid) -> int:
    """Fallable blocks with nothing directly below them inside the schematic (v1 counts the
    bottom layer too: when pasted in mid-air those fall as well)."""
    fallable_idx = np.array([i for i, n in enumerate(bg.palette) if n in FALLABLE_BLOCKS], dtype=np.int64)
    if fallable_idx.size == 0:
        return 0
    is_fallable = np.isin(bg.blocks, fallable_idx)
    below_solid = np.zeros_like(is_fallable)
    below_solid[:, 1:, :] = bg.blocks[:, :-1, :] != 0
    return int(np.count_nonzero(is_fallable & ~below_solid))


def build_report(bg: BlockGrid, name: str = "") -> Report:
    rows = [ReportRow(n, c, round(c / SHULKER_BLOCKS, 3), round(c / STACK_BLOCKS, 2)) for n, c in bg.counts()]
    return Report(
        name=name,
        dims=[int(d) for d in bg.dims],
        total_blocks=bg.count,
        volume=bg.volume,
        unique_blocks=len(rows),
        falling_blocks=count_falling(bg),
        rows=rows,
    )


def format_text(report: Report, top: int | None = None) -> str:
    """Human report: one line per block with full shulkers / stacks / loose blocks, then totals."""
    rows = report.rows if top is None else report.rows[:top]
    short = [r.name.removeprefix("minecraft:") for r in rows]
    width = max([len(s) for s in short] + [8])
    lines = [
        f"{report.name or 'build'}: {report.dims[0]} wide x {report.dims[1]} tall x {report.dims[2]} long",
        "",
    ]
    for r, s in zip(rows, short, strict=True):
        lines.append(f"{s:<{width}}  {format_count(r.count, r.name):<34}  = {r.count:,}")
    if top is not None and len(report.rows) > top:
        rest = sum(r.count for r in report.rows[top:])
        lines.append(f"{'… ' + str(len(report.rows) - top) + ' more types':<{width}}  {'':<34}  = {rest:,}")
    lines.append("")
    lines.append(
        f"Total: {report.total_blocks:,} blocks ({format_count(report.total_blocks)}), "
        f"{report.unique_blocks} block types"
        + (f", {report.falling_blocks:,} would fall" if report.falling_blocks else "")
    )
    return "\n".join(lines)


format_table = format_text  # backwards-compatible name


def write_text(report: Report, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_text(report) + "\n")
    return p


def write_json(report: Report, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), indent=1))
    return p
