"""Block report: counts in shulker boxes and stacks, dimensions, blocks that would fall."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .blockgrid import BlockGrid
from .constants import FALLABLE_BLOCKS, SHULKER_BLOCKS, STACK_BLOCKS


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


def format_table(report: Report, top: int | None = None) -> str:
    rows = report.rows if top is None else report.rows[:top]
    width = max([len(r.name) for r in rows] + [10])
    lines = [
        f"{report.name or 'build'}: {report.dims[0]} x {report.dims[1]} x {report.dims[2]} (W x H x L), "
        f"{report.total_blocks:,} blocks, {report.unique_blocks} block types, "
        f"{report.total_blocks / SHULKER_BLOCKS:.2f} shulkers total, {report.falling_blocks:,} would fall",
        f"{'block':<{width}}  {'count':>9}  {'shulkers':>8}  {'stacks':>8}",
    ]
    for r in rows:
        lines.append(f"{r.name:<{width}}  {r.count:>9,}  {r.shulkers:>8.2f}  {r.stacks:>8.1f}")
    if top is not None and len(report.rows) > top:
        rest = sum(r.count for r in report.rows[top:])
        lines.append(f"{'… ' + str(len(report.rows) - top) + ' more':<{width}}  {rest:>9,}")
    return "\n".join(lines)


def write_json(report: Report, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), indent=1))
    return p
