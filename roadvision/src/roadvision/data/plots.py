"""Static report figures (PNG) for the dataset analysis.

Built with matplotlib's object-oriented API (no pyplot global state), on a light surface
with one fixed colour per class across every figure. The palette is the validated
default categorical order: every figure is paired with a data table in the report,
which is what makes the two lower-contrast slots (aqua, yellow) acceptable.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from roadvision.data.stats import Box
from roadvision.utils.config import DataConfig

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3de"
CLASS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # slots 1-4, fixed order
ORDINAL_BLUES = ("#6da7ec", "#2a78d6", "#104281")  # light -> dark, one hue
DPI = 150


HEADER_INCHES = 0.6  # space reserved above the plots for title + subtitle


def _figure(width: float, height: float, rows: int = 1, cols: int = 1) -> tuple[Figure, list[Axes]]:
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - HEADER_INCHES / height))
    axes = fig.subplots(rows, cols, squeeze=False).flatten().tolist()
    for ax in axes:
        _style(ax)
    return fig, axes


def _style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _title(fig: Figure, text: str, subtitle: str) -> None:
    """Title and subtitle, left-aligned in the header band reserved by `_figure`."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / height, text, ha="left", va="top", fontsize=11, color=TEXT_PRIMARY)
    fig.texts[-1].set_fontweight("bold")
    fig.text(0.01, 1 - 0.33 / height, subtitle, ha="left", va="top", fontsize=8)
    fig.texts[-1].set_color(TEXT_SECONDARY)


def _legend(ax: Axes, ncol: int) -> None:
    legend = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=ncol,
        frameon=False,
        fontsize=8,
        handlelength=1.0,
    )
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    return path


def _grouped_barh(
    ax: Axes,
    groups: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
) -> None:
    """Horizontal grouped bars: one group per row, one thin bar per series."""
    n = len(series)
    height = 0.8 / n
    positions = np.arange(len(groups))
    for k, (label, values, color) in enumerate(series):
        offsets = positions - 0.4 + height * (k + 0.5)
        ax.barh(
            offsets,
            values,
            height=height,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.0,  # surface gap between adjacent bars
            label=label,
        )
    ax.set_yticks(positions, labels=list(groups))
    ax.invert_yaxis()  # first group on top
    ax.grid(axis="y", visible=False)
    for tick in ax.get_yticklabels():
        tick.set_color(TEXT_PRIMARY)


# --------------------------------------------------------------------------- figures
def class_distribution(config: DataConfig, stats: dict, path: Path) -> Path:
    countries = [c for c in stats["class_counts"] if c != "total"]
    fig, (ax,) = _figure(7.5, 0.55 * len(countries) + 1.6)
    series = [
        (f"{c.code} {c.display_name}", [stats["class_counts"][k][c.name] for k in countries], color)
        for c, color in zip(config.classes, CLASS_COLORS, strict=False)
    ]
    _grouped_barh(ax, countries, series)
    ax.set_xlabel("valid objects", color=TEXT_SECONDARY, fontsize=8)
    _legend(ax, ncol=len(series))
    _title(fig, "Objects per class and country", "Valid boxes in usable images")
    return _save(fig, path)


def box_size_by_class(config: DataConfig, boxes: Sequence[Box], path: Path) -> Path:
    fig, axes = _figure(7.5, 5.0, rows=2, cols=2)
    shorter = np.array([min(b.width, b.height) for b in boxes]) if boxes else np.array([1.0])
    upper = max(10.0, float(shorter.max()))
    bins = np.geomspace(1.0, upper * 1.05, 40)
    for ax, spec, color in zip(axes, config.classes, CLASS_COLORS, strict=False):
        values = [min(b.width, b.height) for b in boxes if b.class_id == spec.id]
        ax.hist(
            np.clip(values, 1.0, None), bins=bins, color=color, edgecolor=SURFACE, linewidth=0.5
        )
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_title(
            f"{spec.code} {spec.display_name}  (n={len(values):,})",
            fontsize=9,
            color=TEXT_PRIMARY,
            loc="left",
        )
        ax.grid(axis="x", visible=False)
    for ax in axes[2:]:
        ax.set_xlabel(
            "shorter box side, original pixels (log scale)", color=TEXT_SECONDARY, fontsize=8
        )
    for ax in axes[::2]:
        ax.set_ylabel("boxes", color=TEXT_SECONDARY, fontsize=8)
    _title(fig, "Box size by class", "Shorter side of each valid box, before any resizing")
    return _save(fig, path)


def small_after_resize(stats: dict, path: Path) -> Path:
    section = stats["small_after_resize"]
    sizes = list(section["imgsz"])
    countries = list(section["imgsz"][sizes[0]]["by_country"])
    fig, (ax,) = _figure(7.5, 0.55 * len(countries) + 1.6)
    series = [
        (
            f"imgsz {size}",
            [100 * section["imgsz"][size]["by_country"].get(c, 0.0) for c in countries],
            color,
        )
        for size, color in zip(sizes, ORDINAL_BLUES[-len(sizes) :], strict=False)
    ]
    _grouped_barh(ax, countries, series)
    ax.set_xlabel(
        f"% of boxes with shorter side < {section['threshold_px']:g} px after resizing",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    _legend(ax, ncol=len(series))
    _title(
        fig,
        "Boxes that become tiny at training resolution",
        "Image long side resized to imgsz, as YOLO does before training",
    )
    return _save(fig, path)


def objects_per_image(stats: dict, path: Path) -> Path:
    totals: dict[str, int] = {}
    for country_stats in stats["images"].values():
        for key, count in country_stats["objects_per_image"]["histogram"].items():
            totals[key] = totals.get(key, 0) + count
    keys = sorted(totals, key=lambda k: 10 if k == "10+" else int(k))
    fig, (ax,) = _figure(7.5, 3.2)
    positions = np.arange(len(keys))
    ax.bar(
        positions, [totals[k] for k in keys], color=CLASS_COLORS[0], edgecolor=SURFACE, width=0.7
    )
    ax.set_xticks(positions, labels=keys)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("valid objects in the image", color=TEXT_SECONDARY, fontsize=8)
    ax.set_ylabel("images", color=TEXT_SECONDARY, fontsize=8)
    _title(fig, "Objects per image", "Usable images; 0 = background image")
    return _save(fig, path)


def make_figures(
    config: DataConfig, stats: dict, boxes: Sequence[Box], figures_dir: Path
) -> list[Path]:
    """Render every figure; returns their paths."""
    return [
        class_distribution(config, stats, figures_dir / "class_distribution.png"),
        box_size_by_class(config, boxes, figures_dir / "box_size_by_class.png"),
        small_after_resize(stats, figures_dir / "small_boxes_after_resize.png"),
        objects_per_image(stats, figures_dir / "objects_per_image.png"),
    ]
