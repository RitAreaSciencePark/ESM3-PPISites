#!/usr/bin/env python3
"""Sankey plot of the dataset sizes and 3D scatter plot of the Foldseek hits.

One plot per dataset: the train flow (mirrored, on the left) and the
validation flow (on the right).  Bars are horizontal and rows go from top
to bottom.  The train flow has one row per filter against the external
benchmark; the validation flow has one row per filter (train, then
benchmark) for each of the two tools, so every removal belongs to one
partner dataset.  If the train-validation hits were removed from the
training split instead, the two flows swap roles (train has four rows,
validation two).  Bar widths follow the square root of the protein
counts, with one scale per dataset.  Rounded rectangles mark the structure
filter (Foldseek), sharp rectangles the sequence filter (MMseqs2).

The same script also draws the scatter figure of the Foldseek hits (6 x 6
inches, one panel per dataset: a BioLiP train, b BioLiP validation, c
PDBbind train, d PDBbind validation).  Every point is a hit: -log10(E-value)
on x, query-normalized TM-score on y and target-normalized TM-score on z.
Hits that pass the removal rule of the filtering step (E-value below the
maximum and query- or target-TM-score above the minimum, read from
pipeline.json) are grey, the others take the color of the dataset.  Circles
are hits against ZK448, triangles hits of the validation split against its
train split; dashed outlines mark the thresholds.
"""
import argparse
import json
import math
import string
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as CurvePath
from run_info import announce

MMSEQS_RED = "#8b1a1a"
FOLDSEEK_RED = "#e53935"
SEQUENCE_BAND = "#ececec"
STRUCTURE_BAND = "#d3d3d3"
KEPT_GREEN = "#7fd1b0"
TEST_YELLOW = "#f0e442"
DATASET_COLORS = ["#56b4e9", "#b39ddb", "#b9b9b9", "#8c8c8c"]
METHOD_COLORS = {"mmseqs": MMSEQS_RED, "foldseek": FOLDSEEK_RED}
EDGE = {"ec": "black", "lw": 0.4}
FINAL_LINEWIDTH = 0.8
NODE_THICKNESS = 0.36
BOX_THICKNESS = 0.5
FONT_SIZE = 7
BOX_FONT_SIZE = 7
LEGEND_FONT_SIZE = 8.25
FIGURE_WIDTH = 6.0
PANEL_HEIGHT = 1.82
LEGEND_HEIGHT = 1.05
Y_MIN, Y_MAX = -3.9, 0.95
ROW_SPACING = 0.75
LAST_ROW = 4
TEST_PARTNER = "ZK448"
BENCHMARK_STEPS = [("mmseqs", "ZK448"), ("foldseek", "ZK448")]
OVERLAP_STEPS = [("mmseqs", "train"), ("mmseqs", "ZK448"),
                 ("foldseek", "train"), ("foldseek", "ZK448")]
TRAINING_STEPS = [("mmseqs", "ZK448"), ("mmseqs", "validation"),
                  ("foldseek", "ZK448"), ("foldseek", "validation")]
THRESHOLDS = ("Thresholds: MMseqs2 identity > 25% (E < 1e-3); "
              "Foldseek E < 1e-3, query- or target-TM-score > 0.5")
HIT_COLUMNS = ["query", "target", "aligned_tm", "query_tm", "target_tm",
               "e_value"]
DISCARDED_COLOR = "gray"
MARKERS = {"ZK448": "o", "train": "^"}
E_MIN, E_MAX = -1.0, 45.0               # -log10(E-value) axis limits
MAX_RETAINED = 20000                    # retained points drawn per table
SCATTER_SIZE = (6.0, 6.0)               # inches, final size
SCATTER_FONT_SIZE = 10
SEED = 0
SCATTER_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": SCATTER_FONT_SIZE, "axes.labelsize": SCATTER_FONT_SIZE,
    "axes.titlesize": SCATTER_FONT_SIZE,
    "xtick.labelsize": SCATTER_FONT_SIZE - 1,
    "ytick.labelsize": SCATTER_FONT_SIZE - 1,
    "legend.fontsize": SCATTER_FONT_SIZE, "axes.linewidth": 0.5}


class RoundedPatch(Patch):
    """Marker class so the legend can draw a rounded rectangle."""


class RoundedHandler(HandlerPatch):
    """Legend handler that draws a rounded rectangle."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        """Return a rounded rectangle with the handle color."""
        rounding = height * 0.45
        patch = FancyBboxPatch(
            (-xdescent, -ydescent), width, height,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            fc=orig_handle.get_facecolor(), transform=trans, **EDGE)
        return [patch]


@dataclass
class Flow:
    """One split: counts, plot rows, filter and partner of each step."""

    sizes: list
    rows: list
    methods: list
    partners: list


def read_ids(path: Path) -> set:
    """Read the protein ids (first column) of a split CSV."""
    return set(pd.read_csv(path, dtype=str).iloc[:, 0])


def removed_counts(removed_tsv: Path) -> dict:
    """Count the removed proteins per (tool, partner) of a removed table."""
    table = pd.read_csv(removed_tsv, sep="\t")
    return table.groupby(["tool", "partner"]).size().to_dict()


def removed_from_training(train_removed_tsv: Path) -> bool:
    """Tell if the train-validation hits were removed from the train split."""
    table = pd.read_csv(train_removed_tsv, sep="\t")
    return "validation" in set(table["partner"])


def build_flow(initial_size: int, removed_tsv: Path, steps: list,
               rows: list, partner_sizes: dict) -> Flow:
    """Build a flow from the initial size and the removed-ids table."""
    counts = removed_counts(removed_tsv)
    sizes = [initial_size]
    for tool, partner in steps:
        sizes.append(sizes[-1] - counts.get((tool, partner), 0))
    partners = [(f"{partner} {partner_sizes[partner]}",
                 "test" if partner == TEST_PARTNER else "self")
                for _, partner in steps]
    rows = rows if len(steps) == 4 else rows[::2]
    return Flow(sizes, rows, [tool for tool, _ in steps], partners)


def height(count: float) -> float:
    """Semi-scale width of a bar: square root of the count."""
    return math.sqrt(count)


class Canvas:
    """Axes plus the unit conversions needed for round corners."""

    def __init__(self, axes: Axes, x_range: float, y_range: float,
                 width_in: float, height_in: float) -> None:
        self.axes = axes
        self.x_per_inch = x_range / width_in
        self.y_per_inch = y_range / height_in

    def rect(self, left: float, bottom: float, width: float, thickness: float,
             color: str, rounded: bool = False, line_width: float = 0.4
             ) -> None:
        """Draw a rectangle, with rounded corners for the sequence filter."""
        if not rounded:
            self.axes.add_patch(Rectangle(
                (left, bottom), width, thickness, fc=color, ec="black",
                lw=line_width))
            return
        radius_in = min(0.045, 0.45 * width / self.x_per_inch,
                        0.45 * thickness / self.y_per_inch)
        self.axes.add_patch(FancyBboxPatch(
            (left, bottom), width, thickness,
            boxstyle=("round,pad=0,rounding_size="
                      f"{radius_in * self.x_per_inch}"),
            mutation_aspect=self.y_per_inch / self.x_per_inch, fc=color,
            ec="black", lw=line_width))


def draw_ribbon(axes: Axes, rows: tuple, along_from: tuple,
                along_to: tuple, color: str) -> None:
    """Draw a vertical curved ribbon between two bars."""
    y_top = -rows[0] - NODE_THICKNESS / 2
    y_bottom = -rows[1] + NODE_THICKNESS / 2
    y_mid = (y_top + y_bottom) / 2
    a, b = along_from, along_to
    vertices = [(a[0], y_top), (a[0], y_mid), (b[0], y_mid), (b[0], y_bottom),
                (b[1], y_bottom), (b[1], y_mid), (a[1], y_mid), (a[1], y_top),
                (a[0], y_top)]
    codes = ([CurvePath.MOVETO] + [CurvePath.CURVE4] * 3 + [CurvePath.LINETO]
             + [CurvePath.CURVE4] * 3 + [CurvePath.CLOSEPOLY])
    axes.add_patch(PathPatch(CurvePath(vertices, codes), fc=color,
                             alpha=0.5, ec="none"))


def draw_flow(canvas: Canvas, anchor: float, side: int, flow: Flow,
              color: str, scale: float, box_offset: float) -> None:
    """Draw one flow; side=+1 grows to the right, side=-1 to the left."""
    axes = canvas.axes
    widths = [height(n) for n in flow.sizes]
    gap, box_width = 0.08 * scale, 0.45 * scale
    last = len(flow.sizes) - 1
    connector_start = {}

    def at(value: float) -> float:
        return anchor + side * value

    def span(start: float, width: float) -> tuple:
        return min(at(start), at(start + width)), width

    def write_count(row: int, width: float, count: int) -> None:
        text_width = (0.065 * len(str(count)) + 0.05) * canvas.x_per_inch
        if width >= text_width:
            axes.text(at(width / 2), -row, str(count), ha="center",
                      va="center", fontsize=FONT_SIZE)
        else:
            axes.text(at(-0.03 * scale), -row, str(count),
                      ha="left" if side < 0 else "right", va="center",
                      fontsize=FONT_SIZE)

    left, width = span(0, widths[0])
    canvas.rect(left, -flow.rows[0] - NODE_THICKNESS / 2, width,
                NODE_THICKNESS, color)
    write_count(flow.rows[0], widths[0], flow.sizes[0])
    for step in range(1, last + 1):
        method = flow.methods[step - 1]
        row, previous_row = flow.rows[step], flow.rows[step - 1]
        kept, previous = flow.sizes[step], flow.sizes[step - 1]
        kept_width, previous_width = widths[step], widths[step - 1]
        removed_width = previous_width - kept_width
        final = step == last
        left, width = span(0, kept_width)
        canvas.rect(left, -row - NODE_THICKNESS / 2, width, NODE_THICKNESS,
                    color if final else KEPT_GREEN, False,
                    FINAL_LINEWIDTH if final else 0.4)
        draw_ribbon(axes, (previous_row, row), (at(0), at(kept_width)),
                    (at(0), at(kept_width)), KEPT_GREEN)
        write_count(row, kept_width, kept)
        if previous == kept and method == "mmseqs":
            axes.plot(at(kept_width + gap), -row, marker="o", ms=5,
                      mfc="none", mec=MMSEQS_RED, mew=1.2)
        if previous > kept:
            left, width = span(kept_width + gap, removed_width)
            canvas.rect(left, -row - NODE_THICKNESS / 2, width,
                        NODE_THICKNESS, METHOD_COLORS[method],
                        method == "foldseek")
            draw_ribbon(axes, (previous_row, row),
                        (at(kept_width), at(previous_width)),
                        (at(kept_width + gap),
                         at(kept_width + gap + removed_width)),
                        METHOD_COLORS[method])
            connector_start[step] = kept_width + gap + removed_width
            axes.text(at(connector_start[step] + 0.04 * scale), -row - 0.1,
                      f"-{previous - kept}",
                      ha="right" if side < 0 else "left", va="top",
                      fontsize=FONT_SIZE)
    for step in range(1, last + 1):
        label, origin = flow.partners[step - 1]
        row = flow.rows[step]
        left, width = span(box_offset * scale, box_width)
        canvas.rect(left, -row - BOX_THICKNESS / 2, width, BOX_THICKNESS,
                    TEST_YELLOW if origin == "test" else color,
                    flow.methods[step - 1] == "foldseek")
        axes.text(left + width / 2, -row, label, ha="center", va="center",
                  fontsize=BOX_FONT_SIZE)


def draw_dataset(figure, bottom: float, name: str, color: str,
                 train: Flow, validation: Flow, figure_height: float) -> None:
    """Draw the train and validation flows of one dataset in one axes."""
    scale = height(train.sizes[0])
    gap_between = 0.15 * scale
    x_min = -(1.25 + 0.45 + 0.05) * scale
    x_max = gap_between + (0.55 + 0.45 + 0.05) * scale
    axes = figure.add_axes([0.05 / FIGURE_WIDTH, bottom / figure_height,
                            (FIGURE_WIDTH - 0.1) / FIGURE_WIDTH,
                            PANEL_HEIGHT / figure_height])
    canvas = Canvas(axes, x_max - x_min, Y_MAX - Y_MIN, FIGURE_WIDTH - 0.1,
                    PANEL_HEIGHT)
    band_height = 2 * ROW_SPACING
    for first_row, shade in ((1, SEQUENCE_BAND), (3, STRUCTURE_BAND)):
        top = -(first_row - 0.5) * ROW_SPACING
        axes.add_patch(Rectangle((x_min, top - band_height), x_max - x_min,
                                 band_height,
                                 fc=shade, ec="none", zorder=0))
    draw_flow(canvas, 0, -1, train, color, scale, 1.25)
    draw_flow(canvas, gap_between, +1, validation, color, scale, 0.55)
    axes.text((x_min + x_max) / 2, 0.62, name, ha="center", va="bottom",
              fontsize=9)
    axes.text(-0.5 * scale, 0.3, "train", ha="center", va="bottom",
              fontsize=FONT_SIZE)
    axes.text(gap_between + height(validation.sizes[0]) / 2, 0.3,
              "validation", ha="center", va="bottom", fontsize=FONT_SIZE)
    axes.set_xlim(x_min, x_max)
    axes.set_ylim(Y_MIN, Y_MAX)
    axes.axis("off")


def draw_legends(figure, names: list, figure_height: float) -> None:
    """Add the dataset legend and the removal legend at the bottom."""
    dataset_handles = [Patch(fc=DATASET_COLORS[i], label=name, **EDGE)
                       for i, name in enumerate(names)]
    dataset_handles.append(Patch(fc=TEST_YELLOW, label="ZK448 test", **EDGE))
    removal_handles = [
        Patch(fc=KEPT_GREEN, label="Included", **EDGE),
        Patch(fc=MMSEQS_RED, label="Excluded by MMseqs2 (sequence)", **EDGE),
        RoundedPatch(fc=FOLDSEEK_RED,
                     label="Excluded by Foldseek (structure)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=MMSEQS_RED,
               mew=1.2, ms=5, label="No exclusion at this step"),
        Patch(fc="white", ec="black", lw=FINAL_LINEWIDTH,
              label="Final dataset"),
    ]
    style = {"loc": "lower left", "frameon": False,
             "fontsize": LEGEND_FONT_SIZE,
             "title_fontsize": LEGEND_FONT_SIZE, "handlelength": 1.2,
             "labelspacing": 0.3, "columnspacing": 1.0}
    left = figure.legend(handles=dataset_handles, title="Datasets", ncol=1,
                         bbox_to_anchor=(0.01, 0.3 / figure_height), **style)
    left.get_title().set_fontweight("bold")
    figure.add_artist(left)
    right = figure.legend(handles=removal_handles,
                          title="Inclusion / exclusion", ncol=2,
                          bbox_to_anchor=(0.25, 0.3 / figure_height),
                          handler_map={RoundedPatch: RoundedHandler()},
                          **style)
    right.get_title().set_fontweight("bold")
    figure.text(0.5, 0.012, THRESHOLDS, ha="center", fontsize=7)


def read_hits(path: Path) -> pd.DataFrame:
    """Read a Foldseek hit table and add the -log10(E-value) column."""
    hits = pd.read_csv(path, sep="\t", header=None, names=HIT_COLUMNS,
                       usecols=range(len(HIT_COLUMNS)))
    hits["minus_log_e"] = np.clip(
        -np.log10(hits["e_value"].clip(lower=1e-300)), E_MIN, E_MAX)
    return hits


def is_discarded(hits: pd.DataFrame, min_tm: float,
                 max_e: float) -> pd.Series:
    """Tell which hits pass the removal rule of the filtering step."""
    return (hits["e_value"] < max_e) & (
        (hits["query_tm"] > min_tm) | (hits["target_tm"] > min_tm))


def draw_thresholds(ax: Axes, min_tm: float, max_e: float) -> None:
    """Outline the three threshold planes of the removal rule."""
    log_e = -np.log10(max_e)
    style = {"color": "black", "linestyle": "--", "linewidth": 0.4,
             "alpha": 0.45}
    ax.plot([log_e] * 5, [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], **style)
    ax.plot([E_MIN, E_MAX, E_MAX, E_MIN, E_MIN], [min_tm] * 5,
            [0, 0, 1, 1, 0], **style)
    ax.plot([E_MIN, E_MAX, E_MAX, E_MIN, E_MIN], [0, 0, 1, 1, 0],
            [min_tm] * 5, **style)


def draw_hits(ax: Axes, hits: pd.DataFrame, partner: str, color: str,
              min_tm: float, max_e: float) -> tuple:
    """Draw the hits of one table; return the (discarded, total) counts."""
    discarded = is_discarded(hits, min_tm, max_e)
    retained = hits[~discarded]
    retained = retained.sample(min(len(retained), MAX_RETAINED),
                               random_state=SEED)
    for part, point_color, alpha in ((retained, color, 0.35),
                                     (hits[discarded], DISCARDED_COLOR,
                                      0.6)):
        ax.scatter(part["minus_log_e"], part["query_tm"], part["target_tm"],
                   c=point_color, marker=MARKERS[partner], s=4,
                   alpha=alpha, linewidths=0, rasterized=True)
    return int(discarded.sum()), len(hits)


def draw_scatter_panel(ax: Axes, letter: str, title: str, tables: dict,
                       color: str, min_tm: float, max_e: float) -> None:
    """Draw one dataset panel from its {partner: hit table} dictionary."""
    draw_thresholds(ax, min_tm, max_e)
    for partner, hits in tables.items():
        flagged, total = draw_hits(ax, hits, partner, color, min_tm, max_e)
        print(f"{title} vs {partner}: {flagged} of {total} hits discarded")
    ax.set_xlabel(r"$-\log_{10}E$", labelpad=-6)
    ax.set_ylabel("qTM", labelpad=-2)
    ax.set_zlabel("tTM", labelpad=6)
    ax.set_xlim(E_MIN, E_MAX)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_xticks([0, 20, 40])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_zticks([0, 0.5, 1])
    ax.set_zticklabels(["0", "0.5", "1"])
    ax.tick_params(pad=-4, length=2, width=0.5,
                   labelsize=SCATTER_FONT_SIZE - 1)
    ax.set_box_aspect((1.15, 1, 0.9), zoom=0.86)
    ax.set_facecolor("none")
    ax.zaxis.set_tick_params(pad=4)
    ax.yaxis.set_tick_params(pad=-6)
    ax.view_init(elev=20, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="0.85", linewidth=0.4)
    ax.text2D(0.02, 0.96, letter, transform=ax.transAxes, fontsize=14,
              fontweight="bold", va="top")
    ax.text2D(0.5, 0.97, title, transform=ax.transAxes, ha="center",
              va="top")


def scatter_legend_handles(colors: list, names: list) -> list:
    """Return the legend entries of the scatter figure."""
    def entry(color: str, marker: str, label: str) -> Line2D:
        return Line2D([], [], color=color, marker=marker, linestyle="",
                      markersize=6, label=label)
    handles = [entry(DISCARDED_COLOR, "o", "discarded")]
    handles += [entry(color, "o", f"retained, {name}")
                for color, name in zip(colors, names)]
    return handles + [entry("black", "o", "vs ZK448"),
                      entry("black", "^", "vs train")]


def plot_scatter(m8_dir: Path, config_path: Path, output: Path) -> None:
    """Draw the 2 x 2 scatter figure of the Foldseek hits and save it."""
    config = json.loads(config_path.read_text())
    min_tm, max_e = config["min_tm_score"], config["max_evalue"]
    with plt.rc_context(SCATTER_STYLE):
        figure = plt.figure(figsize=SCATTER_SIZE)
        letters = iter(string.ascii_lowercase)
        for row, name in enumerate(config["datasets"]):
            for column, split in enumerate(("train", "val")):
                query = f"{name}_{split}"
                tables = {"ZK448": read_hits(
                    m8_dir / f"{query}_vs_{config['test_set']}_foldseek.m8")}
                if split == "val":
                    tables["train"] = read_hits(
                        m8_dir / f"{query}_vs_{name}_train_foldseek.m8")
                ax = figure.add_subplot(2, 2, 2 * row + column + 1,
                                        projection="3d")
                kind = "validation" if column else "train"
                draw_scatter_panel(ax, next(letters),
                                   f"{name.split('-')[0]} {kind}", tables,
                                   DATASET_COLORS[row], min_tm, max_e)
        names = [name.split("-")[0] for name in config["datasets"]]
        figure.legend(
            handles=scatter_legend_handles(DATASET_COLORS, names),
            loc="lower center", ncol=3, frameon=False, columnspacing=1.2,
            handletextpad=0.3)
        figure.subplots_adjust(left=0.0, right=0.91, top=0.98, bottom=0.07,
                               wspace=0.0, hspace=0.0)
        figure.savefig(output, dpi=300)
    print(f"saved {output}")


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--dataset", nargs=5, action="append", required=True,
        metavar=("NAME", "TRAIN_INITIAL_CSV", "TRAIN_REMOVED_TSV",
                 "VAL_INITIAL_CSV", "VAL_REMOVED_TSV"),
        help="dataset name, then the initial csv and the removed-ids "
             "table (written by filter_hits.py) of train and validation")
    parser.add_argument("--test-csv", type=Path, required=True,
                        help="external benchmark CSV (ZK448)")
    parser.add_argument("--output", type=Path, required=True,
                        help="output image of the sankey plot (png)")
    parser.add_argument("--scatter-output", type=Path, required=True,
                        help="output image of the Foldseek scatter (png)")
    parser.add_argument("--m8-dir", type=Path, required=True,
                        help="folder with the Foldseek hit tables")
    parser.add_argument("--config", type=Path, required=True,
                        help="pipeline.json (thresholds, datasets)")
    return parser.parse_args()


def main() -> None:
    """Draw the sankey plot and the scatter plot and save both figures."""
    announce("plot_results.py")
    args = parse_args()
    test_size = len(read_ids(args.test_csv))
    figure_height = len(args.dataset) * PANEL_HEIGHT + LEGEND_HEIGHT + 0.05
    figure = plt.figure(figsize=(FIGURE_WIDTH, figure_height))
    names = []
    all_rows = [ROW_SPACING * r for r in range(LAST_ROW + 1)]
    for row, (name, *paths) in enumerate(args.dataset):
        train_size = len(read_ids(Path(paths[0])))
        validation_size = len(read_ids(Path(paths[2])))
        partner_sizes = {"train": train_size, "validation": validation_size,
                         TEST_PARTNER: test_size}
        if removed_from_training(Path(paths[1])):
            train_steps, validation_steps = TRAINING_STEPS, BENCHMARK_STEPS
        else:
            train_steps, validation_steps = BENCHMARK_STEPS, OVERLAP_STEPS
        train = build_flow(train_size, Path(paths[1]), train_steps,
                           all_rows, partner_sizes)
        validation = build_flow(validation_size, Path(paths[3]),
                                validation_steps, all_rows, partner_sizes)
        bottom = LEGEND_HEIGHT + (len(args.dataset) - 1 - row) * PANEL_HEIGHT
        draw_dataset(figure, bottom, name, DATASET_COLORS[row], train,
                     validation, figure_height)
        names.append(name)
    draw_legends(figure, names, figure_height)
    figure.savefig(args.output, dpi=300)
    print(f"saved {args.output}")
    plot_scatter(args.m8_dir, args.config, args.scatter_output)


if __name__ == "__main__":
    main()
