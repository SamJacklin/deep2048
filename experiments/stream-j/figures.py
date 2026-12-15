"""Stream J: the figures of the diagnostics, drawn from the files j1_report.py, j1_redundancy.py, j1_learning.py and
j2_report.py wrote (the reference player's boards, selection half, unless a figure says otherwise).
    existing-tables      the 13 tables of the present network on the board
    candidate-tables     the factorial's two geometries and the shapes that lead the coverage rankings
    coverage-by-stage    how often each small-tile table and candidate is read, and the cell pairs it adds
    redundancy           eight- against nine-cell tables board by board, and why a nine over the outer eight is not read
    tile-limit           each shape's added pairs at one tile limit against the next
    sensitivity          what leaving one table out does to the reference player's moves, greedy and at depth 3
    learning             how much of each table is written and how coherent its updates are
From the repository root:    uv run python experiments/stream-j/figures.py [NAME ...]
Writes experiments/stream-j/figures/NAME.png."""
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

DATA, OUT = "experiments/stream-j/data/", "experiments/stream-j/figures/"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, SOFT, GRID, EMPTY = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe2f8", "#7fb1ec", BLUE, "#124a8c"])
STAGES = ["below 8192", "8192", "16384 before the chain", "full chain to the 32768", "after the 32768"]
SHORT = ["below\n8192", "8192", "16384 before\nthe chain", "full chain\nto the 32768", "after\nthe 32768"]
SMALL = ["E8-A", "E8-B", "N9-A", "N9-B", "N9-C"]
EXISTING = {"S6-A": (0, 1, 2, 4, 5, 6), "S6-B": (4, 5, 6, 7, 8, 9), "S6-C": (0, 1, 2, 3, 4, 5), "S6-D": (2, 3, 4, 5, 6, 9),
            "S6-E": (0, 1, 2, 5, 9, 10), "S6-F": (3, 4, 5, 6, 7, 8), "S6-G": (1, 3, 4, 5, 6, 7), "S6-H": (0, 1, 4, 8, 9, 10),
            "E8-A": (0, 1, 2, 3, 4, 5, 6, 7), "E8-B": (4, 5, 6, 7, 8, 9, 10, 11), "N9-A": (0, 1, 2, 3, 4, 5, 6, 7, 8),
            "N9-B": (0, 1, 2, 3, 4, 5, 6, 7, 9), "N9-C": (0, 1, 2, 4, 5, 6, 8, 9, 10)}

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "axes.edgecolor": GRID, "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.dpi": 170, "legend.frameon": False})


def choices():
    """The factorial's shapes from choices.sh."""
    out = {}
    for line in open("experiments/stream-j/choices.sh"):
        for item in line.split(";"):
            name, _, value = item.strip().partition("=")
            if name in ("A8", "A9", "B8", "B9"):
                out[name] = tuple(int(c) for c in value.split("-"))
    return out


def rankings():
    """j2-rankings.csv's selection-half rows by (cells, limit)."""
    rows = {}
    for row in csv.DictReader(open(DATA + "j2-rankings.csv")):
        if row["half"] == "selection":
            rows[tuple(int(c) for c in row["cells"].split("-")), int(row["limit"])] = row
            if row["existing"]:
                rows[row["existing"], int(row["limit"])] = row
    return rows


def late(row, metric):
    return float(np.mean([float(row[f"{metric}: {s}"]) for s in STAGES[1:]]))


def board(ax, cells, colour, title, note=""):
    """One table on the 4x4 board, cells numbered as the code numbers them."""
    for i in range(16):
        r, c = divmod(i, 4)
        on = i in cells
        ax.add_patch(FancyBboxPatch((c + 0.07, 3 - r + 0.07), 0.86, 0.86, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=colour if on else EMPTY, edgecolor="none"))
        ax.text(c + 0.5, 3 - r + 0.5, str(i), ha="center", va="center", fontsize=7.5, color="white" if on else "#a8a8a8")
    ax.set_xlim(0, 4); ax.set_ylim(-0.05, 4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=10, pad=3)
    if note:
        ax.text(0.07, -0.18, note, fontsize=7.6, color=SOFT, va="top", linespacing=1.25)


def finish(fig, name, heading, caption=""):
    fig.suptitle(heading, x=0.012, y=0.995, ha="left", va="top", fontsize=12.5, fontweight="bold")
    if caption:
        fig.text(0.012, 0.005, caption, ha="left", va="bottom", fontsize=8, color=SOFT, linespacing=1.3)
    fig.savefig(f"{OUT}{name}.png", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}{name}.png")


def clean(ax, grid="x"):
    for side in ("top", "right", "left" if grid == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def existing_tables():
    fig = plt.figure(figsize=(12.4, 5.2))
    names = list(EXISTING)
    for k, name in enumerate(names):
        ax = fig.add_axes([0.012 + 0.123 * (k % 8), 0.555 if k < 8 else 0.085, 0.108, 0.36])
        if k < 8:
            board(ax, EXISTING[name], BLUE, name, "every tile\n16,777,216 weights")
        elif k < 10:
            board(ax, EXISTING[name], ORANGE, name, "tiles to 128, else unread\n16,777,216 weights")
        else:
            board(ax, EXISTING[name], AQUA, name, "tiles to 64, else unread\n40,353,607 weights")
    notes = [(BLUE, "Six-cell tables: read on every board, through\nSplit512's renaming of the large tiles"),
             (ORANGE, "Eight-cell small-tile tables: read only where\nall eight cells hold 128 or less"),
             (AQUA, "Nine-cell small-tile tables: read only where\nall nine cells hold 64 or less")]
    for k, (colour, text) in enumerate(notes):
        fig.patches.append(FancyBboxPatch((0.652, 0.385 - 0.085 * k), 0.012, 0.029, boxstyle="round,pad=0,rounding_size=0.004",
                                          facecolor=colour, edgecolor="none", transform=fig.transFigure))
        fig.text(0.672, 0.3995 - 0.085 * k, text, fontsize=8.6, va="center")
    fig.text(0.652, 0.125, "Each table is read in all eight rotations and reflections.\n288,832,981 weights in all: "
             "134,217,728 six-cell,\n33,554,432 eight-cell, 121,060,821 nine-cell.", fontsize=8.6, color=SOFT, va="center", linespacing=1.4)
    finish(fig, "existing-tables", "The 13 tables of the present network")


def candidate_tables():
    pick, rows = choices(), rankings()
    summary = json.load(open(DATA + "j2-summary.json"))
    fig = plt.figure(figsize=(12.4, 5.5))
    top = [("A8", "Geometry A, eight cells", BLUE, "the square less one corner"), ("A9", "Geometry A, nine cells", BLUE, "the 3x3 square: N9-C"),
           ("B8", "Geometry B, eight cells", ORANGE, "the staircase less one end"), ("B9", "Geometry B, nine cells", ORANGE, "the staircase")]
    for k, (key, title, colour, what) in enumerate(top):
        ax = fig.add_axes([0.012 + 0.155 * k, 0.565, 0.125, 0.335])
        adds = [100 * late(rows[pick[key], limit], "pairs added to less N9-C") for limit in (64, 128)]
        board(ax, pick[key], colour, title, f"{what}\nadds {adds[0]:.2f}% of late cell pairs to 64,\n{adds[1]:.2f}% to 128")
    fig.text(0.652, 0.745, "The factorial's two geometries, fixed before any arm trained.\nA is the nine-cell table R1 removes and an "
             "eight-cell\nsubset of it. B is the staircase: the shape that adds most\nto the two strip-and-a-cell nines and the two eights\n"
             "and has an eight-cell version inside it.", fontsize=8.6, color=SOFT, va="center", linespacing=1.4)
    seen, k = set(), 0
    for size in (8, 9):
        for limit in (32, 64, 128):
            lead = summary["leaders"][f"{size} cells to {limit}"][0]
            cells = tuple(lead["cells"])
            if (cells, limit) in seen:
                continue
            seen.add((cells, limit))
            ax = fig.add_axes([0.012 + 0.155 * k, 0.105, 0.125, 0.335])
            board(ax, cells, AQUA, f"Leads at {size} cells to {limit}", f"adds {100 * lead['score']:.2f}% of late cell pairs\nto the five existing tables")
            k += 1
    finish(fig, "candidate-tables", "Candidate tables: the factorial's geometries and the leaders of the coverage rankings",
           "Late cell pairs: pairs of cells that both hold 128 or less (the working region), on the reference player's boards, averaged over the four stages from the 8192 on. "
           "A table adds a pair on a board\nwhen one of its active placements holds both cells and none of the other tables' does. Top row: added to the two eights and the two strip-and-a-cell nines.")


def heat(ax, values, rows, title, fmt, vmax):
    ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=vmax, aspect="auto")
    for (r, c), v in np.ndenumerate(values):
        ax.text(c, r, fmt(v), ha="center", va="center", fontsize=8.2, color="white" if v > 0.62 * vmax else INK)
    ax.set_xticks(range(5), SHORT, fontsize=8); ax.set_yticks(range(len(rows)), rows, fontsize=8.6)
    ax.tick_params(length=0, colors=INK); ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 5), minor=True); ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
    ax.set_title(title, pad=42, fontsize=10)


def coverage_by_stage():
    pick, rows = choices(), rankings()
    limit_of = {"E8-A": 128, "E8-B": 128, "N9-A": 64, "N9-B": 64, "N9-C": 64}
    entries = [(f"{n}: existing, to {limit_of[n]}", n, limit_of[n], f"pairs added to less {n}") for n in SMALL]
    for key, limit in (("A8", 64), ("B8", 64), ("A8", 128), ("B8", 128), ("B9", 64), ("A9", 128), ("B9", 128)):
        entries.append((f"{key} to {limit}: candidate", pick[key], limit, "pairs added to less N9-C"))
    active = np.array([[float(rows[cells, limit][f"active: {s}"]) for s in STAGES] for _, cells, limit, _ in entries])
    added = np.array([[float(rows[cells, limit][f"{metric}: {s}"]) for s in STAGES] for _, cells, limit, metric in entries])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.1), gridspec_kw={"wspace": 0.42, "left": 0.14, "right": 0.985, "top": 0.78, "bottom": 0.11})
    labels = [e[0] for e in entries]
    heat(axes[0], 100 * active, labels, "Boards on which the table is read at all", lambda v: f"{v:.0f}%", 100)
    heat(axes[1], 100 * added, labels, "Working-region cell pairs only this table reads", lambda v: f"{v:.1f}%", 9)
    for ax in axes:
        ax.axhline(4.5, color=SOFT, linewidth=0.8)
    finish(fig, "coverage-by-stage", "Coverage by stage of the game: the five small-tile tables and the factorial's candidates",
           "Left: the share of the reference player's boards with all of a placement's cells at or under the tile limit. Right: pairs of cells holding 128 or less "
           "that the table reads together\nand the rest of the collection does not: for an existing table the other four, for a candidate the two eights and the two "
           "strip-and-a-cell nines (R1's collection). A9 to 64 is N9-C.")


def redundancy():
    r = json.load(open(DATA + "j1-redundancy.json"))
    parts, rows = r["parts"], r["halves"]["selection half"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.4), sharey=True, gridspec_kw={"wspace": 0.09, "left": 0.155, "right": 0.985, "top": 0.74, "bottom": 0.13})
    y = np.arange(len(parts))[::-1]

    def stack(ax, series, title):
        left = np.zeros(len(parts))
        for label, colour, values in series:
            values = 100 * np.array(values)
            ax.barh(y, values, left=left, height=0.62, color=colour, edgecolor="white", linewidth=1.6, label=label)
            for yy, l, v in zip(y, left, values):
                if v >= 9:
                    ax.text(l + v / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=7.6, color="white" if colour in (BLUE, "#8a8a8a") else INK)
            left += values
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=8)
        clean(ax); ax.set_title(title, pad=44, fontsize=10)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=7.8, handlelength=1.0, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)

    stack(axes[0], [("an eight and a nine", BLUE, [x["both"] for x in rows]), ("an eight only", ORANGE, [x["eight_only"] for x in rows]),
                    ("a nine only", AQUA, [x["nine_only"] for x in rows]), ("neither", "#c9c9c9", [x["neither"] for x in rows])],
          "Boards by which small-tile tables are read")
    for ax, nine in ((axes[1], "N9-A"), (axes[2], "N9-B")):
        stack(ax, [(f"{nine} read too", BLUE, [x[nine][0] for x in rows]), ("no: a 128 in the eight", ORANGE, [x[nine][1] for x in rows]),
                   ("no: ninth cell above 64", AQUA, [x[nine][2] for x in rows]), ("no: both", YELLOW, [x[nine][3] for x in rows])],
              f"E8-A's active placements: is {nine} read on them?")
    axes[0].set_yticks(y, parts, fontsize=8.6); axes[0].tick_params(axis="y", colors=INK)
    finish(fig, "redundancy", "Redundancy: the outer eight against the nines that contain it",
           "The reference player's boards, greedy and depth 3, selection half. Left: an eight is E8-A or E8-B, a nine any of the three. Middle and right: each placement of E8-A "
           "lies inside the same placement of N9-A and N9-B;\nwhere the eight is read and the nine is not, the cause is a 128 among the shared eight cells, a tile above 64 "
           "in the ninth cell, or both.")


def tile_limit():
    pick, rows = choices(), rankings()
    summary = json.load(open(DATA + "j2-summary.json"))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.4), gridspec_kw={"wspace": 0.24, "hspace": 0.34, "left": 0.075, "right": 0.985, "top": 0.885, "bottom": 0.105})
    metric = "pairs added to the five existing"
    for r, size in enumerate((8, 9)):
        shapes = sorted({cells for cells, _ in rows if not isinstance(cells, str) and len(cells) == size})
        for c, (low, high) in enumerate(((32, 64), (64, 128))):
            ax = axes[r, c]
            x = np.array([100 * late(rows[s, low], metric) for s in shapes]); y = np.array([100 * late(rows[s, high], metric) for s in shapes])
            ax.scatter(x, y, s=22, color="#b4b4b4", edgecolor="white", linewidth=0.6, zorder=2, label="every connected shape")
            marks = [(pick[f"A{size}"], BLUE, f"A{size}"), (pick[f"B{size}"], ORANGE, f"B{size}")]
            for cells, colour, label in marks:
                i = shapes.index(cells)
                ax.scatter(x[i], y[i], s=70, color=colour, edgecolor="white", linewidth=1.6, zorder=4, label=f"geometry {label[0]}")
                ax.annotate(label, (x[i], y[i]), xytext=(7, 5), textcoords="offset points", fontsize=8.6, color=INK, zorder=5)
            leads = [shapes.index(tuple(summary["leaders"][f"{size} cells to {limit}"][0]["cells"])) for limit in (low, high)]
            for i, text, offset, ha in ((leads[0], f"leads to {low}", (9, -4), "left"), (leads[1], f"leads to {high}", (0, 9), "center")):
                if leads[0] == leads[1]:
                    text, offset, ha = "leads to both", (9, -4), "left"
                ax.scatter(x[i], y[i], s=70, color=AQUA, edgecolor="white", linewidth=1.6, zorder=3, label="leader at either limit")
                ax.annotate(text, (x[i], y[i]), xytext=offset, textcoords="offset points", fontsize=8, color=SOFT, ha=ha, zorder=5)
            key = f"{size} cells, pairs added to the five, late"
            rho = summary["limit_rank_correlation"][key][c]
            ax.set_title(f"{size} cells: to {low} against to {high}", pad=8)
            ax.text(0.97, 0.04, f"rank correlation {rho:+.2f}", transform=ax.transAxes, fontsize=8.6, color=SOFT, ha="right")
            ax.set_xlabel(f"late cell pairs added, tiles to {low} (%)", fontsize=8.6); ax.set_ylabel(f"tiles to {high} (%)", fontsize=8.6)
            ax.set_xlim(-0.04 * x.max(), 1.2 * x.max()); ax.set_ylim(-0.04 * y.max(), 1.1 * y.max())
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    keep = {l: h for h, l in zip(handles, labels)}
    fig.legend(keep.values(), keep.keys(), loc="upper left", bbox_to_anchor=(0.065, 0.955), ncol=4, fontsize=8.6, handletextpad=0.3, columnspacing=1.6)
    finish(fig, "tile-limit", "Does the best shape depend on the tile limit? Between 32 and 64 no; between 64 and 128 yes",
           "Each dot is one connected shape up to symmetry (195 of eight cells, 261 of nine). The measure is the share of working-region cell pairs the shape adds to "
           "the five existing small-tile tables,\naveraged over the four stages from the 8192 on, on the reference player's boards (selection half). Working region: cells holding 128 or less.")


def sensitivity():
    s = json.load(open(DATA + "j1-summary.json"))
    names = s["tables"]
    greedy, deep = s["views"]["ref-d1, selection half"], s["depth3"]
    fig, axes = plt.subplots(2, 5, figsize=(12.4, 8.2), sharey=True, gridspec_kw={"wspace": 0.1, "hspace": 0.2, "left": 0.062, "right": 0.985, "top": 0.875, "bottom": 0.085})
    y = np.arange(len(names))[::-1]
    for c, stage in enumerate(STAGES):
        for r, (key, unit) in enumerate((("flips", "moves changed (%)"), ("regret", "value lost a decision"))):
            ax = axes[r, c]
            a = np.array(greedy[stage][key][:13]) * (100 if key == "flips" else 1)
            b = np.array(deep[stage][0][key][:13]) * (100 if key == "flips" else 1)
            ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#cfcfcf", linewidth=1.4, zorder=1)
            ax.scatter(a, y, s=42, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3, label="greedy")
            ax.scatter(b, y, s=42, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3, label="depth 3")
            clean(ax); ax.set_xlim(left=0); ax.tick_params(labelsize=8)
            ax.axhline(4.5, color=GRID, linewidth=0.8)
            if r == 0:
                ax.set_title(SHORT[c].replace("\n", " "), fontsize=9.4, pad=6)
            ax.set_xlabel(unit, fontsize=8.4)
    for ax in axes[:, 0]:
        ax.set_yticks(y, names, fontsize=8.8); ax.tick_params(axis="y", colors=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.052, 0.955), ncol=2, fontsize=9, handletextpad=0.2, columnspacing=1.6)
    finish(fig, "sensitivity", "Leaving one table out of the reference player: how often its move changes, and what the change costs",
           "A table's reads are left out of every value and the move chosen again; the cost is the full network's value of its own move less its value of the new one, "
           "averaged over all decisions. Greedy: about 16,000 boards a stage.\nDepth 3: 200 to 800 boards a stage, the inner decisions made again without the table. "
           "A sensitivity of the present weights, which were trained with every table present: not a training ablation.")


def learning():
    runs = [("control-1M", "Split512 from zero at 1M games (rate 0.02)", BLUE), ("split512-6.6M", "Mature Split512 at 6.6M games (rate 0.00125)", ORANGE)]
    data = [json.load(open(f"{DATA}j1-learning-{name}.json")) for name, _, _ in runs]
    names = data[0]["tables"]
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.3), sharey=True, gridspec_kw={"wspace": 0.1, "left": 0.062, "right": 0.985, "top": 0.78, "bottom": 0.16})
    panels = [("Weights ever written (%)", lambda d: 100 * np.array(d["written"]) / np.array(d["weights"])),
              ("Mean coherence of the written weights", lambda d: np.array([c[0] for c in d["coherence"]])),
              ("Coherence weighted by the size of the errors", lambda d: np.array([c[2] for c in d["coherence"]]))]
    for ax, (title, value) in zip(axes, panels):
        a, b = value(data[0]), value(data[1])
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#cfcfcf", linewidth=1.4, zorder=1)
        for v, (_, label, colour) in zip((a, b), runs):
            ax.scatter(v, y, s=46, color=colour, edgecolor="white", linewidth=1.2, zorder=3, label=label)
        clean(ax); ax.set_xlim(left=0); ax.set_title(title, fontsize=9.6, pad=8); ax.tick_params(labelsize=8)
        ax.axhline(4.5, color=GRID, linewidth=0.8)
    axes[0].set_yticks(y, names, fontsize=8.8); axes[0].tick_params(axis="y", colors=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.052, 0.925), ncol=2, fontsize=9, handletextpad=0.2, columnspacing=1.6)
    finish(fig, "learning", "How each table is being trained: weights written and the coherence that scales its learning rate",
           "Coherence is the size of a weight's summed errors over the sum of their sizes: 1 while its errors agree in sign, near 0 once they cancel; the rate times it "
           "is the weight's effective learning rate.\nThe error-weighted figure is the same ratio over a whole table, so it is led by the weights that are updated most.")


FIGURES = {"existing-tables": existing_tables, "candidate-tables": candidate_tables, "coverage-by-stage": coverage_by_stage,
           "redundancy": redundancy, "tile-limit": tile_limit, "sensitivity": sensitivity, "learning": learning}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
