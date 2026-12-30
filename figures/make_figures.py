"""Draws the two figures of the note from the stored result files.

usage: python3 figures/make_figures.py        (from the repository root; needs matplotlib)
writes figures/gain_and_loss.png and figures/phases.png
"""
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "results" / "recorded"
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#d4d4d4"      # categorical slots 1 to 3, and a neutral
DPI = 200
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE})
first, second, third = (json.loads((REC / f"{n}.json").read_text()) for n in ("xeon_8562y_plus", "epyc_9354", "xeon_8470"))
MODES = ("e8_dense", "e8_skip_two2_2pct", "e8_full_two2_2pct")


def contrast(rgb, ink):
    """WCAG contrast ratio between a fill and a text colour, both as (r, g, b) in 0..1."""
    def lum(c):
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(rgb), lum(ink)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def ink_on(fill):
    rgb = matplotlib.colors.to_rgb(fill)
    return "#ffffff" if contrast(rgb, (1, 1, 1)) > contrast(rgb, (11 / 255,) * 3) else "#0b0b0b"


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.6)


def stacked(ax, y, parts, height=0.56, labels=None):
    """Horizontal segments with a 2 px gap in the surface colour between them."""
    fig = ax.figure
    fig.canvas.draw()
    px = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    gap = 2.0 * DPI / 100 / px
    x = 0.0
    for i, (value, colour) in enumerate(parts):
        left, right = x + (gap / 2 if i else 0), x + value - (gap / 2 if i < len(parts) - 1 else 0)
        ax.barh(y, right - left, left=left, height=height, color=colour, edgecolor="none")
        if labels and labels[i] and (right - left) * px > 34 * DPI / 100:
            ax.text((left + right) / 2, y, labels[i], ha="center", va="center", fontsize=8.5, color=ink_on(colour))
        x += value
    return x


# ------------------------------------------------------------------------------------- figure 1: where the speed and the loss come from
a = first["part1_cpu_mt_equal_d64"]["summary"]
b = second["rounds"]
c = third["part1_cpu_alternating_d64"]["summary"]
servers = (("Xeon 8562Y+, 13 threads", [median(a[k + "_d64"]["rounds"]) for k in MODES]),
           ("EPYC 9354, 13 threads", [median(r["tok_per_s"] for r in b[k + "_p64"]) for k in MODES]),
           ("Xeon 8470, 22 threads", [median(c[k]["rounds"]) for k in MODES]))
loss = [mean(first["part2_16k_pareto"]["e8_modes"][k]["per_seq_nll"]) for k in MODES]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.6, 4.9), dpi=DPI, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.62, "top": 0.72, "left": 0.24, "right": 0.9, "bottom": 0.12})
clean(top)
clean(bottom)
top.set_xlim(0, 62)
top.set_ylim(2.6, -0.6)
for i, (name, (d, s, f)) in enumerate(servers):
    g1, g2 = (s - d) / d * 100, (f - s) / d * 100
    end = stacked(top, i, [(g1, BLUE), (g2, ORANGE)], labels=[f"{g1:.0f}", f"{g2:.0f}" if g2 >= 5 else ""])
    top.text(end + 0.9, i, f"+{g1 + g2:.0f}%", ha="left", va="center", fontsize=9.5, color=INK)
top.set_yticks(range(3), [n for n, _ in servers])
top.set_xlabel("more tokens per second than the engine's dense mode, %")
bottom.set_xlim(0, 0.0155)
bottom.set_ylim(0.6, -0.6)
l1, l2 = loss[1] - loss[0], loss[2] - loss[1]
end = stacked(bottom, 0, [(l1, BLUE), (l2, ORANGE)], labels=[f"{l1:.4f}", f"{l2:.4f}"])
bottom.text(end + 0.00022, 0, f"+{l1 + l2:.4f}", ha="left", va="center", fontsize=9.5, color=INK)
bottom.set_yticks([0], ["Xeon 8562Y+, 16,384 predictions"])
bottom.set_xlabel("higher next-token loss than the engine's dense mode, nats per prediction")
fig.text(0.025, 0.95, "Most of the speed came before early termination, most of the loss with it", fontsize=10.5, color=INK, ha="left", va="center")
fig.text(0.025, 0.89, "Minitron-4B-Base, Q4_K_M · every bar starts from the engine's dense mode · two separate scales", fontsize=8.5, color=INK2, ha="left", va="center")
fig.legend(handles=[Patch(facecolor=BLUE, label="dead columns and a two-pass output layer"), Patch(facecolor=ORANGE, label="then early termination")], loc="upper left",
           bbox_to_anchor=(0.02, 0.845), ncol=2, frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.1, handleheight=0.9, columnspacing=1.6, borderaxespad=0)
fig.savefig(ROOT / "figures/gain_and_loss.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ------------------------------------------------------------------------------------- figure 2: the phases of one token
ph = second["median_phases"]
rows = (("dense", ph["e8_dense_p64"]), ("+ dead columns,\n+ two-pass output layer", ph["e8_skip_two2_2pct_p64"]), ("+ early termination", ph["e8_full_two2_2pct_p64"]))
fig, ax = plt.subplots(figsize=(9.6, 3.5), dpi=DPI, gridspec_kw={"top": 0.66, "left": 0.24, "right": 0.9, "bottom": 0.17})
clean(ax)
ax.set_xlim(0, 50)
ax.set_ylim(2.6, -0.6)
for i, (name, t) in enumerate(rows):
    up, down, head = t["ms_ffn_up"], t["ms_ffn_down"], t["ms_head"]
    rest = t["ms_per_tok"] - up - down - head
    end = stacked(ax, i, [(rest, GREY), (up, ORANGE), (down, BLUE), (head, AQUA)], labels=[f"{rest:.1f}", f"{up:.1f}", f"{down:.1f}", f"{head:.1f}"])
    ax.text(end + 0.7, i, f"{t['ms_per_tok']:.1f} ms", ha="left", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(3), [n for n, _ in rows])
ax.set_xlabel("milliseconds per token")
fig.text(0.025, 0.95, "Early termination shortens the first matrix by a quarter and little else", fontsize=10.5, color=INK, ha="left", va="center")
fig.text(0.025, 0.87, "EPYC 9354, 13 threads · Minitron-4B-Base, Q4_K_M · time of one token by phase", fontsize=8.5, color=INK2, ha="left", va="center")
fig.legend(handles=[Patch(facecolor=GREY, label="attention and the rest"), Patch(facecolor=ORANGE, label="first matrix"),
                    Patch(facecolor=BLUE, label="second matrix"), Patch(facecolor=AQUA, label="output layer")], loc="upper left",
           bbox_to_anchor=(0.02, 0.8), ncol=4, frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.1, handleheight=0.9, columnspacing=1.6, borderaxespad=0)
fig.savefig(ROOT / "figures/phases.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print("written: figures/gain_and_loss.png, figures/phases.png")
