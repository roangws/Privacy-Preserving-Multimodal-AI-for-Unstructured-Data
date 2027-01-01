"""Render seven journal figures from the packaged aggregate CSVs."""

from pathlib import Path

Path("build").mkdir(exist_ok=True)
import csv, statistics as st
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import numpy as np
import io

for path in Path("/System/Library/Fonts/Supplemental").glob("Arial*.ttf"):
    fm.fontManager.addfont(str(path))
face = "Arial" if any(f.name=="Arial" for f in fm.fontManager.ttflist) else "DejaVu Sans"
mpl.rcParams.update(
    {
        "font.family": face,
        "font.size": 9,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.54,
        "axes.unicode_minus": True,
    }
)
ink = "#13233B"
muted = "#44556E"
blue = "#1454D6"
teal = "#00775E"
rose = "#BC2C65"
grey = "#75849C"
line = "#DFE6F0"
folder = Path("figures")
folder.mkdir(exist_ok=True)


def get(k):
    return list(csv.DictReader(open("records/" + k + ".csv")))


def v(rows, key, **where):
    (r,) = [r for r in rows if all(r[k] == val for k, val in where.items())]
    return float(r[key])


def page(h):
    global F
    F = plt.figure(figsize=(7.1, h), facecolor="#F2F5F9")


def axis_label(ax, text):
    ax.set_xlabel(text, labelpad=5, color=ink, fontsize=9)


def box(x, y, w, h):
    F.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=.006,rounding_size=.022",
            facecolor="white",
            edgecolor="#E5EAF2",
            linewidth=0.7,
            zorder=-1,
            transform=F.transFigure,
        )
    )


def axis(x, y, w, h, limit, ticks):
    ax = F.add_axes([x, y, w, h])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_xlim(*limit)
    ax.set_xticks(ticks)
    ax.xaxis.grid(True, color=line, lw=0.65)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=8.5, labelcolor=muted)
    ax.set_yticks([])
    return ax


def bars(ax, vals, names, colors, fmt=".2f"):
    ax.set_ylim(len(vals) - 0.4, -0.6)
    ax.set_yticks(range(len(vals)), names)
    for i, (a, c) in enumerate(zip(vals, colors)):
        ax.barh(
            i,
            a,
            height=0.46,
            color=c,
            hatch="////" if c == blue else "",
            edgecolor="white",
            linewidth=0,
        )
        ax.text(
            a
            + (0.055 if names[0] == "Plot + poster" else 0.018) * np.ptp(ax.get_xlim()),
            i,
            format(a, fmt),
            color=ink,
            weight="bold",
            size=8.4,
            va="center",
        )


def save(i):
    path = folder / f"Fig{i}"
    F.savefig(path.with_suffix(".svg"))
    pdf.savefig(F)
    b = io.BytesIO()
    F.savefig(b, format="png", dpi=450)
    b.seek(0)
    im = Image.open(b).convert("RGB")
    im.save(path.with_suffix(".tif"), compression="tiff_lzw", dpi=(450, 450))
    im.thumbnail((780, 600))
    im.save(f"build/fig{i}.png")
    plt.close(F)


pdf = PdfPages(folder / "Figures.pdf")
page(3.23)
box(0.025, 0.05, 0.95, 0.90)
ax = axis(0.20, 0.241, 0.728, 0.63, (0, 60), range(0, 61, 10))
keys = ["adaptive", "plot_only", "poster_only"]
arr = [[float(r["micro"]) for r in get("fresh") if r["arm"] == arm] for arm in keys]
assert all(len(xs) == 20 for xs in arr)
bars(
    ax,
    [st.mean(x) for x in arr],
    ["Plot + poster", "Plot only", "Poster only"],
    [blue, teal, grey],
)
for i, xs in enumerate(arr):
    ax.scatter(
        xs,
        i + np.linspace(-0.18, 0.18, len(xs)),
        s=8,
        color=ink,
        edgecolor="white",
        linewidths=0.28,
        zorder=4,
    )
axis_label(ax, "Micro-F1 (0–100)")
save(1)
page(3.68)
box(0.025, 0.05, 0.95, 0.90)
for j, (arm, name, c) in enumerate(
    [
        ("centralized", "Centralized", grey),
        ("uniform", "Uniform", teal),
        ("adaptive", "Adaptive", blue),
    ]
):
    x = 0.175 + j * 0.267
    F.text(x, 0.823, name, size=10, weight="bold", color=ink)
    ax = axis(x, 0.204, 0.219, 0.566, (0, 95), [0, 40, 80])
    vals = [
        v(get("class-check"), "top1", group=g, arm=arm)
        for g in ["10-19", "20-39", "40+"]
    ]
    bars(ax, vals, ["10–19", "20–39", "40 or more"] if j == 0 else [""] * 3, [c] * 3)
    F.text(x + 0.1095, 0.093, "Accuracy (%)", ha="center", color=ink, size=9)
F.text(0.101, 0.833, "Sources", ha="center", color=ink, size=9, weight="bold")
F.text(0.101, 0.786, "per class", ha="center", color=ink, size=9, weight="bold")
save(2)
page(3.73)
box(0.025, 0.05, 0.95, 0.90)
for j, (task, name) in enumerate(
    [("movie", "Movies   /   micro-F1"), ("sound", "Sound   /   accuracy (%)")]
):
    x = 0.222 + j * 0.37
    F.text(x, 0.837, name, size=9, weight="bold", color=ink)
    ax = axis(x, 0.174, 0.327, 0.604, (0, 68), [0, 20, 40, 60])
    vals = [
        v(get("privacy-summary"), "primary", task=task, arm=k)
        for k in ["central", "clipped", "uniform10", "adaptive10"]
    ]
    bars(
        ax,
        vals,
        ["Centralized", "Clipping only", "Uniform", "Adaptive"] if j == 0 else [""] * 4,
        [grey, grey, teal, blue],
    )
save(3)
page(3.68)
for j, (task, title, unit) in enumerate(
    [("movie", "Movie micro-F1", "Run"), ("sound", "Sound accuracy", "Fold")]
):
    x = 0.025 + 0.485 * j
    box(x, 0.05, 0.465, 0.90)
    (row,) = [
        r
        for r in get("start-summary")
        if r["task"] == task and r["arm"] == "adaptive10"
    ]
    F.text(x + 0.022, 0.835, title, size=9.5, color=ink, weight="bold")
    F.text(
        x + 0.022,
        0.751,
        f"Mean   {float(row['gain']):+.3f}"
        + (" points" if j == 0 else " percentage points"),
        size=9,
        color=blue,
        weight="bold",
    )
    ax = axis(
        x + 0.103, 0.218, 0.322, 0.464, (-0.22, 0.83), [-0.2, 0, 0.2, 0.4, 0.6, 0.8]
    )
    ax.axvline(0, lw=1.1, color=ink)
    ax.set_ylim(4.55, -0.55)
    ax.set_yticks(range(5), [unit + " " + str(k + 1) for k in range(5)])
    for k in range(5):
        a = float(row["gain" + str(k + 1)])
        c = blue if a >= 0 else rose
        ax.plot([0, a], [k, k], lw=1.5, color=c)
        ax.scatter(a, k, s=27, c=c, marker="o" if a >= 0 else "D", zorder=4)
    axis_label(ax, "Change in points" if j == 0 else "Change in percentage points")
save(4)
page(4.03)
box(0.025, 0.05, 0.42, 0.90)
box(0.468, 0.05, 0.507, 0.90)
F.text(0.049, 0.851, "Adaptive minus uniform", weight="bold", size=10, color=ink)
e = get("crema-summary")
paired_mean = v(e, "adaptive_minus_arm", arm="uniform10")
F.text(
    0.049,
    0.777,
    "Macro-F1 points   /   mean " + f"{paired_mean:+.2f}".replace("-", "−"),
    size=9,
    color=muted,
)
ax = axis(0.128, 0.165, 0.277, 0.53, (-2, 1.1), [-2, -1, 0, 1])
ax.axvline(0, c=ink, lw=1)
ax.set_ylim(4.65, -0.65)
ax.set_yticks(range(5), ["Fold " + str(k + 1) for k in range(5)])
for i in range(5):
    a = v(e, "diff" + str(i + 1), arm="uniform10")
    c = blue if a > 0 else rose
    ax.barh(
        i,
        a,
        color=c,
        height=0.45,
        edgecolor="white",
        hatch="///" if a < 0 else "",
        linewidth=0,
    )
    ax.text(
        0.08 if a < 0 else -0.08,
        i,
        f"{a:+.2f}".replace("-", "−"),
        ha="left" if a < 0 else "right",
        va="center",
        color=ink,
        weight="bold",
        size=8.4,
    )
F.text(0.493, 0.851, "Recall by emotion (%)", weight="bold", size=10, color=ink)
ax = axis(0.625, 0.165, 0.303, 0.53, (0, 60), [0, 20, 40, 60])
ax.set_ylim(5.6, -0.6)
ax.set_yticks(range(6), ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness"])
for i, k in enumerate(["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]):
    vals = [v(e, k, arm=a) for a in ["uniform10", "adaptive10"]]
    ax.plot(vals, [i, i], color=grey, lw=1.4)
    for j, (mark, c, label) in enumerate(
        [("s", teal, "Uniform"), ("o", blue, "Adaptive")]
    ):
        ax.scatter(
            vals[j],
            i,
            s=32,
            color=c,
            marker=mark,
            zorder=4,
            label=label if i == 0 else None,
            edgecolor="white",
            linewidth=0.45,
        )
ax.legend(
    loc="lower left",
    bbox_to_anchor=(-0.45, 1.035),
    frameon=False,
    ncol=2,
    handlelength=0.9,
    borderpad=0,
    fontsize=8.5,
    columnspacing=1.4,
)
save(5)
page(3.13)
box(0.025, 0.05, 0.95, 0.90)
ax = axis(0.19, 0.249, 0.74, 0.62, (0, 320), [0, 75, 150, 225, 300])
vals = [
    v(
        get("payload"),
        "median_combined_MB_per_fit",
        task=t,
        study="primary",
        arm="adaptive10",
    )
    for t in ["movie", "sound"]
]
vals.append(
    st.median(
        (int(r["upload"]) + int(r["reply"])) / 1e6
        for r in get("crema-fits")
        if r["arm"] == "adaptive10"
    )
)
bars(ax, vals, ["Movies", "Sound", "Emotion"], [blue] * 3)
axis_label(ax, "Median traffic per run (MB)")
save(6)

page(3.46)
box(.022,.041,.956,.916)
data=list(csv.DictReader(open("extension/curve.csv")))
for i,(task,title,yl,ticks) in enumerate([
    ("movie","Movie micro-F1",(36.5,43.5),[37,39,41,43]),
    ("sound","Sound accuracy (%)",(2.1,12.4),[3,6,9,12])]):
    x0=.091+i*.48
    ax=axis(x0,.235,.365,.523,(2.36,7.52),[2.695,3.406,4.625,7.188])
    ax.grid(False)
    ax.set_xticklabels(["2.70","3.41","4.63","7.19"])
    ax.set_ylim(*yl)
    ax.set_yticks(ticks)
    ax.yaxis.grid(True,color=line,lw=.72)
    ax.set_title(title,loc="left",color=ink,fontsize=10,pad=9,fontweight="bold")
    axis_label(ax,"Privacy bound per fit (ε)")
    for arm,label,c,mark,ls in [('uniform','Equal allocation',teal,'s','--'),('adaptive','Adaptive',blue,'o','-'),('split','Static split',rose,'D','')]:
        rows=[r for r in data if r['task']==task and r['arm']==arm]
        ax.plot([float(r['epsilon']) for r in rows],[float(r['utility']) for r in rows],lw=1.6,ls=ls,marker=mark,ms=6.8 if arm=='uniform' else 5.3,mfc='white' if arm=='uniform' else c,markeredgecolor=c if arm=='uniform' else 'white',color=c,label=label)
F.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.961),ncol=3,frameon=False,fontsize=9,labelcolor=ink)
save(7)
pdf.close()
