"""The five figures, as vector PDFs.

Each generator reads cached results rather than fitting anything, so redrawing a
figure after a styling change costs seconds and cannot silently alter a number.

The style targets print. Text is Times to match a typeset body, sized so labels
stay legible at the 6.5 inch text width, and fonts are embedded as TrueType so
they remain selectable and vector rather than being outlined. Titles and
captions are deliberately absent: those belong to the document, and a figure
carrying its own would duplicate them.

Colour is Okabe-Ito throughout, which stays distinguishable under the common
forms of colour blindness, and the same colour means the same drive contrast in
every figure.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from . import catalog
from .aoi import load_aois
from .config import CONTRAST_NAMES, DENSITY_PATH, FIGURES, RESULTS
from .stats import skill

TEXT_WIDTH_IN = 6.5

CONTRAST_COLORS = {"D1 vs D2": "#0072B2", "D1 vs D3": "#D55E00", "D1 vs D4": "#009E73"}

# The two sides of the volcano answer different questions, so they are coloured
# apart: one set of features falls under alcohol, the other rises.
LOWER_UNDER_ALCOHOL = "#0072B2"
HIGHER_UNDER_ALCOHOL = "#D55E00"

# Labels the automatic stagger still leaves touching a neighbouring marker.
LABEL_NUDGE = {"Return-to-road latency: maximum": (0, -9)}

DENSITY_GRID = 55


def use_print_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "pdf.fonttype": 42,          # embed as TrueType, keep text selectable
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.grid": False,
        "figure.constrained_layout.use": True,
    })


def _shade(colour: str, amount: float):
    """Lighten a colour toward white, for sub-shading members within a bar."""
    r, g, b = mcolors.to_rgb(colour)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _save(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(FIGURES.parent)}")
    return path


def _density_extent() -> tuple:
    """Plot limits wide enough to contain every ellipse of both eyes.

    Derived from the region definitions rather than from the data, so the binned
    density lands on exactly the grid it was binned onto and no region is clipped.
    """
    xs, ys = [], []
    for eye in ("L", "R"):
        for region in load_aois(eye):
            reach = max(region.a, region.b)
            xs += [region.cx - reach, region.cx + reach]
            ys += [region.cy - reach, region.cy + reach]
    pad_x = 0.06 * (max(xs) - min(xs))
    pad_y = 0.10 * (max(ys) - min(ys))
    return (min(xs) - pad_x, max(xs) + pad_x, min(ys) - pad_y, max(ys) + pad_y)


# --- F1: where gaze lands, and the regions drawn over it ---------------------
def aoi_map(save: bool = True):
    """Fixation density per eye with the region boundaries overlaid.

    The density is released as counts on the same hexagonal grid the figure
    draws, so replotting reproduces the published panel exactly while carrying
    no individual record.
    """
    use_print_style()
    density = pd.read_parquet(DENSITY_PATH)
    extent = _density_extent()

    outline = [pe.withStroke(linewidth=1.4, foreground="black")]
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.3))
    mesh = None
    for ax, (eye, title) in zip(axes, [("L", "Left eye"), ("R", "Right eye")]):
        cells = density[density["eye"] == eye]
        # Rasterised so the PDF stays small and no hairline gaps appear between
        # cells; the ellipses, labels and axes stay vector.
        mesh = ax.hexbin(cells["x"], cells["y"], C=cells["count"],
                         reduce_C_function=np.sum, gridsize=DENSITY_GRID,
                         extent=extent, bins="log", cmap="magma", mincnt=1,
                         edgecolors="face", linewidths=0.2, rasterized=True)
        for region in load_aois(eye):
            ax.add_patch(Ellipse((region.cx, region.cy), 2 * region.a, 2 * region.b,
                                 angle=region.angle_deg, fill=False,
                                 edgecolor="#3a3a3a", lw=1.1, zorder=5,
                                 path_effects=halo))
            ax.annotate(region.name.replace("_", " "), (region.cx, region.cy),
                        color="white", ha="center", va="center", fontsize=6,
                        zorder=6, path_effects=outline)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_xlabel("Gaze direction $x$")
        ax.annotate(title, (0.03, 0.97), xycoords="axes fraction", va="top",
                    ha="left", fontsize=8.5, color="white",
                    path_effects=outline, zorder=7)

    axes[0].set_ylabel("Gaze direction $y$")
    bar = fig.colorbar(mesh, ax=axes, location="right", shrink=0.85, pad=0.01)
    bar.set_label("Fixation count (log)")
    return _save(fig, "f1_aoi_map") if save else fig


# --- F2: which constructs the model leans on --------------------------------
def construct_importance(save: bool = True):
    """One bar per construct, split into the three contrasts' contributions.

    Each contrast is weighted by its own skill before being stacked, so a
    contrast the model handled poorly does not push the ranking around. The
    number at the bar end is the combined share; the two names beside it are the
    construct's largest members, so a bar carried by one feature can be told
    from one spread evenly.
    """
    use_print_style()
    features = pd.read_csv(RESULTS / "shap_importance_features.csv", index_col=0)
    constructs = pd.read_csv(RESULTS / "shap_importance_constructs.csv", index_col=0)

    # Each contrast contributes in proportion to how well the model did on it,
    # which is the weighting that produced the combined column, so the stacked
    # bands sum to the number printed at the bar end.
    lightgbm = pd.read_csv(RESULTS / "lightgbm_auc_per_subject.csv", index_col=0)
    weights = {c: skill(lightgbm[c].mean()) for c in CONTRAST_NAMES}
    total_weight = sum(weights.values())
    scale = {c: weights[c] / total_weight for c in CONTRAST_NAMES}

    rows = []
    for name in constructs.index:
        members = catalog.CONSTRUCTS[name]
        members = sorted(members, key=lambda f: features.loc[f, "combined"],
                         reverse=True)
        rows.append((name, members, float(constructs.loc[name, "combined"])))
    rows.sort(key=lambda r: r[2])          # largest ends up on top in a barh

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 6.6))
    annotations = []
    for i, (name, members, total) in enumerate(rows):
        left = 0.0
        for contrast in CONTRAST_NAMES:
            for k, feature in enumerate(members):
                segment = float(features.loc[feature, contrast]) * scale[contrast]
                if segment <= 0:
                    continue
                ax.barh(i, segment, left=left, height=0.74,
                        color=_shade(CONTRAST_COLORS[contrast], min(0.60, 0.16 * k)),
                        edgecolor="white", linewidth=0.25, zorder=3)
                left += segment
        names = (", ".join(catalog.member_label(m) for m in members[:2])
                 if len(members) > 1 else "")
        text = f"{total:.1f}" + (f"  ({names})" if names else "")
        annotations.append(ax.annotate(text, (left + 0.08, i), va="center",
                                       ha="left", fontsize=6.5, color="#444444"))

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Combined weighted SHAP share (%)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=CONTRAST_COLORS[c])
               for c in CONTRAST_NAMES]
    ax.legend(handles, CONTRAST_NAMES, loc="lower right", frameon=False,
              handlelength=1.1, title="Contrast band (darkest = top member)",
              title_fontsize=7)

    # Widen the axis until the longest label sits just inside the edge.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = ax.transData.inverted()
    furthest = max(inverse.transform((t.get_window_extent(renderer).x1, 0))[0]
                   for t in annotations)
    ax.set_xlim(0, furthest * 1.01)
    return _save(fig, "f2_construct_importance") if save else fig


# --- F3: the two model families, subject by subject -------------------------
def head_to_head(save: bool = True):
    """Per-subject AUC of the two families, one panel per contrast.

    Paired by subject against the diagonal, which shows something the two means
    cannot: whether the families fail on the same drivers.
    """
    use_print_style()
    rocket = (pd.read_csv(RESULTS / "rocket_auc_ledger.csv")
              .groupby(["contrast", "subject"])["per_subject_auc"].mean()
              .unstack("contrast"))
    lightgbm = pd.read_csv(RESULTS / "lightgbm_auc_per_subject.csv", index_col=0)

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.45))
    limits = (0.45, 1.02)
    for ax, contrast in zip(axes, CONTRAST_NAMES):
        x = lightgbm[contrast].reindex(rocket.index).to_numpy()
        y = rocket[contrast].to_numpy()
        ax.plot(limits, limits, color="#999999", lw=0.7, ls="--", zorder=1)
        ax.scatter(x, y, s=16, color=CONTRAST_COLORS[contrast], edgecolor="white",
                   linewidth=0.4, zorder=3)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal")
        ax.set_xticks([0.5, 0.7, 0.9])
        ax.set_yticks([0.5, 0.7, 0.9])
        ax.set_xlabel("LightGBM AUC")
        ax.annotate(contrast, (0.04, 0.96), xycoords="axes fraction", va="top",
                    ha="left", fontsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("ROCKET AUC")
    return _save(fig, "f3_head_to_head") if save else fig


# --- F4: do the three contrasts tell the same story? ------------------------
def contrast_agreement(save: bool = True):
    """Rank correlation between the three contrasts' construct importances."""
    use_print_style()
    agreement = pd.read_csv(RESULTS / "contrast_agreement.csv", index_col=0)
    agreement = agreement.loc[CONTRAST_NAMES, CONTRAST_NAMES]
    values = agreement.to_numpy()

    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    image = ax.imshow(values, cmap="viridis", vmin=0.6, vmax=1.0)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CONTRAST_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CONTRAST_NAMES)
    for i in range(3):
        for j in range(3):
            ax.annotate(f"{values[i, j]:.2f}", (j, i), ha="center", va="center",
                        color="white" if values[i, j] < 0.85 else "black",
                        fontsize=8)
    bar = fig.colorbar(image, ax=ax, shrink=0.82, pad=0.03)
    bar.set_label("Spearman $\\rho$")
    return _save(fig, "f4_contrast_agreement") if save else fig


# --- F5: each feature on its own --------------------------------------------
def volcano(save: bool = True):
    """Effect size against significance for every feature, sober versus dosed.

    A model-free counterpart to the importance ranking. Height is how consistent
    a shift is, width is how large; the two answer different questions, and a
    feature can score well on one and poorly on the other.
    """
    use_print_style()
    tests = pd.read_csv(RESULTS / "univariate_d1d2.csv")
    threshold = tests.loc[tests["significant"], "neglog10p"].min()

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 4.0))
    significant = tests[tests["significant"]]
    rest = tests[~tests["significant"]]
    falls = significant[significant["dz"] < 0]
    rises = significant[significant["dz"] > 0]

    ax.scatter(rest["dz"], rest["neglog10p"], s=14, color="#BBBBBB",
               edgecolor="none", zorder=2, label="n.s.")
    ax.scatter(falls["dz"], falls["neglog10p"], s=20, color=LOWER_UNDER_ALCOHOL,
               edgecolor="white", linewidth=0.3, zorder=3,
               label="higher in D1 ($q<0.05$)")
    ax.scatter(rises["dz"], rises["neglog10p"], s=20, color=HIGHER_UNDER_ALCOHOL,
               edgecolor="white", linewidth=0.3, zorder=3,
               label="higher in D2 ($q<0.05$)")
    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.axhline(threshold, color="#999999", lw=0.6, ls="--", zorder=1)

    # Name only the six strongest, staggered and placed on the emptier side.
    leaders = (significant.sort_values("neglog10p", ascending=False)
               .head(6).reset_index(drop=True))
    for i, row in leaders.iterrows():
        to_the_right = row["dz"] > 0
        text = catalog.label(row["feature"])
        dx = -5 if to_the_right else 5
        dy = 6 if i % 2 == 0 else -6
        nudge_x, nudge_y = LABEL_NUDGE.get(text, (0, 0))
        ax.annotate(text, (row["dz"], row["neglog10p"]), fontsize=7.5, zorder=4,
                    color="black", ha="right" if to_the_right else "left",
                    va="center", xytext=(dx + nudge_x, dy + nudge_y),
                    textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#999999"))

    ax.set_xlabel("Effect size, Cohen's $d_z$")
    ax.set_ylabel("$-\\log_{10} p$")
    ax.margins(x=0.14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, ncol=1, handletextpad=0.3)
    return _save(fig, "f5_volcano") if save else fig


ALL = [aoi_map, construct_importance, head_to_head, contrast_agreement, volcano]


def make_all() -> None:
    for generator in ALL:
        generator()
