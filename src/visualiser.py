"""
visualiser.py — Publication-quality figures for HAdV hexon HVR analysis.

All plotting functions accept a ``config`` dict (loaded from config.yaml)
and return a ``matplotlib.figure.Figure`` for further saving or display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------

_DEFAULT_PALETTE = {
    "HAdV-3":  "#2196F3",
    "HAdV-7":  "#F44336",
    "HAdV-16": "#4CAF50",
    "HAdV-21": "#FF9800",
}

_STYLE = "seaborn-v0_8-whitegrid"


def _apply_style(cfg: dict[str, Any] | None = None) -> None:
    """Apply global Matplotlib style."""
    style = cfg.get("plotting", {}).get("style", _STYLE) if cfg else _STYLE
    try:
        plt.style.use(style)
    except OSError:
        plt.style.use("seaborn-v0_8-whitegrid")

    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "figure.dpi":        150,
    })


def _palette(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    if cfg:
        return cfg.get("plotting", {}).get("palette", _DEFAULT_PALETTE)
    return _DEFAULT_PALETTE


def _save(fig: plt.Figure, path: Path, cfg: dict[str, Any] | None = None) -> None:
    dpi = cfg.get("plotting", {}).get("dpi", 300) if cfg else 300
    fmt = cfg.get("plotting", {}).get("figure_format", "png") if cfg else "png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight")
    logger.info("Saved figure: %s", path)


# ---------------------------------------------------------------------------
# Figure 1 — Entropy profile (all types overlaid)
# ---------------------------------------------------------------------------

def plot_entropy_overlay(
    entropy_data:  dict[str, np.ndarray],
    hvr_data:      dict[str, pd.DataFrame],
    out_path:      Path,
    cfg:           dict[str, Any] | None = None,
    smoothed:      bool = True,
) -> plt.Figure:
    """
    Overlay entropy profiles for all types on a single panel.

    Parameters
    ----------
    entropy_data : ``{type_label: entropy_array}``
    hvr_data     : ``{type_label: hvr_df}`` (HVR calls from ``call_hvrs``).
    out_path     : Save destination (extension added from config).
    cfg          : Config dict.
    smoothed     : Plot smoothed (True) or raw entropy.
    """
    _apply_style(cfg)
    colors = _palette(cfg)

    fig, ax = plt.subplots(figsize=(14, 4))

    for adv_type, entropy in entropy_data.items():
        x = np.arange(1, len(entropy) + 1)
        ax.plot(x, entropy, color=colors.get(adv_type, "grey"),
                lw=1.4, alpha=0.85, label=adv_type)

    ax.axhline(y=0.3, color="black", ls="--", lw=0.8, alpha=0.5, label="HVR threshold")

    ax.set_xlabel("Alignment position (AA)", fontsize=11)
    ax.set_ylabel("Shannon entropy (bits)", fontsize=11)
    ax.set_title("Hexon per-column amino-acid entropy — HAdV Species B", fontsize=13, pad=12)
    ax.legend(frameon=False, fontsize=10)
    ax.set_xlim(0, max(len(e) for e in entropy_data.values()))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(100))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(50))

    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 2 — Per-type entropy with HVR shading
# ---------------------------------------------------------------------------

def plot_entropy_per_type(
    entropy:   np.ndarray,
    hvr_df:    pd.DataFrame,
    adv_type:  str,
    out_path:  Path,
    cfg:       dict[str, Any] | None = None,
) -> plt.Figure:
    """Single-type entropy profile with HVR windows shaded."""
    _apply_style(cfg)
    color = _palette(cfg).get(adv_type, "#1976D2")

    fig, ax = plt.subplots(figsize=(13, 3.5))
    x = np.arange(1, len(entropy) + 1)

    ax.fill_between(x, entropy, color=color, alpha=0.15)
    ax.plot(x, entropy, color=color, lw=1.4, label=f"{adv_type} entropy")
    ax.axhline(y=0.3, color="grey", ls="--", lw=0.8)

    for _, row in hvr_df.iterrows():
        ax.axvspan(row["aln_start"], row["aln_end"],
                   color=color, alpha=0.25, lw=0)
        mid = (row["aln_start"] + row["aln_end"]) / 2
        ax.text(mid, ax.get_ylim()[1] * 0.92, row["HVR"],
                ha="center", va="top", fontsize=7.5, color=color, fontweight="bold")

    ax.set_xlabel("Alignment position (AA)", fontsize=10)
    ax.set_ylabel("Shannon entropy (bits)", fontsize=10)
    ax.set_title(f"Hexon entropy profile — {adv_type}", fontsize=12, pad=10)
    ax.set_xlim(0, len(entropy))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(100))

    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 3 — HVR schematic (linear map)
# ---------------------------------------------------------------------------

def plot_hvr_schematic(
    hvr_df:    pd.DataFrame,
    adv_type:  str,
    aln_len:   int,
    out_path:  Path,
    cfg:       dict[str, Any] | None = None,
) -> plt.Figure:
    """
    Horizontal track with labelled HVR boxes — one row per HVR call.
    """
    _apply_style(cfg)
    base_color  = _palette(cfg).get(adv_type, "#1976D2")
    edge_color  = "#1565C0"

    fig, ax = plt.subplots(figsize=(13, 2.2))

    track_y, track_h = 0.3, 0.4
    ax.add_patch(Rectangle(
        (1, track_y), aln_len, track_h,
        facecolor="whitesmoke", edgecolor="#BDBDBD", lw=1.0,
    ))

    for _, row in hvr_df.iterrows():
        width = row["aln_end"] - row["aln_start"]
        ax.add_patch(Rectangle(
            (row["aln_start"], track_y), width, track_h,
            facecolor=base_color, edgecolor=edge_color, lw=1.0, alpha=0.65,
        ))
        mid = (row["aln_start"] + row["aln_end"]) / 2
        ax.text(mid, track_y + track_h + 0.06, row["HVR"],
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=edge_color)
        ax.text(mid, track_y - 0.06,
                f"{row['mean_entropy']:.2f}",
                ha="center", va="top", fontsize=7, color="#555555")

    ax.set_xlim(0, aln_len + 10)
    ax.set_ylim(-0.15, 1.1)
    ax.set_yticks([])
    ax.set_xlabel("Amino-acid alignment position", fontsize=10)
    ax.set_title(f"Hexon HVR map — {adv_type}  (label = mean entropy)", fontsize=11, pad=8)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(100))
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 4 — % Identity boxplots per HVR per type
# ---------------------------------------------------------------------------

def plot_identity_boxplots(
    per_seq_df: pd.DataFrame,
    out_path:   Path,
    cfg:        dict[str, Any] | None = None,
) -> plt.Figure:
    """
    One boxplot panel per type showing %ID vs. prototype, stratified by HVR.
    """
    _apply_style(cfg)
    colors  = _palette(cfg)
    types   = sorted(per_seq_df["type"].dropna().unique())
    n_types = len(types)

    fig, axes = plt.subplots(
        1, n_types, figsize=(4.5 * n_types, 4.5),
        sharey=True,
    )
    if n_types == 1:
        axes = [axes]

    for ax, adv_type in zip(axes, types):
        sub = per_seq_df[(per_seq_df["type"] == adv_type) & (per_seq_df["is_prototype"] == 0)]
        hvr_order = sorted(sub["HVR"].dropna().unique(),
                           key=lambda h: int(h.replace("HVR", "")) if h[3:].isdigit() else 9999)
        data  = [sub.loc[sub["HVR"] == h, "pct_id_vs_proto"].dropna().values for h in hvr_order]
        color = colors.get(adv_type, "#1976D2")

        bp = ax.boxplot(
            data,
            tick_labels=hvr_order,
            showfliers=True,
            patch_artist=True,
            flierprops=dict(marker="o", ms=3, alpha=0.35, markeredgewidth=0),
            medianprops=dict(color="white", lw=2),
            whiskerprops=dict(lw=1.2),
            capprops=dict(lw=1.2),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for flier in bp["fliers"]:
            flier.set(markerfacecolor=color, markeredgecolor="none")

        ax.set_title(adv_type, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("HVR", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(10))

    axes[0].set_ylabel("% identity vs. prototype", fontsize=10)
    fig.suptitle(
        "Hexon HVR amino-acid identity vs. prototype — HAdV Species B",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 5 — Mean entropy heatmap (type × HVR)
# ---------------------------------------------------------------------------

def plot_entropy_heatmap(
    per_type_df: pd.DataFrame,
    out_path:    Path,
    cfg:         dict[str, Any] | None = None,
) -> plt.Figure:
    """
    Heatmap: rows = adenovirus types, columns = HVRs, values = mean entropy.
    """
    _apply_style(cfg)

    pivot = per_type_df.pivot_table(
        index="type", columns="HVR", values="mean_entropy", aggfunc="mean"
    )
    # Natural HVR column order
    def _hvr_key(h: str) -> int:
        return int(h.replace("HVR", "")) if h[3:].isdigit() else 9999

    pivot = pivot[sorted(pivot.columns, key=_hvr_key)]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.0), 3.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=9, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            val = pivot.values[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if val > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Mean Shannon entropy (bits)", shrink=0.8)
    ax.set_title("Mean HVR entropy per type — HAdV Species B", fontsize=12, pad=10)

    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 6 — Sequence count bar chart
# ---------------------------------------------------------------------------

def plot_sequence_counts(
    mapping_df: pd.DataFrame,
    out_path:   Path,
    cfg:        dict[str, Any] | None = None,
) -> plt.Figure:
    """Bar chart of sequences per type, annotated with counts."""
    _apply_style(cfg)
    colors = _palette(cfg)

    counts = mapping_df["type"].value_counts().sort_values(ascending=False)
    type_colors = [colors.get(t, "#90A4AE") for t in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index, counts.values, color=type_colors, edgecolor="white",
                  linewidth=1.2, width=0.6)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.max() * 0.01,
                str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("HAdV type", fontsize=11)
    ax.set_ylabel("Number of sequences", fontsize=11)
    ax.set_title("Hexon sequences per adenovirus type", fontsize=13, pad=10)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Figure 7 — Pairwise identity heatmap (type-level summary)
# ---------------------------------------------------------------------------

def plot_type_identity_summary(
    per_type_df: pd.DataFrame,
    out_path:    Path,
    cfg:         dict[str, Any] | None = None,
) -> plt.Figure:
    """
    Horizontal bar chart of median %ID vs prototype per HVR, faceted by type.
    One panel per type; HVRs on y-axis; bars show median ± IQR.
    """
    _apply_style(cfg)
    colors = _palette(cfg)
    types  = sorted(per_type_df["type"].dropna().unique())
    n      = len(types)

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, adv_type in zip(axes, types):
        sub = per_type_df[per_type_df["type"] == adv_type].copy()
        sub = sub.sort_values("HVR", key=lambda s: s.str.replace("HVR", "").astype(int, errors="ignore"))
        color = colors.get(adv_type, "#1976D2")

        ax.barh(sub["HVR"], sub["median_pct_id"], xerr=sub["iqr_pct_id"] / 2,
                color=color, alpha=0.75, edgecolor="white",
                error_kw=dict(ecolor="#333", lw=1.2, capsize=3))

        ax.axvline(100, color="grey", ls="--", lw=0.8)
        ax.set_xlim(0, 110)
        ax.set_title(adv_type, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Median % ID vs. prototype", fontsize=9)
        ax.tick_params(labelsize=9)

    fig.suptitle(
        "HVR conservation — median % AA identity vs. prototype",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    _save(fig, out_path, cfg)
    return fig


# ---------------------------------------------------------------------------
# Convenience: save all standard figures
# ---------------------------------------------------------------------------

def generate_all_figures(
    entropy_data:  dict[str, np.ndarray],
    hvr_data:      dict[str, pd.DataFrame],
    per_seq_df:    pd.DataFrame,
    per_type_df:   pd.DataFrame,
    mapping_df:    pd.DataFrame,
    figures_dir:   Path,
    cfg:           dict[str, Any] | None = None,
) -> None:
    """
    Render and save every standard figure in the analysis.

    Parameters
    ----------
    entropy_data  : Per-type smoothed entropy arrays.
    hvr_data      : Per-type HVR calls DataFrames.
    per_seq_df    : Per-sequence feature table.
    per_type_df   : Per-HVR type-level summary.
    mapping_df    : Extraction mapping table.
    figures_dir   : Root directory for all saved figures.
    cfg           : Config dict.
    """
    fig_dir = figures_dir
    colors  = _palette(cfg)

    # ── overlay ─────────────────────────────────────────────────────────
    plot_entropy_overlay(
        entropy_data, hvr_data,
        fig_dir / "Fig1_entropy_overlay",
        cfg=cfg,
    )
    plt.close("all")

    # ── per-type entropy + HVR schematic ────────────────────────────────
    for adv_type, entropy in entropy_data.items():
        hvr_df = hvr_data.get(adv_type, pd.DataFrame())

        plot_entropy_per_type(
            entropy, hvr_df, adv_type,
            fig_dir / f"Fig2_{adv_type}_entropy",
            cfg=cfg,
        )
        plt.close("all")

        if not hvr_df.empty:
            plot_hvr_schematic(
                hvr_df, adv_type, len(entropy),
                fig_dir / f"Fig3_{adv_type}_HVR_map",
                cfg=cfg,
            )
            plt.close("all")

    # ── identity boxplots ────────────────────────────────────────────────
    if not per_seq_df.empty:
        plot_identity_boxplots(per_seq_df, fig_dir / "Fig4_identity_boxplots", cfg=cfg)
        plt.close("all")

    # ── entropy heatmap ──────────────────────────────────────────────────
    if not per_type_df.empty:
        plot_entropy_heatmap(per_type_df, fig_dir / "Fig5_entropy_heatmap", cfg=cfg)
        plot_type_identity_summary(per_type_df, fig_dir / "Fig6_identity_summary", cfg=cfg)
        plt.close("all")

    # ── sequence counts ──────────────────────────────────────────────────
    if not mapping_df.empty:
        plot_sequence_counts(mapping_df, fig_dir / "Fig7_sequence_counts", cfg=cfg)
        plt.close("all")

    logger.info("All figures generated in: %s", figures_dir)
