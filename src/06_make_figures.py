#!/usr/bin/env python3
"""06_make_figures.py

Generates 4 publication-grade, 300+ DPI colorblind-safe / monochrome-compatible
figures (PDF + PNG) and booktabs LaTeX Tables 1 & 2 strictly from results/:

  - Figure 1: The Atrophy Yardstick (Noise-Years, 3T Cross-Vendor, 116-Scanner FTHP, HM1/HM2)
  - Figure 2: Vendor Bias Matrix (signed pairwise heatmaps: Raw vs eTIV-norm, Standard vs --robust)
  - Figure 3: Normative Z-Score Decision Flips (IXI curves + z=-1.5/-2.0 bands + real paired arrows)
  - Figure 4: The Silent Failure Audit (SynthSeg --qc vs |Scanner/Motion-Years| by score 1/2/3 + ROC)
  - Table 1 (LaTeX): Cohort & Acquisition Summary
  - Table 2 (LaTeX): Primary Scanner-Years, Motion-Years, Noise-Years & Clinical Decision-Flip Summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import REPO_ROOT, load_cohorts_config

# Okabe-Ito colorblind-safe palette (also distinct by marker & luminance in monochrome)
OKABE_ITO = {
    "black": "#1A1A1A",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}

REGION_LABELS = {
    "bilateral_hippocampus": "Hippocampus",
    "bilateral_amygdala": "Amygdala",
    "bilateral_thalamus": "Thalamus",
    "bilateral_caudate": "Caudate",
    "bilateral_lateral_ventricles": "Lateral Ventricles",
    "cerebral_cortex": "Cerebral Cortex",
    "cerebral_white_matter": "Cerebral WM",
}

FIG1_REGIONS = [
    "bilateral_hippocampus",
    "bilateral_amygdala",
    "bilateral_thalamus",
    "bilateral_caudate",
    "bilateral_lateral_ventricles",
    "cerebral_cortex",
]


def configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def save_dual(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[06_make_figures] Saved {out_base.name}.pdf & .png")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Figure 1: The Atrophy Yardstick
# ---------------------------------------------------------------------------


def make_figure1_atrophy_yardstick(tables_dir: Path, fig_dir: Path) -> None:
    ys = _safe_read_csv(tables_dir / "atrophy_yardstick_summary.csv")
    slopes_df = _safe_read_csv(tables_dir / "ixi_normative_slopes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4), sharey=True)

    source_specs = [
        ("noise_on_harmony", "Noise-Years (ON-Harmony 95% RC)", OKABE_ITO["gray"], "o", -0.28),
        ("vendor_3t_on_harmony", "3T Cross-Vendor (ON-Harmony)", OKABE_ITO["blue"], "s", -0.14),
        ("fthp_116_sd", "116-Scanner Spread (FTHP 1 SD)", OKABE_ITO["green"], "^", 0.00),
        ("motion_hm1", "Mild Head Motion (MR-ART HM1)", OKABE_ITO["orange"], "D", 0.14),
        ("motion_hm2", "Moderate Head Motion (MR-ART HM2)", OKABE_ITO["vermilion"], "P", 0.28),
    ]

    model_panels = [
        ("synthseg_standard", "A. SynthSeg 2.0 (Standard)"),
        ("fastsurfer_segonly", "B. FastSurferCNN (--seg_only)"),
    ]

    y_pos = np.arange(len(FIG1_REGIONS))[::-1]
    y_labels = [REGION_LABELS[r] for r in FIG1_REGIONS]

    for ax, (model_key, panel_title) in zip(axes, model_panels):
        ax.axvline(0.0, color="#333333", lw=1.0, ls="-", zorder=1)
        ax.axvline(3.0, color="#888888", lw=0.9, ls="--", zorder=1, label="3-Year Silent Failure Cutoff")
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

        sub_m = ys[ys["model"] == model_key] if not ys.empty else pd.DataFrame()
        plotted_regions: set[str] = set()
        if sub_m.empty:
            ax.text(0.5, 0.5, f"No data for {model_key}", transform=ax.transAxes, ha="center", va="center")
        else:
            for src_key, src_lbl, col, marker, y_off in source_specs:
                sub_s = sub_m[sub_m["source_key"] == src_key]
                xs, ys_plot, xerr_lo, xerr_hi = [], [], [], []
                for reg, yp in zip(FIG1_REGIONS, y_pos):
                    row = sub_s[sub_s["region"] == reg]
                    if row.empty or pd.isna(row["estimate_years"].iloc[0]):
                        continue
                    est = float(row["estimate_years"].iloc[0])
                    if not np.isfinite(est):
                        continue
                    lo = float(row["ci_lo_years"].iloc[0]) if pd.notna(row["ci_lo_years"].iloc[0]) else est
                    hi = float(row["ci_hi_years"].iloc[0]) if pd.notna(row["ci_hi_years"].iloc[0]) else est
                    xs.append(est)
                    ys_plot.append(yp + y_off)
                    xerr_lo.append(max(est - lo, 0.0))
                    xerr_hi.append(max(hi - est, 0.0))
                    plotted_regions.add(reg)
                if xs:
                    ax.errorbar(
                        xs,
                        ys_plot,
                        xerr=[xerr_lo, xerr_hi],
                        fmt=marker,
                        color=col,
                        ecolor=col,
                        elinewidth=1.4,
                        capsize=2.5,
                        markersize=5.8,
                        markeredgecolor="white",
                        markeredgewidth=0.5,
                        label=src_lbl,
                        zorder=4,
                    )

            # Annotate any structure masked due to flat/non-significant IXI 50-80y aging slope
            x_lo_cur, x_hi_cur = ax.get_xlim()
            x_mid = x_lo_cur + 0.52 * (x_hi_cur - x_lo_cur)
            for reg, yp in zip(FIG1_REGIONS, y_pos):
                if reg not in plotted_regions:
                    p_txt = "n.s."
                    if not slopes_df.empty:
                        sr = slopes_df[
                            (slopes_df["model"] == model_key)
                            & (slopes_df["region"] == reg)
                            & (slopes_df["norm_mode"] == "raw")
                            & (slopes_df["age_arm"] == "ages_50_86")
                            & (slopes_df["site_scope"] == "ALL_ADJUSTED")
                        ]
                        if not sr.empty and pd.notna(sr["linear_slope_p"].iloc[0]):
                            p_txt = f"p = {float(sr['linear_slope_p'].iloc[0]):.2f}, n.s."
                    ax.text(
                        x_mid,
                        yp,
                        f"Flat IXI 50–80y slope ({p_txt}) — years omitted",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        style="italic",
                        color="#666666",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7F7F7", edgecolor="#DDDDDD"),
                    )

        ax.set_title(panel_title, loc="left", pad=8)
        ax.set_xlabel("Apparent Atrophy-Equivalent Years (Anchored to IXI 50–80y Slope)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels)
        for yp in y_pos[:-1]:
            ax.axhline(yp - 0.5, color="#E5E5E5", lw=0.7, zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            bbox_to_anchor=(0.5, -0.06),
        )
    fig.suptitle(
        "Figure 1. The Atrophy Yardstick: Non-Biological MRI Volumetry Drift in Aging-Equivalent Years",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_dual(fig, fig_dir / "fig1_atrophy_yardstick")


# ---------------------------------------------------------------------------
# Figure 2: Vendor Bias Matrix
# ---------------------------------------------------------------------------


def make_figure2_vendor_bias_matrix(tables_dir: Path, fig_dir: Path) -> None:
    mat = _safe_read_csv(tables_dir / "on_harmony_vendor_matrix.csv")
    vendors = ["Siemens", "Philips", "GE"]

    panels = [
        ("synthseg_standard", "raw", "A. SynthSeg 2.0 Standard — Raw Volume"),
        ("synthseg_standard", "etiv_res", "B. SynthSeg 2.0 Standard — eTIV-Normalized"),
        ("synthseg_robust", "raw", "C. SynthSeg 2.0 --robust — Raw Volume"),
        ("synthseg_robust", "etiv_res", "D. SynthSeg 2.0 --robust — eTIV-Normalized"),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(10.8, 8.8), gridspec_kw={"wspace": 0.34, "hspace": 0.34}
    )
    # Scope symmetric color scale strictly to the 4 displayed SynthSeg panels for rich visual contrast
    displayed_models = {p[0] for p in panels}
    displayed_norms = {p[1] for p in panels}
    hipp_mat = (
        mat[
            (mat["region"] == "bilateral_hippocampus")
            & (mat["model"].isin(displayed_models))
            & (mat["norm_mode"].isin(displayed_norms))
        ]
        if not mat.empty
        else pd.DataFrame()
    )
    vmax = 4.5
    if not hipp_mat.empty and hipp_mat["mean_scanner_years"].notna().any():
        obs_max = float(np.nanmax(np.abs(hipp_mat["mean_scanner_years"].to_numpy(dtype=float))))
        vmax = max(2.5, min(np.ceil(obs_max * 1.2 * 2.0) / 2.0, 12.0))

    im_ref = None
    for idx_p, (ax, (model_key, norm_mode, title)) in enumerate(zip(axes.ravel(), panels)):
        grid = np.full((len(vendors), len(vendors)), np.nan)
        annot_grid = [["" for _ in vendors] for _ in vendors]
        np.fill_diagonal(grid, 0.0)
        for i in range(len(vendors)):
            annot_grid[i][i] = "0.0"

        sub = (
            hipp_mat[(hipp_mat["model"] == model_key) & (hipp_mat["norm_mode"] == norm_mode)]
            if not hipp_mat.empty
            else pd.DataFrame()
        )
        for _, r in sub.iterrows():
            va = str(r["vendor_from"])
            vb = str(r["vendor_to"])
            if va in vendors and vb in vendors:
                i = vendors.index(va)
                j = vendors.index(vb)
                sy = float(r["mean_scanner_years"]) if pd.notna(r["mean_scanner_years"]) else np.nan
                pct = float(r["mean_diff_pct"]) if pd.notna(r["mean_diff_pct"]) else np.nan
                qval = float(r["q_value_fdr"]) if "q_value_fdr" in r and pd.notna(r["q_value_fdr"]) else np.nan
                grid[i, j] = sy
                star = "*" if (np.isfinite(qval) and qval < 0.05) else ""
                if np.isfinite(sy):
                    pct_str = f"\n({pct:+.1f}%)" if np.isfinite(pct) else ""
                    annot_grid[i][j] = f"{sy:+.1f}y{star}{pct_str}"

        im_ref = ax.imshow(grid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_xticks(range(len(vendors)))
        ax.set_yticks(range(len(vendors)))
        ax.set_xticklabels(vendors)
        ax.set_yticklabels(vendors)
        ax.set_xlabel("Follow-Up Vendor (To)")
        ax.set_ylabel("Baseline Vendor (From)")
        ax.set_title(title, fontsize=9.8, pad=8)

        for i in range(len(vendors)):
            for j in range(len(vendors)):
                val = grid[i, j]
                txt_col = "white" if (np.isfinite(val) and abs(val) > 0.55 * vmax) else "#1A1A1A"
                ax.text(
                    j,
                    i,
                    annot_grid[i][j] or "—",
                    ha="center",
                    va="center",
                    fontsize=8.4,
                    fontweight="bold" if i != j else "normal",
                    color=txt_col,
                )

    if im_ref is not None:
        cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), shrink=0.80, pad=0.04)
        cbar.set_label("Signed Bilateral Hippocampus Scanner-Years\n(+ = Apparent Accelerated Atrophy; * FDR q < 0.05)", fontsize=9)

    fig.suptitle(
        "Figure 2. 3T Cross-Vendor Bias Matrix (ON-Harmony): Raw vs. eTIV-Normalized & Standard vs. --robust",
        fontsize=11.2,
        fontweight="bold",
        y=0.98,
    )
    save_dual(fig, fig_dir / "fig2_vendor_bias_matrix")


# ---------------------------------------------------------------------------
# Figure 3: Normative Z-Score Decision Flips
# ---------------------------------------------------------------------------


def make_figure3_normative_decision_flips(tables_dir: Path, fig_dir: Path) -> None:
    curves = _safe_read_csv(tables_dir / "ixi_normative_curves.csv")
    traj = _safe_read_csv(tables_dir / "decision_flip_trajectories.csv")
    flips = _safe_read_csv(tables_dir / "decision_flip_rates.csv")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left Panel: IXI Hippocampus Normative Curve + z=-1.5 / -2.0 bands + real paired arrows
    c_sub = (
        curves[
            (curves["model"] == "synthseg_standard")
            & (curves["region"] == "bilateral_hippocampus")
            & (curves["norm_mode"] == "raw")
        ].sort_values("age")
        if not curves.empty
        else pd.DataFrame()
    )

    if not c_sub.empty:
        ages = c_sub["age"].to_numpy(dtype=float)
        mu = c_sub["mean_pred"].to_numpy(dtype=float)
        z15 = c_sub["z_minus_1p5"].to_numpy(dtype=float)
        z20 = c_sub["z_minus_2p0"].to_numpy(dtype=float)
        zp15 = c_sub["z_plus_1p5"].to_numpy(dtype=float)

        ax_l.fill_between(ages, z15, zp15, color=OKABE_ITO["sky"], alpha=0.18, label="Normal Band (±1.5 SD)")
        ax_l.fill_between(ages, z20, z15, color=OKABE_ITO["orange"], alpha=0.22, label="Borderline Atrophy (-2.0 < z ≤ -1.5)")
        ax_l.plot(ages, mu, color=OKABE_ITO["black"], lw=2.0, label="IXI Normative Mean")
        ax_l.plot(ages, z15, color=OKABE_ITO["orange"], lw=1.4, ls="--", label="z = -1.5 Cutoff")
        ax_l.plot(ages, z20, color=OKABE_ITO["vermilion"], lw=1.5, ls=":", label="z = -2.0 Cutoff")

    t_sub = (
        traj[
            (traj["model"] == "synthseg_standard")
            & (traj["region"] == "bilateral_hippocampus")
            & (traj["norm_mode"] == "raw")
        ].dropna(subset=["vol_baseline", "vol_perturbed"])
        if not traj.empty
        else pd.DataFrame()
    )
    if not t_sub.empty:
        t_sub = t_sub.copy()
        t_sub["age_plot"] = t_sub["age"].fillna(70.0)
        t_sub["flipped_15"] = (t_sub["z_baseline"] <= -1.5) != (t_sub["z_perturbed"] <= -1.5)
        t_plot = pd.concat(
            [
                t_sub[t_sub["flipped_15"]].head(30),
                t_sub[~t_sub["flipped_15"]].head(30),
            ],
            ignore_index=True,
        )
        plotted_flip_lbl = False
        plotted_noflip_lbl = False
        for _, r in t_plot.iterrows():
            is_flip = bool(r["flipped_15"])
            col = OKABE_ITO["vermilion"] if is_flip else OKABE_ITO["blue"]
            alpha = 0.85 if is_flip else 0.40
            lw = 1.4 if is_flip else 0.8
            lbl = None
            if is_flip and not plotted_flip_lbl:
                lbl = "Paired Shift Crossing z ≤ -1.5"
                plotted_flip_lbl = True
            elif (not is_flip) and not plotted_noflip_lbl:
                lbl = "Paired Shift (No Cutoff Flip)"
                plotted_noflip_lbl = True
            ax_l.annotate(
                "",
                xy=(r["age_plot"], r["vol_perturbed"]),
                xytext=(r["age_plot"], r["vol_baseline"]),
                arrowprops=dict(arrowstyle="->", color=col, lw=lw, alpha=alpha),
            )
            ax_l.scatter(
                [r["age_plot"]],
                [r["vol_baseline"]],
                s=14,
                color=col,
                alpha=alpha,
                label=lbl,
                zorder=5,
            )

    ax_l.set_title("A. IXI Normative Hippocampus Curve & Paired Swap/Motion Trajectories", loc="left")
    ax_l.set_xlabel("Age (Years)")
    ax_l.set_ylabel("Bilateral Hippocampal Volume (mm³)")
    ax_l.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)
    ax_l.grid(linestyle=":", alpha=0.4)

    # Right Panel: Raw vs eTIV-Normalized Clinical Decision-Flip Rates
    f_sub = (
        flips[
            (flips["model"] == "synthseg_standard")
            & (flips["region"] == "bilateral_hippocampus")
        ]
        if not flips.empty
        else pd.DataFrame()
    )
    if not f_sub.empty and "flip_rate_z_le_minus_1p5" in f_sub.columns:
        sources = sorted(f_sub["source"].unique().tolist())
        x = np.arange(len(sources))
        w = 0.35
        raw_vals = []
        etiv_vals = []
        for s in sources:
            r_row = f_sub[(f_sub["source"] == s) & (f_sub["norm_mode"] == "raw")]
            e_row = f_sub[(f_sub["source"] == s) & (f_sub["norm_mode"] == "etiv_res")]
            raw_vals.append(100.0 * float(r_row["flip_rate_z_le_minus_1p5"].iloc[0]) if not r_row.empty else 0.0)
            etiv_vals.append(100.0 * float(e_row["flip_rate_z_le_minus_1p5"].iloc[0]) if not e_row.empty else 0.0)

        b1 = ax_r.bar(x - w / 2, raw_vals, width=w, color=OKABE_ITO["vermilion"], label="Raw Volume", edgecolor="white")
        b2 = ax_r.bar(x + w / 2, etiv_vals, width=w, color=OKABE_ITO["blue"], label="eTIV-Normalized", edgecolor="white", hatch="//")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax_r.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([s.replace(" (", "\n(") for s in sources], fontsize=8)
        ax_r.set_ylabel("Subjects Crossing z ≤ -1.5 Cutoff (%)")
        ax_r.set_ylim(0, max(max(raw_vals + etiv_vals, default=10.0) * 1.35, 6.0))
        ax_r.legend(frameon=True, facecolor="white")
        ax_r.grid(axis="y", linestyle=":", alpha=0.45)
    else:
        ax_r.text(0.5, 0.5, "No decision-flip data available", transform=ax_r.transAxes, ha="center", va="center")

    ax_r.set_title("B. Clinical Decision-Flip Rate (Raw vs. eTIV-Normalized)", loc="left")
    fig.suptitle(
        "Figure 3. Normative Z-Score Decision Flips Induced by Scanner Swaps and Head Motion",
        fontsize=11.3,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_dual(fig, fig_dir / "fig3_normative_decision_flips")


# ---------------------------------------------------------------------------
# Figure 4: The Silent Failure Audit
# ---------------------------------------------------------------------------


def make_figure4_silent_failure_audit(tables_dir: Path, fig_dir: Path) -> None:
    scan_df = _safe_read_csv(tables_dir / "silent_failure_scan_level.csv")
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    sub = (
        scan_df[
            (scan_df["model"] == "synthseg_standard")
            & (scan_df["region"] == "bilateral_hippocampus")
        ]
        if not scan_df.empty
        else pd.DataFrame()
    )

    # Panel A: SynthSeg --qc vs |Scanner-Years| / |Motion-Years| colored by MR-ART score 1/2/3
    ax_l.axhline(3.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.2, label="|Drift| ≥ 3.0 Years Threshold")
    ax_l.axvline(0.65, color=OKABE_ITO["black"], ls=":", lw=1.2, label="SynthSeg QC = 0.65 Reference")

    if not sub.empty and "qc_mean" in sub.columns:
        valid_sub = sub.dropna(subset=["qc_mean", "abs_atrophy_years"]).copy()
        obs_max_y = float(valid_sub["abs_atrophy_years"].max()) if not valid_sub.empty else 6.0
        # Cap y-axis cleanly at 20y when extreme outliers (>24y) exist, marking clipped outliers at top edge
        y_cap = 20.0 if obs_max_y > 24.0 else max(obs_max_y * 1.15, 6.0)
        n_clipped = int((valid_sub["abs_atrophy_years"] > y_cap).sum())

        ax_l.axvspan(0.65, 1.02, ymin=min(3.0 / y_cap, 0.95), ymax=1.0, color=OKABE_ITO["vermilion"], alpha=0.09)
        ax_l.text(
            0.835,
            y_cap * 0.93,
            "Silent Failure Zone\n(QC ≥ 0.65 & |Drift| ≥ 3y)",
            ha="center",
            va="top",
            fontsize=8.0,
            color="#992200",
            fontweight="bold",
        )

        # ON-Harmony scanner swaps
        oh_s = valid_sub[valid_sub["source"] == "on_harmony_scanner_swap"]
        if not oh_s.empty:
            ax_l.scatter(
                oh_s["qc_mean"],
                oh_s["abs_atrophy_years"].clip(upper=y_cap - 0.4),
                s=28,
                marker="s",
                color=OKABE_ITO["blue"],
                alpha=0.75,
                edgecolors="white",
                linewidths=0.4,
                label="ON-Harmony 3T Swap",
                zorder=4,
            )

        # MR-ART colored by clinical artefact score 1/2/3
        ma_s = valid_sub[valid_sub["source"] == "mr_art_head_motion"]
        score_styles = [
            (1, "MR-ART Score 1 (Clean)", OKABE_ITO["green"], "o"),
            (2, "MR-ART Score 2 (Mild)", OKABE_ITO["orange"], "^"),
            (3, "MR-ART Score 3 (Severe)", OKABE_ITO["vermilion"], "D"),
        ]
        for sc_val, lbl, col, mk in score_styles:
            g = ma_s[ma_s["clinical_artefact_score"].round() == sc_val] if "clinical_artefact_score" in ma_s.columns else pd.DataFrame()
            if not g.empty:
                in_bounds = g[g["abs_atrophy_years"] <= y_cap]
                clipped = g[g["abs_atrophy_years"] > y_cap]
                if not in_bounds.empty:
                    ax_l.scatter(
                        in_bounds["qc_mean"],
                        in_bounds["abs_atrophy_years"],
                        s=32,
                        marker=mk,
                        color=col,
                        alpha=0.80,
                        edgecolors="white",
                        linewidths=0.4,
                        label=lbl,
                        zorder=5,
                    )
                if not clipped.empty:
                    ax_l.scatter(
                        clipped["qc_mean"],
                        np.full(len(clipped), y_cap - 0.5),
                        s=48,
                        marker="^",
                        color=col,
                        edgecolors="#1A1A1A",
                        linewidths=0.7,
                        zorder=6,
                    )

        if n_clipped > 0:
            ax_l.text(
                0.56,
                y_cap - 1.3,
                f"▲ {n_clipped} Score-3 outliers >{y_cap:.0f}y (max {obs_max_y:.0f}y)",
                ha="left",
                va="top",
                fontsize=7.6,
                color="#7A2200",
                style="italic",
            )

        ax_l.set_ylim(0, y_cap)
        ax_l.set_xlim(min(0.55, float(valid_sub["qc_mean"].min()) - 0.03), 0.94)
    else:
        ax_l.text(0.5, 0.5, "No QC scan-level data available", transform=ax_l.transAxes, ha="center", va="center")

    ax_l.set_title("A. SynthSeg --qc Score vs. Volumetric Drift Magnitude", loc="left")
    ax_l.set_xlabel("SynthSeg 2.0 Automated QC Score (Mean)")
    ax_l.set_ylabel("|Scanner-Years| or |Motion-Years| (Hippocampus)")
    ax_l.legend(loc="center left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)
    ax_l.grid(linestyle=":", alpha=0.4)

    # Panel B: Empirical ROC Curves for Detecting |Drift| >= 3.0 Years
    ax_r.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1.0, label="Chance (AUC = 0.50)")
    roc_specs = [
        ("mr_art_head_motion", "mriqc_cnr", -1.0, "MRIQC CNR (MR-ART Motion)", OKABE_ITO["black"], "-"),
        ("mr_art_head_motion", "mriqc_cjv", +1.0, "MRIQC CJV (MR-ART Motion)", OKABE_ITO["green"], "-."),
        ("mr_art_head_motion", "mriqc_efc", +1.0, "MRIQC EFC (MR-ART Motion)", OKABE_ITO["purple"], ":"),
        ("mr_art_head_motion", "qc_mean", -1.0, "SynthSeg --qc (MR-ART Motion)", OKABE_ITO["vermilion"], "-"),
        ("on_harmony_scanner_swap", "qc_mean", -1.0, "SynthSeg --qc (ON-Harmony Swap)", OKABE_ITO["blue"], "--"),
    ]
    plotted_any_roc = False
    for src_key, col_name, sign_dir, lbl, col, ls in roc_specs:
        if sub.empty or col_name not in sub.columns:
            continue
        g = sub[sub["source"] == src_key].dropna(subset=[col_name, "is_silent_failure"])
        yt = g["is_silent_failure"].to_numpy(dtype=int)
        if np.unique(yt).size < 2:
            continue
        ys = sign_dir * g[col_name].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(yt, ys)
        auc = float(roc_auc_score(yt, ys))
        ax_r.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{lbl} (AUC={auc:.2f})")
        plotted_any_roc = True

    if not plotted_any_roc:
        ax_r.text(0.5, 0.5, "Insufficient positive/negative cases\nfor ROC curve", transform=ax_r.transAxes, ha="center", va="center")

    ax_r.set_title("B. ROC Detection of Silent Failures (|Drift| ≥ 3 Years)", loc="left")
    ax_r.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_r.set_ylabel("True Positive Rate (Sensitivity)")
    ax_r.set_xlim(-0.02, 1.02)
    ax_r.set_ylim(-0.02, 1.02)
    ax_r.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.4)
    ax_r.grid(linestyle=":", alpha=0.4)

    fig.suptitle(
        "Figure 4. The Silent Failure Audit: Automated QC Sensitivity to Scanner and Head-Motion Drift",
        fontsize=11.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_dual(fig, fig_dir / "fig4_silent_failure_audit")


# ---------------------------------------------------------------------------
# Publication LaTeX Tables 1 & 2
# ---------------------------------------------------------------------------


def _fmt_val_ci(val: Any, lo: Any, hi: Any, decimals: int = 2) -> str:
    if pd.isna(val) or not np.isfinite(float(val)):
        return "--"
    v_str = f"{float(val):.{decimals}f}"
    if pd.notna(lo) and pd.notna(hi) and np.isfinite(float(lo)) and np.isfinite(float(hi)):
        return f"{v_str} ({float(lo):.{decimals}f}, {float(hi):.{decimals}f})"
    return v_str


def generate_latex_tables(tables_dir: Path) -> None:
    comp = _safe_read_csv(tables_dir / "cohort_compilation_summary.csv")
    ys = _safe_read_csv(tables_dir / "atrophy_yardstick_summary.csv")
    flips = _safe_read_csv(tables_dir / "decision_flip_rates.csv")

    # Table 1: Cohort Characteristics
    t1_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of Neuroimaging Cohorts, Scanners, and Segmented Volumes (SynthSeg 2.0 Standard Reference).}",
        r"\label{tab:cohorts}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort & Scans ($N$) & Subjects & Scanners & Vendors & Age Mean (Range) & Mean Hipp. ($\text{mm}^3$) \\",
        r"\midrule",
    ]
    if not comp.empty:
        ref = comp[comp["model"] == "synthseg_standard"]
        if ref.empty:
            ref = comp.drop_duplicates("cohort")
        for _, r in ref.iterrows():
            age_str = (
                f"{r['age_mean']:.1f} ({r['age_min']:.0f}--{r['age_max']:.0f})"
                if pd.notna(r["age_mean"])
                else "--"
            )
            hipp_str = f"{r['hipp_mean_mm3']:.0f}" if pd.notna(r["hipp_mean_mm3"]) else "--"
            cname = str(r["cohort"]).replace("_", r"\_")
            t1_lines.append(
                f"{cname} & {int(r['n_scans'])} & {int(r['n_subjects'])} & {int(r['n_scanners'])} & "
                f"{int(r['n_vendors'])} & {age_str} & {hipp_str} \\\\"
            )
    else:
        t1_lines.append(r"\multicolumn{7}{c}{No compiled cohort data available.} \\")
    t1_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    (tables_dir / "table1_cohort_characteristics.tex").write_text("\n".join(t1_lines), encoding="utf-8")

    # Table 2: Primary Bilateral Hippocampus Scanner-Years, Motion-Years, Noise-Years & Decision Flips
    t2_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Primary Bilateral Hippocampal Drift Translated to Healthy Aging-Equivalent Years (IXI 50--80y Anchor), MCI-Equivalent Years, and Clinical Decision-Flip Rates.}",
        r"\label{tab:yardstick}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Drift Source & Aging-Equiv. Years (95\% CI) & MCI-Equiv. Years & Flip Rate ($z \le -1.5$) \\",
        r"\midrule",
    ]
    if not ys.empty:
        hipp_ys = ys[ys["region"] == "bilateral_hippocampus"].copy()
        for _, r in hipp_ys.iterrows():
            m_lbl = str(r["model"]).replace("_", r"\_")
            s_lbl = str(r["source_category"]).replace("_", r"\_").replace("%", r"\%")
            yr_str = _fmt_val_ci(r["estimate_years"], r["ci_lo_years"], r["ci_hi_years"], decimals=2)
            mci_str = f"{float(r['mci_equiv_years']):.2f}" if pd.notna(r["mci_equiv_years"]) else "--"

            # Look up matching decision-flip rate when applicable
            flip_str = "--"
            if not flips.empty and "flip_rate_z_le_minus_1p5" in flips.columns:
                src_key = str(r["source_key"])
                match_src = None
                if src_key == "vendor_3t_on_harmony":
                    match_src = "ON-Harmony Vendor Swap"
                elif src_key == "motion_hm1":
                    match_src = "MR-ART Head Motion (HM1)"
                elif src_key == "motion_hm2":
                    match_src = "MR-ART Head Motion (HM2)"
                if match_src:
                    fr = flips[
                        (flips["model"] == r["model"])
                        & (flips["region"] == "bilateral_hippocampus")
                        & (flips["norm_mode"] == "raw")
                        & (flips["source"] == match_src)
                    ]
                    if not fr.empty and pd.notna(fr["flip_rate_z_le_minus_1p5"].iloc[0]):
                        flip_str = f"{100.0 * float(fr['flip_rate_z_le_minus_1p5'].iloc[0]):.1f}\\%"

            t2_lines.append(f"{m_lbl} & {s_lbl} & {yr_str} & {mci_str} & {flip_str} \\\\")
    else:
        t2_lines.append(r"\multicolumn{5}{c}{No statistical yardstick results available.} \\")

    t2_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (tables_dir / "table2_scanner_motion_years.tex").write_text("\n".join(t2_lines), encoding="utf-8")
    print(f"[06_make_figures] Saved LaTeX Tables 1 & 2 -> {tables_dir}")


def run_all_figures(tables_dir: Path, fig_dir: Path) -> None:
    configure_matplotlib_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_figure1_atrophy_yardstick(tables_dir, fig_dir)
    make_figure2_vendor_bias_matrix(tables_dir, fig_dir)
    make_figure3_normative_decision_flips(tables_dir, fig_dir)
    make_figure4_silent_failure_audit(tables_dir, fig_dir)
    generate_latex_tables(tables_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300+ DPI publication figures (PDF+PNG) and LaTeX Tables 1-2."
    )
    parser.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "results" / "tables")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_all_figures(tables_dir=args.tables_dir, fig_dir=args.figures_dir)


if __name__ == "__main__":
    main()
