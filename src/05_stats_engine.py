#!/usr/bin/env python3
"""05_stats_engine.py

Complete pre-registered mathematical and statistical engine for:
  "Scanner-Years and Motion-Years: Decomposing Real-World Brain Volumetry Drift
   Across MRI Vendors, Clinical Scanners, and Head Motion"

Zero hardcoded or fabricated results — every statistic is computed directly from
results/compiled/master_long.parquet (or .csv).

Key outputs saved to results/tables/:
  - ixi_normative_slopes.csv
  - ixi_normative_curves.csv
  - repeatability_noise.csv
  - on_harmony_vendor_swaps.csv
  - on_harmony_vendor_matrix.csv
  - fthp_clinical_spread.csv
  - mr_art_motion_shifts.csv
  - mr_art_motion_age_stratified.csv
  - atrophy_yardstick_summary.csv
  - decision_flip_rates.csv
  - decision_flip_trajectories.csv
  - variance_decomposition.csv
  - silent_failure_qc_roc.csv
  - silent_failure_mr_art_stratified.csv
  - silent_failure_scan_level.csv
  - loso_recalibration.csv
  - stats_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import REPO_ROOT, load_cohorts_config

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Statistical primitives: subject-clustered BC bootstrap & BH-FDR Wilcoxon
# ---------------------------------------------------------------------------


def clustered_bc_bootstrap_ci(
    df: pd.DataFrame,
    cluster_col: str,
    value_col: str,
    stat_fn=np.mean,
    n_boot: int = 10000,
    ci_level: float = 0.95,
    seed: int = 20260401,
) -> tuple[float, float, float]:
    """Subject-clustered bias-corrected (BC) bootstrap 95% confidence interval."""
    sub = df[[cluster_col, value_col]].dropna()
    if sub.empty:
        return np.nan, np.nan, np.nan

    vals_all = sub[value_col].to_numpy(dtype=float)
    point = float(stat_fn(vals_all))
    clusters = sub[cluster_col].unique()
    n_clusters = len(clusters)

    if n_clusters < 2:
        return point, np.nan, np.nan

    grouped = [grp[value_col].to_numpy(dtype=float) for _, grp in sub.groupby(cluster_col, sort=False)]
    rng = np.random.default_rng(seed)

    # Exact vectorized fast paths
    if stat_fn is np.mean:
        c_sums = np.array([float(g.sum()) for g in grouped], dtype=float)
        c_cnts = np.array([float(g.size) for g in grouped], dtype=float)
        idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        boot_stats = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    elif all(len(g) == 1 for g in grouped):
        arr = np.array([g[0] for g in grouped], dtype=float)
        idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
        samples = arr[idx]
        if stat_fn is np.median:
            boot_stats = np.median(samples, axis=1)
        elif stat_fn is np.std:
            boot_stats = samples.std(axis=1, ddof=1)
        else:
            boot_stats = np.array([float(stat_fn(row)) for row in samples], dtype=float)
    else:
        boot_stats = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            merged = np.concatenate([grouped[i] for i in chosen])
            boot_stats[b] = float(stat_fn(merged))

    boot_stats = boot_stats[np.isfinite(boot_stats)]
    if boot_stats.size < 20:
        return point, np.nan, np.nan

    alpha = 1.0 - ci_level
    z_alpha_lo = stats.norm.ppf(alpha / 2.0)
    z_alpha_hi = stats.norm.ppf(1.0 - alpha / 2.0)

    # Bias-correction factor z0
    prop_less = float(np.mean(boot_stats < point))
    prop_less = min(max(prop_less, 1.0 / (2.0 * boot_stats.size)), 1.0 - 1.0 / (2.0 * boot_stats.size))
    z0 = float(stats.norm.ppf(prop_less))

    p_lo = float(stats.norm.cdf(2.0 * z0 + z_alpha_lo))
    p_hi = float(stats.norm.cdf(2.0 * z0 + z_alpha_hi))
    p_lo = min(max(p_lo, 0.001), 0.999)
    p_hi = min(max(p_hi, 0.001), 0.999)

    ci_lo = float(np.quantile(boot_stats, p_lo))
    ci_hi = float(np.quantile(boot_stats, p_hi))
    return point, ci_lo, ci_hi


def safe_wilcoxon(values: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test against 0 with edge-case guards."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    nonzero = x[np.abs(x) > 1e-12]
    if nonzero.size < 3:
        return np.nan, np.nan
    try:
        res = stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return np.nan, np.nan


def apply_bh_fdr(df: pd.DataFrame, p_col: str = "p_value", out_col: str = "q_value_fdr") -> pd.DataFrame:
    """Apply Benjamini-Hochberg FDR correction across finite p-values."""
    out = df.copy()
    out[out_col] = np.nan
    if out.empty or p_col not in out.columns:
        return out
    valid = out[p_col].notna() & np.isfinite(out[p_col])
    if valid.sum() > 0:
        _, qvals, _, _ = multipletests(out.loc[valid, p_col].to_numpy(dtype=float), method="fdr_bh")
        out.loc[valid, out_col] = qvals
    return out


# ---------------------------------------------------------------------------
# eTIV normalization helpers
# ---------------------------------------------------------------------------


def fit_etiv_residual_params(ixi_df: pd.DataFrame, region: str) -> tuple[float, float]:
    """Fit OLS V ~ eTIV in IXI to obtain (gamma_slope, mean_etiv) for residual adjustment."""
    sub = ixi_df[[region, "etiv"]].dropna()
    if len(sub) < 5 or sub["etiv"].std() < 1e-6:
        return 0.0, float(sub["etiv"].mean()) if len(sub) > 0 else np.nan
    mean_etiv = float(sub["etiv"].mean())
    x = sub["etiv"].to_numpy(dtype=float) - mean_etiv
    y = sub[region].to_numpy(dtype=float)
    gamma = float(np.dot(x, y - y.mean()) / np.dot(x, x))
    return gamma, mean_etiv


def add_etiv_adjusted_columns(
    master: pd.DataFrame,
    regions: list[str],
) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[float, float]]]:
    """Add <region>__etiv_res and <region>__etiv_prop columns anchored to IXI per model."""
    df = master.copy()
    params: dict[tuple[str, str], tuple[float, float]] = {}

    for r in regions:
        if r == "etiv":
            continue
        df[f"{r}__etiv_res"] = np.nan
        df[f"{r}__etiv_prop"] = np.nan

    for model, m_grp in df.groupby("model"):
        ixi_m = m_grp[m_grp["cohort"] == "ixi"]
        # Fallback if IXI wasn't run for a model (e.g. synthseg_robust): borrow synthseg_standard IXI
        if ixi_m.empty and model == "synthseg_robust":
            ixi_m = df[(df["cohort"] == "ixi") & (df["model"] == "synthseg_standard")]
        if ixi_m.empty:
            ixi_m = m_grp

        idx = m_grp.index
        for r in regions:
            if r == "etiv" or r not in df.columns:
                continue
            gamma, mean_etiv = fit_etiv_residual_params(ixi_m, r)
            params[(str(model), r)] = (gamma, mean_etiv)
            etiv_vals = df.loc[idx, "etiv"]
            raw_vals = df.loc[idx, r]
            if np.isfinite(mean_etiv):
                df.loc[idx, f"{r}__etiv_res"] = raw_vals - gamma * (etiv_vals - mean_etiv)
            valid_etiv = etiv_vals.notna() & (etiv_vals > 0)
            df.loc[idx[valid_etiv], f"{r}__etiv_prop"] = (
                100.0 * raw_vals[valid_etiv] / etiv_vals[valid_etiv]
            )
    return df, params


# ---------------------------------------------------------------------------
# 1. IXI Normative Aging Curves & Site-Confounding Sensitivity
# ---------------------------------------------------------------------------


def fit_ixi_normative_models(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
    stats_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, str], dict[str, Any]]]:
    """Fit linear, quadratic/spline, within-site, and mixed-effects aging models on IXI."""
    full_lo, full_hi = stats_cfg.get("ixi_full_age_range", [20, 86])
    dem_lo, dem_hi = stats_cfg.get("ixi_dementia_screening_age_range", [50, 86])
    anch_lo, anch_hi = stats_cfg.get("ixi_anchor_age_range", [50, 80])

    slope_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    normative_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}

    ixi_all = df[(df["cohort"] == "ixi") & df["age"].notna()].copy()
    models_present = sorted(df["model"].dropna().unique().tolist())

    for model in models_present:
        sub_m = ixi_all[ixi_all["model"] == model].copy()
        borrowed_from = None
        if sub_m.empty and model == "synthseg_robust":
            # SynthSeg-robust is run on ON-Harmony/MR-ART/FTHP; anchor to SynthSeg-standard IXI
            sub_m = ixi_all[ixi_all["model"] == "synthseg_standard"].copy()
            borrowed_from = "synthseg_standard"
        if sub_m.empty:
            continue

        for r_info in regions_cfg:
            region = r_info["key"]
            if region == "etiv" or region not in sub_m.columns:
                continue

            for norm_mode, col_name in [
                ("raw", region),
                ("etiv_res", f"{region}__etiv_res"),
                ("etiv_prop", f"{region}__etiv_prop"),
            ]:
                if col_name not in sub_m.columns:
                    continue

                for age_arm, a_lo, a_hi in [
                    ("ages_20_86", full_lo, full_hi),
                    ("ages_50_86", dem_lo, dem_hi),
                ]:
                    arm_df = sub_m[(sub_m["age"] >= a_lo) & (sub_m["age"] <= a_hi)].copy()
                    arm_df = arm_df.dropna(subset=[col_name, "age"])
                    if len(arm_df) < 8:
                        continue

                    arm_df["y"] = arm_df[col_name].astype(float)
                    arm_df["age_c"] = arm_df["age"] - 65.0
                    arm_df["age_c2"] = arm_df["age_c"] ** 2
                    arm_df["sex_clean"] = arm_df["sex"].fillna("Unknown").astype(str)
                    arm_df["site_clean"] = arm_df["site_code"].fillna("Unknown").astype(str)

                    has_sex = arm_df["sex_clean"].nunique() >= 2
                    has_site = arm_df["site_clean"].nunique() >= 2
                    rhs_cov = []
                    if has_sex:
                        rhs_cov.append("C(sex_clean)")
                    if has_site:
                        rhs_cov.append("C(site_clean)")
                    cov_str = (" + " + " + ".join(rhs_cov)) if rhs_cov else ""

                    # Linear OLS (site + sex adjusted)
                    lin_mod = smf.ols(f"y ~ age_c{cov_str}", data=arm_df).fit()
                    lin_slope = float(lin_mod.params.get("age_c", np.nan))
                    lin_se = float(lin_mod.bse.get("age_c", np.nan))
                    lin_p = float(lin_mod.pvalues.get("age_c", np.nan))
                    mean_y_65 = float(lin_mod.params.get("Intercept", arm_df["y"].mean()))
                    lin_pct_per_yr = (
                        100.0 * lin_slope / abs(mean_y_65) if np.isfinite(mean_y_65) and abs(mean_y_65) > 1e-6 else np.nan
                    )

                    # Quadratic OLS (site + sex adjusted)
                    quad_mod = smf.ols(f"y ~ age_c + age_c2{cov_str}", data=arm_df).fit()
                    b1 = float(quad_mod.params.get("age_c", np.nan))
                    b2 = float(quad_mod.params.get("age_c2", 0.0))
                    # Average instantaneous slope across 50-80y (age_c in [-15, +15], midpoint 65 => b1)
                    mid_c = 0.5 * (anch_lo + anch_hi) - 65.0
                    quad_slope_50_80 = float(b1 + 2.0 * b2 * mid_c)

                    # Cubic spline (natural B-spline df=4) goodness-of-fit comparison
                    spline_aic = np.nan
                    try:
                        if len(arm_df) >= 15 and arm_df["age"].nunique() >= 6:
                            sp_mod = smf.ols(f"y ~ cr(age, df=4){cov_str}", data=arm_df).fit()
                            spline_aic = float(sp_mod.aic)
                    except Exception:
                        pass

                    # Mixed-effects site- and sex-adjusted slope (random intercept by site_code)
                    lme_slope = lin_slope
                    lme_se = lin_se
                    lme_method = "ols_site_fe"
                    if has_site and len(arm_df) >= 12:
                        try:
                            lme_rhs = "age_c + C(sex_clean)" if has_sex else "age_c"
                            lme_fit = smf.mixedlm(f"y ~ {lme_rhs}", data=arm_df, groups=arm_df["site_clean"]).fit(
                                reml=True, method="lbfgs"
                            )
                            if np.isfinite(lme_fit.params.get("age_c", np.nan)):
                                lme_slope = float(lme_fit.params["age_c"])
                                lme_se = float(lme_fit.bse["age_c"])
                                lme_method = "mixedlm_site_ri"
                        except Exception:
                            pass

                    slope_rows.append(
                        {
                            "model": model,
                            "ixi_source_model": borrowed_from or model,
                            "region": region,
                            "norm_mode": norm_mode,
                            "age_arm": age_arm,
                            "site_scope": "ALL_ADJUSTED",
                            "n_scans": int(len(arm_df)),
                            "linear_slope_per_yr": lin_slope,
                            "linear_slope_se": lin_se,
                            "linear_slope_p": lin_p,
                            "linear_pct_per_yr": lin_pct_per_yr,
                            "quad_slope_50_80_per_yr": quad_slope_50_80,
                            "quad_b2_age2": b2,
                            "lme_slope_per_yr": lme_slope,
                            "lme_slope_se": lme_se,
                            "lme_method": lme_method,
                            "resid_sd": float(np.std(quad_mod.resid, ddof=max(1, int(quad_mod.df_model) + 1))),
                            "lin_aic": float(lin_mod.aic),
                            "quad_aic": float(quad_mod.aic),
                            "spline_aic": spline_aic,
                            "mean_volume_at_65": mean_y_65,
                        }
                    )

                    # Within-site separate slopes (Guys 1.5T Philips, HH 3T Philips, IOP 1.5T GE)
                    for site_code, s_grp in arm_df.groupby("site_clean", sort=True):
                        if len(s_grp) < 6 or s_grp["age"].std() < 1e-3:
                            continue
                        s_rhs = "age_c + C(sex_clean)" if s_grp["sex_clean"].nunique() >= 2 else "age_c"
                        s_mod = smf.ols(f"y ~ {s_rhs}", data=s_grp).fit()
                        s_sl = float(s_mod.params.get("age_c", np.nan))
                        s_mean = float(s_mod.params.get("Intercept", s_grp["y"].mean()))
                        slope_rows.append(
                            {
                                "model": model,
                                "ixi_source_model": borrowed_from or model,
                                "region": region,
                                "norm_mode": norm_mode,
                                "age_arm": age_arm,
                                "site_scope": f"SITE_{site_code}",
                                "n_scans": int(len(s_grp)),
                                "linear_slope_per_yr": s_sl,
                                "linear_slope_se": float(s_mod.bse.get("age_c", np.nan)),
                                "linear_slope_p": float(s_mod.pvalues.get("age_c", np.nan)),
                                "linear_pct_per_yr": 100.0 * s_sl / abs(s_mean) if abs(s_mean) > 1e-6 else np.nan,
                                "quad_slope_50_80_per_yr": np.nan,
                                "quad_b2_age2": np.nan,
                                "lme_slope_per_yr": np.nan,
                                "lme_slope_se": np.nan,
                                "lme_method": "within_site_ols",
                                "resid_sd": float(np.std(s_mod.resid, ddof=max(1, int(s_mod.df_model) + 1))),
                                "lin_aic": float(s_mod.aic),
                                "quad_aic": np.nan,
                                "spline_aic": np.nan,
                                "mean_volume_at_65": s_mean,
                            }
                        )

                    # Store primary normative curve & 50-80y anchor from full 20-86 quadratic model
                    if age_arm == "ages_20_86":
                        # Also compute dedicated 50-80 linear anchor slope for transparency
                        sub_50_80 = arm_df[(arm_df["age"] >= anch_lo) & (arm_df["age"] <= anch_hi)]
                        if len(sub_50_80) >= 8 and sub_50_80["age"].std() > 1e-3:
                            a_cov = []
                            if sub_50_80["sex_clean"].nunique() >= 2:
                                a_cov.append("C(sex_clean)")
                            if sub_50_80["site_clean"].nunique() >= 2:
                                a_cov.append("C(site_clean)")
                            a_cov_str = (" + " + " + ".join(a_cov)) if a_cov else ""
                            anch_mod = smf.ols(f"y ~ age_c{a_cov_str}", data=sub_50_80).fit()
                            anchor_slope_raw = float(anch_mod.params.get("age_c", quad_slope_50_80))
                            anchor_slope_p = float(anch_mod.pvalues.get("age_c", np.nan))
                            anchor_mean_65 = float(sub_50_80["y"].mean())
                        else:
                            anchor_slope_raw = quad_slope_50_80
                            anchor_slope_p = lin_p
                            anchor_mean_65 = mean_y_65

                        # Site- & sex-marginalized quadratic curve parameters for clean z-score evaluation
                        ref_sex = arm_df["sex_clean"].mode().iloc[0]
                        ref_site = arm_df["site_clean"].mode().iloc[0]
                        grid_ages = np.arange(full_lo, full_hi + 1, 1.0)
                        grid_df = pd.DataFrame(
                            {
                                "age": grid_ages,
                                "age_c": grid_ages - 65.0,
                                "age_c2": (grid_ages - 65.0) ** 2,
                                "sex_clean": ref_sex,
                                "site_clean": ref_site,
                            }
                        )
                        # Marginalize predictions over observed sex & site frequencies
                        sex_weights = arm_df["sex_clean"].value_counts(normalize=True).to_dict()
                        site_weights = arm_df["site_clean"].value_counts(normalize=True).to_dict()
                        pred_mean = np.zeros(len(grid_ages), dtype=float)
                        for sx, wx in sex_weights.items():
                            for st, wt in site_weights.items():
                                g_tmp = grid_df.copy()
                                g_tmp["sex_clean"] = sx
                                g_tmp["site_clean"] = st
                                pred_mean += (wx * wt) * quad_mod.predict(g_tmp).to_numpy(dtype=float)

                        resid_sd = float(np.std(quad_mod.resid, ddof=max(1, int(quad_mod.df_model) + 1)))
                        dir_atrophy = int(r_info["direction_atrophy"])
                        # Never divide by a statistically flat or biologically inverted 50-80y slope
                        anchor_slope_valid = bool(
                            np.isfinite(anchor_slope_raw)
                            and abs(anchor_slope_raw) > 1e-6
                            and (dir_atrophy == 0 or (dir_atrophy * anchor_slope_raw > 0))
                            and (not np.isfinite(anchor_slope_p) or anchor_slope_p < 0.05)
                        )
                        anchor_slope_50_80 = anchor_slope_raw if anchor_slope_valid else np.nan
                        # Sign-oriented z-score: negative z = worse atrophy (smaller parenchyma / larger ventricles)
                        normative_lookup[(model, region, norm_mode)] = {
                            "anchor_slope_50_80": anchor_slope_50_80,
                            "anchor_slope_raw_50_80": anchor_slope_raw,
                            "anchor_slope_p": anchor_slope_p,
                            "anchor_slope_valid": anchor_slope_valid,
                            "anchor_mean_65": anchor_mean_65,
                            "resid_sd": resid_sd,
                            "direction_atrophy": dir_atrophy,
                            "grid_ages": grid_ages,
                            "grid_mean": pred_mean,
                        }

                        for age_v, mu_v in zip(grid_ages, pred_mean):
                            # For ventricles (dir=+1), atrophy threshold is mu + 1.5*SD; for parenchyma (dir=-1), mu - 1.5*SD
                            curve_rows.append(
                                {
                                    "model": model,
                                    "region": region,
                                    "norm_mode": norm_mode,
                                    "age": float(age_v),
                                    "mean_pred": float(mu_v),
                                    "resid_sd": resid_sd,
                                    "z_minus_1p5": float(mu_v + dir_atrophy * 1.5 * resid_sd),
                                    "z_minus_2p0": float(mu_v + dir_atrophy * 2.0 * resid_sd),
                                    "z_plus_1p5": float(mu_v - dir_atrophy * 1.5 * resid_sd),
                                }
                            )

    return pd.DataFrame(slope_rows), pd.DataFrame(curve_rows), normative_lookup


def convert_to_atrophy_years(delta_vol: float, anchor_slope: float, direction_atrophy: int) -> float:
    """Convert raw volume shift into signed Atrophy-Equivalent Years (positive = accelerated atrophy)."""
    if not (np.isfinite(delta_vol) and np.isfinite(anchor_slope)):
        return np.nan
    # Guard against near-zero or biologically inverted empirical slope
    if abs(anchor_slope) < 1e-6:
        return np.nan
    # If anchor_slope matches expected biological direction (direction_atrophy * anchor_slope > 0):
    # delta_vol / anchor_slope is positive when shift is in the atrophy direction.
    # If small synthetic/noisy dataset flips slope sign, orient denominator using direction_atrophy * |anchor_slope|.
    oriented_slope = direction_atrophy * abs(anchor_slope) if direction_atrophy != 0 else anchor_slope
    return float(delta_vol / oriented_slope)


def compute_normative_z(
    value: float,
    age: float,
    norm_entry: dict[str, Any] | None,
    fallback_age: float = 70.0,
) -> float:
    """Compute atrophy-oriented normative z-score (negative z = more atrophic than peers)."""
    if norm_entry is None or not np.isfinite(value):
        return np.nan
    sd = norm_entry["resid_sd"]
    if not np.isfinite(sd) or sd <= 1e-9:
        return np.nan
    use_age = float(age) if np.isfinite(age) else fallback_age
    use_age = float(np.clip(use_age, norm_entry["grid_ages"][0], norm_entry["grid_ages"][-1]))
    mu = float(np.interp(use_age, norm_entry["grid_ages"], norm_entry["grid_mean"]))
    raw_z = (value - mu) / sd
    # Flip sign for expanding structures (ventricles, direction_atrophy == +1) so z <= -1.5 ALWAYS means pathological atrophy
    return float(-raw_z if norm_entry["direction_atrophy"] == 1 else raw_z)


# ---------------------------------------------------------------------------
# 2. Within-Scanner Repeatability Noise & 95% RC
# ---------------------------------------------------------------------------


def compute_within_scanner_repeatability(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
    normative_lookup: dict[tuple[str, str, str], dict[str, Any]],
    mci_rate_pct: float,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Compute within-scanner sigma_within, 95% RC = 1.96*sqrt(2)*sigma, and Noise-Years."""
    rows: list[dict[str, Any]] = []

    for cohort in ("on_harmony", "fthp"):
        sub_c = df[df["cohort"] == cohort].copy()
        if sub_c.empty:
            continue

        # Define repeat cluster key: ON-Harmony = (subject_id, scanner_id); FTHP = (scanner_id, session_id/date)
        if cohort == "on_harmony":
            sub_c["_rep_cluster"] = sub_c["subject_id"].astype(str) + "__" + sub_c["scanner_id"].astype(str)
        else:
            date_tok = pd.to_datetime(sub_c["scan_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            sess_tok = np.where(sub_c["session_id"].astype(str).str.len() > 0, sub_c["session_id"].astype(str), date_tok)
            sub_c["_rep_cluster"] = sub_c["scanner_id"].astype(str) + "__" + pd.Series(sess_tok, index=sub_c.index)

        for model, m_grp in sub_c.groupby("model", sort=True):
            # Keep only clusters with >= 2 repeated scans
            counts = m_grp.groupby("_rep_cluster")["scan_id"].transform("count")
            rep_df = m_grp[counts >= 2].copy()
            if rep_df.empty:
                continue

            for r_info in regions_cfg:
                region = r_info["key"]
                if region == "etiv":
                    continue
                for norm_mode, col_name in [("raw", region), ("etiv_res", f"{region}__etiv_res")]:
                    if col_name not in rep_df.columns:
                        continue
                    valid = rep_df[["_rep_cluster", "subject_id", col_name]].dropna()
                    if valid.empty:
                        continue

                    # Exact pooled within-cluster variance
                    ss_within = 0.0
                    dof = 0
                    cluster_sds: list[dict[str, Any]] = []
                    for cid, cgrp in valid.groupby("_rep_cluster"):
                        vals = cgrp[col_name].to_numpy(dtype=float)
                        if vals.size < 2:
                            continue
                        ss = float(np.sum((vals - vals.mean()) ** 2))
                        ss_within += ss
                        dof += vals.size - 1
                        cluster_sds.append(
                            {
                                "cluster": cid,
                                "var_within": ss / (vals.size - 1),
                                "mean_vol": float(vals.mean()),
                            }
                        )

                    if dof < 1 or not cluster_sds:
                        continue

                    sigma_within = float(np.sqrt(ss_within / dof))
                    rc_95 = float(1.96 * np.sqrt(2.0) * sigma_within)
                    grand_mean = float(valid[col_name].mean())
                    rc_95_pct = 100.0 * rc_95 / abs(grand_mean) if abs(grand_mean) > 1e-6 else np.nan

                    # Bootstrap 95% CI on RC_95 across repeat clusters
                    cs_df = pd.DataFrame(cluster_sds)
                    _, var_lo, var_hi = clustered_bc_bootstrap_ci(
                        cs_df,
                        cluster_col="cluster",
                        value_col="var_within",
                        stat_fn=np.mean,
                        n_boot=min(n_boot, 2000),
                        seed=seed,
                    )
                    rc_lo = float(1.96 * np.sqrt(2.0) * np.sqrt(max(var_lo, 0.0))) if np.isfinite(var_lo) else np.nan
                    rc_hi = float(1.96 * np.sqrt(2.0) * np.sqrt(max(var_hi, 0.0))) if np.isfinite(var_hi) else np.nan

                    norm_entry = normative_lookup.get((str(model), region, norm_mode))
                    anch_sl = norm_entry["anchor_slope_50_80"] if norm_entry else np.nan
                    noise_years = abs(rc_95 / anch_sl) if (np.isfinite(anch_sl) and abs(anch_sl) > 1e-6) else np.nan
                    noise_years_lo = abs(rc_lo / anch_sl) if (np.isfinite(rc_lo) and np.isfinite(anch_sl) and abs(anch_sl) > 1e-6) else np.nan
                    noise_years_hi = abs(rc_hi / anch_sl) if (np.isfinite(rc_hi) and np.isfinite(anch_sl) and abs(anch_sl) > 1e-6) else np.nan
                    mci_years = rc_95_pct / mci_rate_pct if (region == "bilateral_hippocampus" and np.isfinite(rc_95_pct)) else np.nan

                    rows.append(
                        {
                            "cohort": cohort,
                            "model": model,
                            "region": region,
                            "norm_mode": norm_mode,
                            "n_clusters": len(cluster_sds),
                            "n_scans": int(len(valid)),
                            "dof": int(dof),
                            "sigma_within_mm3": sigma_within,
                            "rc_95_mm3": rc_95,
                            "rc_95_ci_lo": rc_lo,
                            "rc_95_ci_hi": rc_hi,
                            "rc_95_pct": rc_95_pct,
                            "noise_years": noise_years,
                            "noise_years_ci_lo": noise_years_lo,
                            "noise_years_ci_hi": noise_years_hi,
                            "mci_equiv_years": mci_years,
                        }
                    )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. ON-Harmony 3T Cross-Vendor Signed Bias & Vendor Matrix
# ---------------------------------------------------------------------------


def compute_on_harmony_vendor_shifts(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
    normative_lookup: dict[tuple[str, str, str], dict[str, Any]],
    mci_rate_pct: float,
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute within-subject pairwise vendor swaps on ON-Harmony (signed bias + Scanner-Years)."""
    oh = df[df["cohort"] == "on_harmony"].copy()
    if oh.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    pair_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []

    vendor_pairs = [("Philips", "Siemens"), ("GE", "Siemens"), ("GE", "Philips")]

    for model, m_grp in oh.groupby("model", sort=True):
        # Average within-scanner repeats per (subject_id, vendor) so each subject contributes 1 balanced value per vendor
        for r_info in regions_cfg:
            region = r_info["key"]
            if region == "etiv":
                continue
            dir_atrophy = int(r_info["direction_atrophy"])

            for norm_mode, col_name in [("raw", region), ("etiv_res", f"{region}__etiv_res")]:
                if col_name not in m_grp.columns:
                    continue
                norm_entry = normative_lookup.get((str(model), region, norm_mode))
                anch_sl = norm_entry["anchor_slope_50_80"] if norm_entry else np.nan

                # Per-subject mean per vendor + mean QC & age
                agg_cols = {col_name: "mean", "age": "first", "sex": "first"}
                if "qc_mean" in m_grp.columns:
                    agg_cols["qc_mean"] = "mean"
                if "qc_min" in m_grp.columns:
                    agg_cols["qc_min"] = "mean"
                if "qc_hipp_amyg" in m_grp.columns:
                    agg_cols["qc_hipp_amyg"] = "mean"

                subj_ven = m_grp.groupby(["subject_id", "vendor"], as_index=False).agg(agg_cols)
                piv = subj_ven.pivot(index="subject_id", columns="vendor", values=col_name)

                # Build all ordered vendor pairs present
                present_vendors = sorted([v for v in piv.columns if v != "Unknown"])
                for va in present_vendors:
                    for vb in present_vendors:
                        if va == vb:
                            continue
                        common_s = piv[[va, vb]].dropna()
                        if common_s.empty:
                            continue
                        diff_mm3 = common_s[vb] - common_s[va]
                        diff_pct = 100.0 * diff_mm3 / common_s[va].abs().replace(0, np.nan)
                        sy = diff_mm3.apply(lambda d: convert_to_atrophy_years(d, anch_sl, dir_atrophy))

                        tmp_df = pd.DataFrame(
                            {
                                "subject_id": common_s.index,
                                "diff_mm3": diff_mm3.to_numpy(dtype=float),
                                "diff_pct": diff_pct.to_numpy(dtype=float),
                                "scanner_years": sy.to_numpy(dtype=float),
                            }
                        )
                        mean_sy, sy_lo, sy_hi = clustered_bc_bootstrap_ci(
                            tmp_df, "subject_id", "scanner_years", np.mean, n_boot=n_boot, seed=seed
                        )
                        mean_mm3, mm3_lo, mm3_hi = clustered_bc_bootstrap_ci(
                            tmp_df, "subject_id", "diff_mm3", np.mean, n_boot=n_boot, seed=seed + 1
                        )
                        mean_pct, pct_lo, pct_hi = clustered_bc_bootstrap_ci(
                            tmp_df, "subject_id", "diff_pct", np.mean, n_boot=n_boot, seed=seed + 2
                        )
                        w_stat, w_p = safe_wilcoxon(diff_mm3.to_numpy(dtype=float))

                        matrix_rows.append(
                            {
                                "model": model,
                                "region": region,
                                "norm_mode": norm_mode,
                                "vendor_from": va,
                                "vendor_to": vb,
                                "pair_label": f"{vb} - {va}",
                                "n_subjects": int(len(common_s)),
                                "mean_diff_mm3": mean_mm3,
                                "diff_mm3_ci_lo": mm3_lo,
                                "diff_mm3_ci_hi": mm3_hi,
                                "mean_diff_pct": mean_pct,
                                "diff_pct_ci_lo": pct_lo,
                                "diff_pct_ci_hi": pct_hi,
                                "mean_scanner_years": mean_sy,
                                "scanner_years_ci_lo": sy_lo,
                                "scanner_years_ci_hi": sy_hi,
                                "wilcoxon_stat": w_stat,
                                "p_value": w_p,
                            }
                        )

                        # Keep canonical unique directional pairs for primary summary & subject-level table
                        if (vb, va) in vendor_pairs:
                            for sid in common_s.index:
                                val_a = float(common_s.loc[sid, va])
                                val_b = float(common_s.loc[sid, vb])
                                age_s = float(
                                    subj_ven.loc[subj_ven["subject_id"] == sid, "age"].dropna().iloc[0]
                                ) if subj_ven.loc[subj_ven["subject_id"] == sid, "age"].notna().any() else np.nan
                                qc_b = float(
                                    subj_ven.loc[
                                        (subj_ven["subject_id"] == sid) & (subj_ven["vendor"] == vb), "qc_mean"
                                    ].mean()
                                ) if "qc_mean" in subj_ven.columns else np.nan
                                qc_min_pair = float(
                                    subj_ven.loc[
                                        (subj_ven["subject_id"] == sid) & (subj_ven["vendor"].isin([va, vb])), "qc_min"
                                    ].min()
                                ) if "qc_min" in subj_ven.columns else np.nan
                                qc_ha_pair = float(
                                    subj_ven.loc[
                                        (subj_ven["subject_id"] == sid) & (subj_ven["vendor"].isin([va, vb])), "qc_hipp_amyg"
                                    ].min()
                                ) if "qc_hipp_amyg" in subj_ven.columns else np.nan

                                pair_records.append(
                                    {
                                        "cohort": "on_harmony",
                                        "model": model,
                                        "region": region,
                                        "norm_mode": norm_mode,
                                        "subject_id": sid,
                                        "age": age_s,
                                        "vendor_from": va,
                                        "vendor_to": vb,
                                        "pair_label": f"{vb} - {va}",
                                        "vol_from": val_a,
                                        "vol_to": val_b,
                                        "diff_mm3": val_b - val_a,
                                        "diff_pct": 100.0 * (val_b - val_a) / abs(val_a) if abs(val_a) > 1e-6 else np.nan,
                                        "scanner_years": float(sy.loc[sid]),
                                        "abs_scanner_years": abs(float(sy.loc[sid])) if np.isfinite(sy.loc[sid]) else np.nan,
                                        "z_from": compute_normative_z(val_a, age_s, norm_entry),
                                        "z_to": compute_normative_z(val_b, age_s, norm_entry),
                                        "qc_mean": qc_b,
                                        "qc_min": qc_min_pair,
                                        "qc_hipp_amyg": qc_ha_pair,
                                    }
                                )

                # Aggregate absolute cross-vendor swap magnitude across all canonical vendor pairs
                m_pairs = [
                    rec
                    for rec in pair_records
                    if rec["model"] == model and rec["region"] == region and rec["norm_mode"] == norm_mode
                ]
                if m_pairs:
                    mp_df = pd.DataFrame(m_pairs)
                    abs_mean, abs_lo, abs_hi = clustered_bc_bootstrap_ci(
                        mp_df, "subject_id", "abs_scanner_years", np.mean, n_boot=n_boot, seed=seed + 3
                    )
                    abs_pct_mean, _, _ = clustered_bc_bootstrap_ci(
                        mp_df.assign(abs_pct=mp_df["diff_pct"].abs()),
                        "subject_id",
                        "abs_pct",
                        np.mean,
                        n_boot=min(n_boot, 2000),
                        seed=seed + 4,
                    )
                    summary_rows.append(
                        {
                            "cohort": "on_harmony",
                            "model": model,
                            "region": region,
                            "norm_mode": norm_mode,
                            "n_pairs": int(len(mp_df)),
                            "n_subjects": int(mp_df["subject_id"].nunique()),
                            "mean_abs_scanner_years": abs_mean,
                            "abs_scanner_years_ci_lo": abs_lo,
                            "abs_scanner_years_ci_hi": abs_hi,
                            "max_pair_signed_scanner_years": float(
                                mp_df.groupby("pair_label")["scanner_years"].mean().reindex(
                                    mp_df.groupby("pair_label")["scanner_years"].mean().abs().sort_values(ascending=False).index
                                ).iloc[0]
                            ),
                            "mean_abs_pct": abs_pct_mean,
                            "mci_equiv_years": abs_pct_mean / mci_rate_pct
                            if (region == "bilateral_hippocampus" and np.isfinite(abs_pct_mean))
                            else np.nan,
                        }
                    )

    matrix_df = apply_bh_fdr(pd.DataFrame(matrix_rows), p_col="p_value", out_col="q_value_fdr")
    return pd.DataFrame(summary_rows), matrix_df, pd.DataFrame(pair_records)


# ---------------------------------------------------------------------------
# 4. FTHP 116-Scanner Clinical Spread (Detrending 2.5-Year Aging Trend)
# ---------------------------------------------------------------------------


def compute_fthp_clinical_spread(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
    normative_lookup: dict[tuple[str, str, str], dict[str, Any]],
    mci_rate_pct: float,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Compute FTHP cross-scanner spread after regressing out the 2.5-year scan-date trend."""
    fthp = df[df["cohort"] == "fthp"].copy()
    if fthp.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for model, m_grp in fthp.groupby("model", sort=True):
        for r_info in regions_cfg:
            region = r_info["key"]
            if region == "etiv":
                continue

            for norm_mode, col_name in [("raw", region), ("etiv_res", f"{region}__etiv_res")]:
                if col_name not in m_grp.columns:
                    continue
                sub = m_grp[["scanner_id", "vendor", "years_since_first_scan", col_name]].dropna(subset=[col_name]).copy()
                if len(sub) < 4:
                    continue

                # Regress out biological aging trend across scan dates if years_since_first_scan varies
                time_slope = 0.0
                time_p = np.nan
                if sub["years_since_first_scan"].notna().sum() >= 5 and sub["years_since_first_scan"].std() > 1e-4:
                    t_sub = sub.dropna(subset=["years_since_first_scan"])
                    ols_t = smf.ols(f"Q('{col_name}') ~ years_since_first_scan", data=t_sub).fit()
                    time_slope = float(ols_t.params.get("years_since_first_scan", 0.0))
                    time_p = float(ols_t.pvalues.get("years_since_first_scan", np.nan))
                    t_mean = float(t_sub["years_since_first_scan"].mean())
                    sub["detrended_vol"] = sub[col_name] - time_slope * (
                        sub["years_since_first_scan"].fillna(t_mean) - t_mean
                    )
                else:
                    sub["detrended_vol"] = sub[col_name]

                # Collapse repeats to one mean per unique clinical scanner
                sc_df = sub.groupby("scanner_id", as_index=False)["detrended_vol"].mean()
                if len(sc_df) < 3:
                    continue

                vals = sc_df["detrended_vol"].to_numpy(dtype=float)
                mean_v = float(np.mean(vals))
                sd_v = float(np.std(vals, ddof=1))
                iqr_v = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                p95_p05 = float(np.percentile(vals, 95) - np.percentile(vals, 5))
                # Expected 95% absolute difference between two random clinical scanners: 1.96*sqrt(2)*SD
                swap_95_mm3 = float(1.96 * np.sqrt(2.0) * sd_v)
                sd_pct = 100.0 * sd_v / abs(mean_v) if abs(mean_v) > 1e-6 else np.nan
                swap_95_pct = 100.0 * swap_95_mm3 / abs(mean_v) if abs(mean_v) > 1e-6 else np.nan

                # Bootstrap CI on SD across scanners
                _, sd_lo, sd_hi = clustered_bc_bootstrap_ci(
                    sc_df, "scanner_id", "detrended_vol", np.std, n_boot=min(n_boot, 2000), seed=seed
                )

                norm_entry = normative_lookup.get((str(model), region, norm_mode))
                anch_sl = norm_entry["anchor_slope_50_80"] if norm_entry else np.nan
                denom = abs(anch_sl) if (np.isfinite(anch_sl) and abs(anch_sl) > 1e-6) else np.nan

                rows.append(
                    {
                        "cohort": "fthp",
                        "model": model,
                        "region": region,
                        "norm_mode": norm_mode,
                        "n_scans": int(len(sub)),
                        "n_scanners": int(len(sc_df)),
                        "aging_detrend_slope_per_yr": time_slope,
                        "aging_detrend_p": time_p,
                        "detrended_mean_mm3": mean_v,
                        "scanner_sd_mm3": sd_v,
                        "scanner_sd_ci_lo": sd_lo,
                        "scanner_sd_ci_hi": sd_hi,
                        "scanner_iqr_mm3": iqr_v,
                        "scanner_p95_p05_mm3": p95_p05,
                        "random_swap_95_mm3": swap_95_mm3,
                        "scanner_sd_pct": sd_pct,
                        "random_swap_95_pct": swap_95_pct,
                        "scanner_sd_years": sd_v / denom if np.isfinite(denom) else np.nan,
                        "scanner_sd_years_ci_lo": sd_lo / denom if (np.isfinite(sd_lo) and np.isfinite(denom)) else np.nan,
                        "scanner_sd_years_ci_hi": sd_hi / denom if (np.isfinite(sd_hi) and np.isfinite(denom)) else np.nan,
                        "random_swap_95_years": swap_95_mm3 / denom if np.isfinite(denom) else np.nan,
                        "p95_p05_years": p95_p05 / denom if np.isfinite(denom) else np.nan,
                        "mci_equiv_years_sd": sd_pct / mci_rate_pct
                        if (region == "bilateral_hippocampus" and np.isfinite(sd_pct))
                        else np.nan,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. MR-ART Graded Head-Motion Signed Bias & Age-Tertile / >=45y Stratification
# ---------------------------------------------------------------------------


def compute_mr_art_motion_shifts(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
    normative_lookup: dict[tuple[str, str, str], dict[str, Any]],
    stats_cfg: dict[str, Any],
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute HM1-STAND and HM2-STAND signed bias, age tertiles, and >=45y subgroup."""
    ma = df[df["cohort"] == "mr_art"].copy()
    if ma.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    mci_rate_pct = float(stats_cfg.get("mci_ad_hippocampus_annual_pct_loss", 3.5))
    older_min_age = float(stats_cfg.get("mr_art_older_subgroup_min_age", 45.0))

    summary_rows: list[dict[str, Any]] = []
    strat_rows: list[dict[str, Any]] = []
    pair_records: list[dict[str, Any]] = []

    mriqc_cols = [c for c in ma.columns if c.startswith("mriqc_")]

    for model, m_grp in ma.groupby("model", sort=True):
        stand_df = m_grp[m_grp["motion_condition"] == "STAND"].drop_duplicates("subject_id")
        if stand_df.empty:
            continue

        # Compute age tertiles on unique MR-ART subjects with valid age
        subj_ages = stand_df[["subject_id", "age"]].dropna().drop_duplicates("subject_id")
        if len(subj_ages) >= 6 and subj_ages["age"].nunique() >= 3:
            try:
                subj_ages["age_tertile"] = pd.qcut(
                    subj_ages["age"], q=3, labels=["T1_Young", "T2_Middle", "T3_Older"]
                ).astype(str)
            except ValueError:
                subj_ages["age_tertile"] = "All"
        else:
            subj_ages["age_tertile"] = "All"
        tertile_map = dict(zip(subj_ages["subject_id"], subj_ages["age_tertile"]))

        for cond in ("HM1", "HM2"):
            cond_df = m_grp[m_grp["motion_condition"] == cond].drop_duplicates("subject_id")
            if cond_df.empty:
                continue
            merged = stand_df.merge(cond_df, on="subject_id", suffixes=("_stand", "_hm"))
            if merged.empty:
                continue

            for r_info in regions_cfg:
                region = r_info["key"]
                if region == "etiv":
                    continue
                dir_atrophy = int(r_info["direction_atrophy"])

                for norm_mode, col_name in [("raw", region), ("etiv_res", f"{region}__etiv_res")]:
                    c_st = f"{col_name}_stand"
                    c_hm = f"{col_name}_hm"
                    if c_st not in merged.columns or c_hm not in merged.columns:
                        continue
                    valid = merged.dropna(subset=[c_st, c_hm]).copy()
                    if valid.empty:
                        continue

                    norm_entry = normative_lookup.get((str(model), region, norm_mode))
                    anch_sl = norm_entry["anchor_slope_50_80"] if norm_entry else np.nan

                    valid["diff_mm3"] = valid[c_hm] - valid[c_st]
                    valid["diff_pct"] = 100.0 * valid["diff_mm3"] / valid[c_st].abs().replace(0, np.nan)
                    valid["motion_years"] = valid["diff_mm3"].apply(
                        lambda d: convert_to_atrophy_years(d, anch_sl, dir_atrophy)
                    )
                    valid["abs_motion_years"] = valid["motion_years"].abs()
                    valid["age_val"] = valid["age_stand"].combine_first(valid["age_hm"])
                    valid["age_tertile"] = valid["subject_id"].map(tertile_map).fillna("Unknown")

                    # Record subject-level pairs for decision flips & silent-failure ROC audit
                    for _, r in valid.iterrows():
                        rec: dict[str, Any] = {
                            "cohort": "mr_art",
                            "model": model,
                            "condition": cond,
                            "region": region,
                            "norm_mode": norm_mode,
                            "subject_id": str(r["subject_id"]),
                            "age": float(r["age_val"]) if pd.notna(r["age_val"]) else np.nan,
                            "age_tertile": str(r["age_tertile"]),
                            "clinical_artefact_score": float(r["clinical_artefact_score_hm"])
                            if "clinical_artefact_score_hm" in r and pd.notna(r["clinical_artefact_score_hm"])
                            else np.nan,
                            "vol_stand": float(r[c_st]),
                            "vol_hm": float(r[c_hm]),
                            "diff_mm3": float(r["diff_mm3"]),
                            "diff_pct": float(r["diff_pct"]),
                            "motion_years": float(r["motion_years"]),
                            "abs_motion_years": float(r["abs_motion_years"]),
                            "z_stand": compute_normative_z(float(r[c_st]), float(r["age_val"]), norm_entry),
                            "z_hm": compute_normative_z(float(r[c_hm]), float(r["age_val"]), norm_entry),
                            "qc_mean": float(r["qc_mean_hm"]) if "qc_mean_hm" in r and pd.notna(r["qc_mean_hm"]) else np.nan,
                            "qc_min": float(r["qc_min_hm"]) if "qc_min_hm" in r and pd.notna(r["qc_min_hm"]) else np.nan,
                            "qc_hipp_amyg": float(r["qc_hipp_amyg_hm"])
                            if "qc_hipp_amyg_hm" in r and pd.notna(r["qc_hipp_amyg_hm"])
                            else np.nan,
                        }
                        for iq in mriqc_cols:
                            col_iq_hm = f"{iq}_hm"
                            if col_iq_hm in r:
                                rec[iq] = float(r[col_iq_hm]) if pd.notna(r[col_iq_hm]) else np.nan
                        pair_records.append(rec)

                    # Overall summary + clustered BC bootstrap + Wilcoxon
                    mean_my, my_lo, my_hi = clustered_bc_bootstrap_ci(
                        valid, "subject_id", "motion_years", np.mean, n_boot=n_boot, seed=seed
                    )
                    mean_mm3, mm3_lo, mm3_hi = clustered_bc_bootstrap_ci(
                        valid, "subject_id", "diff_mm3", np.mean, n_boot=n_boot, seed=seed + 1
                    )
                    mean_pct, pct_lo, pct_hi = clustered_bc_bootstrap_ci(
                        valid, "subject_id", "diff_pct", np.mean, n_boot=n_boot, seed=seed + 2
                    )
                    w_stat, w_p = safe_wilcoxon(valid["diff_mm3"].to_numpy(dtype=float))

                    # Signed MCI-equivalent years for hippocampus (positive = apparent loss)
                    mci_yr = (
                        (-mean_pct) / mci_rate_pct
                        if (region == "bilateral_hippocampus" and np.isfinite(mean_pct))
                        else np.nan
                    )

                    summary_rows.append(
                        {
                            "cohort": "mr_art",
                            "model": model,
                            "condition": cond,
                            "contrast": f"{cond} - STAND",
                            "region": region,
                            "norm_mode": norm_mode,
                            "n_subjects": int(len(valid)),
                            "mean_diff_mm3": mean_mm3,
                            "diff_mm3_ci_lo": mm3_lo,
                            "diff_mm3_ci_hi": mm3_hi,
                            "mean_diff_pct": mean_pct,
                            "diff_pct_ci_lo": pct_lo,
                            "diff_pct_ci_hi": pct_hi,
                            "mean_motion_years": mean_my,
                            "motion_years_ci_lo": my_lo,
                            "motion_years_ci_hi": my_hi,
                            "median_motion_years": float(valid["motion_years"].median()),
                            "mci_equiv_years": mci_yr,
                            "wilcoxon_stat": w_stat,
                            "p_value": w_p,
                        }
                    )

                    # Age-tertile stratification + explicit age >= 45y clinical subgroup
                    strata = [(f"tertile_{t}", g) for t, g in valid.groupby("age_tertile", sort=True)]
                    older_grp = valid[valid["age_val"] >= older_min_age]
                    if not older_grp.empty:
                        strata.append((f"age_ge_{int(older_min_age)}", older_grp))

                    for stratum_name, s_grp in strata:
                        if len(s_grp) < 2:
                            continue
                        s_my, s_lo, s_hi = clustered_bc_bootstrap_ci(
                            s_grp, "subject_id", "motion_years", np.mean, n_boot=min(n_boot, 2000), seed=seed + 10
                        )
                        _, s_p = safe_wilcoxon(s_grp["diff_mm3"].to_numpy(dtype=float))
                        strat_rows.append(
                            {
                                "model": model,
                                "condition": cond,
                                "region": region,
                                "norm_mode": norm_mode,
                                "age_stratum": stratum_name,
                                "n_subjects": int(len(s_grp)),
                                "age_mean": float(s_grp["age_val"].mean()) if s_grp["age_val"].notna().any() else np.nan,
                                "mean_diff_mm3": float(s_grp["diff_mm3"].mean()),
                                "mean_diff_pct": float(s_grp["diff_pct"].mean()),
                                "mean_motion_years": s_my,
                                "motion_years_ci_lo": s_lo,
                                "motion_years_ci_hi": s_hi,
                                "p_value": s_p,
                            }
                        )

    summary_df = apply_bh_fdr(pd.DataFrame(summary_rows), p_col="p_value", out_col="q_value_fdr")
    strat_df = apply_bh_fdr(pd.DataFrame(strat_rows), p_col="p_value", out_col="q_value_fdr")
    return summary_df, strat_df, pd.DataFrame(pair_records)


# ---------------------------------------------------------------------------
# 6. Clinical Decision-Flip Rates (Raw vs eTIV-Normalized)
# ---------------------------------------------------------------------------


def compute_decision_flip_rates(
    oh_pairs: pd.DataFrame,
    ma_pairs: pd.DataFrame,
    stats_cfg: dict[str, Any],
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute fraction of subjects crossing z <= -1.5, z <= -2.0, or >2% apparent hippocampal loss."""
    z_cutoffs = stats_cfg.get("decision_flip_z_cutoffs", [-1.5, -2.0])
    hipp_pct_cut = float(stats_cfg.get("decision_flip_hipp_annual_pct_cutoff", 2.0))

    rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    datasets = []
    if not oh_pairs.empty:
        oh_t = oh_pairs.copy()
        oh_t["source"] = "ON-Harmony Vendor Swap"
        oh_t["perturbation"] = oh_t["pair_label"]
        oh_t["vol_baseline"] = oh_t["vol_from"]
        oh_t["vol_perturbed"] = oh_t["vol_to"]
        oh_t["z_baseline"] = oh_t["z_from"]
        oh_t["z_perturbed"] = oh_t["z_to"]
        datasets.append(oh_t)
        traj_frames.append(oh_t[["source", "model", "region", "norm_mode", "subject_id", "age", "perturbation", "vol_baseline", "vol_perturbed", "z_baseline", "z_perturbed", "diff_pct"]])

    if not ma_pairs.empty:
        ma_t = ma_pairs.copy()
        ma_t["source"] = "MR-ART Head Motion (" + ma_t["condition"].astype(str) + ")"
        ma_t["perturbation"] = ma_t["condition"]
        ma_t["vol_baseline"] = ma_t["vol_stand"]
        ma_t["vol_perturbed"] = ma_t["vol_hm"]
        ma_t["z_baseline"] = ma_t["z_stand"]
        ma_t["z_perturbed"] = ma_t["z_hm"]
        datasets.append(ma_t)
        traj_frames.append(ma_t[["source", "model", "region", "norm_mode", "subject_id", "age", "perturbation", "vol_baseline", "vol_perturbed", "z_baseline", "z_perturbed", "diff_pct"]])

    if not datasets:
        return pd.DataFrame(), pd.DataFrame()

    combined = pd.concat(datasets, ignore_index=True)

    for (source, model, region, norm_mode), grp in combined.groupby(
        ["source", "model", "region", "norm_mode"], sort=True
    ):
        valid = grp.dropna(subset=["z_baseline", "z_perturbed"]).copy()
        if valid.empty:
            continue

        row: dict[str, Any] = {
            "source": source,
            "model": model,
            "region": region,
            "norm_mode": norm_mode,
            "n_pairs": int(len(valid)),
            "n_subjects": int(valid["subject_id"].nunique()),
        }

        for zc in z_cutoffs:
            tag = str(abs(zc)).replace(".", "p")
            # Any crossing of the clinical cutoff (either false positive or false negative flip)
            valid[f"flip_z_{tag}"] = (
                (valid["z_baseline"] <= zc) != (valid["z_perturbed"] <= zc)
            ).astype(float)
            valid[f"fp_atrophy_z_{tag}"] = (
                (valid["z_baseline"] > zc) & (valid["z_perturbed"] <= zc)
            ).astype(float)
            rate, lo, hi = clustered_bc_bootstrap_ci(
                valid, "subject_id", f"flip_z_{tag}", np.mean, n_boot=min(n_boot, 2000), seed=seed
            )
            row[f"flip_rate_z_le_minus_{tag}"] = rate
            row[f"flip_ci_lo_z_{tag}"] = lo
            row[f"flip_ci_hi_z_{tag}"] = hi
            row[f"false_atrophy_rate_z_le_minus_{tag}"] = float(valid[f"fp_atrophy_z_{tag}"].mean())

        if region == "bilateral_hippocampus":
            # Apparent annual hippocampal loss > 2% (negative diff_pct < -2% or absolute swap > 2%)
            valid["loss_gt_2pct"] = ((-valid["diff_pct"]) > hipp_pct_cut).astype(float)
            valid["abs_change_gt_2pct"] = (valid["diff_pct"].abs() > hipp_pct_cut).astype(float)
            r_loss, l_lo, l_hi = clustered_bc_bootstrap_ci(
                valid, "subject_id", "loss_gt_2pct", np.mean, n_boot=min(n_boot, 2000), seed=seed + 5
            )
            row["hipp_apparent_loss_gt_2pct_rate"] = r_loss
            row["hipp_apparent_loss_gt_2pct_ci_lo"] = l_lo
            row["hipp_apparent_loss_gt_2pct_ci_hi"] = l_hi
            row["hipp_abs_change_gt_2pct_rate"] = float(valid["abs_change_gt_2pct"].mean())
        else:
            row["hipp_apparent_loss_gt_2pct_rate"] = np.nan
            row["hipp_apparent_loss_gt_2pct_ci_lo"] = np.nan
            row["hipp_apparent_loss_gt_2pct_ci_hi"] = np.nan
            row["hipp_abs_change_gt_2pct_rate"] = np.nan

        rows.append(row)

    traj_df = pd.concat(traj_frames, ignore_index=True) if traj_frames else pd.DataFrame()
    return pd.DataFrame(rows), traj_df


# ---------------------------------------------------------------------------
# 7. Linear Mixed-Effects Non-Biological Variance Decomposition
# ---------------------------------------------------------------------------


def _fit_exact_reml_vc(
    y: np.ndarray,
    factor_arrays: dict[str, np.ndarray],
) -> tuple[dict[str, float], float, str]:
    """Exact REML variance components for crossed random effects via Woodbury-Cholesky identity.

    Minimizes -2 * l_REML for y = mu*1 + sum_k Z_k u_k + e using precomputed Q x Q
    sufficient statistics (Q = sum of factor levels << N), so each evaluation costs
    one tiny Q x Q Cholesky factorization and handles boundary sigma_k^2 = 0 cleanly.
    """
    from scipy.optimize import minimize

    n = int(y.size)
    keys = list(factor_arrays.keys())
    y_var = float(np.var(y, ddof=1)) if n > 1 else 0.0
    if y_var <= 1e-12 or not keys:
        return {k: 0.0 for k in keys}, max(y_var, 0.0), "degenerate_zero_var"

    # Standardize y by SD for numerically well-conditioned optimization, then rescale by y_var
    y_std = (y - float(np.mean(y))) / np.sqrt(y_var)
    x_vec = np.ones(n, dtype=float)

    # Build sparse indicator columns Z = [Z_1, ..., Z_K]
    z_blocks = []
    block_slices: dict[str, slice] = {}
    col_offset = 0
    for k in keys:
        _, inv = np.unique(factor_arrays[k], return_inverse=True)
        n_lvl = int(inv.max()) + 1
        blk = np.zeros((n, n_lvl), dtype=float)
        blk[np.arange(n), inv] = 1.0
        z_blocks.append(blk)
        block_slices[k] = slice(col_offset, col_offset + n_lvl)
        col_offset += n_lvl

    Z = np.hstack(z_blocks)
    q_total = Z.shape[1]

    # Precompute sufficient statistics ONCE
    ZtZ = Z.T @ Z
    Zty = Z.T @ y_std
    Ztx = Z.T @ x_vec
    yty = float(y_std @ y_std)
    xty = float(x_vec @ y_std)
    xtx = float(n)
    eye_q = np.eye(q_total, dtype=float)

    def neg2_reml(params: np.ndarray) -> float:
        # params: [sd_1, ..., sd_K, sd_e] >= 0 (with sd_e >= 1e-4)
        sds = params[:-1]
        se2 = float(params[-1] ** 2)
        if se2 <= 1e-10:
            return 1e12
        g_half = np.empty(q_total, dtype=float)
        for k_i, k_name in enumerate(keys):
            g_half[block_slices[k_name]] = sds[k_i]

        # M = I_Q + (1/se2) * diag(g_half) @ ZtZ @ diag(g_half)
        M = eye_q + (ZtZ * np.outer(g_half, g_half)) / se2
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            return 1e12

        logdet_V = n * np.log(se2) + 2.0 * float(np.sum(np.log(np.diag(L))))

        def quad_form(a_dot_b: float, Zta: np.ndarray, Ztb: np.ndarray) -> float:
            wa = g_half * Zta
            wb = g_half * Ztb
            u_a = np.linalg.solve(L, wa)
            u_b = np.linalg.solve(L, wb)
            return a_dot_b / se2 - float(u_a @ u_b) / (se2 * se2)

        xtVinvx = quad_form(xtx, Ztx, Ztx)
        if xtVinvx <= 1e-12:
            return 1e12
        xtVinvy = quad_form(xty, Ztx, Zty)
        ytVinvy = quad_form(yty, Zty, Zty)

        beta = xtVinvy / xtVinvx
        rVinvy = ytVinvy - 2.0 * beta * xtVinvy + (beta ** 2) * xtVinvx
        return float(logdet_V + np.log(xtVinvx) + max(rVinvy, 0.0))

    init = np.array([0.3] * len(keys) + [0.7], dtype=float)
    bounds = [(0.0, 5.0)] * len(keys) + [(1e-3, 5.0)]
    res = minimize(neg2_reml, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})

    if res.success or np.isfinite(res.fun):
        est_vars = {k: float((res.x[i] ** 2) * y_var) for i, k in enumerate(keys)}
        est_resid = float((res.x[-1] ** 2) * y_var)
        return est_vars, est_resid, "exact_woodbury_reml"

    return {k: 0.0 for k in keys}, y_var, "reml_fallback"


def compute_variance_decomposition(
    df: pd.DataFrame,
    regions_cfg: list[dict[str, Any]],
) -> pd.DataFrame:
    """Partition non-biological variance across vendor, scanner, field strength, motion, and within-scanner noise.

    Uses within-subject demeaned volumes across the repeated-measures cohorts (ON-Harmony,
    FTHP, MR-ART) so true inter-subject biological anatomy is removed cleanly before
    estimating crossed random-effect variance components via exact Woodbury-Cholesky REML.
    """
    rep_cohorts = df[df["cohort"].isin(["on_harmony", "fthp", "mr_art"])].copy()
    if rep_cohorts.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for model, m_grp in rep_cohorts.groupby("model", sort=True):
        for r_info in regions_cfg:
            region = r_info["key"]
            if region == "etiv":
                continue

            for norm_mode, col_name in [("raw", region), ("etiv_res", f"{region}__etiv_res")]:
                if col_name not in m_grp.columns:
                    continue
                sub = m_grp[
                    ["cohort", "subject_id", "vendor", "scanner_id", "field_strength_t", "motion_condition", col_name]
                ].dropna(subset=[col_name]).copy()
                # Keep subjects with >=2 scans so subject baseline is removed exactly
                sub["_subj_key"] = sub["cohort"].astype(str) + "__" + sub["subject_id"].astype(str)
                scounts = sub.groupby("_subj_key")[col_name].transform("count")
                sub = sub[scounts >= 2].copy()
                if len(sub) < 12:
                    continue

                # Demean within each subject (removes inter-individual biological variance)
                sub["y_nonbio"] = sub[col_name] - sub.groupby("_subj_key")[col_name].transform("mean")
                sub["vendor_f"] = sub["vendor"].fillna("Unknown").astype(str)
                sub["scanner_f"] = sub["scanner_id"].fillna("Unknown").astype(str)
                sub["field_f"] = sub["field_strength_t"].round(1).fillna(-1.0).astype(str)
                sub["motion_f"] = sub["motion_condition"].replace("", "STAND").fillna("STAND").astype(str)

                factors: dict[str, np.ndarray] = {}
                if sub["vendor_f"].nunique() >= 2:
                    factors["vendor"] = sub["vendor_f"].to_numpy()
                if sub["scanner_f"].nunique() >= 2:
                    factors["scanner"] = sub["scanner_f"].to_numpy()
                if sub["field_f"].nunique() >= 2:
                    factors["field_strength"] = sub["field_f"].to_numpy()
                if sub["motion_f"].nunique() >= 2:
                    factors["motion"] = sub["motion_f"].to_numpy()

                if not factors:
                    continue

                est_vars, est_resid, fit_method = _fit_exact_reml_vc(
                    sub["y_nonbio"].to_numpy(dtype=float),
                    factors,
                )
                var_comp: dict[str, float] = {
                    "vendor": float(est_vars.get("vendor", 0.0)),
                    "scanner": float(est_vars.get("scanner", 0.0)),
                    "field_strength": float(est_vars.get("field_strength", 0.0)),
                    "motion": float(est_vars.get("motion", 0.0)),
                    "within_scanner_noise": float(max(est_resid, 0.0)),
                }

                total_v = sum(var_comp.values())
                rows.append(
                    {
                        "model": model,
                        "region": region,
                        "norm_mode": norm_mode,
                        "n_scans": int(len(sub)),
                        "fit_method": fit_method,
                        "var_vendor": var_comp["vendor"],
                        "var_scanner": var_comp["scanner"],
                        "var_field_strength": var_comp["field_strength"],
                        "var_motion": var_comp["motion"],
                        "var_within_scanner_noise": var_comp["within_scanner_noise"],
                        "var_total_nonbio": total_v,
                        "pct_vendor": 100.0 * var_comp["vendor"] / total_v if total_v > 0 else np.nan,
                        "pct_scanner": 100.0 * var_comp["scanner"] / total_v if total_v > 0 else np.nan,
                        "pct_field_strength": 100.0 * var_comp["field_strength"] / total_v if total_v > 0 else np.nan,
                        "pct_motion": 100.0 * var_comp["motion"] / total_v if total_v > 0 else np.nan,
                        "pct_within_scanner_noise": 100.0 * var_comp["within_scanner_noise"] / total_v if total_v > 0 else np.nan,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Silent Failure QC Audit (SynthSeg --qc & MRIQC ROC-AUC)
# ---------------------------------------------------------------------------


def evaluate_qc_roc(
    y_true: np.ndarray,
    risk_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20260401,
) -> dict[str, float]:
    """Compute ROC-AUC (with bootstrap 95% CI), Youden-optimal sensitivity & specificity."""
    mask = np.isfinite(y_true) & np.isfinite(risk_score)
    yt = y_true[mask].astype(int)
    ys = risk_score[mask].astype(float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos < 1 or n_neg < 1:
        return {
            "n_eval": int(yt.size),
            "n_failures": n_pos,
            "failure_rate": float(n_pos / yt.size) if yt.size > 0 else np.nan,
            "roc_auc": np.nan,
            "auc_ci_lo": np.nan,
            "auc_ci_hi": np.nan,
            "youden_sensitivity": np.nan,
            "youden_specificity": np.nan,
            "youden_threshold_risk": np.nan,
        }

    auc = float(roc_auc_score(yt, ys))
    fpr, tpr, thresholds = roc_curve(yt, ys)
    youden = tpr - fpr
    best_i = int(np.argmax(youden))
    sens = float(tpr[best_i])
    spec = float(1.0 - fpr[best_i])
    thr = float(thresholds[best_i])

    # Vectorized tie-aware Mann-Whitney U ROC-AUC bootstrap (exact match to roc_auc_score, ~100x faster)
    rng = np.random.default_rng(seed)
    n = yt.size
    n_b = min(n_boot, 1000)
    idx = rng.integers(0, n, size=(n_b, n))
    yt_b = yt[idx]
    ys_b = ys[idx]
    n1 = yt_b.sum(axis=1)
    valid_b = (n1 > 0) & (n1 < n)
    if int(valid_b.sum()) >= 20:
        yt_v = yt_b[valid_b]
        ys_v = ys_b[valid_b]
        n1_v = n1[valid_b].astype(float)
        n0_v = float(n) - n1_v
        ranks = stats.rankdata(ys_v, axis=1)
        rank_sum_pos = (ranks * yt_v).sum(axis=1)
        aucs = (rank_sum_pos - n1_v * (n1_v + 1.0) / 2.0) / (n1_v * n0_v)
        ci_lo = float(np.percentile(aucs, 2.5))
        ci_hi = float(np.percentile(aucs, 97.5))
    else:
        ci_lo = np.nan
        ci_hi = np.nan

    return {
        "n_eval": int(n),
        "n_failures": n_pos,
        "failure_rate": float(n_pos / n),
        "roc_auc": auc,
        "auc_ci_lo": ci_lo,
        "auc_ci_hi": ci_hi,
        "youden_sensitivity": sens,
        "youden_specificity": spec,
        "youden_threshold_risk": thr,
    }


def compute_silent_failure_audit(
    oh_pairs: pd.DataFrame,
    ma_pairs: pd.DataFrame,
    stats_cfg: dict[str, Any],
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit SynthSeg --qc and MR-ART MRIQC IQMs for detecting |Scanner-Years|>=3 or |Motion-Years|>=3."""
    thresh = float(stats_cfg.get("silent_failure_years_threshold", 3.0))
    roc_rows: list[dict[str, Any]] = []
    strat_rows: list[dict[str, Any]] = []
    scan_level_frames: list[pd.DataFrame] = []

    # Higher value = worse quality risk score direction
    # For SynthSeg QC (0..1, higher is better), risk = 1 - qc
    # For MRIQC: higher cjv/efc/qi_1/fwhm_avg = worse; higher cnr/snr_total = better
    qc_metric_specs = [
        ("qc_mean", -1.0),
        ("qc_min", -1.0),
        ("qc_hipp_amyg", -1.0),
        ("mriqc_cjv", +1.0),
        ("mriqc_efc", +1.0),
        ("mriqc_qi_1", +1.0),
        ("mriqc_fwhm_avg", +1.0),
        ("mriqc_cnr", -1.0),
        ("mriqc_snr_total", -1.0),
    ]

    for source_name, pair_df, years_col in [
        ("on_harmony_scanner_swap", oh_pairs, "abs_scanner_years"),
        ("mr_art_head_motion", ma_pairs, "abs_motion_years"),
    ]:
        if pair_df.empty or years_col not in pair_df.columns:
            continue

        # Focus on raw primary hippocampus + all primary regions combined for scan-level export
        sl = pair_df[pair_df["norm_mode"] == "raw"].copy()
        sl["source"] = source_name
        sl["abs_atrophy_years"] = sl[years_col]
        sl["is_silent_failure"] = (sl["abs_atrophy_years"] >= thresh).astype(int)
        keep_sl = [
            c
            for c in [
                "source",
                "model",
                "region",
                "subject_id",
                "condition",
                "pair_label",
                "clinical_artefact_score",
                "abs_atrophy_years",
                "is_silent_failure",
                "qc_mean",
                "qc_min",
                "qc_hipp_amyg",
                "mriqc_cjv",
                "mriqc_efc",
                "mriqc_cnr",
                "mriqc_snr_total",
            ]
            if c in sl.columns
        ]
        scan_level_frames.append(sl[keep_sl])

        for (model, region), grp in sl.groupby(["model", "region"], sort=True):
            for metric_col, sign_dir in qc_metric_specs:
                if metric_col not in grp.columns or grp[metric_col].notna().sum() < 4:
                    continue
                risk = sign_dir * grp[metric_col].to_numpy(dtype=float)
                res = evaluate_qc_roc(
                    y_true=grp["is_silent_failure"].to_numpy(dtype=float),
                    risk_score=risk,
                    n_boot=min(n_boot, 1000),
                    seed=seed,
                )
                # Sensitivity/specificity at standard SynthSeg QC cutoff 0.65 (flag if qc < 0.65)
                sens_065 = np.nan
                spec_065 = np.nan
                if metric_col.startswith("qc_"):
                    v = grp.dropna(subset=[metric_col, "is_silent_failure"])
                    pos = v[v["is_silent_failure"] == 1]
                    neg = v[v["is_silent_failure"] == 0]
                    if len(pos) > 0:
                        sens_065 = float((pos[metric_col] < 0.65).mean())
                    if len(neg) > 0:
                        spec_065 = float((neg[metric_col] >= 0.65).mean())

                roc_rows.append(
                    {
                        "source": source_name,
                        "model": model,
                        "region": region,
                        "qc_metric": metric_col,
                        "threshold_years": thresh,
                        **res,
                        "sens_at_qc_0p65": sens_065,
                        "spec_at_qc_0p65": spec_065,
                    }
                )

            # MR-ART stratification by clinical artefact score (1, 2, 3)
            if source_name == "mr_art_head_motion" and "clinical_artefact_score" in grp.columns:
                for score_val, s_grp in grp.dropna(subset=["clinical_artefact_score"]).groupby(
                    "clinical_artefact_score", sort=True
                ):
                    qc_vals = s_grp["qc_mean"].dropna() if "qc_mean" in s_grp.columns else pd.Series(dtype=float)
                    strat_rows.append(
                        {
                            "model": model,
                            "region": region,
                            "clinical_artefact_score": int(round(float(score_val))),
                            "n_scans": int(len(s_grp)),
                            "mean_abs_motion_years": float(s_grp["abs_atrophy_years"].mean()),
                            "median_abs_motion_years": float(s_grp["abs_atrophy_years"].median()),
                            "pct_ge_3_years": 100.0 * float(s_grp["is_silent_failure"].mean()),
                            "mean_qc_mean": float(qc_vals.mean()) if not qc_vals.empty else np.nan,
                            "pct_passing_qc_0p65_despite_ge_3yr": (
                                100.0
                                * float(
                                    (
                                        (s_grp["is_silent_failure"] == 1) & (s_grp["qc_mean"] >= 0.65)
                                    ).mean()
                                )
                                if "qc_mean" in s_grp.columns and s_grp["qc_mean"].notna().any()
                                else np.nan
                            ),
                        }
                    )

    scan_level_df = pd.concat(scan_level_frames, ignore_index=True) if scan_level_frames else pd.DataFrame()
    return pd.DataFrame(roc_rows), pd.DataFrame(strat_rows), scan_level_df


# ---------------------------------------------------------------------------
# 9. Actionable Clinical Physics Recalibration (LOSO Travelling-Subject k=3,5,10)
# ---------------------------------------------------------------------------


def compute_loso_recalibration(
    oh_pairs: pd.DataFrame,
    stats_cfg: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Leave-One-Subject-Out travelling-subject vendor-offset subtraction on ON-Harmony (k=3, 5, 10)."""
    if oh_pairs.empty:
        return pd.DataFrame()

    k_list = [int(k) for k in stats_cfg.get("loso_calibration_k", [3, 5, 10])]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for (model, region, norm_mode, pair_label), grp in oh_pairs.groupby(
        ["model", "region", "norm_mode", "pair_label"], sort=True
    ):
        sub = grp.dropna(subset=["diff_mm3", "scanner_years"]).drop_duplicates("subject_id").reset_index(drop=True)
        n_subj = len(sub)
        if n_subj < 3:
            continue

        diffs = sub["diff_mm3"].to_numpy(dtype=float)
        sy = sub["scanner_years"].to_numpy(dtype=float)
        # Constant scaling factor from mm3 to scanner_years for this (model, region, norm_mode)
        valid_scale = np.abs(diffs) > 1e-9
        yr_per_mm3 = float(np.median(sy[valid_scale] / diffs[valid_scale])) if np.any(valid_scale) else np.nan

        before_mae_mm3 = float(np.mean(np.abs(diffs)))
        before_rmse_mm3 = float(np.sqrt(np.mean(diffs ** 2)))
        before_bias_mm3 = float(np.mean(diffs))
        before_mae_yr = float(np.mean(np.abs(sy)))

        for k in k_list:
            k_eff = min(k, n_subj - 1)
            n_mc = 50 if (n_subj - 1 > k_eff) else 1
            resid_all = []
            for i in range(n_subj):
                train_idx = [j for j in range(n_subj) if j != i]
                for _ in range(n_mc):
                    if len(train_idx) > k_eff:
                        chosen = rng.choice(train_idx, size=k_eff, replace=False)
                    else:
                        chosen = train_idx
                    offset = float(np.mean(diffs[chosen]))
                    resid_all.append(diffs[i] - offset)

            resid_arr = np.asarray(resid_all, dtype=float)
            after_mae_mm3 = float(np.mean(np.abs(resid_arr)))
            after_rmse_mm3 = float(np.sqrt(np.mean(resid_arr ** 2)))
            after_bias_mm3 = float(np.mean(resid_arr))
            after_mae_yr = float(np.mean(np.abs(resid_arr * yr_per_mm3))) if np.isfinite(yr_per_mm3) else np.nan
            pct_red_mae = (
                100.0 * (before_mae_mm3 - after_mae_mm3) / before_mae_mm3
                if before_mae_mm3 > 1e-9
                else np.nan
            )

            rows.append(
                {
                    "model": model,
                    "region": region,
                    "norm_mode": norm_mode,
                    "pair_label": pair_label,
                    "n_total_subjects": int(n_subj),
                    "k_requested": int(k),
                    "k_effective": int(k_eff),
                    "before_mae_mm3": before_mae_mm3,
                    "after_mae_mm3": after_mae_mm3,
                    "before_rmse_mm3": before_rmse_mm3,
                    "after_rmse_mm3": after_rmse_mm3,
                    "before_signed_bias_mm3": before_bias_mm3,
                    "after_signed_bias_mm3": after_bias_mm3,
                    "before_mae_scanner_years": before_mae_yr,
                    "after_mae_scanner_years": after_mae_yr,
                    "mae_reduction_pct": pct_red_mae,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Unified Atrophy Yardstick Summary Table (Feeds Figure 1 & Table 2)
# ---------------------------------------------------------------------------


def build_atrophy_yardstick_table(
    rep_df: pd.DataFrame,
    oh_summary: pd.DataFrame,
    fthp_df: pd.DataFrame,
    ma_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Combine Noise-Years, 3T Cross-Vendor Scanner-Years, 116-Scanner FTHP Spread, and HM1/HM2 Motion-Years."""
    parts: list[dict[str, Any]] = []

    if not rep_df.empty:
        for _, r in rep_df[rep_df["norm_mode"] == "raw"].iterrows():
            parts.append(
                {
                    "source_category": f"Noise-Years ({r['cohort'].upper()} 95% RC)",
                    "source_key": f"noise_{r['cohort']}",
                    "model": r["model"],
                    "region": r["region"],
                    "norm_mode": r["norm_mode"],
                    "estimate_years": r["noise_years"],
                    "ci_lo_years": r["noise_years_ci_lo"],
                    "ci_hi_years": r["noise_years_ci_hi"],
                    "mci_equiv_years": r["mci_equiv_years"],
                    "n_units": r["n_clusters"],
                }
            )

    if not oh_summary.empty:
        for _, r in oh_summary[oh_summary["norm_mode"] == "raw"].iterrows():
            parts.append(
                {
                    "source_category": "3T Cross-Vendor Scanner-Years (ON-Harmony)",
                    "source_key": "vendor_3t_on_harmony",
                    "model": r["model"],
                    "region": r["region"],
                    "norm_mode": r["norm_mode"],
                    "estimate_years": r["mean_abs_scanner_years"],
                    "ci_lo_years": r["abs_scanner_years_ci_lo"],
                    "ci_hi_years": r["abs_scanner_years_ci_hi"],
                    "mci_equiv_years": r["mci_equiv_years"],
                    "n_units": r["n_subjects"],
                }
            )

    if not fthp_df.empty:
        for _, r in fthp_df[fthp_df["norm_mode"] == "raw"].iterrows():
            parts.append(
                {
                    "source_category": "116-Scanner Clinical Spread (FTHP 1 SD)",
                    "source_key": "fthp_116_sd",
                    "model": r["model"],
                    "region": r["region"],
                    "norm_mode": r["norm_mode"],
                    "estimate_years": r["scanner_sd_years"],
                    "ci_lo_years": r["scanner_sd_years_ci_lo"],
                    "ci_hi_years": r["scanner_sd_years_ci_hi"],
                    "mci_equiv_years": r["mci_equiv_years_sd"],
                    "n_units": r["n_scanners"],
                }
            )

    if not ma_summary.empty:
        for _, r in ma_summary[ma_summary["norm_mode"] == "raw"].iterrows():
            parts.append(
                {
                    "source_category": f"Head Motion {r['condition']} (MR-ART)",
                    "source_key": f"motion_{str(r['condition']).lower()}",
                    "model": r["model"],
                    "region": r["region"],
                    "norm_mode": r["norm_mode"],
                    "estimate_years": r["mean_motion_years"],
                    "ci_lo_years": r["motion_years_ci_lo"],
                    "ci_hi_years": r["motion_years_ci_hi"],
                    "mci_equiv_years": r["mci_equiv_years"],
                    "n_units": r["n_subjects"],
                }
            )

    return pd.DataFrame(parts)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_stats_engine(
    master_long_path: Path,
    out_dir: Path,
    config_path: Path | None = None,
    n_boot_override: int | None = None,
) -> dict[str, Any]:
    cfg = load_cohorts_config(config_path)
    regions_cfg = cfg["primary_regions"]
    stats_cfg = cfg["statistics"]
    seed = int(cfg.get("project", {}).get("seed", 20260401))
    n_boot = int(n_boot_override if n_boot_override is not None else stats_cfg.get("bootstrap_resamples", 10000))
    mci_rate_pct = float(stats_cfg.get("mci_ad_hippocampus_annual_pct_loss", 3.5))

    if master_long_path.suffix == ".parquet":
        master = pd.read_parquet(master_long_path)
    else:
        master = pd.read_csv(master_long_path)

    primary_keys = [r["key"] for r in regions_cfg]
    if "fthp_exclude" in master.columns:
        drop_mask = (master["cohort"] == "fthp") & (
            pd.to_numeric(master["fthp_exclude"], errors="coerce").fillna(0).astype(int) == 1
        )
        n_drop = int(drop_mask.sum())
        if n_drop > 0:
            print(f"[05_stats_engine] Excluding {n_drop} FTHP author-flagged rows (fthp_exclude==1: postprocessing-only duplicates / DICOM discrepancy)")
            master = master[~drop_mask].reset_index(drop=True)
    master, etiv_params = add_etiv_adjusted_columns(master, primary_keys)

    print(f"[05_stats_engine] Loaded {len(master)} rows across models={sorted(master['model'].unique().tolist())}, n_boot={n_boot}")

    # 1. IXI normative aging curves
    ixi_slopes, ixi_curves, normative_lookup = fit_ixi_normative_models(master, regions_cfg, stats_cfg)

    # 2. Within-scanner repeatability noise & 95% RC
    rep_df = compute_within_scanner_repeatability(
        master, regions_cfg, normative_lookup, mci_rate_pct, n_boot, seed
    )

    # 3. ON-Harmony 3T cross-vendor signed bias & vendor matrix
    oh_summary, oh_matrix, oh_pairs = compute_on_harmony_vendor_shifts(
        master, regions_cfg, normative_lookup, mci_rate_pct, n_boot, seed
    )

    # 4. FTHP 116-scanner clinical spread
    fthp_df = compute_fthp_clinical_spread(
        master, regions_cfg, normative_lookup, mci_rate_pct, n_boot, seed
    )

    # 5. MR-ART graded head motion + age tertiles & >=45y subgroup
    ma_summary, ma_strat, ma_pairs = compute_mr_art_motion_shifts(
        master, regions_cfg, normative_lookup, stats_cfg, n_boot, seed
    )

    # 6. Clinical decision-flip rates
    flips_df, traj_df = compute_decision_flip_rates(oh_pairs, ma_pairs, stats_cfg, n_boot, seed)

    # 7. Variance decomposition (LME)
    var_df = compute_variance_decomposition(master, regions_cfg)

    # 8. Silent failure QC audit (SynthSeg --qc & MRIQC)
    qc_roc_df, qc_strat_df, qc_scan_df = compute_silent_failure_audit(
        oh_pairs, ma_pairs, stats_cfg, n_boot, seed
    )

    # 9. Actionable LOSO travelling-subject recalibration (k=3, 5, 10)
    loso_df = compute_loso_recalibration(oh_pairs, stats_cfg, seed)

    # 10. Unified Atrophy Yardstick table
    yardstick_df = build_atrophy_yardstick_table(rep_df, oh_summary, fthp_df, ma_summary)

    # Save all CSV outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "ixi_normative_slopes.csv": ixi_slopes,
        "ixi_normative_curves.csv": ixi_curves,
        "repeatability_noise.csv": rep_df,
        "on_harmony_vendor_swaps.csv": oh_summary,
        "on_harmony_vendor_matrix.csv": oh_matrix,
        "fthp_clinical_spread.csv": fthp_df,
        "mr_art_motion_shifts.csv": ma_summary,
        "mr_art_motion_age_stratified.csv": ma_strat,
        "atrophy_yardstick_summary.csv": yardstick_df,
        "decision_flip_rates.csv": flips_df,
        "decision_flip_trajectories.csv": traj_df,
        "variance_decomposition.csv": var_df,
        "silent_failure_qc_roc.csv": qc_roc_df,
        "silent_failure_mr_art_stratified.csv": qc_strat_df,
        "silent_failure_scan_level.csv": qc_scan_df,
        "loso_recalibration.csv": loso_df,
    }
    for fname, df_out in outputs.items():
        df_out.to_csv(out_dir / fname, index=False)

    summary_payload = {
        "n_rows_master_long": int(len(master)),
        "cohorts_present": sorted(master["cohort"].dropna().unique().tolist()),
        "models_present": sorted(master["model"].dropna().unique().tolist()),
        "bootstrap_resamples": n_boot,
        "mci_ad_hippocampus_annual_pct_loss": mci_rate_pct,
        "table_row_counts": {k: int(len(v)) for k, v in outputs.items()},
        "etiv_residual_params": {
            f"{m}__{r}": {"gamma": g, "mean_etiv": mu}
            for (m, r), (g, mu) in etiv_params.items()
        },
    }
    with open(out_dir / "stats_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"[05_stats_engine] Wrote {len(outputs)} tables + stats_summary.json -> {out_dir}")
    return summary_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete Scanner-Years & Motion-Years statistical engine."
    )
    parser.add_argument(
        "--master-long",
        type=Path,
        default=REPO_ROOT / "results" / "compiled" / "master_long.parquet",
        help="Path to compiled master_long.parquet or master_long.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "tables",
        help="Output directory for statistical CSV tables and stats_summary.json.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "cohorts.yaml",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="Override bootstrap resamples (default: 10000 from configs/cohorts.yaml).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_stats_engine(
        master_long_path=args.master_long,
        out_dir=args.out_dir,
        config_path=args.config,
        n_boot_override=args.n_boot,
    )


if __name__ == "__main__":
    main()
