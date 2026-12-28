#!/usr/bin/env python3
"""04_compile_master_table.py

Joins SynthSeg 2.0 (standard + --robust), FastSurferCNN (--seg_only), SynthSeg --qc
scores, ON-Harmony participants.tsv + BIDS scanner JSONs + session_delays, MR-ART
participants.tsv + derivatives/scores.tsv + MRIQC TSVs, IXI IXI.xls + site codes
(Guys/HH/IOP), and FTHP scan dates/scanner IDs into clean tidy Parquet & CSV tables
under results/compiled/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import REPO_ROOT, load_cohorts_config, load_models_config, strip_nifti_ext


PRIMARY_REGIONS = [
    "bilateral_hippocampus",
    "bilateral_amygdala",
    "bilateral_thalamus",
    "bilateral_caudate",
    "bilateral_lateral_ventricles",
    "cerebral_cortex",
    "cerebral_white_matter",
    "etiv",
]


def canonicalize_vendor(val: Any) -> str:
    """Normalize MRI vendor strings into Siemens / Philips / GE / Other / Unknown."""
    if pd.isna(val) or not str(val).strip():
        return "Unknown"
    s = str(val).strip().lower()
    if "siemens" in s:
        return "Siemens"
    if "philips" in s:
        return "Philips"
    if "ge" in s or "general electric" in s:
        return "GE"
    if "canon" in s or "toshiba" in s:
        return "Canon"
    return str(val).strip()


def canonicalize_sex(val: Any) -> str:
    """Normalize sex coding across BIDS (M/F) and IXI (1=M, 2=F)."""
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip().upper()
    if s in ("M", "MALE", "1", "1.0"):
        return "M"
    if s in ("F", "FEMALE", "2", "2.0"):
        return "F"
    return "Unknown"


def extract_bids_entity(text: str, key: str) -> str:
    m = re.search(rf"(?:^|[/_-]){key}-([A-Za-z0-9]+)", text)
    return f"{key}-{m.group(1)}" if m else ""


def infer_motion_condition(text: str) -> str:
    """Map MR-ART filename/acq tags to canonical STAND / HM1 / HM2."""
    low = text.lower()
    if "headmotion2" in low or "hm2" in low or "motion2" in low:
        return "HM2"
    if "headmotion1" in low or "hm1" in low or "motion1" in low:
        return "HM1"
    if "standard" in low or "stand" in low or "nomotion" in low:
        return "STAND"
    return ""


def _read_tabular_any(path: Path) -> pd.DataFrame:
    """Read TSV, CSV, XLS, or XLSX robustly."""
    suffix = path.suffix.lower()
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".xls", ".xlsx"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported tabular file extension: {path}")


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for lc, orig in lower_map.items():
            if cand.lower() in lc:
                return orig
    return None


def standardize_synthseg_volumes(
    df: pd.DataFrame,
    vol_map: dict[str, list[str]],
    model_label: str,
) -> pd.DataFrame:
    """Map raw SynthSeg 2.0 CSV columns to canonical region volumes (mm3)."""
    if df.empty:
        return pd.DataFrame(columns=["scan_id", "cohort", "model"] + PRIMARY_REGIONS)

    out = pd.DataFrame()
    out["scan_id"] = df["scan_id"].astype(str)
    out["cohort"] = df["cohort"].astype(str) if "cohort" in df.columns else ""
    out["model"] = model_label

    col_lookup = {str(c).strip().lower(): c for c in df.columns}

    def get_col(keys: list[str]) -> pd.Series:
        for k in keys:
            if k.lower() in col_lookup:
                return pd.to_numeric(df[col_lookup[k.lower()]], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype=float)

    for target_key, aliases in vol_map.items():
        out[target_key] = get_col(aliases)

    out["bilateral_hippocampus"] = out["left_hippocampus"] + out["right_hippocampus"]
    out["bilateral_amygdala"] = out["left_amygdala"] + out["right_amygdala"]
    out["bilateral_thalamus"] = out["left_thalamus"] + out["right_thalamus"]
    out["bilateral_caudate"] = out["left_caudate"] + out["right_caudate"]
    out["bilateral_lateral_ventricles"] = (
        out["left_lateral_ventricle"].fillna(0.0)
        + out["right_lateral_ventricle"].fillna(0.0)
        + out["left_inf_lat_vent"].fillna(0.0)
        + out["right_inf_lat_vent"].fillna(0.0)
    )
    # Preserve NaN when both primary lateral ventricle columns are missing
    both_lv_missing = out["left_lateral_ventricle"].isna() & out["right_lateral_ventricle"].isna()
    out.loc[both_lv_missing, "bilateral_lateral_ventricles"] = np.nan

    out["cerebral_cortex"] = out["left_cerebral_cortex"] + out["right_cerebral_cortex"]
    out["cerebral_white_matter"] = (
        out["left_cerebral_white_matter"] + out["right_cerebral_white_matter"]
    )
    out["etiv_native"] = out["etiv"]
    out["etiv_source"] = "synthseg_native"
    return out.drop_duplicates(subset=["scan_id"], keep="last").reset_index(drop=True)


def standardize_synthseg_qc(
    df: pd.DataFrame,
    qc_cols_cfg: list[str],
    prefix: str = "qc",
) -> pd.DataFrame:
    """Extract SynthSeg --qc columns and summary scores (mean, min, hipp+amyg)."""
    if df.empty:
        return pd.DataFrame(columns=["scan_id", f"{prefix}_mean", f"{prefix}_min", f"{prefix}_hipp_amyg"])

    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    out = pd.DataFrame({"scan_id": df["scan_id"].astype(str)})
    numeric_cols: list[str] = []

    for qcol in qc_cols_cfg:
        safe_name = f"{prefix}_" + re.sub(r"[^a-z0-9]+", "_", qcol.lower()).strip("_")
        if qcol.lower() in col_lookup:
            out[safe_name] = pd.to_numeric(df[col_lookup[qcol.lower()]], errors="coerce")
            numeric_cols.append(safe_name)

    if numeric_cols:
        out[f"{prefix}_mean"] = out[numeric_cols].mean(axis=1)
        out[f"{prefix}_min"] = out[numeric_cols].min(axis=1)
    else:
        out[f"{prefix}_mean"] = np.nan
        out[f"{prefix}_min"] = np.nan

    hipp_col = f"{prefix}_hippocampus_amygdala"
    out[f"{prefix}_hipp_amyg"] = out[hipp_col] if hipp_col in out.columns else out[f"{prefix}_mean"]
    return out.drop_duplicates(subset=["scan_id"], keep="last").reset_index(drop=True)


def standardize_fastsurfer_volumes(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize FastSurferCNN --seg_only checkpoint CSVs."""
    if df.empty:
        return pd.DataFrame(columns=["scan_id", "cohort", "model"] + PRIMARY_REGIONS)

    out = pd.DataFrame()
    out["scan_id"] = df["scan_id"].astype(str)
    out["cohort"] = df["cohort"].astype(str) if "cohort" in df.columns else ""
    out["model"] = "fastsurfer_segonly"

    for col in [
        "left_hippocampus",
        "right_hippocampus",
        "left_amygdala",
        "right_amygdala",
        "left_thalamus",
        "right_thalamus",
        "left_caudate",
        "right_caudate",
        "left_lateral_ventricle",
        "right_lateral_ventricle",
        "left_inf_lat_vent",
        "right_inf_lat_vent",
        "left_cerebral_cortex",
        "right_cerebral_cortex",
        "left_cerebral_white_matter",
        "right_cerebral_white_matter",
        "bilateral_hippocampus",
        "bilateral_amygdala",
        "bilateral_thalamus",
        "bilateral_caudate",
        "bilateral_lateral_ventricles",
        "cerebral_cortex",
        "cerebral_white_matter",
        "brain_seg_vol_mm3",
        "brainmask_vol_mm3",
        "etiv",
    ]:
        out[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan

    out["etiv_native"] = out["etiv"]
    out["etiv_source"] = np.where(out["etiv"].notna(), "fastsurfer_native", "pending_join")
    return out.drop_duplicates(subset=["scan_id"], keep="last").reset_index(drop=True)


def load_checkpoint_csvs(directory: Path, pattern: str) -> pd.DataFrame:
    """Concatenate all checkpoint CSVs matching a glob pattern."""
    files = sorted(directory.glob(pattern)) if directory.exists() else []
    frames = []
    for f in files:
        if f.stat().st_size > 0:
            frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def enrich_on_harmony(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Attach ON-Harmony participants.tsv, session_delays, vendor, scanner_id, and repeat flags."""
    sub = df.copy()
    sub["subject_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "sub"))
    sub["session_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "ses"))
    sub["run_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "run"))

    # participants.tsv
    part_path = raw_dir / "participants.tsv"
    if part_path.is_file():
        part = _read_tabular_any(part_path)
        pid_col = _find_col(part, ["participant_id", "subject_id", "subject"])
        age_col = _find_col(part, ["age"])
        sex_col = _find_col(part, ["sex", "gender"])
        if pid_col:
            pmap = pd.DataFrame({"subject_id": part[pid_col].astype(str).str.strip()})
            pmap["age"] = pd.to_numeric(part[age_col], errors="coerce") if age_col else np.nan
            pmap["sex"] = part[sex_col].apply(canonicalize_sex) if sex_col else "Unknown"
            sub = sub.merge(pmap.drop_duplicates("subject_id"), on="subject_id", how="left")

    # session_delays file(s)
    delay_files = sorted(raw_dir.glob("*session_delays*"))
    if delay_files:
        try:
            dtab = _read_tabular_any(delay_files[0])
            pid_c = _find_col(dtab, ["participant_id", "subject_id", "sub"])
            ses_c = _find_col(dtab, ["session_id", "session", "ses"])
            delay_c = _find_col(dtab, ["delay_days", "session_delay", "delay", "days"])
            scan_c = _find_col(dtab, ["scanner_id", "scanner", "site"])
            if pid_c and ses_c:
                dclean = pd.DataFrame(
                    {
                        "subject_id": dtab[pid_c].astype(str).str.strip(),
                        "session_id": dtab[ses_c].astype(str).str.strip(),
                    }
                )
                dclean["session_delay_days"] = (
                    pd.to_numeric(dtab[delay_c], errors="coerce") if delay_c else np.nan
                )
                if scan_c:
                    dclean["delay_scanner_label"] = dtab[scan_c].astype(str).str.strip()
                sub = sub.merge(
                    dclean.drop_duplicates(["subject_id", "session_id"]),
                    on=["subject_id", "session_id"],
                    how="left",
                )
        except Exception:
            pass

    if "age" not in sub.columns:
        sub["age"] = np.nan
    if "sex" not in sub.columns:
        sub["sex"] = "Unknown"
    if "session_delay_days" not in sub.columns:
        sub["session_delay_days"] = np.nan

    sub["vendor"] = sub["Manufacturer"].apply(canonicalize_vendor)
    sub["field_strength_t"] = pd.to_numeric(sub["MagneticFieldStrength"], errors="coerce")

    # Build canonical scanner_id from delay_scanner_label if available, else vendor + model + field
    def make_scanner_id(row: pd.Series) -> str:
        if "delay_scanner_label" in row and pd.notna(row["delay_scanner_label"]) and str(row["delay_scanner_label"]).strip():
            return str(row["delay_scanner_label"]).strip()
        v = str(row.get("vendor", "Unknown"))
        m = str(row.get("ManufacturersModelName", "") or "").strip()
        m_clean = re.sub(r"[^A-Za-z0-9]+", "_", m).strip("_") if m and m.lower() != "nan" else "UnknownModel"
        f_val = row.get("field_strength_t", np.nan)
        f_str = f"{f_val:.1f}T" if pd.notna(f_val) else "unkT"
        return f"{v}_{m_clean}_{f_str}"

    sub["scanner_id"] = sub.apply(make_scanner_id, axis=1)
    sub["site_code"] = sub["scanner_id"]

    # Flag within-scanner repeats (>=2 scans for same subject on same scanner)
    counts = sub.groupby(["subject_id", "scanner_id"])["scan_id"].transform("count")
    sub["is_within_scanner_repeat"] = counts >= 2
    return sub


def enrich_mr_art(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Attach MR-ART participants.tsv, derivatives/scores.tsv, MRIQC IQMs, and motion conditions."""
    sub = df.copy()
    sub["subject_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "sub"))
    sub["session_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "ses"))
    sub["run_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "run"))
    sub["bids_stem"] = sub["rel_path"].apply(lambda p: strip_nifti_ext(Path(str(p)).name))
    sub["motion_condition"] = sub["bids_stem"].apply(infer_motion_condition)

    # participants.tsv
    part_path = raw_dir / "participants.tsv"
    if part_path.is_file():
        part = _read_tabular_any(part_path)
        pid_col = _find_col(part, ["participant_id", "subject_id"])
        age_col = _find_col(part, ["age"])
        sex_col = _find_col(part, ["sex", "gender"])
        if pid_col:
            pmap = pd.DataFrame({"subject_id": part[pid_col].astype(str).str.strip()})
            pmap["age"] = pd.to_numeric(part[age_col], errors="coerce") if age_col else np.nan
            pmap["sex"] = part[sex_col].apply(canonicalize_sex) if sex_col else "Unknown"
            sub = sub.merge(pmap.drop_duplicates("subject_id"), on="subject_id", how="left")

    # derivatives/scores.tsv (clinical artefact score 1/2/3) + per-subject sub-*/*_scans.tsv fallback
    score_frames = []
    scores_path = raw_dir / "derivatives" / "scores.tsv"
    if scores_path.is_file():
        sc = _read_tabular_any(scores_path)
        name_col = _find_col(sc, ["bids_name", "filename", "scan", "image", "subject"])
        score_col = _find_col(sc, ["scores", "score", "clinical_artefact_score", "artefact_score", "rating"])
        if name_col and score_col:
            score_frames.append(
                pd.DataFrame(
                    {
                        "bids_stem": sc[name_col].astype(str).apply(lambda x: strip_nifti_ext(Path(x.strip()).name)),
                        "clinical_artefact_score": pd.to_numeric(sc[score_col], errors="coerce"),
                    }
                )
            )
    for scans_tsv in sorted(raw_dir.glob("sub-*/*_scans.tsv")):
        try:
            st = _read_tabular_any(scans_tsv)
            name_col = _find_col(st, ["filename", "bids_name"])
            score_col = _find_col(st, ["scores", "score", "artefact_score", "rating"])
            if name_col and score_col:
                score_frames.append(
                    pd.DataFrame(
                        {
                            "bids_stem": st[name_col].astype(str).apply(lambda x: strip_nifti_ext(Path(x.strip()).name)),
                            "clinical_artefact_score": pd.to_numeric(st[score_col], errors="coerce"),
                        }
                    )
                )
        except Exception:
            continue
    if score_frames:
        sc_all = pd.concat(score_frames, ignore_index=True).dropna(subset=["clinical_artefact_score"])
        sub = sub.merge(sc_all.drop_duplicates("bids_stem", keep="first"), on="bids_stem", how="left")

    # derivatives/mriqc*/*.tsv (MR-ART ds004173 uses derivatives/mriqc-0.16.1/group_T1w.tsv or derivatives/mriqc/)
    deriv_dir = raw_dir / "derivatives"
    if deriv_dir.is_dir():
        iqm_frames = []
        for tsv in sorted(deriv_dir.glob("mriqc*/*.tsv")):
            try:
                iq = _read_tabular_any(tsv)
                name_c = _find_col(iq, ["bids_name", "filename"])
                if not name_c:
                    continue
                iq["bids_stem"] = iq[name_c].astype(str).apply(lambda x: strip_nifti_ext(Path(x.strip()).name))
                keep_iqms = [
                    "cjv",
                    "cnr",
                    "efc",
                    "fber",
                    "fwhm_avg",
                    "inu_med",
                    "qi_1",
                    "qi_2",
                    "snr_total",
                    "snr_gm",
                    "snr_wm",
                    "snrd_total",
                    "wm2max",
                ]
                selected = ["bids_stem"] + [c for c in keep_iqms if c in iq.columns]
                iq_sub = iq[selected].copy()
                rename_map = {c: f"mriqc_{c}" for c in selected if c != "bids_stem"}
                iq_sub = iq_sub.rename(columns=rename_map)
                iqm_frames.append(iq_sub)
            except Exception:
                continue
        if iqm_frames:
            iqm_all = pd.concat(iqm_frames, ignore_index=True).drop_duplicates("bids_stem", keep="last")
            sub = sub.merge(iqm_all, on="bids_stem", how="left")

    if "age" not in sub.columns:
        sub["age"] = np.nan
    if "sex" not in sub.columns:
        sub["sex"] = "Unknown"
    if "clinical_artefact_score" not in sub.columns:
        sub["clinical_artefact_score"] = np.nan

    sub["vendor"] = sub["Manufacturer"].apply(canonicalize_vendor)
    sub.loc[sub["vendor"] == "Unknown", "vendor"] = "Siemens"  # MR-ART single 3T Siemens Magnetom Prisma
    sub["field_strength_t"] = pd.to_numeric(sub["MagneticFieldStrength"], errors="coerce").fillna(3.0)
    sub["scanner_id"] = "MRART_Siemens_Prisma_3T"
    sub["site_code"] = "MRART"
    sub["is_within_scanner_repeat"] = False
    return sub


def enrich_ixi(df: pd.DataFrame, raw_dir: Path, ixi_sites_cfg: dict[str, Any]) -> pd.DataFrame:
    """Attach IXI.xls demographics and Guys/HH/IOP scanner metadata."""
    sub = df.copy()

    def parse_ixi_id(rel_path: str) -> int | None:
        m = re.search(r"IXI(\d+)", str(rel_path), flags=re.IGNORECASE)
        return int(m.group(1)) if m else None

    def parse_ixi_site(rel_path: str) -> str:
        upper = str(rel_path).upper()
        for site_key in ixi_sites_cfg.keys():
            if f"-{site_key.upper()}-" in upper or f"_{site_key.upper()}_" in upper:
                return site_key
        return "Unknown"

    sub["ixi_num_id"] = sub["rel_path"].apply(parse_ixi_id)
    sub["subject_id"] = sub["ixi_num_id"].apply(lambda x: f"IXI{int(x):03d}" if pd.notna(x) else "")
    sub["site_code"] = sub["rel_path"].apply(parse_ixi_site)
    sub["session_id"] = "ses-01"
    sub["run_id"] = "run-01"

    # Load IXI.xls / IXI.xlsx / IXI.csv
    meta_candidates = [
        raw_dir / "IXI.xls",
        raw_dir / "IXI.xlsx",
        raw_dir / "IXI.csv",
        raw_dir / "IXI.tsv",
    ]
    meta_file = next((p for p in meta_candidates if p.is_file()), None)
    if meta_file is not None:
        ix = _read_tabular_any(meta_file)
        id_c = _find_col(ix, ["IXI_ID", "ixi_id", "subject_id"])
        age_c = _find_col(ix, ["AGE", "age"])
        sex_c = _find_col(ix, ["SEX_ID (1=m, 2=f)", "SEX_ID", "sex"])
        if id_c:
            ix_clean = pd.DataFrame(
                {
                    "ixi_num_id": pd.to_numeric(ix[id_c], errors="coerce"),
                    "age": pd.to_numeric(ix[age_c], errors="coerce") if age_col_ok(age_c) else np.nan,
                    "sex": ix[sex_c].apply(canonicalize_sex) if sex_c else "Unknown",
                }
            ).dropna(subset=["ixi_num_id"])
            ix_clean["ixi_num_id"] = ix_clean["ixi_num_id"].astype(int)
            sub = sub.merge(ix_clean.drop_duplicates("ixi_num_id"), on="ixi_num_id", how="left")

    if "age" not in sub.columns:
        sub["age"] = np.nan
    if "sex" not in sub.columns:
        sub["sex"] = "Unknown"

    sub["vendor"] = sub["site_code"].apply(
        lambda s: ixi_sites_cfg.get(s, {}).get("vendor", "Unknown")
    )
    sub["field_strength_t"] = sub["site_code"].apply(
        lambda s: ixi_sites_cfg.get(s, {}).get("field_strength_t", np.nan)
    )
    sub["scanner_id"] = sub["site_code"].apply(
        lambda s: (
            f"IXI_{s}_{ixi_sites_cfg[s]['field_strength_t']}T_{ixi_sites_cfg[s]['vendor']}"
            if s in ixi_sites_cfg
            else "IXI_Unknown"
        )
    )
    sub["is_within_scanner_repeat"] = False
    return sub


def age_col_ok(col: str | None) -> bool:
    return col is not None


def enrich_fthp(df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """Attach FTHP scan dates/ages, 116 scanner IDs, vendor/field metadata, and within-session repeats."""
    sub = df.copy()
    sub["subject_id"] = sub["rel_path"].apply(
        lambda p: extract_bids_entity(str(p), "sub") or "sub-FTHP01"
    )
    sub["session_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "ses"))
    sub["run_id"] = sub["rel_path"].apply(lambda p: extract_bids_entity(str(p), "run"))
    sub["bids_stem"] = sub["rel_path"].apply(lambda p: strip_nifti_ext(Path(str(p)).name))

    # Search for FTHP metadata tables: FTHP_Metadata.xlsx (Kaggle official) + BIDS TSV/CSV fallbacks
    meta_files = (
        sorted(raw_dir.rglob("*Metadata*.xlsx"))
        + sorted(raw_dir.rglob("*metadata*.xlsx"))
        + sorted(raw_dir.rglob("*fthp*.xlsx"))
        + sorted(raw_dir.rglob("*scans*.tsv"))
        + sorted(raw_dir.rglob("*sessions*.tsv"))
        + sorted(raw_dir.rglob("*metadata*.csv"))
        + sorted(raw_dir.rglob("*fthp*.csv"))
    )
    # Deduplicate preserving order
    seen_mf: set[Path] = set()
    uniq_meta_files = []
    for mf in meta_files:
        if mf not in seen_mf:
            seen_mf.add(mf)
            uniq_meta_files.append(mf)

    date_map: dict[str, Any] = {}
    scanner_map: dict[str, str] = {}
    site_map: dict[str, str] = {}
    session_map: dict[str, str] = {}
    repeat_map: dict[str, str] = {}
    vendor_map: dict[str, str] = {}
    field_map: dict[str, float] = {}
    age_map: dict[str, float] = {}
    sex_map: dict[str, str] = {}
    exclude_map: dict[str, int] = {}

    for mf in uniq_meta_files:
        try:
            mt = _read_tabular_any(mf)
        except Exception:
            continue
        key_c = _find_col(mt, ["scanID", "scan_id", "filename", "bids_name", "session_id", "ses"])
        date_c = _find_col(mt, ["acq_time", "scan_date", "date", "acquisition_date"])
        sc_c = _find_col(mt, ["scannerID", "scanner_id", "scanner", "device_serial"])
        site_c = _find_col(mt, ["siteID", "site_id", "site"])
        ses_c = _find_col(mt, ["sessionID", "session_id", "session"])
        rep_c = _find_col(mt, ["repeatID", "repeat_id", "run"])
        ven_c = _find_col(mt, ["manufacturer", "vendor"])
        fld_c = _find_col(mt, ["fieldStrength", "magnetic_field_strength", "field_strength", "field_strength_t"])
        age_c = _find_col(mt, ["age"])
        sex_c = _find_col(mt, ["sex"])
        exc_c = _find_col(mt, ["exclude"])
        if not key_c:
            continue

        for _, r in mt.iterrows():
            raw_val = r[key_c]
            if pd.isna(raw_val):
                continue
            raw_k = str(raw_val).strip()
            keys = {raw_k, strip_nifti_ext(Path(raw_k).name)}
            # Handle numeric scanID (e.g. 0 or 0.0 -> "0")
            try:
                num_k = str(int(float(raw_k)))
                keys.add(num_k)
            except (ValueError, TypeError):
                pass

            for k in keys:
                if date_c and pd.notna(r[date_c]):
                    date_map[k] = r[date_c]
                if sc_c and pd.notna(r[sc_c]):
                    sc_val = r[sc_c]
                    try:
                        scanner_map[k] = f"FTHP_SC{int(float(sc_val)):03d}"
                    except (ValueError, TypeError):
                        scanner_map[k] = str(sc_val).strip()
                if site_c and pd.notna(r[site_c]):
                    st_val = r[site_c]
                    try:
                        site_map[k] = f"FTHP_SITE{int(float(st_val)):03d}"
                    except (ValueError, TypeError):
                        site_map[k] = str(st_val).strip()
                if ses_c and pd.notna(r[ses_c]):
                    s_val = r[ses_c]
                    try:
                        session_map[k] = f"ses-{int(float(s_val)):03d}"
                    except (ValueError, TypeError):
                        session_map[k] = str(s_val).strip()
                if rep_c and pd.notna(r[rep_c]):
                    rp_val = r[rep_c]
                    try:
                        repeat_map[k] = f"rep-{int(float(rp_val)):02d}"
                    except (ValueError, TypeError):
                        repeat_map[k] = str(rp_val).strip()
                if ven_c and pd.notna(r[ven_c]):
                    vendor_map[k] = canonicalize_vendor(r[ven_c])
                if fld_c and pd.notna(r[fld_c]):
                    try:
                        field_map[k] = float(r[fld_c])
                    except ValueError:
                        pass
                if age_c and pd.notna(r[age_c]):
                    try:
                        age_map[k] = float(r[age_c])
                    except ValueError:
                        pass
                if sex_c and pd.notna(r[sex_c]):
                    sex_map[k] = canonicalize_sex(r[sex_c])
                if exc_c and pd.notna(r[exc_c]):
                    try:
                        exclude_map[k] = int(float(r[exc_c]))
                    except ValueError:
                        pass

    def lookup(row: pd.Series, mapping: dict[str, Any]) -> Any:
        for k in (row["rel_path"], row["bids_stem"], row["session_id"]):
            if k in mapping:
                return mapping[k]
        return np.nan

    meta_session = sub.apply(lambda r: lookup(r, session_map), axis=1)
    sub["session_id"] = np.where(meta_session.notna(), meta_session, sub["session_id"])

    meta_repeat = sub.apply(lambda r: lookup(r, repeat_map), axis=1)
    sub["run_id"] = np.where(meta_repeat.notna(), meta_repeat, sub["run_id"])

    sub["age"] = pd.to_numeric(sub.apply(lambda r: lookup(r, age_map), axis=1), errors="coerce")
    meta_sex = sub.apply(lambda r: lookup(r, sex_map), axis=1)
    sub["sex"] = np.where(meta_sex.notna(), meta_sex, "Unknown")
    sub["fthp_exclude"] = pd.to_numeric(sub.apply(lambda r: lookup(r, exclude_map), axis=1), errors="coerce").fillna(0).astype(int)

    sub["scan_date_raw"] = sub.apply(lambda r: lookup(r, date_map), axis=1)
    sub["scan_date"] = pd.to_datetime(sub["scan_date_raw"], errors="coerce")

    if sub["scan_date"].notna().any():
        min_dt = sub["scan_date"].min()
        sub["years_since_first_scan"] = (sub["scan_date"] - min_dt).dt.total_seconds() / (365.25 * 86400.0)
    elif sub["age"].notna().any():
        # FTHP_Metadata.xlsx provides exact fractional age spanning ~2.60 years (48.64-51.23y)
        sub["years_since_first_scan"] = sub["age"] - float(sub["age"].min())
    else:
        sub["years_since_first_scan"] = np.nan

    meta_vendor = sub.apply(lambda r: lookup(r, vendor_map), axis=1)
    json_vendor = sub["Manufacturer"].apply(canonicalize_vendor)
    sub["vendor"] = np.where(meta_vendor.notna(), meta_vendor, json_vendor)

    meta_field = pd.to_numeric(sub.apply(lambda r: lookup(r, field_map), axis=1), errors="coerce")
    json_field = pd.to_numeric(sub["MagneticFieldStrength"], errors="coerce")
    sub["field_strength_t"] = meta_field.combine_first(json_field)

    meta_scanner = sub.apply(lambda r: lookup(r, scanner_map), axis=1)
    fallback_scanner = sub.apply(
        lambda r: f"FTHP_{r['vendor']}_{re.sub(r'[^A-Za-z0-9]+', '_', str(r.get('ManufacturersModelName', 'unk'))).strip('_')}_{r['session_id'] or r['bids_stem']}",
        axis=1,
    )
    sub["scanner_id"] = np.where(meta_scanner.notna(), meta_scanner, fallback_scanner)

    meta_site = sub.apply(lambda r: lookup(r, site_map), axis=1)
    sub["site_code"] = np.where(meta_site.notna(), meta_site, sub["scanner_id"])

    # Within-session repeats: multiple non-excluded scans on the same scanner & session/date
    session_key = np.where(
        sub["session_id"].astype(str).str.len() > 0,
        sub["session_id"].astype(str),
        sub["scan_date"].dt.strftime("%Y-%m-%d").fillna(sub["bids_stem"]),
    )
    sub["_fthp_sess_key"] = sub["scanner_id"].astype(str) + "__" + pd.Series(session_key, index=sub.index).astype(str)
    valid_mask = sub["fthp_exclude"] == 0
    counts = sub.loc[valid_mask].groupby("_fthp_sess_key")["scan_id"].transform("count")
    sub["is_within_scanner_repeat"] = False
    sub.loc[valid_mask, "is_within_scanner_repeat"] = counts >= 2
    sub = sub.drop(columns=["_fthp_sess_key", "scan_date_raw"], errors="ignore")
    return sub


def compile_master_tables(
    manifest_path: Path,
    raw_root: Path,
    synthseg_dir: Path,
    fastsurfer_dir: Path,
    out_dir: Path,
    tables_dir: Path | None = None,
    cohorts_config_path: Path | None = None,
    models_config_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohorts_cfg = load_cohorts_config(cohorts_config_path)
    models_cfg = load_models_config(models_config_path)

    manifest = pd.read_csv(manifest_path)
    manifest["scan_id"] = manifest["scan_id"].astype(str)

    # Enrich each cohort's scan metadata
    enriched_parts: list[pd.DataFrame] = []
    for cohort, grp in manifest.groupby("cohort", sort=True):
        c_subdir = cohorts_cfg["cohorts"].get(cohort, {}).get("raw_subdir", cohort)
        c_raw_dir = raw_root / c_subdir
        if cohort == "on_harmony":
            enriched_parts.append(enrich_on_harmony(grp, c_raw_dir))
        elif cohort == "mr_art":
            enriched_parts.append(enrich_mr_art(grp, c_raw_dir))
        elif cohort == "ixi":
            ixi_sites = cohorts_cfg["cohorts"]["ixi"]["sites"]
            enriched_parts.append(enrich_ixi(grp, c_raw_dir, ixi_sites))
        elif cohort == "fthp":
            enriched_parts.append(enrich_fthp(grp, c_raw_dir))
        else:
            enriched_parts.append(grp.copy())

    scan_meta = pd.concat(enriched_parts, ignore_index=True) if enriched_parts else manifest.copy()

    # Ensure standard metadata columns exist across all cohorts
    defaults: dict[str, Any] = {
        "subject_id": "",
        "session_id": "",
        "run_id": "",
        "age": np.nan,
        "sex": "Unknown",
        "vendor": "Unknown",
        "scanner_id": "Unknown",
        "site_code": "Unknown",
        "field_strength_t": np.nan,
        "scan_date": pd.NaT,
        "years_since_first_scan": np.nan,
        "session_delay_days": np.nan,
        "motion_condition": "",
        "clinical_artefact_score": np.nan,
        "is_within_scanner_repeat": False,
    }
    for col, val in defaults.items():
        if col not in scan_meta.columns:
            scan_meta[col] = val

    # Load segmentation checkpoint CSVs
    ss_cfg = models_cfg["models"]["synthseg"]
    vol_map = ss_cfg["volume_column_map"]
    qc_cols = ss_cfg["qc_columns"]

    ss_std_vol_raw = load_checkpoint_csvs(synthseg_dir, "synthseg_standard_*_volumes.csv")
    ss_std_qc_raw = load_checkpoint_csvs(synthseg_dir, "synthseg_standard_*_qc.csv")
    ss_rob_vol_raw = load_checkpoint_csvs(synthseg_dir, "synthseg_robust_*_volumes.csv")
    ss_rob_qc_raw = load_checkpoint_csvs(synthseg_dir, "synthseg_robust_*_qc.csv")
    fs_vol_raw = load_checkpoint_csvs(fastsurfer_dir, "fastsurfer_segonly_*_volumes.csv")

    ss_std_vol = standardize_synthseg_volumes(ss_std_vol_raw, vol_map, "synthseg_standard")
    ss_std_qc = standardize_synthseg_qc(ss_std_qc_raw, qc_cols, prefix="qc")
    ss_rob_vol = standardize_synthseg_volumes(ss_rob_vol_raw, vol_map, "synthseg_robust")
    ss_rob_qc = standardize_synthseg_qc(ss_rob_qc_raw, qc_cols, prefix="qc")
    fs_vol = standardize_fastsurfer_volumes(fs_vol_raw)

    # Attach SynthSeg standard QC to each scan_id as a scan-level reference + model-specific QC
    ss_std_merged = ss_std_vol.merge(ss_std_qc, on="scan_id", how="left")
    ss_rob_merged = ss_rob_vol.merge(ss_rob_qc, on="scan_id", how="left")

    # For FastSurfer rows lacking native Talairach eTIV, join SynthSeg standard eTIV as reference
    if not fs_vol.empty:
        ss_etiv_ref = ss_std_vol[["scan_id", "etiv"]].rename(columns={"etiv": "etiv_synthseg_ref"})
        fs_merged = fs_vol.merge(ss_etiv_ref, on="scan_id", how="left")
        fs_merged = fs_merged.merge(ss_std_qc, on="scan_id", how="left")
        missing_etiv = fs_merged["etiv"].isna()
        has_ss_ref = missing_etiv & fs_merged["etiv_synthseg_ref"].notna()
        fs_merged.loc[has_ss_ref, "etiv"] = fs_merged.loc[has_ss_ref, "etiv_synthseg_ref"]
        fs_merged.loc[has_ss_ref, "etiv_source"] = "synthseg_standard_ref"
        still_missing = fs_merged["etiv"].isna() & fs_merged["brainmask_vol_mm3"].notna()
        fs_merged.loc[still_missing, "etiv"] = fs_merged.loc[still_missing, "brainmask_vol_mm3"]
        fs_merged.loc[still_missing, "etiv_source"] = "fastsurfer_brainmask"
    else:
        fs_merged = fs_vol

    long_models = pd.concat(
        [df for df in (ss_std_merged, ss_rob_merged, fs_merged) if not df.empty],
        ignore_index=True,
    )

    meta_drop_dupes = [c for c in ["cohort"] if c in long_models.columns and c in scan_meta.columns]
    master_long = long_models.drop(columns=meta_drop_dupes, errors="ignore").merge(
        scan_meta, on="scan_id", how="left"
    )

    # Build wide table (1 row per scan_id)
    master_wide = scan_meta.copy()
    for m_name, m_df in [
        ("ss_std", ss_std_merged),
        ("ss_rob", ss_rob_merged),
        ("fs", fs_merged),
    ]:
        if m_df.empty:
            continue
        keep_cols = ["scan_id"] + [
            c for c in PRIMARY_REGIONS + ["qc_mean", "qc_min", "qc_hipp_amyg"] if c in m_df.columns
        ]
        renamed = m_df[keep_cols].rename(
            columns={c: f"{m_name}__{c}" for c in keep_cols if c != "scan_id"}
        )
        master_wide = master_wide.merge(renamed, on="scan_id", how="left")

    # Save compiled tables
    out_dir.mkdir(parents=True, exist_ok=True)
    master_long.to_parquet(out_dir / "master_long.parquet", index=False)
    master_long.to_csv(out_dir / "master_long.csv", index=False)
    master_wide.to_parquet(out_dir / "master_wide.parquet", index=False)
    master_wide.to_csv(out_dir / "master_wide.csv", index=False)

    # Compilation summary table
    summary_rows: list[dict[str, Any]] = []
    if not master_long.empty:
        for (cohort, model), grp in master_long.groupby(["cohort", "model"], sort=True):
            summary_rows.append(
                {
                    "cohort": cohort,
                    "model": model,
                    "n_scans": int(len(grp)),
                    "n_subjects": int(grp["subject_id"].nunique()),
                    "n_scanners": int(grp["scanner_id"].nunique()),
                    "n_vendors": int(grp["vendor"].nunique()),
                    "age_mean": round(float(grp["age"].mean()), 2) if grp["age"].notna().any() else np.nan,
                    "age_min": round(float(grp["age"].min()), 2) if grp["age"].notna().any() else np.nan,
                    "age_max": round(float(grp["age"].max()), 2) if grp["age"].notna().any() else np.nan,
                    "hipp_mean_mm3": round(float(grp["bilateral_hippocampus"].mean()), 1)
                    if grp["bilateral_hippocampus"].notna().any()
                    else np.nan,
                    "qc_mean": round(float(grp["qc_mean"].mean()), 4)
                    if "qc_mean" in grp.columns and grp["qc_mean"].notna().any()
                    else np.nan,
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "compilation_summary.csv", index=False)
    if tables_dir is not None:
        tables_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(tables_dir / "cohort_compilation_summary.csv", index=False)

    print(
        f"[04_compile_master_table] Compiled master_long ({len(master_long)} rows) & "
        f"master_wide ({len(master_wide)} rows) -> {out_dir}"
    )
    return master_long, master_wide


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile SynthSeg, FastSurferCNN, QC, MRIQC, and clinical metadata into tidy master tables."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "manifests" / "master_nifti_audit.csv",
    )
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument(
        "--synthseg-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw_inference" / "synthseg",
    )
    parser.add_argument(
        "--fastsurfer-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw_inference" / "fastsurfer",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "compiled",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=REPO_ROOT / "results" / "tables",
    )
    parser.add_argument(
        "--cohorts-config",
        type=Path,
        default=REPO_ROOT / "configs" / "cohorts.yaml",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=REPO_ROOT / "configs" / "models.yaml",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    compile_master_tables(
        manifest_path=args.manifest,
        raw_root=args.raw_root,
        synthseg_dir=args.synthseg_dir,
        fastsurfer_dir=args.fastsurfer_dir,
        out_dir=args.out_dir,
        tables_dir=args.tables_dir,
        cohorts_config_path=args.cohorts_config,
        models_config_path=args.models_config,
    )


if __name__ == "__main__":
    main()
