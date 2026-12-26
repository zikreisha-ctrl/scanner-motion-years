#!/usr/bin/env python3
"""01_nifti_qc_audit.py

Exhaustive NIfTI header, affine, intensity, scale-slope, and BIDS JSON metadata audit
across ON-Harmony, FTHP, MR-ART, and IXI cohorts.

Explicitly excludes *defacemask* files and specifically flags the ON-Harmony Phase A
Philips 40-130x raw scl_slope quirk.

Outputs:
    - manifests/master_nifti_audit.csv
    - manifests/qc_flags_summary.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    REPO_ROOT,
    is_excluded_path,
    load_cohorts_config,
    make_scan_id,
    strip_nifti_ext,
)

BIDS_METADATA_FIELDS = [
    "Manufacturer",
    "ManufacturersModelName",
    "MagneticFieldStrength",
    "RepetitionTime",
    "EchoTime",
    "ReceiveCoilName",
    "SoftwareVersions",
]


def find_bids_json_metadata(nifti_path: Path, cohort_root: Path) -> dict[str, Any]:
    """Load BIDS JSON sidecar with standard BIDS inheritance up to cohort_root."""
    stem = strip_nifti_ext(nifti_path.name)
    merged: dict[str, Any] = {}

    # Walk from cohort_root down to nifti_path.parent so deeper sidecars override parents
    try:
        rel_parents = list(reversed(nifti_path.relative_to(cohort_root).parents))
    except ValueError:
        rel_parents = [Path(".")]

    # Inherited root/modality JSONs (e.g. T1w.json)
    suffix_token = stem.split("_")[-1] if "_" in stem else stem
    for rel_dir in rel_parents:
        d = cohort_root / rel_dir
        for candidate in (d / f"{suffix_token}.json", d / "T1w.json"):
            if candidate.is_file():
                try:
                    with open(candidate, "r", encoding="utf-8") as fh:
                        merged.update(json.load(fh))
                except Exception:
                    pass

    # Exact matching sidecar JSON
    exact_json = nifti_path.parent / f"{stem}.json"
    if exact_json.is_file():
        try:
            with open(exact_json, "r", encoding="utf-8") as fh:
                merged.update(json.load(fh))
        except Exception:
            pass

    return {field: merged.get(field, np.nan) for field in BIDS_METADATA_FIELDS}


def infer_ixi_site_metadata(filename: str, ixi_sites_cfg: dict[str, Any]) -> dict[str, Any]:
    """Infer Manufacturer/Model/FieldStrength for IXI NIfTIs lacking BIDS JSON sidecars."""
    upper = filename.upper()
    for site_key, meta in ixi_sites_cfg.items():
        if f"-{site_key.upper()}-" in upper or upper.startswith(f"{site_key.upper()}-") or f"_{site_key.upper()}_" in upper:
            return {
                "Manufacturer": meta.get("vendor", np.nan),
                "ManufacturersModelName": meta.get("scanner_model", np.nan),
                "MagneticFieldStrength": meta.get("field_strength_t", np.nan),
            }
    return {}


def discover_cohort_niftis(
    cohort_dir: Path,
    exclude_globs: list[str],
) -> list[Path]:
    """Recursively discover all .nii / .nii.gz files while strictly excluding *defacemask*."""
    if not cohort_dir.exists():
        return []

    hard_excludes = list(exclude_globs) + ["*defacemask*"]
    found: list[Path] = []
    for path in sorted(cohort_dir.rglob("*")):
        if not path.is_file():
            continue
        lname = path.name.lower()
        if not (lname.endswith(".nii.gz") or lname.endswith(".nii")):
            continue
        if is_excluded_path(path, hard_excludes):
            continue
        found.append(path)
    return found


def audit_single_nifti(
    nifti_path: Path,
    cohort: str,
    cohort_dir: Path,
    qc_cfg: dict[str, Any],
    ixi_sites_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit a single NIfTI volume and its BIDS JSON sidecar."""
    rel_path = nifti_path.relative_to(cohort_dir).as_posix()
    scan_id = make_scan_id(cohort, rel_path)
    file_size_mb = round(nifti_path.stat().st_size / (1024.0 * 1024.0), 4)

    record: dict[str, Any] = {
        "cohort": cohort,
        "scan_id": scan_id,
        "rel_path": rel_path,
        "abs_path": str(nifti_path.resolve()),
        "file_size_mb": file_size_mb,
        "load_ok": False,
        "error_msg": "",
        "ndim": np.nan,
        "shape": "",
        "shape_x": np.nan,
        "shape_y": np.nan,
        "shape_z": np.nan,
        "zooms": "",
        "zoom_x": np.nan,
        "zoom_y": np.nan,
        "zoom_z": np.nan,
        "voxel_vol_mm3": np.nan,
        "anisotropy_ratio": np.nan,
        "axcodes": "",
        "det_affine_sign": np.nan,
        "qform_code": np.nan,
        "sform_code": np.nan,
        "dtype": "",
        "scl_slope": np.nan,
        "scl_inter": np.nan,
        "has_nan_inf": False,
        "p01": np.nan,
        "p50": np.nan,
        "p99": np.nan,
        "min": np.nan,
        "max": np.nan,
        "zero_frac": np.nan,
    }

    # BIDS JSON metadata
    bids_meta = find_bids_json_metadata(nifti_path, cohort_dir)
    if cohort == "ixi" and ixi_sites_cfg:
        inferred = infer_ixi_site_metadata(nifti_path.name, ixi_sites_cfg)
        for k, v in inferred.items():
            if pd.isna(bids_meta.get(k)):
                bids_meta[k] = v
    record.update(bids_meta)

    # Read NIfTI header and voxel intensities
    try:
        img = nib.load(str(nifti_path))
        hdr = img.header
        shape = tuple(int(s) for s in img.shape)
        zooms = tuple(float(z) for z in hdr.get_zooms())

        record["load_ok"] = True
        record["ndim"] = int(len(shape))
        record["shape"] = "x".join(str(s) for s in shape)
        if len(shape) >= 3:
            record["shape_x"], record["shape_y"], record["shape_z"] = shape[0], shape[1], shape[2]

        record["zooms"] = "x".join(f"{z:.4f}" for z in zooms[:3])
        if len(zooms) >= 3:
            zx, zy, zz = zooms[0], zooms[1], zooms[2]
            record["zoom_x"], record["zoom_y"], record["zoom_z"] = zx, zy, zz
            record["voxel_vol_mm3"] = float(zx * zy * zz)
            min_z = min(zx, zy, zz)
            max_z = max(zx, zy, zz)
            record["anisotropy_ratio"] = float(max_z / min_z) if min_z > 0 else np.nan

        axcodes = nib.aff2axcodes(img.affine)
        record["axcodes"] = "".join(str(c) for c in axcodes)
        det = float(np.linalg.det(img.affine[:3, :3]))
        record["det_affine_sign"] = int(np.sign(det)) if det != 0.0 else 0

        try:
            record["qform_code"] = int(hdr["qform_code"])
        except Exception:
            record["qform_code"] = np.nan
        try:
            record["sform_code"] = int(hdr["sform_code"])
        except Exception:
            record["sform_code"] = np.nan

        record["dtype"] = str(img.get_data_dtype())

        # Raw on-disk scl_slope and scl_inter: nibabel moves on-disk scaling into img.dataobj
        # and resets img.header['scl_slope'] to NaN upon load to prevent double-scaling on save.
        dataobj_slope = getattr(img.dataobj, "slope", None)
        dataobj_inter = getattr(img.dataobj, "inter", None)
        if dataobj_slope is not None and np.isfinite(float(dataobj_slope)):
            raw_slope = float(dataobj_slope)
        else:
            raw_slope = float(hdr["scl_slope"]) if "scl_slope" in hdr else np.nan
        if dataobj_inter is not None and np.isfinite(float(dataobj_inter)):
            raw_inter = float(dataobj_inter)
        else:
            raw_inter = float(hdr["scl_inter"]) if "scl_inter" in hdr else np.nan
        record["scl_slope"] = raw_slope
        record["scl_inter"] = raw_inter

        # Intensity statistics (using float32 scaled data)
        data = np.asanyarray(img.get_fdata(dtype=np.float32))
        has_nan_inf = bool(not np.all(np.isfinite(data)))
        record["has_nan_inf"] = has_nan_inf
        finite = data[np.isfinite(data)] if has_nan_inf else data.ravel()

        if finite.size > 0:
            p01, p50, p99 = np.percentile(finite, [1, 50, 99])
            record["p01"] = float(p01)
            record["p50"] = float(p50)
            record["p99"] = float(p99)
            record["min"] = float(np.min(finite))
            record["max"] = float(np.max(finite))
            record["zero_frac"] = float(np.mean(finite == 0.0))
    except Exception as exc:
        record["load_ok"] = False
        record["error_msg"] = f"{type(exc).__name__}: {exc}"

    # QC flags
    slope_val = record["scl_slope"]
    slope_flag_min = float(qc_cfg.get("philips_scl_slope_flag_min", 10.0))
    band_lo, band_hi = qc_cfg.get("philips_scl_slope_expected_band", [40.0, 130.0])
    manuf_str = str(record.get("Manufacturer", "") or "").lower()

    flag_high_scl_slope = bool(np.isfinite(slope_val) and abs(slope_val) >= slope_flag_min)
    flag_philips_40_130 = bool(
        np.isfinite(slope_val)
        and (band_lo <= abs(slope_val) <= band_hi)
        and ("philips" in manuf_str or cohort == "on_harmony")
    )
    flag_on_harmony_philips_quirk = bool(
        cohort == "on_harmony"
        and flag_high_scl_slope
        and ("philips" in manuf_str or "philips" in rel_path.lower())
    )
    flag_bad_ndim = bool(record["load_ok"] and record["ndim"] != int(qc_cfg.get("expected_ndim", 3)))
    flag_high_anisotropy = bool(
        np.isfinite(record["anisotropy_ratio"])
        and record["anisotropy_ratio"] > float(qc_cfg.get("max_anisotropy_ratio", 2.5))
    )
    flag_high_zero_frac = bool(
        np.isfinite(record["zero_frac"])
        and record["zero_frac"] > float(qc_cfg.get("max_zero_frac", 0.95))
    )
    flag_missing_xform = bool(
        record["load_ok"]
        and (record["qform_code"] == 0 and record["sform_code"] == 0)
    )

    record["flag_load_failed"] = not bool(record["load_ok"])
    record["flag_bad_ndim"] = flag_bad_ndim
    record["flag_nan_inf"] = bool(record["has_nan_inf"])
    record["flag_high_anisotropy"] = flag_high_anisotropy
    record["flag_high_zero_frac"] = flag_high_zero_frac
    record["flag_missing_xform"] = flag_missing_xform
    record["flag_high_scl_slope"] = flag_high_scl_slope
    record["flag_philips_scl_slope_40_130"] = flag_philips_40_130
    record["flag_on_harmony_philips_quirk"] = flag_on_harmony_philips_quirk
    record["eligible_for_inference"] = bool(
        record["load_ok"] and not flag_bad_ndim and not record["has_nan_inf"]
    )
    return record


def build_flags_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize NIfTI QC flags per cohort and overall."""
    flag_cols = [
        "flag_load_failed",
        "flag_bad_ndim",
        "flag_nan_inf",
        "flag_high_anisotropy",
        "flag_high_zero_frac",
        "flag_missing_xform",
        "flag_high_scl_slope",
        "flag_philips_scl_slope_40_130",
        "flag_on_harmony_philips_quirk",
        "eligible_for_inference",
    ]
    if df.empty:
        return pd.DataFrame(columns=["cohort", "n_scans", "total_size_gb"] + flag_cols)

    rows: list[dict[str, Any]] = []
    for cohort, grp in df.groupby("cohort", sort=True):
        row: dict[str, Any] = {
            "cohort": cohort,
            "n_scans": int(len(grp)),
            "total_size_gb": round(float(grp["file_size_mb"].sum()) / 1024.0, 4),
            "median_voxel_vol_mm3": round(float(grp["voxel_vol_mm3"].median()), 4),
            "max_scl_slope": float(grp["scl_slope"].dropna().max()) if grp["scl_slope"].notna().any() else np.nan,
            "unique_axcodes": ";".join(sorted(grp["axcodes"].dropna().astype(str).unique().tolist())),
        }
        for col in flag_cols:
            row[col] = int(grp[col].sum())
        rows.append(row)

    # Overall row
    overall: dict[str, Any] = {
        "cohort": "ALL",
        "n_scans": int(len(df)),
        "total_size_gb": round(float(df["file_size_mb"].sum()) / 1024.0, 4),
        "median_voxel_vol_mm3": round(float(df["voxel_vol_mm3"].median()), 4),
        "max_scl_slope": float(df["scl_slope"].dropna().max()) if df["scl_slope"].notna().any() else np.nan,
        "unique_axcodes": ";".join(sorted(df["axcodes"].dropna().astype(str).unique().tolist())),
    }
    for col in flag_cols:
        overall[col] = int(df[col].sum())
    rows.append(overall)

    return pd.DataFrame(rows)


def run_audit(
    raw_root: Path,
    out_dir: Path,
    config_path: Path | None = None,
    cohorts: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_cohorts_config(config_path)
    qc_cfg = cfg.get("qc_audit", {})
    cohorts_cfg = cfg["cohorts"]
    selected = cohorts if cohorts else list(cohorts_cfg.keys())

    records: list[dict[str, Any]] = []
    for cohort in selected:
        if cohort not in cohorts_cfg:
            raise ValueError(f"Unknown cohort '{cohort}'. Valid: {list(cohorts_cfg.keys())}")
        c_cfg = cohorts_cfg[cohort]
        cohort_dir = raw_root / c_cfg.get("raw_subdir", cohort)
        exclude_globs = c_cfg.get("exclude_globs", ["*defacemask*"])
        niftis = discover_cohort_niftis(cohort_dir, exclude_globs)
        print(f"[01_nifti_qc_audit] {cohort}: discovered {len(niftis)} NIfTI files in {cohort_dir}")
        ixi_sites = c_cfg.get("sites") if cohort == "ixi" else None
        for nifti_path in niftis:
            records.append(
                audit_single_nifti(
                    nifti_path=nifti_path,
                    cohort=cohort,
                    cohort_dir=cohort_dir,
                    qc_cfg=qc_cfg,
                    ixi_sites_cfg=ixi_sites,
                )
            )

    master_df = pd.DataFrame(records)
    summary_df = build_flags_summary(master_df)

    out_dir.mkdir(parents=True, exist_ok=True)
    master_csv = out_dir / "master_nifti_audit.csv"
    summary_csv = out_dir / "qc_flags_summary.csv"
    master_df.to_csv(master_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    print(f"[01_nifti_qc_audit] Saved {len(master_df)} rows -> {master_csv}")
    print(f"[01_nifti_qc_audit] Saved QC summary -> {summary_csv}")
    return master_df, summary_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit all raw NIfTI scans across the 4 cohorts.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Root directory containing cohort subdirectories (on_harmony, fthp, mr_art, ixi).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "manifests",
        help="Output directory for master_nifti_audit.csv and qc_flags_summary.csv.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "cohorts.yaml",
        help="Path to configs/cohorts.yaml.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        help="Optional subset of cohorts to audit (default: all 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_audit(
        raw_root=args.raw_root,
        out_dir=args.out_dir,
        config_path=args.config,
        cohorts=args.cohorts,
    )


if __name__ == "__main__":
    main()
