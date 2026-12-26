"""End-to-end smoke tests using tiny synthetic NIfTI volumes (kept strictly inside tmp_path).

Verifies:
  1. 01_nifti_qc_audit.py (including *defacemask* exclusion and Philips scl_slope flagging)
  2. 02_run_synthseg.py & 03_run_fastsurfer.py (dry-run CLI + FastSurfer label volume extraction)
  3. 04_compile_master_table.py (all 4 cohorts + SynthSeg std/robust + FastSurfer + QC + MRIQC)
  4. 05_stats_engine.py (all 16 statistical tables + stats_summary.json, zero math/schema errors)
  5. 06_make_figures.py (all 4 PDF+PNG figures + LaTeX Tables 1 & 2)
  6. notebooks/colab_scanner_motion_years_L4.ipynb (valid nbformat v4 with cleared outputs)
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import nibabel as nib
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def _write_tiny_nifti(
    path: Path,
    rng: np.random.Generator,
    shape: tuple[int, int, int] = (8, 8, 8),
    zooms: tuple[float, float, float] = (1.0, 1.0, 1.0),
    scl_slope: float | None = None,
    scl_inter: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = rng.integers(10, 200, size=shape, dtype=np.int16)
    affine = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
    img = nib.Nifti1Image(arr, affine)
    img.header.set_qform(affine, code=1)
    img.header.set_sform(affine, code=1)
    if scl_slope is not None:
        img.header.set_slope_inter(float(scl_slope), float(scl_inter))
    nib.save(img, str(path))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_synthetic_workspace(tmp_path: Path) -> dict[str, Path]:
    """Build tiny synthetic 4-cohort NIfTI tree + synthetic checkpoint CSVs in tmp_path."""
    rng = np.random.default_rng(42)
    raw_root = tmp_path / "raw"
    manifests_dir = tmp_path / "manifests"
    ss_dir = tmp_path / "checkpoints" / "synthseg"
    fs_dir = tmp_path / "checkpoints" / "fastsurfer"
    compiled_dir = tmp_path / "compiled"
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    for d in (raw_root, manifests_dir, ss_dir, fs_dir, compiled_dir, tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) ON-Harmony: 6 subjects x 3 vendors (Siemens, Philips, GE) + 2 repeats on Siemens for 3 subjects
    #    Also includes 1 *defacemask* file (MUST be excluded) and Philips scl_slope=82.5 quirk!
    # ------------------------------------------------------------------
    oh_dir = raw_root / "on_harmony"
    oh_participants = []
    oh_delays = []
    vendors_oh = [
        ("ses-siem1", "Siemens", "Prisma", 3.0, None),
        ("ses-phil1", "Philips", "Ingenia", 3.0, 82.5),  # ON-Harmony Phase A Philips quirk!
        ("ses-ge1", "GE MEDICAL SYSTEMS", "DISCOVERY MR750", 3.0, None),
    ]
    for s_idx in range(1, 7):
        sid = f"sub-OH{s_idx:02d}"
        age = 28.0 + s_idx * 8.0
        sex = "M" if s_idx % 2 == 0 else "F"
        oh_participants.append({"participant_id": sid, "age": age, "sex": sex})
        for ses_id, manuf, model_name, field_t, slope in vendors_oh:
            n_runs = 2 if (ses_id == "ses-siem1" and s_idx <= 3) else 1
            for run_i in range(1, n_runs + 1):
                fname = f"{sid}_{ses_id}_run-{run_i:02d}_T1w.nii.gz"
                fpath = oh_dir / sid / ses_id / "anat" / fname
                _write_tiny_nifti(fpath, rng, scl_slope=slope)
                _write_json(
                    fpath.parent / fname.replace(".nii.gz", ".json"),
                    {
                        "Manufacturer": manuf,
                        "ManufacturersModelName": model_name,
                        "MagneticFieldStrength": field_t,
                        "RepetitionTime": 2.3,
                        "EchoTime": 0.0029,
                        "ReceiveCoilName": "Head_32",
                        "SoftwareVersions": "syngo_MR_E11",
                    },
                )
            oh_delays.append(
                {
                    "participant_id": sid,
                    "session_id": ses_id,
                    "delay_days": 14 if ses_id != "ses-siem1" else 0,
                    "scanner_id": f"{manuf.split()[0]}_{model_name.replace(' ', '_')}_3T",
                }
            )
    # Add a defacemask file that MUST be ignored by 01_nifti_qc_audit.py
    _write_tiny_nifti(
        oh_dir / "sub-OH01" / "ses-siem1" / "anat" / "sub-OH01_ses-siem1_T1w_defacemask.nii.gz",
        rng,
    )
    pd.DataFrame(oh_participants).to_csv(oh_dir / "participants.tsv", sep="\t", index=False)
    pd.DataFrame(oh_delays).to_csv(oh_dir / "session_delays.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 2) MR-ART: 12 subjects spanning ages 24-72 (so >=45y subgroup has >=6 subjects) x STAND/HM1/HM2
    # ------------------------------------------------------------------
    ma_dir = raw_root / "mr_art"
    ma_participants = []
    ma_scores = []
    ma_mriqc = []
    for s_idx in range(1, 13):
        sid = f"sub-MA{s_idx:02d}"
        age = 22.0 + s_idx * 4.5  # 26.5 .. 76.0
        sex = "F" if s_idx % 2 == 0 else "M"
        ma_participants.append({"participant_id": sid, "age": age, "sex": sex})
        for acq, score, cjv, efc in [
            ("standard", 1, 0.42, 0.50),
            ("headmotion1", 2, 0.58, 0.62),
            ("headmotion2", 3, 0.78, 0.77),
        ]:
            stem = f"{sid}_acq-{acq}_T1w"
            fpath = ma_dir / sid / "anat" / f"{stem}.nii.gz"
            _write_tiny_nifti(fpath, rng)
            _write_json(
                fpath.parent / f"{stem}.json",
                {
                    "Manufacturer": "Siemens",
                    "ManufacturersModelName": "Prisma",
                    "MagneticFieldStrength": 3.0,
                    "RepetitionTime": 2.3,
                    "EchoTime": 0.003,
                },
            )
            ma_scores.append({"bids_name": stem, "score": score})
            ma_mriqc.append(
                {
                    "bids_name": stem,
                    "cjv": cjv + rng.normal(0, 0.03),
                    "efc": efc + rng.normal(0, 0.03),
                    "qi_1": 0.01 * score,
                    "cnr": 3.2 - 0.5 * score,
                    "snr_total": 12.0 - 1.5 * score,
                    "fwhm_avg": 3.0 + 0.4 * score,
                }
            )
    pd.DataFrame(ma_participants).to_csv(ma_dir / "participants.tsv", sep="\t", index=False)
    (ma_dir / "derivatives" / "mriqc").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ma_scores).to_csv(ma_dir / "derivatives" / "scores.tsv", sep="\t", index=False)
    pd.DataFrame(ma_mriqc).to_csv(ma_dir / "derivatives" / "mriqc" / "group_T1w.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 3) IXI: 36 healthy subjects across ages 22-84 across Guys (1.5T Philips), HH (3T Philips), IOP (1.5T GE)
    # ------------------------------------------------------------------
    ixi_dir = raw_root / "ixi"
    ixi_meta = []
    sites = ["Guys", "HH", "IOP"]
    for idx in range(1, 37):
        site = sites[(idx - 1) % 3]
        age = float(22.0 + (idx - 1) * (62.0 / 35.0))
        sex_id = 1 if idx % 2 == 0 else 2
        fname = f"IXI{idx:03d}-{site}-0{100 + idx}-T1.nii.gz"
        _write_tiny_nifti(ixi_dir / fname, rng)
        ixi_meta.append({"IXI_ID": idx, "SEX_ID (1=m, 2=f)": sex_id, "AGE": age})
    # Write IXI.xlsx (openpyxl-supported) — loader supports .xls/.xlsx/.csv identically
    pd.DataFrame(ixi_meta).to_excel(ixi_dir / "IXI.xlsx", index=False)

    # ------------------------------------------------------------------
    # 4) FTHP: 10 clinical scanners over 2.5 years + 3 within-session repeats
    # ------------------------------------------------------------------
    fthp_dir = raw_root / "fthp"
    fthp_scans = []
    vendors_fthp = [("Siemens", 3.0), ("Philips", 3.0), ("GE", 1.5), ("Siemens", 1.5), ("Philips", 1.5)]
    base_date = pd.Timestamp("2021-01-15")
    for sc_i in range(1, 11):
        ven, fld = vendors_fthp[(sc_i - 1) % len(vendors_fthp)]
        ses_id = f"ses-{sc_i:03d}"
        scan_dt = (base_date + pd.Timedelta(days=int(sc_i * 90))).strftime("%Y-%m-%d")
        n_runs = 2 if sc_i <= 3 else 1
        for r_i in range(1, n_runs + 1):
            fname = f"sub-FTHP01_{ses_id}_run-{r_i:02d}_T1w.nii.gz"
            fpath = fthp_dir / "sub-FTHP01" / ses_id / "anat" / fname
            _write_tiny_nifti(fpath, rng)
            _write_json(
                fpath.parent / fname.replace(".nii.gz", ".json"),
                {"Manufacturer": ven, "ManufacturersModelName": f"Model{sc_i}", "MagneticFieldStrength": fld},
            )
            fthp_scans.append(
                {
                    "filename": f"sub-FTHP01/{ses_id}/anat/{fname}",
                    "acq_time": scan_dt,
                    "scanner_id": f"FTHP_SC{sc_i:02d}_{ven}_{fld}T",
                    "manufacturer": ven,
                    "field_strength_t": fld,
                }
            )
    pd.DataFrame(fthp_scans).to_csv(fthp_dir / "fthp_scans.tsv", sep="\t", index=False)

    return {
        "raw_root": raw_root,
        "manifests_dir": manifests_dir,
        "ss_dir": ss_dir,
        "fs_dir": fs_dir,
        "compiled_dir": compiled_dir,
        "tables_dir": tables_dir,
        "figures_dir": figures_dir,
    }


def _populate_synthetic_inference_csvs(paths: dict[str, Path], audit_df: pd.DataFrame) -> None:
    """Create realistic schema-compliant SynthSeg (std/robust) + FastSurfer checkpoint CSVs for smoke testing."""
    rng = np.random.default_rng(1234)
    ss_dir = paths["ss_dir"]
    fs_dir = paths["fs_dir"]

    # Deterministic realistic baseline anatomy with plausible age, vendor, and motion shifts
    def synth_volumes_for_row(row: pd.Series, model: str) -> tuple[dict, dict]:
        cohort = str(row["cohort"])
        rel = str(row["rel_path"])
        manuf = str(row.get("Manufacturer", "") or "").lower()

        # Derive approximate age from filename/index for realistic IXI aging slope
        age = 55.0
        if cohort == "ixi":
            num = int("".join(ch for ch in rel.split("-")[0] if ch.isdigit()))
            age = 22.0 + (num - 1) * (62.0 / 35.0)
        elif cohort == "mr_art":
            num = int("".join(ch for ch in rel.split("/")[0] if ch.isdigit()))
            age = 22.0 + num * 4.5

        etiv = 1_500_000.0 + rng.normal(0, 60_000.0)
        # Age-related atrophy: hippocampus shrinks ~45 mm3/yr, ventricles expand ~450 mm3/yr
        age_delta = age - 50.0
        l_hipp = 4100.0 - 22.5 * age_delta + 0.0012 * (etiv - 1_500_000.0)
        r_hipp = 4200.0 - 22.5 * age_delta + 0.0012 * (etiv - 1_500_000.0)
        l_amyg = 1650.0 - 7.0 * age_delta
        r_amyg = 1700.0 - 7.0 * age_delta
        l_thal = 7600.0 - 30.0 * age_delta
        r_thal = 7550.0 - 30.0 * age_delta
        l_caud = 3600.0 - 14.0 * age_delta
        r_caud = 3650.0 - 14.0 * age_delta
        l_vent = 11000.0 + 240.0 * max(age_delta, -20.0)
        r_vent = 10500.0 + 240.0 * max(age_delta, -20.0)
        l_ctx = 230_000.0 - 900.0 * age_delta
        r_ctx = 232_000.0 - 900.0 * age_delta
        l_wm = 220_000.0 - 500.0 * age_delta
        r_wm = 222_000.0 - 500.0 * age_delta

        # Inject controlled vendor / motion / scanner perturbations + noise
        vendor_shift = 0.0
        if "philips" in manuf:
            vendor_shift = -160.0 if model == "synthseg_standard" else (-90.0 if model == "synthseg_robust" else -210.0)
        elif "ge" in manuf:
            vendor_shift = -95.0 if model == "synthseg_standard" else (-60.0 if model == "synthseg_robust" else -130.0)

        motion_shift = 0.0
        qc_base = 0.84
        if "headmotion1" in rel:
            motion_shift = -130.0 if model != "synthseg_robust" else -70.0
            qc_base = 0.72
        elif "headmotion2" in rel:
            motion_shift = -310.0 if model != "synthseg_robust" else -160.0
            qc_base = 0.56

        noise = rng.normal(0, 28.0)
        total_shift = vendor_shift + motion_shift + noise
        l_hipp += 0.5 * total_shift
        r_hipp += 0.5 * total_shift
        l_amyg += 0.25 * total_shift
        r_amyg += 0.25 * total_shift
        l_thal += 0.6 * total_shift
        r_thal += 0.6 * total_shift
        l_caud += 0.3 * total_shift
        r_caud += 0.3 * total_shift
        l_vent -= 2.5 * total_shift
        r_vent -= 2.5 * total_shift
        l_ctx += 12.0 * total_shift
        r_ctx += 12.0 * total_shift
        l_wm += 8.0 * total_shift
        r_wm += 8.0 * total_shift

        qc_val = float(np.clip(qc_base + rng.normal(0, 0.06), 0.35, 0.96))

        ss_vol = {
            "scan_id": row["scan_id"],
            "cohort": cohort,
            "model": model,
            "rel_path": rel,
            "total intracranial": etiv,
            "left hippocampus": l_hipp,
            "right hippocampus": r_hipp,
            "left amygdala": l_amyg,
            "right amygdala": r_amyg,
            "left thalamus": l_thal,
            "right thalamus": r_thal,
            "left caudate": l_caud,
            "right caudate": r_caud,
            "left lateral ventricle": l_vent,
            "right lateral ventricle": r_vent,
            "left inferior lateral ventricle": 450.0,
            "right inferior lateral ventricle": 460.0,
            "left cerebral cortex": l_ctx,
            "right cerebral cortex": r_ctx,
            "left cerebral white matter": l_wm,
            "right cerebral white matter": r_wm,
        }
        ss_qc = {
            "scan_id": row["scan_id"],
            "cohort": cohort,
            "model": model,
            "general white matter": qc_val,
            "general grey matter": float(np.clip(qc_val - 0.01, 0.3, 0.99)),
            "general csf": float(np.clip(qc_val + 0.01, 0.3, 0.99)),
            "cerebellum": qc_val,
            "brainstem": qc_val,
            "thalamus": qc_val,
            "putamen+pallidum": qc_val,
            "hippocampus+amygdala": float(np.clip(qc_val - 0.02, 0.3, 0.99)),
        }
        return ss_vol, ss_qc

    for cohort, grp in audit_df.groupby("cohort"):
        std_vols, std_qcs = [], []
        rob_vols, rob_qcs = [], []
        fs_vols = []
        for _, r in grp.iterrows():
            v_s, q_s = synth_volumes_for_row(r, "synthseg_standard")
            std_vols.append(v_s)
            std_qcs.append(q_s)

            if cohort in ("on_harmony", "mr_art", "fthp"):
                v_r, q_r = synth_volumes_for_row(r, "synthseg_robust")
                rob_vols.append(v_r)
                rob_qcs.append(q_r)

            v_f, _ = synth_volumes_for_row(r, "fastsurfer_segonly")
            fs_vols.append(
                {
                    "scan_id": r["scan_id"],
                    "cohort": cohort,
                    "model": "fastsurfer_segonly",
                    "left_hippocampus": v_f["left hippocampus"],
                    "right_hippocampus": v_f["right hippocampus"],
                    "left_amygdala": v_f["left amygdala"],
                    "right_amygdala": v_f["right amygdala"],
                    "left_thalamus": v_f["left thalamus"],
                    "right_thalamus": v_f["right thalamus"],
                    "left_caudate": v_f["left caudate"],
                    "right_caudate": v_f["right caudate"],
                    "left_lateral_ventricle": v_f["left lateral ventricle"],
                    "right_lateral_ventricle": v_f["right lateral ventricle"],
                    "left_inf_lat_vent": v_f["left inferior lateral ventricle"],
                    "right_inf_lat_vent": v_f["right inferior lateral ventricle"],
                    "left_cerebral_cortex": v_f["left cerebral cortex"],
                    "right_cerebral_cortex": v_f["right cerebral cortex"],
                    "left_cerebral_white_matter": v_f["left cerebral white matter"],
                    "right_cerebral_white_matter": v_f["right cerebral white matter"],
                    "bilateral_hippocampus": v_f["left hippocampus"] + v_f["right hippocampus"],
                    "bilateral_amygdala": v_f["left amygdala"] + v_f["right amygdala"],
                    "bilateral_thalamus": v_f["left thalamus"] + v_f["right thalamus"],
                    "bilateral_caudate": v_f["left caudate"] + v_f["right caudate"],
                    "bilateral_lateral_ventricles": (
                        v_f["left lateral ventricle"]
                        + v_f["right lateral ventricle"]
                        + v_f["left inferior lateral ventricle"]
                        + v_f["right inferior lateral ventricle"]
                    ),
                    "cerebral_cortex": v_f["left cerebral cortex"] + v_f["right cerebral cortex"],
                    "cerebral_white_matter": v_f["left cerebral white matter"] + v_f["right cerebral white matter"],
                    "brain_seg_vol_mm3": 1_150_000.0,
                    "brainmask_vol_mm3": v_f["total intracranial"] * 0.97,
                    "etiv": np.nan,  # Exercises automatic SynthSeg reference eTIV join in 04_compile!
                }
            )

        pd.DataFrame(std_vols).to_csv(ss_dir / f"synthseg_standard_{cohort}_volumes.csv", index=False)
        pd.DataFrame(std_qcs).to_csv(ss_dir / f"synthseg_standard_{cohort}_qc.csv", index=False)
        if rob_vols:
            pd.DataFrame(rob_vols).to_csv(ss_dir / f"synthseg_robust_{cohort}_volumes.csv", index=False)
            pd.DataFrame(rob_qcs).to_csv(ss_dir / f"synthseg_robust_{cohort}_qc.csv", index=False)
        pd.DataFrame(fs_vols).to_csv(fs_dir / f"fastsurfer_segonly_{cohort}_volumes.csv", index=False)


def test_fastsurfer_label_volume_extraction(tmp_path: Path) -> None:
    """Verify 03_run_fastsurfer.py computes exact mm3 volumes from FreeSurfer aseg+DKT labels."""
    spec = importlib.util.spec_from_file_location("run_fastsurfer", SRC_DIR / "03_run_fastsurfer.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    seg = np.zeros((10, 10, 10), dtype=np.int32)
    seg[0:2, 0:2, 0:2] = 17    # 8 voxels Left-Hippocampus
    seg[2:4, 0:2, 0:2] = 53    # 8 voxels Right-Hippocampus
    seg[4:6, 0:2, 0:2] = 1002  # 8 voxels LH DKT cortex
    seg[6:8, 0:2, 0:2] = 2002  # 8 voxels RH DKT cortex
    seg_path = tmp_path / "aparc.DKTatlas+aseg.deep.mgz"
    nib.save(nib.Nifti1Image(seg, np.diag([1.0, 1.0, 2.0, 1.0])), str(seg_path))  # voxel_vol = 2.0 mm3

    models_cfg = mod.load_models_config()["models"]["fastsurfer"]["freesurfer_label_ids"]
    vols = mod.extract_fastsurfer_volumes(seg_path, models_cfg)
    assert vols["left_hippocampus"] == pytest.approx(16.0)
    assert vols["right_hippocampus"] == pytest.approx(16.0)
    assert vols["bilateral_hippocampus"] == pytest.approx(32.0)
    assert vols["cerebral_cortex"] == pytest.approx(32.0)


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    """Run scripts 01 -> (02/03 dry-run) -> 04 -> 05 -> 06 end-to-end on synthetic NIfTIs."""
    paths = _build_synthetic_workspace(tmp_path)

    # Step 1: 01_nifti_qc_audit.py
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "01_nifti_qc_audit.py"),
            "--raw-root",
            str(paths["raw_root"]),
            "--out-dir",
            str(paths["manifests_dir"]),
        ],
        check=True,
    )
    audit_csv = paths["manifests_dir"] / "master_nifti_audit.csv"
    summary_csv = paths["manifests_dir"] / "qc_flags_summary.csv"
    assert audit_csv.is_file() and summary_csv.is_file()

    audit_df = pd.read_csv(audit_csv)
    # Must strictly exclude *defacemask*
    assert not audit_df["rel_path"].str.contains("defacemask", case=False).any()
    # Must flag the 6 ON-Harmony Philips scl_slope=82.5 scans
    assert int(audit_df["flag_on_harmony_philips_quirk"].sum()) == 6
    assert set(audit_df["cohort"].unique()) == {"on_harmony", "mr_art", "ixi", "fthp"}
    assert audit_df["load_ok"].all()

    # Step 2 & 3: verify 02_run_synthseg.py and 03_run_fastsurfer.py CLI dry-run cleanly
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "02_run_synthseg.py"),
            "--manifest",
            str(audit_csv),
            "--checkpoint-dir",
            str(paths["ss_dir"]),
            "--mode",
            "all",
            "--dry-run",
            "--cpu",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "03_run_fastsurfer.py"),
            "--manifest",
            str(audit_csv),
            "--checkpoint-dir",
            str(paths["fs_dir"]),
            "--dry-run",
            "--cpu",
        ],
        check=True,
    )

    # Populate synthetic inference outputs strictly inside tmp_path
    _populate_synthetic_inference_csvs(paths, audit_df)

    # Step 4: 04_compile_master_table.py
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "04_compile_master_table.py"),
            "--manifest",
            str(audit_csv),
            "--raw-root",
            str(paths["raw_root"]),
            "--synthseg-dir",
            str(paths["ss_dir"]),
            "--fastsurfer-dir",
            str(paths["fs_dir"]),
            "--out-dir",
            str(paths["compiled_dir"]),
            "--tables-dir",
            str(paths["tables_dir"]),
        ],
        check=True,
    )
    master_long_pq = paths["compiled_dir"] / "master_long.parquet"
    assert master_long_pq.is_file()
    ml = pd.read_parquet(master_long_pq)
    assert set(ml["model"].unique()) == {"synthseg_standard", "synthseg_robust", "fastsurfer_segonly"}
    assert ml["bilateral_hippocampus"].notna().all()
    assert ml["etiv"].notna().all()
    assert ml.loc[ml["cohort"] == "mr_art", "clinical_artefact_score"].notna().all()

    # Step 5: 05_stats_engine.py (fast bootstrap count for unit test; production defaults to 10,000)
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "05_stats_engine.py"),
            "--master-long",
            str(master_long_pq),
            "--out-dir",
            str(paths["tables_dir"]),
            "--n-boot",
            "300",
        ],
        check=True,
    )
    expected_tables = [
        "ixi_normative_slopes.csv",
        "ixi_normative_curves.csv",
        "repeatability_noise.csv",
        "on_harmony_vendor_swaps.csv",
        "on_harmony_vendor_matrix.csv",
        "fthp_clinical_spread.csv",
        "mr_art_motion_shifts.csv",
        "mr_art_motion_age_stratified.csv",
        "atrophy_yardstick_summary.csv",
        "decision_flip_rates.csv",
        "decision_flip_trajectories.csv",
        "variance_decomposition.csv",
        "silent_failure_qc_roc.csv",
        "silent_failure_mr_art_stratified.csv",
        "silent_failure_scan_level.csv",
        "loso_recalibration.csv",
        "stats_summary.json",
    ]
    for fname in expected_tables:
        fpath = paths["tables_dir"] / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty output: {fname}"

    # Verify key statistical invariants
    slopes = pd.read_csv(paths["tables_dir"] / "ixi_normative_slopes.csv")
    assert {"ages_20_86", "ages_50_86"}.issubset(set(slopes["age_arm"].unique()))
    assert {"SITE_Guys", "SITE_HH", "SITE_IOP", "ALL_ADJUSTED"}.issubset(set(slopes["site_scope"].unique()))

    ma_strat = pd.read_csv(paths["tables_dir"] / "mr_art_motion_age_stratified.csv")
    assert "age_ge_45" in set(ma_strat["age_stratum"].unique())

    var_df = pd.read_csv(paths["tables_dir"] / "variance_decomposition.csv")
    pct_sum = (
        var_df["pct_vendor"]
        + var_df["pct_scanner"]
        + var_df["pct_field_strength"]
        + var_df["pct_motion"]
        + var_df["pct_within_scanner_noise"]
    )
    assert np.allclose(pct_sum, 100.0, atol=1e-4)

    loso_df = pd.read_csv(paths["tables_dir"] / "loso_recalibration.csv")
    assert set(loso_df["k_requested"].unique()) == {3, 5, 10}

    # Step 6: 06_make_figures.py
    subprocess.run(
        [
            sys.executable,
            str(SRC_DIR / "06_make_figures.py"),
            "--tables-dir",
            str(paths["tables_dir"]),
            "--figures-dir",
            str(paths["figures_dir"]),
        ],
        check=True,
    )
    for fig_stem in [
        "fig1_atrophy_yardstick",
        "fig2_vendor_bias_matrix",
        "fig3_normative_decision_flips",
        "fig4_silent_failure_audit",
    ]:
        for ext in (".pdf", ".png"):
            fp = paths["figures_dir"] / f"{fig_stem}{ext}"
            assert fp.is_file() and fp.stat().st_size > 5_000, f"Missing/tiny figure: {fp.name}"

    for tex in ("table1_cohort_characteristics.tex", "table2_scanner_motion_years.tex"):
        tp = paths["tables_dir"] / tex
        assert tp.is_file() and r"\toprule" in tp.read_text(encoding="utf-8")


def test_colab_notebook_valid_v4_and_clean() -> None:
    """Validate colab_scanner_motion_years_L4.ipynb is valid nbformat v4 with cleared outputs."""
    nb_path = REPO_ROOT / "notebooks" / "colab_scanner_motion_years_L4.ipynb"
    assert nb_path.is_file()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat == 4
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 12
    for cell in code_cells:
        assert cell.outputs == [], "Notebook code cells must have cleared outputs before commit."
        assert cell.execution_count is None
