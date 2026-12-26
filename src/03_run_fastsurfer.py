#!/usr/bin/env python3
"""03_run_fastsurfer.py

Runs pinned FastSurferCNN (FastSurferVINN, --seg_only, skipping FreeSurfer surface
reconstruction) across all 4 cohorts with NVIDIA L4 (24 GB VRAM) optimized batching,
automatic T4 (16 GB VRAM) fallback, OOM backoff, and per-scan Google Drive CSV
checkpointing.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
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
    append_csv_row,
    detect_gpu_profile,
    load_models_config,
    read_completed_scan_ids,
    utc_now_iso,
)


def parse_aseg_stats_measures(stats_path: Path) -> dict[str, float]:
    """Parse header # Measure lines (e.g. EstimatedTotalIntraCranialVol, MaskVol) from aseg+DKT.stats."""
    measures: dict[str, float] = {}
    if not stats_path.is_file():
        return measures
    pattern = re.compile(r"^#\s*Measure\s+([^,]+),\s*[^,]+,\s*[^,]+,\s*([0-9eE.+-]+)")
    with open(stats_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = pattern.match(line.strip())
            if m:
                key = m.group(1).strip()
                try:
                    measures[key] = float(m.group(2))
                except ValueError:
                    pass
    return measures


def extract_fastsurfer_volumes(
    seg_path: Path,
    label_cfg: dict[str, Any],
    mask_path: Path | None = None,
    stats_path: Path | None = None,
) -> dict[str, float]:
    """Compute exact mm3 structure volumes from FastSurferVINN aparc.DKTatlas+aseg.deep.mgz."""
    img = nib.load(str(seg_path))
    data = np.rint(np.asanyarray(img.get_fdata(dtype=np.float32))).astype(np.int32)
    zooms = img.header.get_zooms()[:3]
    vox_vol = float(zooms[0] * zooms[1] * zooms[2])

    unique_labels, counts = np.unique(data, return_counts=True)
    count_map = {int(lbl): int(cnt) for lbl, cnt in zip(unique_labels, counts)}

    def sum_labels(lbl_ids: list[int]) -> float:
        return float(sum(count_map.get(lbl, 0) for lbl in lbl_ids) * vox_vol)

    vols: dict[str, float] = {
        "left_hippocampus": sum_labels(label_cfg["left_hippocampus"]),
        "right_hippocampus": sum_labels(label_cfg["right_hippocampus"]),
        "left_amygdala": sum_labels(label_cfg["left_amygdala"]),
        "right_amygdala": sum_labels(label_cfg["right_amygdala"]),
        "left_thalamus": sum_labels(label_cfg["left_thalamus"]),
        "right_thalamus": sum_labels(label_cfg["right_thalamus"]),
        "left_caudate": sum_labels(label_cfg["left_caudate"]),
        "right_caudate": sum_labels(label_cfg["right_caudate"]),
        "left_lateral_ventricle": sum_labels(label_cfg["left_lateral_ventricle"]),
        "right_lateral_ventricle": sum_labels(label_cfg["right_lateral_ventricle"]),
        "left_inf_lat_vent": sum_labels(label_cfg["left_inf_lat_vent"]),
        "right_inf_lat_vent": sum_labels(label_cfg["right_inf_lat_vent"]),
        "left_cerebral_white_matter": sum_labels(label_cfg["left_cerebral_white_matter"]),
        "right_cerebral_white_matter": sum_labels(label_cfg["right_cerebral_white_matter"]),
    }

    # Cortical gray matter from DKT cortical parcellation range (1002-1035 / 2002-2035) + fallback 3/42
    lh_lo, lh_hi = label_cfg["left_cerebral_cortex_range"]
    rh_lo, rh_hi = label_cfg["right_cerebral_cortex_range"]
    lh_ctx_ids = list(range(int(lh_lo), int(lh_hi) + 1)) + list(label_cfg["left_cerebral_cortex_fallback"])
    rh_ctx_ids = list(range(int(rh_lo), int(rh_hi) + 1)) + list(label_cfg["right_cerebral_cortex_fallback"])
    vols["left_cerebral_cortex"] = sum_labels(lh_ctx_ids)
    vols["right_cerebral_cortex"] = sum_labels(rh_ctx_ids)

    # Bilateral composites
    vols["bilateral_hippocampus"] = vols["left_hippocampus"] + vols["right_hippocampus"]
    vols["bilateral_amygdala"] = vols["left_amygdala"] + vols["right_amygdala"]
    vols["bilateral_thalamus"] = vols["left_thalamus"] + vols["right_thalamus"]
    vols["bilateral_caudate"] = vols["left_caudate"] + vols["right_caudate"]
    vols["bilateral_lateral_ventricles"] = (
        vols["left_lateral_ventricle"]
        + vols["right_lateral_ventricle"]
        + vols["left_inf_lat_vent"]
        + vols["right_inf_lat_vent"]
    )
    vols["cerebral_cortex"] = vols["left_cerebral_cortex"] + vols["right_cerebral_cortex"]
    vols["cerebral_white_matter"] = (
        vols["left_cerebral_white_matter"] + vols["right_cerebral_white_matter"]
    )

    # Total segmented brain volume (nonzero labels)
    vols["brain_seg_vol_mm3"] = float(sum(cnt for lbl, cnt in count_map.items() if lbl != 0) * vox_vol)

    # Brainmask volume (eTIV proxy when Talairach/FreeSurfer is skipped)
    if mask_path is not None and mask_path.is_file():
        m_img = nib.load(str(mask_path))
        m_data = np.asanyarray(m_img.get_fdata(dtype=np.float32))
        m_zooms = m_img.header.get_zooms()[:3]
        vols["brainmask_vol_mm3"] = float(np.sum(m_data > 0) * m_zooms[0] * m_zooms[1] * m_zooms[2])
    else:
        vols["brainmask_vol_mm3"] = vols["brain_seg_vol_mm3"]

    # eTIV from aseg+DKT.stats if available; otherwise NaN (joined with SynthSeg eTIV in 04_compile)
    stats_measures = parse_aseg_stats_measures(stats_path) if stats_path else {}
    vols["etiv"] = float(stats_measures.get("EstimatedTotalIntraCranialVol", np.nan))
    return vols


def run_fastsurfer_single_scan(
    scan_path: Path,
    scan_id: str,
    fastsurfer_repo: Path,
    batch_size: int,
    viewagg_device: str,
    threads: int,
    device: str,
    runner: str,
    label_cfg: dict[str, Any],
) -> tuple[dict[str, float], int]:
    """Run FastSurferCNN (--seg_only) on one scan with automatic OOM batch-size backoff."""
    safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", scan_id)
    env = os.environ.copy()
    env["FASTSURFER_HOME"] = str(fastsurfer_repo)
    env["PYTHONPATH"] = f"{fastsurfer_repo}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["OMP_NUM_THREADS"] = str(threads)

    candidate_batches = [batch_size]
    if batch_size > 4:
        candidate_batches.append(4)
    if batch_size > 1:
        candidate_batches.append(1)

    last_err = ""
    for bs in candidate_batches:
        with tempfile.TemporaryDirectory(prefix="fastsurfer_scan_") as tmp:
            sd_dir = Path(tmp) / "sd"
            sd_dir.mkdir(parents=True, exist_ok=True)
            subj_mri = sd_dir / safe_sid / "mri"
            seg_out = subj_mri / "aparc.DKTatlas+aseg.deep.mgz"
            mask_out = subj_mri / "mask.mgz"
            stats_out = sd_dir / safe_sid / "stats" / "aseg+DKT.stats"

            if runner == "shell":
                cmd = [
                    "bash",
                    str(fastsurfer_repo / "run_fastsurfer.sh"),
                    "--t1",
                    str(scan_path),
                    "--sid",
                    safe_sid,
                    "--sd",
                    str(sd_dir),
                    "--seg_only",
                    "--no_cereb",
                    "--no_hypothal",
                    "--no_biasfield",
                    "--batch",
                    str(bs),
                    "--device",
                    device,
                    "--viewagg_device",
                    viewagg_device if bs >= 8 else "cpu",
                    "--threads",
                    str(threads),
                ]
            else:
                # Pure PyTorch FastSurferVINN entrypoint (no FreeSurfer binary/license required)
                cmd = [
                    sys.executable,
                    str(fastsurfer_repo / "FastSurferCNN" / "run_prediction.py"),
                    "--t1",
                    str(scan_path),
                    "--sid",
                    safe_sid,
                    "--sd",
                    str(sd_dir),
                    "--asegdkt_segfile",
                    str(seg_out),
                    "--brainmask_name",
                    str(mask_out),
                    "--batch_size",
                    str(bs),
                    "--device",
                    device,
                    "--viewagg_device",
                    viewagg_device if bs >= 8 else "cpu",
                    "--threads",
                    str(threads),
                    "--vox_size",
                    "min",
                ]

            proc = subprocess.run(
                cmd,
                cwd=str(fastsurfer_repo),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and seg_out.is_file():
                vols = extract_fastsurfer_volumes(
                    seg_path=seg_out,
                    label_cfg=label_cfg,
                    mask_path=mask_out if mask_out.is_file() else None,
                    stats_path=stats_out if stats_out.is_file() else None,
                )
                return vols, bs

            combined_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
            last_err = combined_err[-1200:]
            is_oom = ("out of memory" in combined_err.lower()) or ("cuda error" in combined_err.lower())
            if is_oom and bs > 1:
                print(f"    [OOM fallback] {scan_id}: CUDA OOM at batch_size={bs}, retrying smaller batch...")
                continue
            break

    raise RuntimeError(f"FastSurferCNN failed for {scan_id}: {last_err}")


def run_cohort(
    manifest_df: pd.DataFrame,
    cohort: str,
    checkpoint_dir: Path,
    fastsurfer_repo: Path,
    gpu_info: dict[str, Any],
    model_cfg: dict[str, Any],
    runner: str = "python",
    batch_override: int | None = None,
    max_scans: int | None = None,
    dry_run: bool = False,
    use_cpu: bool = False,
    fail_on_error: bool = False,
) -> dict[str, int]:
    """Run FastSurferCNN --seg_only for one cohort with per-scan checkpointing."""
    vol_csv = checkpoint_dir / model_cfg["checkpoint_vol_template"].format(cohort=cohort)
    status_csv = checkpoint_dir / f"fastsurfer_segonly_{cohort}_status.csv"

    cohort_df = manifest_df[
        (manifest_df["cohort"] == cohort) & (manifest_df["eligible_for_inference"].astype(bool))
    ].copy()
    cohort_df = cohort_df.sort_values("scan_id").reset_index(drop=True)

    done_ids = read_completed_scan_ids(vol_csv, id_col="scan_id")
    pending_df = cohort_df[~cohort_df["scan_id"].isin(done_ids)].reset_index(drop=True)
    if max_scans is not None:
        pending_df = pending_df.iloc[:max_scans]

    profile_name = "CPU_FALLBACK" if use_cpu else gpu_info["profile"]
    gpu_prof = model_cfg["gpu_profiles"].get(profile_name, model_cfg["gpu_profiles"]["T4"])
    batch_size = int(batch_override if batch_override is not None else gpu_prof["batch_size"])
    viewagg_device = "cpu" if use_cpu else str(gpu_prof["viewagg_device"])
    threads = int(gpu_prof["threads"])
    device = "cpu" if (use_cpu or not gpu_info["has_gpu"]) else "cuda"

    print(
        f"[03_run_fastsurfer] cohort={cohort} | total={len(cohort_df)} "
        f"completed={len(done_ids)} pending={len(pending_df)} | "
        f"gpu={gpu_info['gpu_name']} ({profile_name}) batch={batch_size} viewagg={viewagg_device}"
    )

    if dry_run or pending_df.empty:
        return {"completed_now": 0, "failed_now": 0, "already_done": len(done_ids)}

    label_cfg = model_cfg["freesurfer_label_ids"]
    completed_now = 0
    failed_now = 0
    total_pending = len(pending_df)

    for _, row in pending_df.iterrows():
        scan_id = str(row["scan_id"])
        scan_path = Path(str(row["abs_path"]))
        t0 = time.perf_counter()

        try:
            vols, used_batch = run_fastsurfer_single_scan(
                scan_path=scan_path,
                scan_id=scan_id,
                fastsurfer_repo=fastsurfer_repo,
                batch_size=batch_size,
                viewagg_device=viewagg_device,
                threads=threads,
                device=device,
                runner=runner,
                label_cfg=label_cfg,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            out_row = {
                "scan_id": scan_id,
                "cohort": cohort,
                "model": "fastsurfer_segonly",
                "rel_path": str(row["rel_path"]),
                "batch_used": used_batch,
                "elapsed_sec": elapsed,
                "timestamp_utc": utc_now_iso(),
                **vols,
            }
            append_csv_row(vol_csv, out_row)
            append_csv_row(
                status_csv,
                {
                    "scan_id": scan_id,
                    "cohort": cohort,
                    "status": "ok",
                    "batch_used": used_batch,
                    "elapsed_sec": elapsed,
                    "gpu_name": gpu_info["gpu_name"],
                    "error_msg": "",
                    "timestamp_utc": utc_now_iso(),
                },
            )
            completed_now += 1
            print(
                f"  [{completed_now + failed_now}/{total_pending}] OK {scan_id} "
                f"(batch={used_batch}, {elapsed:.2f}s) -> checkpointed"
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            failed_now += 1
            append_csv_row(
                status_csv,
                {
                    "scan_id": scan_id,
                    "cohort": cohort,
                    "status": "error",
                    "batch_used": batch_size,
                    "elapsed_sec": elapsed,
                    "gpu_name": gpu_info["gpu_name"],
                    "error_msg": f"{type(exc).__name__}: {str(exc)[:800]}",
                    "timestamp_utc": utc_now_iso(),
                },
            )
            print(
                f"  [{completed_now + failed_now}/{total_pending}] FAIL {scan_id} "
                f"({elapsed:.2f}s): {exc}"
            )
            if fail_on_error:
                raise

    return {
        "completed_now": completed_now,
        "failed_now": failed_now,
        "already_done": len(done_ids),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FastSurferCNN (--seg_only) with L4/T4 optimization and per-scan Drive checkpointing."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "manifests" / "master_nifti_audit.csv",
        help="Path to master_nifti_audit.csv.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw_inference" / "fastsurfer",
        help="Directory for per-scan checkpointed CSVs (point to Google Drive in Colab).",
    )
    parser.add_argument(
        "--fastsurfer-repo",
        type=Path,
        default=Path("/content/external/FastSurfer"),
        help="Path to cloned Deep-MI/FastSurfer repository (v2.6.1).",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        help="Optional subset of cohorts (default: all 4).",
    )
    parser.add_argument(
        "--runner",
        choices=["python", "shell"],
        default="python",
        help="'python' runs FastSurferCNN/run_prediction.py directly (no FreeSurfer needed); 'shell' runs run_fastsurfer.sh --seg_only.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override auto-detected GPU batch size (default: 16 on L4, 4 on T4).",
    )
    parser.add_argument(
        "--max-scans",
        type=int,
        default=None,
        help="Optional cap on newly processed scans per cohort for smoke testing.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--dry-run", action="store_true", help="Report pending scan counts only.")
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Raise immediately on first scan failure (recommended for smoke tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models_cfg = load_models_config()["models"]["fastsurfer"]
    gpu_info = detect_gpu_profile() if not args.cpu else {
        "has_gpu": False,
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "profile": "CPU_FALLBACK",
    }

    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}. Run 01_nifti_qc_audit.py first.")
    manifest_df = pd.read_csv(args.manifest)

    allowed = models_cfg["cohorts"]
    target_cohorts = [c for c in args.cohorts if c in allowed] if args.cohorts else allowed
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for cohort in target_cohorts:
        run_cohort(
            manifest_df=manifest_df,
            cohort=cohort,
            checkpoint_dir=args.checkpoint_dir,
            fastsurfer_repo=args.fastsurfer_repo,
            gpu_info=gpu_info,
            model_cfg=models_cfg,
            runner=args.runner,
            batch_override=args.batch_size,
            max_scans=args.max_scans,
            dry_run=args.dry_run,
            use_cpu=args.cpu,
            fail_on_error=args.fail_on_error,
        )


if __name__ == "__main__":
    main()
