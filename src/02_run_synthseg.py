#!/usr/bin/env python3
"""02_run_synthseg.py

Runs pinned SynthSeg 2.0 (--parc --vol --qc) in two modes:
  1. standard: on all 4 cohorts (on_harmony, fthp, mr_art, ixi)
  2. robust (--robust): on on_harmony, mr_art, and fthp

Includes runtime compatibility shims so pinned BBillot/SynthSeg (written for Keras 2
and NumPy 1.23) runs cleanly on Google Colab's TensorFlow 2.16-2.19 + tf-keras +
NumPy 2.x environment without modifying the pinned upstream checkout.

Implements crash-safe per-scan checkpointing directly to Google Drive CSVs so any
Colab disconnect resumes seamlessly from the last completed scan.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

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

# Bootstrap snippet injected when running SynthSeg_predict.py in subprocess mode
_SUBPROCESS_SHIM_CODE = r"""
import os, runpy, sys, numpy as np
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
for _a, _t in [("int", int), ("float", float), ("bool", bool), ("object", object), ("complex", complex)]:
    if not hasattr(np, _a):
        setattr(np, _a, _t)
try:
    import tf_keras
    _orig_bn = tf_keras.layers.BatchNormalization
    class _PatchedBN(_orig_bn):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("fused", False)
            super().__init__(*args, **kwargs)
    tf_keras.layers.BatchNormalization = _PatchedBN
    for _sub in ["", "layers", "backend", "models", "callbacks", "initializers", "regularizers",
                 "constraints", "activations", "utils", "optimizers", "losses", "metrics"]:
        _m = f"keras.{_sub}" if _sub else "keras"
        sys.modules[_m] = getattr(tf_keras, _sub) if _sub else tf_keras
    for _kt_path in ("tf_keras.src.engine.keras_tensor", "tf_keras.engine.keras_tensor"):
        try:
            _kt = __import__(_kt_path, fromlist=["KerasTensor"]).KerasTensor
            if not hasattr(_kt, "get_shape"):
                _kt.get_shape = lambda self: self.shape
        except Exception:
            pass
except ImportError:
    pass
_script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(_script, run_name="__main__")
"""


def patch_synthseg_repo_numpy2(synthseg_repo: Path) -> None:
    """Idempotently patch all 4 NumPy 1.24+/2.x scalar-assignment bugs in pinned BBillot/SynthSeg.

    Fixes:
      - SynthSeg/predict.py lines 579, 587, 589 (get_flip_indices: 1D np.where assigned to scalar)
      - ext/lab2im/edit_volumes.py line 640 (align_volume_to_ref: non-RAS axis swap np.where)
    """
    patches = [
        (
            synthseg_repo / "SynthSeg" / "predict.py",
            [
                (
                    "lr_indices[i, j] = np.where(labels_segmentation == lab)[0]\n",
                    "lr_indices[i, j] = np.where(labels_segmentation == lab)[0][0]\n",
                ),
                (
                    "flip_indices[i] = lr_indices[1, np.where(lr_corresp_unique[0, :] == labels_segmentation[i])]\n",
                    "flip_indices[i] = lr_indices[1, np.where(lr_corresp_unique[0, :] == labels_segmentation[i])[0][0]]\n",
                ),
                (
                    "flip_indices[i] = lr_indices[0, np.where(lr_corresp_unique[1, :] == labels_segmentation[i])]\n",
                    "flip_indices[i] = lr_indices[0, np.where(lr_corresp_unique[1, :] == labels_segmentation[i])[0][0]]\n",
                ),
            ],
        ),
        (
            synthseg_repo / "ext" / "lab2im" / "edit_volumes.py",
            [
                (
                    "swapped_axis_idx = np.where(ras_axes_flo == ras_axes_ref[i])\n",
                    "swapped_axis_idx = np.where(ras_axes_flo == ras_axes_ref[i])[0][0]\n",
                ),
            ],
        ),
    ]
    for fpath, repls in patches:
        if not fpath.is_file():
            continue
        orig = fpath.read_text(encoding="utf-8")
        updated = orig
        for old, new in repls:
            updated = updated.replace(old, new)
        if updated != orig:
            fpath.write_text(updated, encoding="utf-8")
            print(f"[02_run_synthseg] Applied NumPy 2.x compatibility patch to {fpath.name}")


def install_synthseg_compat_shims() -> None:
    """Shim NumPy 2.x removed aliases and redirect bare `import keras` to legacy `tf_keras`."""
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    # 1) NumPy 1.x -> 2.x aliases used in BBillot/SynthSeg/ext/lab2im/utils.py
    for alias, target in [
        ("int", int),
        ("float", float),
        ("bool", bool),
        ("complex", complex),
    ]:
        if not hasattr(np, alias):
            setattr(np, alias, target)

    # 2) Redirect bare `import keras` (Keras 3 on Colab) to legacy Keras 2 (`tf_keras`)
    try:
        import tf_keras

        # Match FreeSurfer mri_synthseg fix: fused=False on 5D 3D-UNet BatchNormalization under TF_USE_LEGACY_KERAS
        orig_bn = tf_keras.layers.BatchNormalization
        if not getattr(orig_bn, "_synthseg_fused_patched", False):
            class _PatchedBatchNormalization(orig_bn):
                _synthseg_fused_patched = True

                def __init__(self, *args, **kwargs):
                    kwargs.setdefault("fused", False)
                    super().__init__(*args, **kwargs)

            tf_keras.layers.BatchNormalization = _PatchedBatchNormalization

        for sub in [
            "",
            "layers",
            "backend",
            "models",
            "callbacks",
            "initializers",
            "regularizers",
            "constraints",
            "activations",
            "utils",
            "optimizers",
            "losses",
            "metrics",
        ]:
            mod_name = f"keras.{sub}" if sub else "keras"
            tf_mod = getattr(tf_keras, sub) if sub else tf_keras
            sys.modules[mod_name] = tf_mod

        # 3) KerasTensor.get_shape() shim for SynthSeg/predict_synthseg.py lines 585 & 637
        for kt_mod_path in (
            "tf_keras.src.engine.keras_tensor",
            "tf_keras.engine.keras_tensor",
            "keras.engine.keras_tensor",
        ):
            try:
                kt_mod = __import__(kt_mod_path, fromlist=["KerasTensor"])
                kt_cls = getattr(kt_mod, "KerasTensor", None)
                if kt_cls is not None and not hasattr(kt_cls, "get_shape"):
                    kt_cls.get_shape = lambda self: self.shape
            except Exception:
                pass
    except ImportError:
        pass


def read_single_row_csv(path: Path) -> dict[str, Any]:
    """Read the last non-empty data row from a SynthSeg output CSV."""
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"SynthSeg produced empty CSV: {path}")
    return dict(rows[-1])


def run_synthseg_subprocess(
    scan_path: Path,
    synthseg_repo: Path,
    mode: str,
    threads: int,
    crop: int,
    python_bin: str,
    use_cpu: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run SynthSeg_predict.py on a single scan via compatibility shim in a temp dir."""
    patch_synthseg_repo_numpy2(synthseg_repo)
    predict_script = synthseg_repo / "scripts" / "commands" / "SynthSeg_predict.py"
    if not predict_script.is_file():
        raise FileNotFoundError(f"SynthSeg entrypoint not found: {predict_script}")

    env = os.environ.copy()
    env["TF_USE_LEGACY_KERAS"] = "1"
    env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    env["PYTHONPATH"] = f"{synthseg_repo}:{env.get('PYTHONPATH', '')}".rstrip(":")

    with tempfile.TemporaryDirectory(prefix="synthseg_scan_") as tmp:
        tmp_dir = Path(tmp)
        seg_out = tmp_dir / "seg.nii.gz"
        vol_out = tmp_dir / "vol.csv"
        qc_out = tmp_dir / "qc.csv"

        cmd = [
            python_bin,
            "-c",
            _SUBPROCESS_SHIM_CODE,
            str(predict_script),
            "--i",
            str(scan_path),
            "--o",
            str(seg_out),
            "--parc",
            "--vol",
            str(vol_out),
            "--qc",
            str(qc_out),
            "--threads",
            str(threads),
            "--crop",
            str(crop),
        ]
        if mode == "robust":
            cmd.append("--robust")
        if use_cpu:
            cmd.append("--cpu")

        proc = subprocess.run(
            cmd,
            cwd=str(synthseg_repo),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            stderr_tail = (proc.stderr or proc.stdout or "")[-1500:]
            raise RuntimeError(f"SynthSeg failed (rc={proc.returncode}): {stderr_tail}")

        vol_row = read_single_row_csv(vol_out)
        qc_row = read_single_row_csv(qc_out)
        return vol_row, qc_row


class InProcessSynthSegRunner:
    """Loads SynthSeg 2.0 Keras models once per mode and runs scan-by-scan inference.

    Matches upstream BBillot/SynthSeg/SynthSeg/predict_synthseg.py line-for-line while
    avoiding the ~15 s TensorFlow model reload overhead per scan across ~3,100 scans.
    """

    def __init__(
        self,
        synthseg_repo: Path,
        mode: str,
        threads: int,
        crop: int | None,
        use_cpu: bool = False,
    ):
        patch_synthseg_repo_numpy2(synthseg_repo)
        install_synthseg_compat_shims()
        if use_cpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        if str(synthseg_repo) not in sys.path:
            sys.path.insert(0, str(synthseg_repo))

        import tensorflow as tf
        from SynthSeg.predict import get_flip_indices
        from SynthSeg.predict_synthseg import build_model, postprocess, preprocess
        from ext.lab2im import utils

        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        tf.config.threading.set_inter_op_parallelism_threads(threads)
        tf.config.threading.set_intra_op_parallelism_threads(threads)

        self.utils = utils
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.mode = mode
        self.robust = mode == "robust"
        self.fast = self.robust  # SynthSeg 2.0 enforces fast=True when robust=True
        self.cropping = utils.reformat_to_list(crop, length=3, dtype="int") if crop else None
        self.min_pad = self.cropping if self.cropping is not None else 128

        model_dir = synthseg_repo / "models"
        labels_dir = synthseg_repo / "data" / "labels_classes_priors"
        seg_weights = model_dir / ("synthseg_robust_2.0.h5" if self.robust else "synthseg_2.0.h5")
        parc_weights = model_dir / "synthseg_parc_2.0.h5"
        qc_weights = model_dir / "synthseg_qc_2.0.h5"
        for wf in (seg_weights, parc_weights, qc_weights):
            if not wf.is_file():
                raise FileNotFoundError(f"Missing SynthSeg 2.0 weight file: {wf}")

        # Exact label & name preparation from SynthSeg_predict.py + predict_synthseg.py (v2.0: n_neutral_labels=19)
        n_neutral_labels = 19
        labels_seg_raw, _ = utils.get_list_labels(
            label_list=str(labels_dir / "synthseg_segmentation_labels_2.0.npy")
        )
        if (not self.fast) and (not self.robust):
            self.labels_segmentation, self.flip_indices, unique_idx = get_flip_indices(
                labels_seg_raw, n_neutral_labels
            )
        else:
            self.labels_segmentation, unique_idx = np.unique(labels_seg_raw, return_index=True)
            self.flip_indices = None

        names_segmentation = utils.load_array_if_path(
            str(labels_dir / "synthseg_segmentation_names_2.0.npy")
        )[unique_idx]
        self.topology_classes = utils.load_array_if_path(
            str(labels_dir / "synthseg_topological_classes_2.0.npy"), load_as_numpy=True
        )[unique_idx]
        self.labels_denoiser = np.unique(
            utils.get_list_labels(str(labels_dir / "synthseg_denoiser_labels_2.0.npy"))[0]
        )

        self.labels_parcellation, unique_i_parc = np.unique(
            utils.get_list_labels(str(labels_dir / "synthseg_parcellation_labels.npy"))[0],
            return_index=True,
        )
        names_parcellation = utils.load_array_if_path(
            str(labels_dir / "synthseg_parcellation_names.npy")
        )[unique_i_parc][1:]

        labels_volumes = np.concatenate([self.labels_segmentation, self.labels_parcellation[1:]])
        names_volumes = np.concatenate([names_segmentation, names_parcellation])
        labels_volumes = np.concatenate([labels_volumes, np.array([np.max(labels_volumes + 1)])])
        names_volumes = np.concatenate([names_volumes, np.array(["total intracranial"])])

        # Exact header order produced by SynthSeg.predict.write_csv(..., skip_first=True, last_first=True)
        _, vol_u_idx = np.unique(labels_volumes, return_index=True)
        vol_headers = names_volumes[vol_u_idx].tolist()[1:]  # drop background label 0
        self.vol_headers = [vol_headers[-1]] + vol_headers[:-1]  # 'total intracranial' first

        self.labels_qc = utils.get_list_labels(
            str(labels_dir / "synthseg_qc_labels_2.0.npy")
        )[0][unique_idx]
        names_qc = utils.load_array_if_path(
            str(labels_dir / "synthseg_qc_names_2.0.npy")
        )[unique_idx]
        _, qc_u_idx = np.unique(self.labels_qc, return_index=True)
        self.qc_headers = names_qc[qc_u_idx].tolist()[1:]  # drop background label 0

        print(f"[02_run_synthseg] Building in-process SynthSeg 2.0 ({mode}) Keras graph...")
        self.net = build_model(
            path_model_segmentation=str(seg_weights),
            path_model_parcellation=str(parc_weights),
            path_model_qc=str(qc_weights),
            input_shape_qc=224,
            labels_segmentation=self.labels_segmentation,
            labels_denoiser=self.labels_denoiser,
            labels_parcellation=self.labels_parcellation,
            labels_qc=self.labels_qc,
            sigma_smoothing=0.5,
            flip_indices=self.flip_indices,
            robust=self.robust,
            do_parcellation=True,
            do_qc=True,
        )

    def predict_one(self, scan_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        image, aff, h, im_res, shape, pad_idx, crop_idx = self.preprocess(
            path_image=str(scan_path),
            ct=False,
            crop=self.cropping,
            min_pad=self.min_pad,
            path_resample=None,
        )
        shape_input = self.utils.add_axis(np.array(image.shape[1:-1]))
        post_patch_segmentation, post_patch_parcellation, qc_score = self.net.predict(
            [image, shape_input], verbose=0
        )
        _, _, volumes = self.postprocess(
            post_patch_seg=post_patch_segmentation,
            post_patch_parc=post_patch_parcellation,
            shape=shape,
            pad_idx=pad_idx,
            crop_idx=crop_idx,
            labels_segmentation=self.labels_segmentation,
            labels_parcellation=self.labels_parcellation,
            aff=aff,
            im_res=im_res,
            fast=self.fast,
            topology_classes=self.topology_classes,
            v1=False,
        )

        subj_name = scan_path.name.replace(".nii.gz", "").replace(".nii", "")
        volumes_list = [float(v) for v in volumes]
        if len(volumes_list) != len(self.vol_headers):
            raise RuntimeError(
                f"SynthSeg volume count mismatch: got {len(volumes_list)}, expected {len(self.vol_headers)}"
            )
        vol_dict: dict[str, Any] = {"subject": subj_name}
        for hdr, val in zip(self.vol_headers, volumes_list):
            vol_dict[str(hdr)] = val

        # Drop background index 0 identically to SynthSeg/predict_synthseg.py line 211
        qc_vals = np.around(np.clip(np.squeeze(qc_score)[1:], 0.0, 1.0), 4)
        qc_list = [float(q) for q in np.atleast_1d(qc_vals)]
        if len(qc_list) != len(self.qc_headers):
            raise RuntimeError(
                f"SynthSeg QC count mismatch: got {len(qc_list)}, expected {len(self.qc_headers)}"
            )
        qc_dict: dict[str, Any] = {"subject": subj_name}
        for hdr, val in zip(self.qc_headers, qc_list):
            qc_dict[str(hdr)] = val

        return vol_dict, qc_dict


def run_cohort_mode(
    manifest_df: pd.DataFrame,
    cohort: str,
    mode: str,
    checkpoint_dir: Path,
    synthseg_repo: Path,
    gpu_info: dict[str, Any],
    model_cfg: dict[str, Any],
    engine: str = "auto",
    max_scans: int | None = None,
    dry_run: bool = False,
    use_cpu: bool = False,
    fail_on_error: bool = False,
) -> dict[str, int]:
    """Run SynthSeg for one (cohort, mode) pair with per-scan checkpointing."""
    mode_cfg = model_cfg["modes"][mode]
    vol_csv = checkpoint_dir / mode_cfg["checkpoint_vol_template"].format(cohort=cohort)
    qc_csv = checkpoint_dir / mode_cfg["checkpoint_qc_template"].format(cohort=cohort)
    status_csv = checkpoint_dir / f"synthseg_{mode}_{cohort}_status.csv"

    cohort_df = manifest_df[
        (manifest_df["cohort"] == cohort) & (manifest_df["eligible_for_inference"].astype(bool))
    ].copy()
    cohort_df = cohort_df.sort_values("scan_id").reset_index(drop=True)

    done_vol = read_completed_scan_ids(vol_csv, id_col="scan_id")
    done_qc = read_completed_scan_ids(qc_csv, id_col="scan_id")
    done_ids = done_vol & done_qc

    pending_df = cohort_df[~cohort_df["scan_id"].isin(done_ids)].reset_index(drop=True)
    if max_scans is not None:
        pending_df = pending_df.iloc[:max_scans]

    print(
        f"[02_run_synthseg] cohort={cohort} mode={mode} | "
        f"total={len(cohort_df)} completed={len(done_ids)} pending={len(pending_df)} | "
        f"gpu={gpu_info['gpu_name']} ({gpu_info['profile']})"
    )

    if dry_run or pending_df.empty:
        return {"completed_now": 0, "failed_now": 0, "already_done": len(done_ids)}

    gpu_profile_cfg = model_cfg["gpu_profiles"].get(
        gpu_info["profile"], model_cfg["gpu_profiles"]["T4"]
    )
    threads = int(gpu_profile_cfg.get("threads", 2))
    crop = int(gpu_profile_cfg.get("crop", 192))

    in_proc_runner = None
    active_engine = engine
    if active_engine in ("auto", "python"):
        try:
            in_proc_runner = InProcessSynthSegRunner(
                synthseg_repo=synthseg_repo,
                mode=mode,
                threads=threads,
                crop=crop,
                use_cpu=use_cpu,
            )
            active_engine = "python"
        except Exception as exc:
            if engine == "python":
                raise
            import traceback
            print(
                f"[02_run_synthseg] In-process loader unavailable ({exc}); "
                "falling back to per-scan subprocess mode.\n"
                + traceback.format_exc()
            )
            active_engine = "subprocess"

    completed_now = 0
    failed_now = 0
    total_pending = len(pending_df)

    for _, row in pending_df.iterrows():
        scan_id = str(row["scan_id"])
        scan_path = Path(str(row["abs_path"]))
        t0 = time.perf_counter()

        try:
            if active_engine == "python" and in_proc_runner is not None:
                vol_row, qc_row = in_proc_runner.predict_one(scan_path)
            else:
                vol_row, qc_row = run_synthseg_subprocess(
                    scan_path=scan_path,
                    synthseg_repo=synthseg_repo,
                    mode=mode,
                    threads=threads,
                    crop=crop,
                    python_bin=sys.executable,
                    use_cpu=use_cpu,
                )

            elapsed = round(time.perf_counter() - t0, 3)
            meta = {
                "scan_id": scan_id,
                "cohort": cohort,
                "model": f"synthseg_{mode}",
                "rel_path": str(row["rel_path"]),
                "elapsed_sec": elapsed,
                "timestamp_utc": utc_now_iso(),
            }
            full_vol_row = {**meta, **vol_row}
            full_qc_row = {**meta, **qc_row}

            append_csv_row(vol_csv, full_vol_row)
            append_csv_row(qc_csv, full_qc_row)
            append_csv_row(
                status_csv,
                {
                    "scan_id": scan_id,
                    "cohort": cohort,
                    "mode": mode,
                    "status": "ok",
                    "elapsed_sec": elapsed,
                    "gpu_name": gpu_info["gpu_name"],
                    "engine": active_engine,
                    "error_msg": "",
                    "timestamp_utc": utc_now_iso(),
                },
            )
            completed_now += 1
            print(
                f"  [{completed_now + failed_now}/{total_pending}] OK {scan_id} "
                f"({elapsed:.2f}s) -> checkpointed"
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 3)
            failed_now += 1
            append_csv_row(
                status_csv,
                {
                    "scan_id": scan_id,
                    "cohort": cohort,
                    "mode": mode,
                    "status": "error",
                    "elapsed_sec": elapsed,
                    "gpu_name": gpu_info["gpu_name"],
                    "engine": active_engine,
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
        description="Run SynthSeg 2.0 (standard and --robust) with per-scan Drive checkpointing."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "manifests" / "master_nifti_audit.csv",
        help="Path to master_nifti_audit.csv generated by 01_nifti_qc_audit.py.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw_inference" / "synthseg",
        help="Directory for per-scan checkpointed CSVs (point to Google Drive in Colab).",
    )
    parser.add_argument(
        "--synthseg-repo",
        type=Path,
        default=Path("/content/external/SynthSeg"),
        help="Path to cloned BBillot/SynthSeg repository with models/*.h5 downloaded.",
    )
    parser.add_argument(
        "--mode",
        choices=["standard", "robust", "all"],
        default="all",
        help="SynthSeg inference mode: standard (4 cohorts), robust (3 cohorts), or all.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=None,
        help="Optional subset of cohorts to process (filtered by mode eligibility).",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "python", "subprocess"],
        default="auto",
        help="Inference backend: auto (in-process Keras with subprocess fallback), python, or subprocess.",
    )
    parser.add_argument(
        "--max-scans",
        type=int,
        default=None,
        help="Optional cap on newly processed scans per (cohort, mode) for smoke testing.",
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
    models_cfg = load_models_config()["models"]["synthseg"]
    gpu_info = (
        detect_gpu_profile()
        if not args.cpu
        else {
            "has_gpu": False,
            "gpu_name": "CPU",
            "vram_gb": 0.0,
            "profile": "CPU_FALLBACK",
        }
    )

    if not args.manifest.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {args.manifest}. Run 01_nifti_qc_audit.py first."
        )
    manifest_df = pd.read_csv(args.manifest)

    modes = ["standard", "robust"] if args.mode == "all" else [args.mode]
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        allowed_cohorts = models_cfg["modes"][mode]["cohorts"]
        target_cohorts = (
            [c for c in args.cohorts if c in allowed_cohorts]
            if args.cohorts
            else allowed_cohorts
        )
        for cohort in target_cohorts:
            run_cohort_mode(
                manifest_df=manifest_df,
                cohort=cohort,
                mode=mode,
                checkpoint_dir=args.checkpoint_dir,
                synthseg_repo=args.synthseg_repo,
                gpu_info=gpu_info,
                model_cfg=models_cfg,
                engine=args.engine,
                max_scans=args.max_scans,
                dry_run=args.dry_run,
                use_cpu=args.cpu,
                fail_on_error=args.fail_on_error,
            )


if __name__ == "__main__":
    main()
