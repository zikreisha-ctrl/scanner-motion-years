"""Shared utilities for the Scanner-Years and Motion-Years pipeline."""

from __future__ import annotations

import csv
import fnmatch
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_cohorts_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else REPO_ROOT / "configs" / "cohorts.yaml"
    return load_yaml(path)


def load_models_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else REPO_ROOT / "configs" / "models.yaml"
    return load_yaml(path)


def strip_nifti_ext(filename: str) -> str:
    """Remove .nii.gz or .nii extension from a filename or path string."""
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return filename[:-7]
    if lower.endswith(".nii"):
        return filename[:-4]
    return filename


def make_scan_id(cohort: str, rel_path: str | Path) -> str:
    """Create a deterministic, collision-free scan_id from cohort and relative path."""
    rel = Path(rel_path).as_posix()
    stem = strip_nifti_ext(Path(rel).name)
    # Include parent session/subject components only if stem doesn't already carry them
    parts = [p for p in Path(rel).parent.parts if p not in (".", "anat")]
    prefix_parts = [p for p in parts if p not in stem]
    token = "_".join(prefix_parts + [stem]) if prefix_parts else stem
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("_")
    return f"{cohort}__{token}"


def is_excluded_path(path: Path, exclude_globs: list[str]) -> bool:
    """Check whether a file path matches any exclusion glob (case-insensitive)."""
    name_l = path.name.lower()
    posix_l = path.as_posix().lower()
    for pat in exclude_globs:
        pat_l = pat.lower()
        if fnmatch.fnmatch(name_l, pat_l) or fnmatch.fnmatch(posix_l, pat_l):
            return True
    return False


def detect_gpu_profile() -> dict[str, Any]:
    """Detect NVIDIA GPU model and total VRAM (GB), selecting L4, T4, or CPU_FALLBACK."""
    info: dict[str, Any] = {
        "has_gpu": False,
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "profile": "CPU_FALLBACK",
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            name_str, mem_mib_str = [x.strip() for x in first_line.split(",", 1)]
            vram_gb = float(mem_mib_str) / 1024.0
            info["has_gpu"] = True
            info["gpu_name"] = name_str
            info["vram_gb"] = round(vram_gb, 2)
            if vram_gb >= 20.0 or "L4" in name_str.upper() or "A100" in name_str.upper():
                info["profile"] = "L4"
            elif vram_gb >= 11.0:
                info["profile"] = "T4"
            else:
                info["profile"] = "T4"
    except Exception:
        pass
    return info


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_completed_scan_ids(csv_path: Path, id_col: str = "scan_id") -> set[str]:
    """Read already-checkpointed scan_ids from a CSV file if it exists."""
    done: set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return done
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames and id_col in reader.fieldnames:
            for row in reader:
                val = (row.get(id_col) or "").strip()
                if val:
                    done.add(val)
    return done


def append_csv_row(
    csv_path: Path,
    row: dict[str, Any],
    fieldnames: list[str] | None = None,
) -> None:
    """Append a single row to a CSV file and fsync immediately for crash-safe Drive checkpointing."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            existing_header = next(reader, None)
        cols = existing_header if existing_header else (fieldnames or list(row.keys()))
    else:
        cols = fieldnames or list(row.keys())

    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in cols})
        fh.flush()
        os.fsync(fh.fileno())
