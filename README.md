# Scanner-Years and Motion-Years

**Decomposing Real-World Brain Volumetry Drift Across MRI Vendors, Clinical Scanners, and Head Motion**

Reproducible radiology AI research repository targeting *Radiology: Artificial Intelligence* (RSNA), *Medical Physics* (AAPM), or *Human Brain Mapping / NeuroImage: Clinical*.

## Manuscript

- **Full Manuscript (PDF):** [paper/manuscript_radiology_ai.pdf](paper/manuscript_radiology_ai.pdf)
- **Manuscript Source (Markdown):** [paper/manuscript_radiology_ai.md](paper/manuscript_radiology_ai.md)
- **Publication Figures (300+ DPI PDF & PNG):** [figures/](figures/)
- **Statistical Tables & LaTeX Tables 1–2:** [results/tables/](results/tables/)

## Repository Structure

```text
scanner-motion-years/
├── configs/
│   ├── cohorts.yaml            # Cohort definitions, OpenNeuro/IXI/Kaggle sources, BIDS rules
│   └── models.yaml             # Pinned SynthSeg 2.0 & FastSurferCNN versions/hashes and L4/T4 presets
├── src/
│   ├── 01_nifti_qc_audit.py    # Exhaustive NIfTI header, affine, scl_slope & BIDS JSON audit
│   ├── 02_run_synthseg.py      # SynthSeg 2.0 (standard + --robust) with per-scan Drive checkpointing
│   ├── 03_run_fastsurfer.py    # FastSurferCNN (--seg_only) with L4/T4 GPU auto-tuning & checkpointing
│   ├── 04_compile_master_table.py  # Joins segmentations, QC scores, demographics & acquisition metadata
│   ├── 05_stats_engine.py      # Normative aging, Scanner/Motion/Noise-Years, decision flips, LME, ROC, LOSO
│   └── 06_make_figures.py      # 300+ DPI publication figures (PDF + PNG) & LaTeX Tables 1–2
├── notebooks/
│   └── colab_scanner_motion_years_L4.ipynb  # Single upload-ready Google Colab L4 notebook
├── manifests/                  # NIfTI QC audit manifests (tracked)
├── results/tables/             # Publication CSV/JSON/LaTeX tables (tracked)
├── figures/                    # 300+ DPI PDF & PNG figures (tracked)
├── paper/
│   ├── manuscript_radiology_ai.pdf  # Compiled submission-ready manuscript PDF
│   └── manuscript_radiology_ai.md   # Markdown manuscript source
└── tests/
    └── test_pipeline_smoke.py  # End-to-end synthetic NIfTI smoke tests
```

## Quick Start (Google Colab L4 GPU)

1. Place your Kaggle API key (`kaggle.json`) in Google Drive at `/MyDrive/scanner-motion-years/kaggle.json` (or upload it interactively in Section 2).
2. Upload `notebooks/colab_scanner_motion_years_L4.ipynb` to Google Colab and select **Runtime → Change runtime type → L4 GPU** (automatic fallback to T4 16 GB VRAM is built in).
3. Run cells top-to-bottom. All inference outputs checkpoint per-scan directly to Google Drive (`/content/drive/MyDrive/scanner-motion-years/`) so disconnects resume seamlessly.

## Local Smoke Testing

```bash
pip install -r requirements.txt
pytest -v tests/test_pipeline_smoke.py
```
