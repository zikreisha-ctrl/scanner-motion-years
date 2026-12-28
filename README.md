# Scanner-Years and Motion-Years

**Decomposing Real-World Brain Volumetry Drift Across MRI Vendors, Clinical Scanners, and Head Motion**

Author: Muiz Zikri ([ORCID: 0009-0004-2857-4222](https://orcid.org/0009-0004-2857-4222))  
License: [MIT](LICENSE)

## Overview

This repository contains the analysis code, statistical outputs, figures, and manuscript for a four-cohort, 1,739-scan evaluation of non-biological drift in deep learning brain MRI volumetry. We benchmarked SynthSeg 2.0 (standard and `--robust` modes) and FastSurferCNN (`--seg_only`) across IXI (*n* = 581), ON-Harmony (165 scans, six 3-T scanners across three vendors), FTHP (557 scans across 116 clinical scanners), and MR-ART (436 scans under clean and graded head motion). Regional volume shifts are translated into aging-equivalent Scanner-Years, Motion-Years, and Noise-Years anchored to IXI 50–80-year normative aging slopes, alongside a quality control audit and traveling-subject vendor calibration analysis.

## Key Findings

- **Cross-vendor and multi-scanner drift:** On 3-T vendor swaps (ON-Harmony), mean absolute bilateral hippocampal drift was 2.87 Scanner-Years for SynthSeg 2.0 standard (3.14 for `--robust`) versus 9.30 Scanner-Years for FastSurferCNN; across 116 clinical scanners (FTHP), detrended 1-SD dispersion reached 4.54 (SynthSeg standard), 3.28 (`--robust`), and 10.99 (FastSurferCNN) Scanner-Years.
- **Opposing head-motion bias across architectures:** Under severe head motion (MR-ART HM2), SynthSeg `--robust` showed apparent hippocampal shrinkage (+3.45 Motion-Years, *q* < .001), whereas FastSurferCNN inflated hippocampal volume (-3.35 Motion-Years, *q* < .001; -5.80 years in adults aged ≥45 years).
- **Silent failure of segmentation QC:** For volumetric drifts of at least 3 aging-equivalent years, built-in SynthSeg `qc_mean` achieved 0.0%–2.9% sensitivity at QC < 0.65 (AUC 0.41–0.62), whereas pre-segmentation MRIQC gray-white contrast-to-noise ratio (CNR) reached AUC 0.74–0.77 under head motion.
- **Small-sample vendor calibration:** Leave-one-subject-out subtraction of empirical pairwise vendor offsets estimated from three traveling subjects reduced SynthSeg standard cross-vendor hippocampal MAE by 29.2% (Philips–Siemens) to 41.4% (GE–Philips).

## Manuscript & Outputs

- **Preprint Manuscript (PDF):** [paper/manuscript_radiology_ai.pdf](paper/manuscript_radiology_ai.pdf)
- **Manuscript Source (Markdown):** [paper/manuscript_radiology_ai.md](paper/manuscript_radiology_ai.md)
- **Figures (PDF and PNG, 300+ DPI):** [figures/](figures/)
- **Statistical Tables and LaTeX Tables 1–2:** [results/tables/](results/tables/)

## Public Data Sources

All T1-weighted MRI cohorts analyzed in this study are publicly available from their original repositories (raw imaging data are excluded from this repository):

- **IXI (Information eXtraction from Images):** https://brain-development.org/ixi-dataset/ (581 healthy adult scans, ages 20–86 years)
- **ON-Harmony (Oxford-Nottingham Harmonisation, OpenNeuro `ds004712`, v2.0.1):** https://doi.org/10.18112/openneuro.ds004712.v2.0.1 (165 scans, 20 traveling adults across six 3-T Siemens, Philips, and GE scanners)
- **FTHP (Frequently Traveling Human Phantom):** https://www.kaggle.com/datasets/ukeppendorf/frequently-traveling-human-phantom-fthp-dataset (557 scans of one adult across 116 clinical scanners at 104 sites)
- **MR-ART (Movement-Related Artefacts, OpenNeuro `ds004173`, v1.0.2):** https://doi.org/10.18112/openneuro.ds004173.v1.0.2 (436 scans, 148 adults with STAND, HM1, and HM2 conditions, clinical artifact ratings, and MRIQC metrics)

## Repository Structure

```text
scanner-motion-years/
├── LICENSE
├── README.md
├── requirements.txt
├── configs/
│   ├── cohorts.yaml            # Cohort sources, BIDS rules, and statistical parameters
│   └── models.yaml             # Pinned SynthSeg 2.0 and FastSurferCNN commits/weights
├── src/
│   ├── common.py               # Shared configuration loading and I/O helpers
│   ├── 01_nifti_qc_audit.py    # NIfTI header, affine, scl_slope, and BIDS JSON audit
│   ├── 02_run_synthseg.py      # SynthSeg 2.0 (standard and --robust) runner with checkpointing
│   ├── 03_run_fastsurfer.py    # FastSurferCNN (--seg_only) runner with L4/T4 GPU presets
│   ├── 04_compile_master_table.py  # Joins segmentations, QC scores, demographics, and metadata
│   ├── 05_stats_engine.py      # Normative slopes, Scanner/Motion/Noise-Years, REML, ROC, LOSO
│   └── 06_make_figures.py      # Publication figures (PDF/PNG) and LaTeX Tables 1–2
├── notebooks/
│   └── colab_scanner_motion_years_L4.ipynb  # End-to-end Google Colab L4 execution notebook
├── manifests/
│   ├── master_nifti_audit.csv  # Per-scan NIfTI header and signal audit manifest (1,739 scans)
│   └── qc_flags_summary.csv    # Cohort-level NIfTI QC flag summary
├── results/
│   └── tables/                 # Statistical CSV/JSON tables, stats_summary.json, LaTeX Tables 1–2
├── figures/
│   ├── fig1_atrophy_yardstick.{pdf,png}
│   ├── fig2_vendor_bias_matrix.{pdf,png}
│   ├── fig3_normative_decision_flips.{pdf,png}
│   └── fig4_silent_failure_audit.{pdf,png}
├── paper/
│   ├── manuscript_radiology_ai.pdf
│   └── manuscript_radiology_ai.md
└── tests/
    └── test_pipeline_smoke.py  # Synthetic NIfTI end-to-end pipeline smoke tests
```

## Quick Start (Google Colab L4)

1. Place your Kaggle API credentials (`kaggle.json`) in Google Drive at `/MyDrive/scanner-motion-years/kaggle.json` (or upload the file when prompted in the notebook).
2. Open `notebooks/colab_scanner_motion_years_L4.ipynb` in Google Colab and select **Runtime -> Change runtime type -> L4 GPU** (automatic T4 fallback is included).
3. Run cells sequentially. Inference outputs checkpoint per scan to `/content/drive/MyDrive/scanner-motion-years/` so interrupted sessions resume from the last completed scan.

## Local Smoke Testing

```bash
pip install -r requirements.txt
pytest -v tests/test_pipeline_smoke.py
```

## Citation

```bibtex
@misc{zikri2026scannermotionyears,
  author       = {Zikri, Muiz},
  title        = {Scanner-Years and Motion-Years: Decomposing Real-World Brain Volumetry Drift Across MRI Vendors, Clinical Scanners, and Head Motion},
  year         = {2026},
  howpublished = {\url{https://github.com/zikreisha-ctrl/scanner-motion-years}},
  note         = {ORCID: 0009-0004-2857-4222}
}
```
