# Scanner-Years and Motion-Years: Decomposing Real-World Brain Volumetry Drift Across MRI Vendors, Clinical Scanners, and Head Motion

**Article Type:** Original Research  
**Target Journal:** *Radiology: Artificial Intelligence* (RSNA)  
**Running Title:** Scanner-Years and Motion-Years in Brain MRI Volumetry  

---

## Summary Statement

Switching MRI vendors or incurring graded head motion causes hippocampal volume drift equal to 2.9 to 13.5 aging-equivalent years, while automated segmentation quality control misses over 97% of failures.

## Key Results

- Across 1,739 T1-weighted scans from four public cohorts, 3-T vendor swaps produced mean absolute hippocampal shifts of 2.87 aging-equivalent years (95% CI: 2.35, 3.46) with SynthSeg 2.0 and 9.30 years (95% CI: 6.59, 12.25) with FastSurferCNN, while 116-scanner clinical 1-SD dispersion reached 4.54 and 10.99 years.
- Severe head motion (HM2) diverged in sign across architectures: SynthSeg `--robust` showed apparent hippocampal loss (+3.45 Motion-Years; *q* < .001), whereas FastSurferCNN inflated hippocampal volume (-3.35 years; *q* < .001; -5.80 years in adults ≥45 years).
- Built-in SynthSeg quality control failed to detect drifts of 3 years or greater across vendors (AUC, 0.41–0.49; 0% sensitivity at QC < 0.65) and underperformed MRIQC contrast-to-noise ratio during motion (AUC, 0.58–0.62 vs 0.74–0.77); vendor calibration using three traveling subjects cut SynthSeg cross-vendor error by 29% to 41%.

---

## Abstract

### Background
Automated deep learning brain volumetry is increasingly used in dementia evaluation, yet non-biological volume shifts from MRI scanner transitions and head motion are rarely expressed on a clinical aging scale.

### Purpose
To decompose brain volumetry drift across repeat scans, 3-T MRI vendors, 116 clinical scanners, and graded head motion into aging-equivalent Scanner-Years and Motion-Years, and to audit quality control (QC) and vendor calibration.

### Materials and Methods
This retrospective study analyzed 1,739 T1-weighted scans from four public cohorts: IXI (*n* = 581, ages 20–86 years), ON-Harmony (165 scans, 20 adults, six 3-T scanners, three vendors), FTHP (557 scans, 1 adult, 116 clinical scanners), and MR-ART (436 scans, 148 adults, clean and two graded motion conditions). Scans were segmented using SynthSeg 2.0 (standard and `--robust`) and FastSurferCNN (`--seg_only`). Raw and estimated total intracranial volume–adjusted bilateral hippocampal shifts were anchored to IXI 50–80-year slopes using 10,000-resample subject-clustered bootstrapping and Benjamini–Hochberg–adjusted Wilcoxon tests.

### Results
Within-scanner 95% repeatability spanned 3.37 to 7.63 Noise-Years. On ON-Harmony, GE-to-Siemens swaps caused +13.50 Scanner-Years (95% CI: 9.10, 17.87; *q* < .001) with FastSurferCNN versus -1.06 years (*q* = .15) with SynthSeg standard; Philips-to-Siemens swaps caused +2.51 years (*q* < .001) with SynthSeg standard and +0.50 years (*q* = .50) with `--robust`. Detrended FTHP 116-scanner 1-SD spread reached 4.54 years (SynthSeg standard), 3.28 years (`--robust`), and 10.99 years (FastSurferCNN). Severe motion caused +3.45 Motion-Years with SynthSeg `--robust` (*q* < .001) versus -3.35 years with FastSurferCNN (*q* < .001). SynthSeg QC achieved 0.0% to 2.9% sensitivity at QC < 0.65 for drifts of 3 years or greater (AUC, 0.41–0.62), whereas MRIQC contrast-to-noise ratio reached AUC 0.74 to 0.77. Calibrating vendor offsets with three traveling subjects reduced SynthSeg cross-vendor error by 29.2% to 41.4%.

### Conclusion
Scanner transitions and head motion induce multi-year hippocampal errors that bypass segmentation-derived QC and diverge across architectures; pre-segmentation image quality metrics and three-subject vendor calibration mitigate this risk.

---

## Abbreviations

AD = Alzheimer disease; BIDS = Brain Imaging Data Structure; CJV = coefficient of joint variation; CNR = contrast-to-noise ratio; EFC = entropy focus criterion; eTIV = estimated total intracranial volume; FDR = false discovery rate; FTHP = Frequently Traveling Human Phantom; HM1 = low head motion; HM2 = high head motion; IQM = image quality metric; IXI = Information eXtraction from Images; LOSO = leave-one-subject-out; MAE = mean absolute error; MCI = mild cognitive impairment; MR-ART = Movement-Related Artefacts; ON-Harmony = Oxford-Nottingham Harmonisation; QC = quality control; RC = repeatability coefficient; REML = restricted maximum likelihood; STAND = motion-free standard acquisition; T1w = T1-weighted.

---

## Introduction

Automated brain volumetry has transitioned from research pipelines into routine clinical neuroradiology workflows for dementia workup, epilepsy presurgical assessment, and multiple sclerosis monitoring. Deep learning segmentation models such as SynthSeg 2.0 (1,2) and FastSurferCNN (3,4) generate regional subcortical and cortical volumes in seconds rather than hours, enabling longitudinal tracking of hippocampal volume loss—a structural marker that declines by approximately 0.5% to 1.4% per year in cognitively unimpaired older adults and 3.5% to 4.7% per year in mild cognitive impairment (MCI) and Alzheimer disease (AD) (5). Yet in real-world health systems, patients undergoing serial MRI rarely return to the same scanner, vendor, or magnetic field strength, and cognitively impaired patients frequently move during three-dimensional T1-weighted (T1w) acquisitions.

Non-biological measurement error from hardware heterogeneity and patient motion has been documented separately in technical neuroimaging studies. Multi-scanner traveling-subject studies demonstrate systematic inter-vendor volume offsets driven by pulse sequence physics, gradient nonlinearity, and tissue contrast differences (6,7), while controlled in-scanner motion experiments show that head movement blurs gray-white boundaries and biases gray matter volume estimates (8,9). Most prior evaluations report these errors as Dice overlap scores, intraclass correlation coefficients, or millimeter-cubed differences. Although statistically valid, such metrics do not directly inform a radiologist whether switching a patient from a 3-T Siemens scanner to a 3-T GE scanner—or accepting a mildly motion-degraded T1w scan—can push a healthy hippocampus across a clinical atrophy threshold (*z* ≤ -1.5 or >2% apparent annual loss). Head-to-head comparisons of domain-randomized architectures (SynthSeg 2.0) against contrast-trained resolution-adaptive networks (FastSurferCNN) across paired real-world scanner swaps and real head motion within a unified variance decomposition framework remain scarce, and little evidence addresses whether built-in automated quality control (QC) flags clinically consequential volumetric drift.

The purpose of this study was to decompose non-biological brain volumetry error across four distinct real-world acquisition regimes—within-scanner repeat noise, 3-T cross-vendor swaps, 116-scanner clinical fleet dispersion, and real graded head motion—into clinically interpretable aging-equivalent Scanner-Years, Motion-Years, and Noise-Years. We also quantified clinical normative decision-flip rates before and after estimated total intracranial volume (eTIV) normalization, evaluated whether SynthSeg QC scores and image-level MRIQC metrics detect multi-year volumetric errors, and tested minimal traveling-subject vendor recalibration.

---

## Materials and Methods

### Study Design and Publicly Available Cohorts
This retrospective secondary analysis used four publicly available, de-identified human structural MRI datasets; institutional review board approval and written informed consent were obtained by the original investigators for each cohort. Across all four cohorts, 1,739 three-dimensional T1w MRI volumes were analyzed without synthetic motion simulation or image augmentation.

**Information eXtraction from Images (IXI)** (`https://brain-development.org/ixi-dataset/`) contributed 581 healthy adult T1w scans (563 with documented age: mean 48.6 years, range 20.0–86.3 years; 313 women, 253 men) from three London centers: Guy's Hospital (1.5-T Philips Intera; *n* = 313 with age/sex), Hammersmith Hospital (3.0-T Philips Intera; *n* = 181), and Institute of Psychiatry (1.5-T GE Signa; *n* = 66). IXI served exclusively to establish normative adult aging trajectories and site-adjusted annual atrophy slopes.

**Oxford-Nottingham Harmonisation (ON-Harmony; OpenNeuro `ds004712`, v2.0.1)** (6) contributed 165 T1w scans from 20 healthy traveling adults (mean age 32.1 years, range 19–50 years; 103 male and 62 female scan sessions) imaged across six 3-T scanners spanning Siemens (75 scans), Philips (50 scans), and GE (40 scans), including 108 within-scanner repeat scans in 33 clusters.

**Frequently Traveling Human Phantom (FTHP)** (7) contributed 557 T1w scans of one healthy male volunteer across 116 clinical scanners at 104 sites over 2.60 years (ages 48.64–51.23 years, mean 49.7 years) spanning Siemens (325), Philips (181), and GE (51) at 1.5 T (400), 3.0 T (153), and 1.0 T (4). Following `FTHP_Metadata.xlsx`, 26 author-flagged scans (25 postprocessing-only duplicates, 1 DICOM/NIfTI discrepancy) were excluded from primary inter-scanner dispersion analyses, leaving 531 primary scans across 116 scanners (and 516 within-session repeat scans across 132 sessions).

**Movement-Related Artefacts (MR-ART; OpenNeuro `ds004173`, v1.0.2)** (9) contributed 436 single-scanner 3-T Siemens Prisma T1w scans from 148 healthy adults (mean age 29.5 years, range 18.2–74.8 years; 281 female and 155 male scan sessions), each undergoing one motion-free scan (STAND; *n* = 148) and two same-session instructed head-nodding acquisitions: mild (HM1; *n* = 141) and severe (HM2; *n* = 147). Every scan included an independent neuroradiologist clinical artifact rating (1 = good, 2 = medium, 3 = clinically unusable) and MRIQC (v0.16.1) image quality metrics (IQMs) (10).

### NIfTI Audit and Deep Learning Segmentation Pipelines
All 1,739 T1w volumes underwent automated header and signal verification (`src/01_nifti_qc_audit.py`), explicitly excluding `*defacemask*` files. We audited voxel spacing, anisotropy ratio, canonical orientation, affine determinant sign, qform/sform codes, raw header scaling (`dataobj.slope` and `dataobj.inter`, checking explicitly for Philips scale-slope anomalies), NaN/Inf presence, intensity percentiles, and Brain Imaging Data Structure (BIDS) JSON scanner metadata.

Scans were segmented on an NVIDIA L4 GPU (24 GB VRAM) using pinned repository commits and checksum-verified weights. **SynthSeg 2.0** (`BBillot/SynthSeg`, commit `2a2aa3bb`) (1,2) was executed in `standard` mode (`--parc --vol --qc`) on all 1,739 scans and in `--robust` mode (denoiser-regularized clinical cascade) on all 1,158 scans across ON-Harmony, FTHP, and MR-ART, outputting regional volumes, native eTIV (`total intracranial`), and eight predicted-Dice QC scores (0–1 scale, summarized by global `qc_mean`, `qc_min`, and `qc_hipp_amyg`). **FastSurferCNN / FastSurferVINN** (`Deep-MI/FastSurfer`, v2.6.1, commit `6fa0b027`) (3,4) was executed in `--seg_only` mode (`--no_cereb --no_hypothal --no_biasfield`), skipping FreeSurfer surface reconstruction. Volumes were extracted directly from label maps across bilateral hippocampus, amygdala, thalamus, caudate, lateral ventricles (including inferior horns), cerebral cortex (DKT parcellation), and cerebral white matter. Because `--seg_only` omits Talairach eTIV estimation, scan-matched SynthSeg 2.0 standard eTIV served as the common intracranial volume reference for FastSurfer eTIV-residualized analyses.

### Normative Aging Curves and Clinical Yardstick Translation
Primary analyses targeted bilateral hippocampus; secondary analyses covered six additional regions. On IXI participants with complete age and sex data (*n* = 560, ages 20–86 years; *n* = 272 in the mandatory ages 50–86 dementia-screening arm), we fit site- and sex-adjusted linear, quadratic, natural cubic spline, and linear mixed-effects (random site intercept) models, alongside separate within-site models for Guy's, Hammersmith, and Institute of Psychiatry to guard against site–age confounding. SynthSeg `--robust` (not run on IXI) was anchored to SynthSeg standard IXI slopes. Residual eTIV normalization followed $V_{\text{adj}} = V_{\text{raw}} - \gamma(\text{eTIV} - \overline{\text{eTIV}}_{\text{IXI}})$, with $\gamma$ estimated on IXI per model and region.

Every volumetric shift ($\Delta V$, in $\text{mm}^3$) was converted into signed aging-equivalent years:

$$\text{Drift-Years} = \frac{\Delta V}{\beta_{\text{IXI, 50–80}}}$$

where $\beta_{\text{IXI, 50–80}}$ is the site- and sex-adjusted IXI linear aging slope over ages 50 to 80 years (avoiding unstable ratios from near-zero young-adult hippocampal slopes). Positive values always denote apparent accelerated atrophy (tissue loss or ventricular expansion). Structures whose 50–80-year IXI slope was non-significant (*P* ≥ .05) were omitted from year translation. Hippocampal percentage shifts were also divided by a 3.5%/year MCI/AD atrophy benchmark (5) to express **MCI-equivalent years**.

### Paired Drift, Variance Decomposition, QC Audit, and Recalibration
Within-scanner repeatability ($\sigma_{\text{within}}$) was estimated from ON-Harmony repeat clusters (33 clusters, 108 scans) and FTHP within-session repeats (132 sessions, 516 scans SynthSeg; 113 sessions, 443 scans FastSurfer) and converted to the 95% repeatability coefficient ($\text{RC}_{95} = 1.96\sqrt{2}\,\sigma_{\text{within}}$). Pairwise 3-T vendor bias was computed across all six directed Siemens, Philips, and GE transitions in ON-Harmony (*n* = 20). On FTHP, linear biological aging over the 2.60-year span was regressed out before computing detrended across-scanner 1-SD dispersion and 95% random-swap intervals ($1.96\sqrt{2}\,\text{SD}$). On MR-ART, paired motion shifts (`HM1 − STAND`, *n* = 141; `HM2 − STAND`, *n* = 147) were evaluated overall and stratified by age tertile plus adults aged 45 years or older (HM1 *n* = 11; HM2 *n* = 16).

Normative clinical decision-flip rates measured the fraction of scan pairs crossing age- and sex-adjusted IXI quadratic thresholds (*z* ≤ -1.5, *z* ≤ -2.0, or >2% apparent hippocampal loss) purely from a vendor swap or head motion. Non-biological hippocampal variance across pooled repeated-measures cohorts (*n* = 1,132 SynthSeg; *n* = 1,057 FastSurfer) was partitioned across vendor, scanner, field strength, motion condition, and within-scanner noise via exact Woodbury-Cholesky restricted maximum likelihood (REML) after absorbing fixed subject effects and phantom age. For the silent failure audit, scan pairs with $|\text{Scanner-Years}| \ge 3$ or $|\text{Motion-Years}| \ge 3$ were labeled volumetric failures; ROC AUCs and sensitivities at QC < 0.65 were evaluated for SynthSeg QC scores and MR-ART MRIQC IQMs (CNR, CJV, EFC, `qi_1`, total SNR, FWHM), stratified by neuroradiologist clinical score (1–3). Finally, leave-one-subject-out (LOSO) vendor recalibration on ON-Harmony subtracted mean pairwise vendor offsets estimated from *k* ∈ {3, 5, 10} calibration subjects (200 random draws per held-out subject) and quantified mean absolute error (MAE) reduction.

### Statistical Analysis
All 95% CIs were computed using 10,000-resample subject-clustered bias-corrected bootstrapping. Paired shifts were tested with two-sided Wilcoxon signed-rank tests and Benjamini–Hochberg false discovery rate (FDR) correction (*q* < .05). All scripts, model hashes, and tables are reproducible (`src/01_nifti_qc_audit.py`–`src/06_make_figures.py`).

---

## Results

### Cohort Characteristics and Image Quality Audit
All 1,739 T1w scans passed NIfTI validation with zero NaN/Inf intensities and zero missing affine transforms (Table 1). Eighteen FTHP scans had slice anisotropy ratios greater than 2.5, and three FTHP scans had `scl_slope` greater than 10 (maximum, 10.17); all ON-Harmony OpenNeuro scans had `scl_slope` equal to 1.0. SynthSeg 2.0 completed 100% of assigned scans in standard (1,739/1,739; median 14.1–23.5 seconds/scan) and `--robust` (1,158/1,158; median 9.3–12.3 seconds/scan) modes. FastSurferCNN completed 100% of IXI (581/581), MR-ART (436/436), and ON-Harmony (165/165) scans (median 41.7–43.9 seconds/scan) and 470 of 557 FTHP scans (84.4%; 456 primary scans across 103 scanners), as 87 sub-millimeter (0.5-mm) clinical FTHP scans exceeded 24 GB VRAM during VINN inference even at batch size 1.

### Normative Aging Curves
Across IXI ages 20 to 86 years (*n* = 560), site- and sex-adjusted linear hippocampal decline was -19.8 mm³/year (-0.25%/year; *P* < .001) for SynthSeg standard and -17.3 mm³/year (-0.22%/year; *P* < .001) for FastSurferCNN (identical under mixed-effects modeling). Within the ages 50 to 86 dementia-screening arm (*n* = 272), slopes steepened to -51.1 mm³/year (-0.64%/year; *P* < .001) for SynthSeg and -43.7 mm³/year (-0.55%/year; *P* < .001) for FastSurferCNN, with consistent within-site slopes at Guy's (-51.4 and -44.8 mm³/year) and Hammersmith (-56.1 and -45.8 mm³/year; all *P* < .001) and non-significant estimates at the smaller Institute of Psychiatry site (*n* = 16; -14.4 and -11.1 mm³/year; *P* ≥ .64).

Dedicated 50–80-year IXI anchor slopes were -45.07 mm³/year (SynthSeg) and -36.28 mm³/year (FastSurfer) for hippocampus. Secondary 50–80-year anchor slopes (SynthSeg / FastSurfer) were -18.20 / -18.20 mm³/year (amygdala), -72.38 / -92.78 mm³/year (thalamus), +784.03 / +756.06 mm³/year (lateral ventricles), -1,169.10 / -1,493.19 mm³/year (cortex), and -1,698.31 / -1,715.79 mm³/year (white matter). Caudate declined with SynthSeg (-20.66 mm³/year; ages 50–86 *P* = .009) but was flat with FastSurfer (+2.28 mm³/year; *P* = .73) and omitted from FastSurfer year translation.

### Within-Scanner Repeatability Noise
Same-scanner repeats defined the precision floor (Table 2; Figure 1). On ON-Harmony (33 clusters, 108 scans), bilateral hippocampal $\text{RC}_{95}$ was 208.8 mm³ (2.30%; 4.63 Noise-Years, 95% CI: 3.87, 6.80; 0.66 MCI-equivalent years) for SynthSeg standard, 208.4 mm³ (2.49%; 4.62 years, 95% CI: 3.89, 5.44) for `--robust`, and 276.9 mm³ (3.04%; 7.63 years, 95% CI: 6.33, 10.77; 0.87 MCI-equivalent years) for FastSurferCNN. On FTHP within-session repeats, $\text{RC}_{95}$ narrowed to 153.7 mm³ (1.82%; 3.41 Noise-Years) for SynthSeg standard, 152.0 mm³ (2.01%; 3.37 years) for `--robust`, and 125.7 mm³ (1.55%; 3.47 years) for FastSurferCNN.

### Cross-Vendor Scanner Bias and 116-Scanner Clinical Spread
On ON-Harmony (*n* = 20), pairwise 3-T vendor swaps produced model-dependent hippocampal bias (Table 2; Figure 2). With raw SynthSeg standard volumes, Philips − Siemens shifted by -113.1 mm³ (-1.23%; +2.51 Scanner-Years, 95% CI: 1.68, 3.37; *q* < .001), GE − Philips by +160.7 mm³ (+1.76%; -3.56 years, 95% CI: -4.63, -2.61; *q* < .001), and GE − Siemens by -1.06 years (*q* = .15), yielding a mean absolute shift of 2.87 Scanner-Years (95% CI: 2.35, 3.46; 0.40 MCI-equivalent years). SynthSeg `--robust` eliminated systematic raw pairwise vendor bias (Philips − Siemens +0.50 years, *q* = .50; GE − Philips -0.50 years, *q* = .75; GE − Siemens 0.00 years, *q* = .65), with random subject spread of 3.14 absolute Scanner-Years (95% CI: 2.37, 4.15). FastSurferCNN exhibited large systematic bias: GE − Siemens shifted by -489.7 mm³ (-5.23%; +13.50 Scanner-Years, 95% CI: 9.10, 17.87; *q* < .001), GE − Philips by -364.4 mm³ (-3.98%; +10.05 years, 95% CI: 5.97, 14.43; *q* < .001), and Philips − Siemens by -125.3 mm³ (-1.30%; +3.45 years, 95% CI: 1.91, 4.96; *q* < .001), averaging 9.30 absolute Scanner-Years (95% CI: 6.59, 12.25; 1.04 MCI-equivalent years).

Residual eTIV normalization failed to stabilize vendor swaps (Figure 2). On the exact same 20 ON-Harmony adults, native eTIV dropped 3.9% to 4.3% from Siemens to Philips (SynthSeg standard: 1,578,299 vs 1,517,295 mm³; `--robust`: 1,545,388 vs 1,479,662 mm³). Residual eTIV adjustment attenuated SynthSeg standard Philips − Siemens bias (+2.51 to +0.89 years; *q* = .16) but doubled GE − Siemens bias (-1.06 to -2.04 years; *q* = .020), introduced a significant Philips − Siemens bias in SynthSeg `--robust` (+0.50 to -2.07 years; 95% CI: -3.21, -1.09; *q* = .003), and increased FastSurferCNN GE − Siemens bias (+13.50 to +14.37 years; *q* < .001).

Across 116 clinical scanners in FTHP (detrended over 2.60 years), raw 1-SD hippocampal dispersion was 204.5 mm³ (2.42%; 4.54 Scanner-Years, 95% CI: 3.96, 5.18; 95% random swap = 12.58 years) for SynthSeg standard, 147.6 mm³ (1.96%; 3.28 years, 95% CI: 2.80, 3.80; 95% swap = 9.08 years) for `--robust`, and 398.6 mm³ (4.91%; 10.99 years, 95% CI: 7.82, 15.26; 95% swap = 30.45 years; 1.40 MCI-equivalent years) for FastSurferCNN (456 scans, 103 scanners). Residual eTIV normalization widened FTHP 1-SD spread in every pipeline (5.17, 3.93, and 13.17 years). Across secondary FTHP structures (Figure 1), lateral ventricles were most stable (1-SD spread 0.64 years SynthSeg; 1.16 years FastSurfer), whereas cerebral cortex (10.73 / 10.01 / 13.57 years) and amygdala (8.14 / 5.33 / 12.31 years) drifted most.

### Real Graded Head Motion and Age Stratification
On MR-ART, real head motion diverged in sign across architectures (Table 2; Figure 1). SynthSeg `--robust` showed dose-dependent apparent hippocampal shrinkage: -94.6 mm³ (-1.12%; +2.10 Motion-Years, 95% CI: 1.43, 2.97; *q* < .001) during HM1 and -155.4 mm³ (-1.82%; +3.45 years, 95% CI: 2.68, 4.40; *q* < .001; 0.52 MCI-equivalent years) during HM2. SynthSeg standard showed smaller mean shifts (+1.35 years HM1, *q* = .040; +0.44 years HM2, *q* = .056) with wide individual dispersion. Conversely, FastSurferCNN inflated hippocampal volume under motion: +52.7 mm³ (+0.57%; -1.45 Motion-Years, *q* < .001) during HM1 and +121.6 mm³ (+1.34%; -3.35 years, 95% CI: -4.52, -1.87; *q* < .001) during HM2.

In adults aged 45 years or older (HM1 *n* = 11, mean 60.2 years; HM2 *n* = 16, mean 61.7 years), HM2 produced +3.33 Motion-Years of apparent hippocampal loss with SynthSeg `--robust` (95% CI: 1.60, 5.78; *q* = .005) versus -5.80 Motion-Years of volume inflation with FastSurferCNN (95% CI: -8.39, -3.26; *q* = .003; +210.3 mm³, +2.34%). Across secondary structures under HM2, SynthSeg standard and FastSurferCNN both exhibited marked apparent cortical thinning (+14.48 and +12.54 Motion-Years; *q* < .001), amygdala shrinkage (+11.47 and +8.26 years; *q* < .001), and thalamic expansion (-4.69 and -2.87 years; *q* < .001), whereas lateral ventricles remained nearly unchanged (+0.34 and +0.01 years).

### Clinical Decision-Flip Rates
Non-biological drift frequently crossed clinical atrophy cutoffs (Table 2; Figure 3). Apparent hippocampal loss exceeding 2% occurred in 45.0% raw (40.0% eTIV) of FastSurferCNN, 15.0% (11.7%) of SynthSeg `--robust`, and 5.0% (1.7%) of SynthSeg standard ON-Harmony vendor swaps. Under MR-ART HM2, >2% apparent loss occurred in 39.5% (21.8% eTIV) of SynthSeg `--robust` and 14.3% (7.5%) of SynthSeg standard pairs versus 2.7% (1.4%) for FastSurferCNN; even mild motion (HM1) triggered >2% loss in 23.4% (`--robust`) and 16.3% (standard) of raw pairs. For normative *z* ≤ -1.5 crossings, FastSurferCNN ON-Harmony vendor swaps rose from 3.3% raw to 16.7% after eTIV residualization (13.3% at *z* ≤ -2.0). Under head motion, SynthSeg `--robust` flipped 5.7% (HM1) and 5.4% (HM2; 4.8% at *z* ≤ -2.0) of raw pairs across *z* ≤ -1.5, compared with 2.8% and 2.7% for SynthSeg standard and 2.1% and 1.4% for FastSurferCNN.

### Non-Biological Variance Decomposition
Woodbury-Cholesky REML partitioning of pooled repeated-measures hippocampal volumes (*n* = 1,132 SynthSeg; *n* = 1,057 FastSurfer) showed distinct error profiles. For raw SynthSeg standard, non-biological variance split across within-scanner noise (33.6%), scanner identity (31.0%), field strength (24.3%), vendor (10.1%), and motion (0.9%); after eTIV adjustment, scanner identity (44.8%) and field strength (31.5%) explained 76.3%. For raw SynthSeg `--robust`, field-strength share fell to 7.8%, while scanner identity (38.2%), noise (29.7%), motion (14.9%), and vendor (9.4%) dominated (scanner identity rose to 50.6% after eTIV adjustment). For raw FastSurferCNN, within-scanner noise (57.9%) and scanner identity (35.0%) accounted for 92.9%, followed by vendor (5.4%), field strength (1.1%), and motion (0.7%).

### Silent Failure Quality Control Audit
Built-in SynthSeg QC missed almost all multi-year volumetric errors (Figure 4). Across 60 ON-Harmony vendor-swap pairs, failures ($|\text{Scanner-Years}| \ge 3$) occurred in 43.3% (26/60) of SynthSeg standard, 31.7% (19/60) of `--robust`, and 71.7% (43/60) of FastSurferCNN pairs. SynthSeg `qc_mean` discriminated at or below chance—AUC 0.41 (95% CI: 0.27, 0.57) for standard and 0.49 (95% CI: 0.31, 0.66) for `--robust` (`qc_hipp_amyg` AUC 0.51 and 0.63)—with 0.0% sensitivity at QC < 0.65.

Across 288 MR-ART motion pairs, $|\text{Motion-Years}| \ge 3$ occurred in 36.5% (105/288) of SynthSeg standard, 41.0% (118/288) of `--robust`, and 43.4% (125/288) of FastSurferCNN pairs. SynthSeg `qc_mean` yielded weak discrimination (AUC 0.62 [95% CI: 0.55, 0.69] standard; 0.58 [95% CI: 0.51, 0.64] `--robust`), catching only 2.9% (standard) and 0.0% (`--robust`) of failures at QC < 0.65. Image-level MRIQC metrics substantially outperformed segmentation QC: MRIQC CNR achieved AUC 0.74 (95% CI: 0.68, 0.80) for standard and 0.77 (95% CI: 0.71, 0.82) for `--robust`, followed by CJV (AUC 0.73 and 0.76) and total SNR (AUC 0.75 and 0.74). Among 197 neuroradiologist-rejected Score 3 scans, 45.2% (standard), 51.3% (`--robust`), and 52.8% (FastSurferCNN) incurred at least 3 Motion-Years of hippocampal drift (mean 4.39, 4.47, and 5.64 years; maximums 91.4, 37.9, and 66.3 years). Yet mean `qc_mean` on Score 3 scans (0.853 standard; 0.831 `--robust`) matched clinically good Score 1 scans (0.859 and 0.830), so 43.7% (standard) and 51.3% (`--robust`) of all Score 3 scans silently passed QC ≥ 0.65 with multi-year errors.

### Traveling-Subject Vendor Recalibration
On ON-Harmony, LOSO subtraction of pairwise vendor offsets reduced error whenever systematic vendor bias existed. For raw SynthSeg standard volumes, calibrating with *k* = 3 traveling subjects reduced GE − Philips MAE from 3.62 to 2.12 Scanner-Years (-41.4%; -44.4% at *k* = 5; -47.4% at *k* = 10) and Philips − Siemens MAE from 2.62 to 1.85 years (-29.2% at *k* = 3; -34.6% at *k* = 5; -37.3% at *k* = 10), while unbiased GE − Siemens pairs (*q* = .15) stayed flat (2.37 to 2.44 years at *k* = 3; 2.30 years at *k* = 10). For FastSurferCNN, *k* = 3 calibration reduced GE − Siemens MAE from 13.50 to 10.23 years (-24.2%; -27.0% at *k* = 10), Philips − Siemens from 4.02 to 3.25 years (-19.1%; -29.0% at *k* = 10), and GE − Philips modestly (-5.7% at *k* = 3; -8.5% at *k* = 10). For already unbiased SynthSeg `--robust` (*q* ≥ .50), subtracting noisy small-sample offsets slightly inflated MAE (+0.5% to +26.5% at *k* = 3).

---

## Discussion

Translating technical measurement error into aging-equivalent years demonstrates that routine clinical MRI variability operates on the same scale as neurodegenerative disease. In older adults aged 50 to 80 years, bilateral hippocampal volume declines by 0.55% to 0.64% per year in healthy aging (IXI) and 3.5% to 4.7% per year in MCI and AD (5). Against that yardstick, even optimal same-scanner repeat acquisitions carry a 95% repeatability margin of 3.4 to 7.6 Noise-Years (0.44 to 0.87 MCI-equivalent years). Crossing MRI vendors at 3 T adds 2.9 to 9.3 mean absolute Scanner-Years (up to +13.5 years on a GE-to-Siemens FastSurferCNN transition), and scanning across a heterogeneous 116-scanner clinical fleet produces a 1-SD dispersion of 3.3 to 11.0 Scanner-Years (95% random-swap span of 9.1 to 30.5 years). For longitudinal dementia surveillance, a single unharmonized scanner change or moderately motion-degraded scan can fabricate or erase several years of biological aging—and up to a full year of Alzheimer-rate hippocampal loss—within one follow-up interval.

Head-to-head comparison of SynthSeg 2.0 and FastSurferCNN reveals an architectural trade-off between hardware invariance and motion behavior. Because SynthSeg is trained exclusively on synthetic scans generated with randomized tissue contrasts, bias fields, and resolution kernels (1,2), its representations are far less sensitive to pulse-sequence contrast shifts between Siemens, Philips, and GE than FastSurferCNN, which is trained on real empirical T1w cohorts dominated by Siemens MPRAGE contrast (3,4). Consequently, SynthSeg `--robust` cut 116-scanner FTHP hippocampal dispersion by 70% relative to FastSurferCNN (3.28 vs 10.99 Scanner-Years) and eliminated group-level 3-T vendor offsets. Under real head motion, however, the two architectures diverged in opposite clinical directions: SynthSeg `--robust` translated motion blurring into consistent apparent hippocampal shrinkage (+3.45 Motion-Years under HM2; 39.5% exceeding 2% loss), risking false-positive atrophy calls, whereas FastSurferCNN expanded hippocampal boundaries (-3.35 Motion-Years overall; -5.80 years in adults ≥45 years), risking false-negative masking of true neurodegeneration. This divergence extends prior FreeSurfer motion findings (8) by showing that deep learning networks do not share a single motion bias sign; radiologists and memory clinics cannot interchange pipelines or assume that a "robust" segmentation model is immune to patient movement.

Our findings expose an eTIV normalization paradox relevant to clinical volumetry software. Head-size adjustment via eTIV is widely assumed to cancel scanner scaling differences. Yet on ON-Harmony, eTIV itself shifted by 3.9% to 4.3% (~61,000–66,000 mm³) between Siemens and Philips scanners on the exact same adult heads, reflecting vendor-dependent skull-base signal intensity, gradient distortion, and intracranial boundary contrast. When hippocampal and eTIV biases moved in the same direction (SynthSeg standard Philips − Siemens), residualization partially canceled error; when raw hippocampal volume was already unbiased across vendors (SynthSeg `--robust`) or shifted oppositely (FastSurferCNN), eTIV residualization injected additional cross-vendor bias (-2.07 years, *q* = .003) and widened FTHP 116-scanner spread across all three pipelines. In FastSurferCNN, eTIV adjustment quintupled normative *z* ≤ -1.5 decision-flip rates on vendor swaps from 3.3% to 16.7%. For longitudinal tracking of a single adult—whose true cranial vault volume is fixed—locking a baseline eTIV across follow-up scans rather than re-estimating eTIV independently at every visit should prevent intracranial drift from contaminating serial atrophy calculations.

The most immediate clinical safety finding is the failure of segmentation-derived automated QC to catch multi-year volumetric errors. SynthSeg's built-in QC regressor predicts Dice similarity from segmentation geometry (2); because vendor contrast shifts and motion ringing preserve globally plausible brain shapes, the regressor assigned high scores (`qc_mean` ≈ 0.83–0.85) to nearly half of neuroradiologist-rejected Score 3 scans that incurred 3 to 91 years of hippocampal drift. Sensitivity at the recommended QC < 0.65 cutoff was 0% across all vendor swaps and 0% to 2.9% under head motion. In contrast, physics-based image-level IQMs from MRIQC—specifically gray-white CNR (AUC 0.74–0.77) and CJV (AUC 0.73–0.76)—directly measure contrast degradation and motion ringing before segmentation and provided substantially stronger failure detection. Clinical volumetry deployments should gate automated reporting with pre-segmentation image quality metrics rather than relying solely on post-segmentation Dice regressors, and should pair hippocampal volumetry with lateral ventricular volume, which proved the most stable marker across both 116 clinical scanners (0.64–1.16 years) and severe head motion (0.01–0.34 years).

When multi-scanner fleets are unavoidable, LOSO calibration demonstrates a practical clinical physics intervention. Statistical harmonization tools such as ComBat require large multi-site patient cohorts to estimate scanner parameters (11). Scanning as few as three healthy traveling volunteers across two institutional scanners and subtracting the empirical vendor offset reduced SynthSeg standard cross-vendor hippocampal MAE by 29% to 41%, approaching the physical repeatability floor without large cohort recalibration. Offset subtraction should be applied selectively only when statistically confirmed systematic vendor bias exists; applying small-sample offsets to an already unbiased model such as SynthSeg `--robust` adds estimation variance.

This study has several limitations. First, the four public cohorts consist of healthy adults rather than longitudinal AD or MCI patients; although we anchored shifts to IXI ages 50 to 80 and a meta-analytic AD atrophy rate (5) and confirmed motion bias in MR-ART adults aged 45 years or older, motion and scanner interactions in severely atrophic medial temporal lobes require dedicated patient validation. Second, the FTHP clinical fleet cohort represents a single healthy male volunteer across 116 systems, so scanner-by-subject interactions could not be estimated in FTHP and were instead captured by ON-Harmony. Third, FastSurferCNN ran in `--seg_only` mode without FreeSurfer surface reconstruction and experienced out-of-memory failures on 87 sub-millimeter (0.5-mm) clinical FTHP scans on a 24-GB GPU, requiring SynthSeg standard eTIV as the common head-size reference and leaving 0.5-mm clinical acquisitions under-represented in FastSurfer FTHP dispersion. Fourth, MR-ART instructed discrete head-nodding motion on a single 3-T Siemens scanner; involuntary drift and translational motion on 1.5-T clinical scanners may exhibit different artifact profiles.

In conclusion, real-world MRI vendor swaps, clinical scanner heterogeneity, and patient head motion produce bilateral hippocampal volume errors spanning 3 to 14 aging-equivalent years—frequently exceeding 2% apparent volume loss while silently bypassing segmentation-derived quality control. Reliable clinical brain volumetry requires architecture-aware pipeline selection, pre-segmentation image quality gating with metrics such as CNR or CJV, longitudinal eTIV locking, and targeted small-sample traveling-subject calibration across institutional MRI fleets.

---

## Tables

### Table 1. Summary of Neuroimaging Cohorts, Scanners, and Segmented Bilateral Hippocampal Volumes

| Cohort | Scans (*N*) | Subjects | Scanners | Vendors | Field Strengths | Age, Mean (Range), y | Mean Bilat. Hippocampus, mm³ (SynthSeg Std / Robust / FastSurfer) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| IXI | 581 | 581 | 3 | 2 (Philips, GE) | 1.5 T, 3.0 T | 48.6 (20.0–86.3)* | 8,542 / — / 8,762 |
| ON-Harmony (`ds004712`) | 165 | 20 | 6 | 3 (Siemens, Philips, GE) | 3.0 T | 32.1 (19.0–50.0) | 9,118 / 8,415 / 9,081 |
| FTHP | 557† | 1 | 116‡ | 3 (Siemens, Philips, GE) | 1.0 T, 1.5 T, 3.0 T | 49.7 (48.6–51.2) | 8,442 / 7,544 / 8,097‡ |
| MR-ART (`ds004173`) | 436 | 148 | 1 | 1 (Siemens) | 3.0 T | 29.5 (18.2–74.8) | 9,008 / 8,336 / 9,114 |

*Note.—* IXI = Information eXtraction from Images; ON-Harmony = Oxford-Nottingham Harmonisation; FTHP = Frequently Traveling Human Phantom; MR-ART = Movement-Related Artefacts.  
\* Age documented in 563 IXI participants (560 with complete age, sex, and site for regression modeling).  
† Primary FTHP inter-scanner analyses excluded 26 author-flagged scans (*n* = 531 primary scans across 116 scanners).  
‡ FastSurferCNN completed 470 of 557 FTHP scans across 104 scanners (456 primary non-excluded scans across 103 scanners) due to 24-GB VRAM exhaustion on 87 sub-millimeter (0.5-mm) clinical acquisitions.

---

### Table 2. Bilateral Hippocampal Volumetric Drift Translated to Aging-Equivalent Years, MCI-Equivalent Years, and Clinical Decision-Flip Rates (Raw Volumes)

| Drift Source | Segmentation Model | Aging-Equivalent Years (95% CI)* | MCI-Equivalent Years† | Flip Rate, *z* ≤ -1.5 (%) | Apparent Loss > 2% (%) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Within-scanner 95% RC (ON-Harmony) | SynthSeg standard | 4.63 (3.87, 6.80) | 0.66 | — | — |
| Within-scanner 95% RC (ON-Harmony) | SynthSeg `--robust` | 4.62 (3.89, 5.44) | 0.71 | — | — |
| Within-scanner 95% RC (ON-Harmony) | FastSurferCNN | 7.63 (6.33, 10.77) | 0.87 | — | — |
| Within-session 95% RC (FTHP) | SynthSeg standard | 3.41 (3.07, 3.61) | 0.52 | — | — |
| Within-session 95% RC (FTHP) | SynthSeg `--robust` | 3.37 (2.99, 3.56) | 0.58 | — | — |
| Within-session 95% RC (FTHP) | FastSurferCNN | 3.47 (2.93, 3.69) | 0.44 | — | — |
| 3-T cross-vendor mean absolute shift (ON-Harmony) | SynthSeg standard | 2.87 (2.35, 3.46) | 0.40 | 0.0 (0.0‡) | 5.0 (1.7‡) |
| 3-T cross-vendor mean absolute shift (ON-Harmony) | SynthSeg `--robust` | 3.14 (2.37, 4.15) | 0.48 | 0.0 (3.3‡) | 15.0 (11.7‡) |
| 3-T cross-vendor mean absolute shift (ON-Harmony) | FastSurferCNN | 9.30 (6.59, 12.25) | 1.04 | 3.3 (16.7‡) | 45.0 (40.0‡) |
| 116-scanner clinical 1-SD spread (FTHP) | SynthSeg standard | 4.54 (3.96, 5.18) | 0.69 | — | — |
| 116-scanner clinical 1-SD spread (FTHP) | SynthSeg `--robust` | 3.28 (2.80, 3.80) | 0.56 | — | — |
| 116-scanner clinical 1-SD spread (FTHP) | FastSurferCNN | 10.99 (7.82, 15.26) | 1.40 | — | — |
| Mild head motion HM1 − STAND (MR-ART) | SynthSeg standard | +1.35 (0.55, 2.44) | +0.20 | 2.8 (0.0‡) | 16.3 (10.6‡) |
| Mild head motion HM1 − STAND (MR-ART) | SynthSeg `--robust` | +2.10 (1.43, 2.97) | +0.32 | 5.7 (5.7‡) | 23.4 (12.8‡) |
| Mild head motion HM1 − STAND (MR-ART) | FastSurferCNN | -1.45 (-2.50, -0.04) | -0.16 | 2.1 (0.7‡) | 3.5 (1.4‡) |
| Severe head motion HM2 − STAND (MR-ART) | SynthSeg standard | +0.44 (-0.78, 2.42) | +0.04 | 2.7 (2.0‡) | 14.3 (7.5‡) |
| Severe head motion HM2 − STAND (MR-ART) | SynthSeg `--robust` | +3.45 (2.68, 4.40) | +0.52 | 5.4 (4.1‡) | 39.5 (21.8‡) |
| Severe head motion HM2 − STAND (MR-ART) | FastSurferCNN | -3.35 (-4.52, -1.87) | -0.38 | 1.4 (1.4‡) | 2.7 (1.4‡) |

*Note.—* RC = repeatability coefficient ($1.96\sqrt{2}\,\sigma_{\text{within}}$); HM1 = mild head motion; HM2 = severe head motion; STAND = motion-free standard acquisition. LaTeX source versions of Tables 1 and 2 are archived in `results/tables/table1_cohort_characteristics.tex` and `results/tables/table2_scanner_motion_years.tex`.  
\* Anchored to IXI site- and sex-adjusted 50–80-year linear bilateral hippocampal slopes (-45.07 mm³/year for SynthSeg; -36.28 mm³/year for FastSurferCNN). Positive signed values denote apparent accelerated atrophy; negative values denote apparent expansion. Confidence intervals reflect 10,000-resample subject-clustered bias-corrected bootstrapping.  
† Percentage hippocampal shift divided by a 3.5%/year MCI/AD annual hippocampal atrophy reference rate (5).  
‡ Values in parentheses denote corresponding rates after residual eTIV normalization.

---

## Figure Legends

**Figure 1. The Atrophy Yardstick across seven brain structures and two segmentation architectures.** Forest plots compare non-biological volumetric drift translated to IXI 50–80-year healthy aging-equivalent years (positive = apparent accelerated atrophy) across bilateral hippocampus, amygdala, thalamus, caudate, lateral ventricles, cerebral cortex, and cerebral white matter for **(A)** SynthSeg 2.0 standard and **(B)** FastSurferCNN (`--seg_only`). Plotted sources include ON-Harmony within-scanner 95% repeatability (Noise-Years), ON-Harmony 3-T cross-vendor mean absolute Scanner-Years, FTHP 116-scanner detrended 1-SD spread, and MR-ART signed mild (HM1) and severe (HM2) Motion-Years with 95% subject-clustered bootstrap CIs. Lateral ventricles remain near zero years across all perturbations, whereas cortex, amygdala, and hippocampus incur multi-year errors. FastSurferCNN caudate is omitted because its IXI 50–80-year aging slope was statistically flat (*P* = .73).

**Figure 2. Signed 3-T cross-vendor hippocampal bias matrices before and after eTIV normalization.** Pairwise directed vendor-swap heatmaps (row vendor minus column vendor; positive values indicate apparent hippocampal atrophy in Scanner-Years) across the 20 ON-Harmony traveling adults for **(A)** SynthSeg 2.0 standard raw volumes, **(B)** SynthSeg 2.0 standard eTIV-residualized volumes, **(C)** SynthSeg 2.0 `--robust` raw volumes, and **(D)** SynthSeg 2.0 `--robust` eTIV-residualized volumes (asterisks indicate Benjamini–Hochberg–adjusted Wilcoxon *q* < .05). Raw SynthSeg `--robust` eliminates systematic pairwise vendor bias, whereas eTIV residualization reintroduces a significant Philips-to-Siemens shift (-2.07 years, *q* = .003) because eTIV itself drifts by 4.3% across vendors.

**Figure 3. Normative hippocampal aging curves and paired clinical decision-flip trajectories.** Age-adjusted bilateral hippocampal volumes from IXI (*n* = 560, ages 20–86 years) plotted with site- and sex-adjusted quadratic normative medians and *z* = -1.5 (dashed) and *z* = -2.0 (dotted) atrophy bands for **(A)** SynthSeg 2.0 standard and **(B)** FastSurferCNN (`--seg_only`). Overlaid vertical arrows depict real within-subject paired trajectories from ON-Harmony 3-T vendor swaps and MR-ART head motion, illustrating non-biological crossings of normative clinical thresholds without underlying disease progression.

**Figure 4. The Silent Failure Quality Control Audit.** **(A)** Scatterplot of SynthSeg 2.0 standard global automated QC score (`qc_mean`) versus absolute bilateral hippocampal Motion-Years on MR-ART (*n* = 288 motion pairs), colored by neuroradiologist clinical artifact score (Score 1 = good, Score 2 = medium, Score 3 = clinically unusable; vertical dashed line = recommended 0.65 QC cutoff; horizontal dashed line = 3-year failure threshold; y-axis capped at 20 years with extreme Score 3 outliers up to 91.4 years annotated). Nearly all severe volumetric errors cluster above QC 0.80. **(B)** Receiver operating characteristic (ROC) curves for detecting volumetric drift of 3 aging-equivalent years or greater, comparing SynthSeg `qc_mean` on ON-Harmony vendor swaps (AUC, 0.41) and MR-ART head motion (AUC, 0.62) against pre-segmentation MRIQC image quality metrics on MR-ART (CNR AUC, 0.74; CJV AUC, 0.73; EFC AUC, 0.64).

---

## References

1. Billot B, Greve DN, Puonti O, et al. SynthSeg: Segmentation of brain MRI scans of any contrast and resolution without retraining. *Med Image Anal*. 2023;86:102789. doi:10.1016/j.media.2023.102789
2. Billot B, Magdamo C, Cheng Y, Arnold SE, Das S, Iglesias JE. Robust machine learning segmentation for large-scale analysis of heterogeneous clinical brain MRI datasets. *Proc Natl Acad Sci U S A*. 2023;120(9):e2216399120. doi:10.1073/pnas.2216399120
3. Henschel L, Conjeti S, Estrada S, Diers K, Fischl B, Reuter M. FastSurfer - A fast and accurate deep learning based neuroimaging pipeline. *NeuroImage*. 2020;219:117012. doi:10.1016/j.neuroimage.2020.117012
4. Henschel L, Kügler D, Reuter M. FastSurferVINN: Building resolution-independence into deep learning segmentation methods — A solution for HighRes brain MRI. *NeuroImage*. 2022;251:118933. doi:10.1016/j.neuroimage.2022.118933
5. Barnes J, Bartlett JW, van de Pol LA, et al. A meta-analysis of hippocampal atrophy rates in Alzheimer's disease. *Neurobiol Aging*. 2009;30(11):1711–1723. doi:10.1016/j.neurobiolaging.2008.01.010
6. Warrington S, Ntata A, Mougin O, et al. A resource for development and comparison of multimodal brain 3 T MRI harmonisation approaches. *Imaging Neurosci*. 2023;1:imag_a_00042. doi:10.1162/imag_a_00042
7. Opfer R, Krüger J, Spies L, et al. Automatic segmentation of the thalamus using a massively trained 3D convolutional neural network: higher sensitivity for the detection of reduced thalamus volume by improved inter-scanner stability. *Eur Radiol*. 2023;33(3):1852–1861. doi:10.1007/s00330-022-09170-y
8. Reuter M, Tisdall MD, Qureshi A, Buckner RL, van der Kouwe AJW, Fischl B. Head motion during MRI acquisition reduces gray matter volume and thickness estimates. *NeuroImage*. 2015;107:107–115. doi:10.1016/j.neuroimage.2014.12.006
9. Nárai Á, Hermann P, Auer T, et al. Movement-related artefacts (MR-ART) dataset of matched motion-corrupted and clean structural MRI brain scans. *Sci Data*. 2022;9(1):630. doi:10.1038/s41597-022-01694-8
10. Esteban O, Birman D, Schaer M, Koyejo OO, Poldrack RA, Gorgolewski KJ. MRIQC: Advancing the automatic prediction of image quality in MRI from unseen sites. *PLoS One*. 2017;12(9):e0184661. doi:10.1371/journal.pone.0184661
11. Fortin JP, Cullen N, Sheline YI, et al. Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage*. 2018;167:104–120. doi:10.1016/j.neuroimage.2017.11.024

---

## Data and Code Availability

All imaging cohorts analyzed in this study are publicly accessible: IXI (`https://brain-development.org/ixi-dataset/`), ON-Harmony (`doi:10.18112/openneuro.ds004712.v2.0.1`), MR-ART (`doi:10.18112/openneuro.ds004173.v1.0.2`), and FTHP (`https://www.kaggle.com/datasets/ukeppendorf/frequently-traveling-human-phantom-fthp-dataset`). Complete analysis code, pinned model hashes, Colab L4 execution notebook, statistical tables, and figure generation scripts are maintained in the study repository (`https://github.com/zikreisha-ctrl/scanner-motion-years`).
