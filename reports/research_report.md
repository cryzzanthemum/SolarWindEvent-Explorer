# Detection of Unusual Variations in Solar Wind Conditions Using Statistical and Machine Learning Techniques

**Study Period:** 2009-01-01 00:00 UTC to 2020-12-31 23:00 UTC (105,192 hourly observations)  
**Primary Archives:** NASA/SPDF OMNI2 (1-hour, bow-shock-nose shifted) and WDC Kyoto Final Dst (`doi:10.17593/14515-74000`)  
**Reference Catalogues:** Richardson & Cane Near-Earth ICME List (`doi:10.7910/DVN/C2MHTH`); Nguyen, Bernoux & Ferlin (2025) OMNI SIR, ICME & Sheath Catalogues (`doi:10.57745/BYC2WC`)

---

## Abstract

Near-Earth solar wind is never truly quiet. Even between major eruptions, bulk flow speed, proton density, proton temperature, and the embedded interplanetary magnetic field (IMF) ebb and surge every 27 days as the Sun rotates. This study asks a precise retrospective question: *which time intervals in twelve years of hourly near-Earth solar-wind observations (2009–2020 UTC, spanning Solar Cycle 24) depart meaningfully from an explicitly defined reference population, where do statistical and multivariate unsupervised detectors agree or diverge, and what evidence links those departures to catalogued heliospheric structures and terrestrial geomagnetic disturbances?*

Using 105,192 hourly records from NASA/SPDF OMNI2 paired with 100% definitive World Data Center (WDC) Kyoto Final Dst measurements, we construct a strictly causal physical feature set and evaluate six unsupervised detectors (three per-parameter statistical baselines and three multivariate models) under a time-ordered validation split (Train 2009–2016, Validation 2017–2018, Held-out Test 2019–2020) separated by 31-day purge gaps exceeding one solar rotation. At a matched 5.0% validation alert budget, multivariate models substantially outperform single-parameter baselines in recovering Richardson & Cane Interplanetary Coronal Mass Ejections (ICMEs): on the untouched 2019–2020 test set, Isolation Forest recovers 81.8% of catalogued ICMEs while flagging 3.7% of hours (63.6% overall catalogue match rate), whereas static global statistical baselines suffer severe solar-minimum threshold drift. Conversely, a causal 27-day rolling Median/MAD baseline adapts naturally to quiet solar-minimum conditions and maintains superior Stream Interaction Region (SIR) recovery (58.8% on test). Across 523 continuous intervals identified by Isolation Forest, 88.9% overlap a catalogued ICME, sheath, or SIR within ±12 hours. A 7-day block bootstrap analysis confirms a strong temporal association with terrestrial ring-current depression: flagged hours average −29.94 nT in Final Dst compared with −9.28 nT during unflagged hours (difference −20.66 nT, 95% CI [−24.02, −17.79] nT), with a 25.4× higher prevalence of moderate storm conditions (Dst ≤ −50 nT; 95% CI [20.6, 31.9]). Individual case studies show that statistical rarity alone does not imply geoeffectiveness, as strong compressions with northward IMF leave Earth's magnetosphere calm, underscoring why automated anomaly flags should be treated as screening hypotheses rather than physical event labels or causal proof.

---

## 1. Introduction and Research Question

The solar wind is a continuous stream of magnetized plasma propagating outward from the solar corona past 1 AU. Even under ambient conditions, bulk flow speed ($V_{\text{sw}}$), proton number density ($N_p$), proton temperature ($T_p$), and the interplanetary magnetic field (IMF) fluctuate continuously across hours to weeks as slow and fast streams co-rotate with the Sun. Superimposed on this background variability are large-scale heliospheric structures that drive major space-weather disturbances: **Interplanetary Coronal Mass Ejections (ICMEs)** originating from coronal eruptions, **High-Speed Streams (HSSs)** emerging from coronal holes, **Stream Interaction Regions (SIRs)** formed where fast wind compresses slower plasma ahead of it, and **interplanetary shocks** where disturbances steepen faster than local magnetosonic wave speeds.

Because spacecraft record near-Earth plasma and magnetic-field observations continuously across entire solar cycles, manual inspection of multi-year time series is impractical. Automated statistical and machine-learning anomaly detection offers a scalable way to screen historical records for unusual solar-wind intervals and prioritize candidate events for physical analysis. This study addresses the following research question:

> **Which time intervals in near-Earth solar-wind observations are statistically unusual relative to an explicitly defined reference population, which detection methods agree, and what evidence supports a physical event association or geomagnetic response?**

This framework is designed for **retrospective anomaly screening and physical interpretation**, not operational space-weather forecasting. Algorithmic flags are treated as statistical screening hypotheses rather than verified physical classifications, uncatalogued intervals are treated as unknown rather than verified false alarms, and temporal co-occurrence with depressed geomagnetic indices is reported strictly as association rather than proof of causation.

---

## 2. Physical Context and Authoritative Data Sources

### 2.1 Why Each Measurement Matters Physically

Five near-Earth plasma and magnetic-field parameters form the backbone of this study, paired with one terrestrial geomagnetic index:

1. **Solar-Wind Bulk Speed ($V_{\text{sw}}$, km/s):** Measures how rapidly solar plasma advects past 1 AU. Slow ambient wind typically travels near 300–400 km/s, whereas coronal-hole high-speed streams and fast ICMEs exceed 600–800 km/s.
2. **Proton Number Density ($N_p$, cm⁻³):** Tracks plasma compression. Density piles up sharply ahead of fast ICMEs (in turbulent sheaths) and along the leading compression edge of SIRs, then often drops inside expanding magnetic ejecta.
3. **Proton Kinetic Temperature ($T_p$, K):** Probes the thermal history of the plasma. Ordinarily, faster wind is hotter; deviations from that empirical speed–temperature trend separate heated compression regions from adiabatically expanding, unusually cool ICME magnetic clouds.
4. **Interplanetary Magnetic Field Magnitude ($|B|$, nT):** Quantifies magnetic-field compression and flux-rope strength. Intense magnetic fields store the energy that can later transfer into Earth's magnetosphere.
5. **North–South IMF Component ($B_z$ in Geocentric Solar Magnetospheric [GSM] coordinates, nT):** Determines magnetic coupling geometry. Because Earth's dayside magnetic field points northward, sustained *southward* ($B_z < 0$) IMF favors magnetic reconnection across the magnetopause, opening a conduit for solar-wind energy into the magnetosphere.
6. **Disturbance Storm Time Index ($\text{Dst}$, nT):** Hourly average of horizontal geomagnetic field depressions at four low-latitude ground observatories, measuring the axially symmetric ring current encircling Earth. By standard convention (Gonzalez et al., 1994), $\text{Dst} \le -50$ nT marks a moderate geomagnetic storm and $\text{Dst} \le -100$ nT an intense storm.

### 2.2 Archive Selection, Alignment, and Provenance

We chose **2009-01-01 00:00 UTC through 2020-12-31 23:00 UTC** (12 complete calendar years, 105,192 hours) covering all of **Solar Cycle 24**, from the deep solar minimum of 2009 through the 2012–2014 maximum and 2015–2018 declining phase to the 2019–2020 minimum. This window was selected directly from archive verification: WDC Kyoto's HAPI `hour_dst_final` service supplies **definitive (Final) Dst** through 2020-12-31 UTC (`versionCode = 20` on every hour), avoiding any mixing of provisional or quick-look indices.

Hourly OMNI2 files (`omni2_2009.dat` through `omni2_2020.dat`) were retrieved directly from NASA/SPDF and parsed according to the official `omni2.text` specification. OMNI2 timestamps denote the start of each one-hour UTC averaging bin (`HH:00:00Z`), whereas WDC Kyoto HAPI timestamps mark bin centers (`HH:29:30Z`); flooring WDC timestamps to `HH:00:00Z` aligns identical `[HH:00, HH+1:00)` intervals with zero artificial lag. For physical context, we retrieved two complementary public archives: the **Richardson & Cane Near-Earth ICME list** (209 events in 2009–2020) and the **Nguyen, Bernoux & Ferlin (2025) OMNI Interplanetary Solar Events Catalogs** (v2.1, Etalab 2.0 license: 324 ICMEs, 525 SIRs, and 63 ICME sheaths in 2009–2020). Every raw file is preserved immutably under `data/raw/` with SHA-256 checksums and retrieval timestamps recorded in `data/raw/manifest.json`.

```mermaid
flowchart LR
    A["NASA/SPDF OMNI2\n(2009-2020 Hourly ASCII)"] --> C["Quality Audit & UTC Join\n(Sentinels -> NaN, No Imputation)"]
    B["WDC Kyoto HAPI\n(Final Dst, 2009-2020)"] --> C
    C --> D["Causal Feature Engineering\n(Log, T_p/T_exp, E_y, 27d MAD)"]
    D --> E["Blocked Split + 31d Purge Gaps\n(Train 09-16 | Val 17-18 | Test 19-20)"]
    E --> F["6 Unsupervised Detectors\n(3 Statistical + 3 Multivariate ML)"]
    F --> G["Intervalization\n(min 3h, gap <= 3h)"]
    H["Reference Catalogues\n(Richardson-Cane + Nguyen 2025)"] --> I["Evidence-Graded Catalogue\n& 7d Block Bootstrap Dst Analysis"]
    G --> I
    I --> J["Research Report &\nSolar Wind Event Explorer"]
```

---

## 3. Data Quality Audit and Exploratory Analysis

Before fitting a single model, we audited every record for completeness, sentinel handling, coordinate consistency, and cross-source agreement (`outputs/data_quality_report.json`):

- **Schema & Completeness:** All 105,192 expected UTC hours are present in strict monotonic order with zero duplicate timestamps. Across the five core solar-wind parameters, **99.22%** of hours (`104,368 / 105,192`) are simultaneously complete. Proton density ($N_p$) exhibits the largest missingness (`0.726%`, 764 hours, longest contiguous gap 54 h), followed by $T_p$ (`0.212%`, longest gap 23 h), $B_z$ (`0.031%`, longest gap 20 h), $V_{\text{sw}}$ (`0.015%`, 6 h), and $|B|$ (`0.007%`, 6 h). Final Dst is **100.000% complete** with zero missing hours. No extreme physically valid measurements were removed (`physical_bounds_masked = 0` across all five variables).
- **Magnetic-Field & Dst Cross-Checks:** Comparing OMNI2's hourly scalar magnitude average $|B|$ (Word 9) against the vector average magnitude $\sqrt{B_x^2 + B_{y,\text{GSM}}^2 + B_{z,\text{GSM}}^2}$ across 105,159 paired hours confirms Jensen's inequality (`|B| >= |<B>|` in 100.0% of hours within a −0.15 nT OMNI2 rounding tolerance; correlation $r = 0.9588$, median intra-hour fluctuation difference $0.34$ nT). Comparing WDC Kyoto Final Dst directly against OMNI2's embedded Dst column (Word 41) yields a **100.00% exact match** (`max_abs_diff = 0.0 nT`) across all 105,192 hours, confirming exact UTC alignment.

![Monthly data completeness heatmap and annual core-5 coverage across Solar Cycle 24](figures/fig01_data_coverage_missingness.png)
*Figure 1. Monthly completeness of the five core OMNI2 parameters and WDC Kyoto Final Dst (top) and annual simultaneous core-5 completeness colored by chronological validation split (bottom), 2009–2020 UTC.*

### 3.1 Distributional Properties and 27-Day Recurrence

Exploratory summaries (`reports/tables/eda_summary_stats.csv`) immediately reveal why Gaussian assumptions fail on raw solar-wind measurements:

| Parameter | Unit | Valid Hours | Mean ± SD | Median (IQR) | P01 / P99 | Skewness | Excess Kurtosis |
|---|---|---:|---:|---:|---:|---:|---:|
| $V_{\text{sw}}$ | km/s | 105,176 | 409.7 ± 91.0 | 389.0 (115.0) | 278.0 / 678.0 | +1.03 | +0.77 |
| $N_p$ | cm⁻³ | 104,428 | 6.15 ± 4.75 | 4.90 (4.40) | 1.10 / 23.97 | +3.55 | +31.45 |
| $T_p$ | K | 104,969 | 79,876 ± 77,428 | 57,285 (69,855) | 9,990 / 349,418 | +4.82 | +75.35 |
| $|B|$ | nT | 105,185 | 5.19 ± 2.59 | 4.60 (2.70) | 1.70 / 14.60 | +2.32 | +10.86 |
| $B_z$ (GSM) | nT | 105,159 | −0.05 ± 2.65 | −0.10 (2.70) | −7.30 / +7.10 | −0.04 | +6.32 |
| Final Dst | nT | 105,192 | −10.50 ± 15.80 | −8.0 (16.0) | −65.0 / +16.0 | −1.95 | +9.50 |

Proton density ($N_p$), proton temperature ($T_p$), and field magnitude ($|B|$) are strongly right-skewed with heavy tails (excess kurtosis 10.9 to 75.4). A symmetric classical mean/standard-deviation threshold on raw units is therefore structurally blind to low-density/low-temperature magnetic-cloud interiors while firing disproportionately on right-tail spikes. Transforming positive skewed quantities via $\log_{10}$ before robust standardization restores near-symmetry.

![Marginal distributions of core solar-wind parameters and Final Dst](figures/fig02_eda_distributions_solar_cycle.png)
*Figure 2. Marginal distributions of the five core OMNI2 parameters (log₁₀-scaled for $N_p$, $T_p$, $|B|$) and WDC Kyoto Final Dst over 2009–2020 UTC, with median and 1st/99th percentile markers.*

Equally important is the **27-day solar-rotation memory** visible in Figure 3. Solar-wind speed retains a striking autocorrelation of **$r(648\text{ h}) = 0.461$** at exactly one 27-day Bartels rotation, reflecting long-lived coronal holes sweeping recurrent high-speed streams past Earth. By contrast, $B_z$ loses correlation almost immediately ($r(648\text{ h}) = 0.049$) because magnetic-field polarity fluctuates on hours-to-days timescales. This physical structure directly motivates two design choices: (1) a 27-day (648-hour) causal rolling baseline for local anomaly detection, and (2) 31-day purge gaps between chronological validation splits so no rolling window ever straddles a split boundary.

![30-day autocorrelation showing 27-day Bartels recurrence and Spearman correlation heatmap](figures/fig03_eda_autocorrelation_correlations.png)
*Figure 3. Left: 30-day hourly autocorrelation highlighting the 27-day Bartels solar rotation peak in $V_{\text{sw}}$ ($r = 0.461$). Right: Pairwise hourly Spearman rank correlations across Solar Cycle 24.*

---

## 4. Methods: Causal Features, Detector Ladder, and Blocked Validation

### 4.1 Strictly Causal Physical Feature Engineering

Rather than feeding raw hourly values blindly into a black-box model, we engineered an **18-feature strictly causal representation** (`src/solarwind/features/engineer.py`, `ml_features_complete = 98.49%`):

- **Core 5 Physical State:** $V_{\text{sw}}$, $\log_{10} N_p$, $\log_{10} T_p$, $\log_{10} |B|$, $B_z$ (GSM).
- **Heliophysical Diagnostics:** $\log_{10}(T_p / T_{\text{exp}}(V_{\text{sw}}))$ following Lopez (1987) and Richardson & Cane (1995) to distinguish cool expanding ICME ejecta from hot compressed sheaths; rectified dawn–dusk motional electric field $E_y^+ = \max(0, -V_{\text{sw}} B_z \times 10^{-3})$ (cross-checked against OMNI2 `e_field`, $r = 0.9998$); and trailing 12-hour integrated southward IMF $\sum_{12\text{h}}\max(0, -B_z)$.
- **Short-Scale Transitions & Turbulence:** Causal backward differences ($\Delta_3 V_{\text{sw}}$, $\Delta_1 \log_{10} N_p$, $\Delta_1 \log_{10}|B|$) and trailing 24-hour standard deviations of $\log_{10}|B|$ and $B_z$ to separate turbulent sheaths/SIRs from smooth magnetic clouds.
- **27-Day Local Context:** Causal 648-hour trailing rolling robust z-scores (`rz27d_*`) for all five core parameters, using the fast causal approximation $\text{MAD}_t = \text{median}_k(|x_k - \text{med}_k|)$ with a Train-only IQR numerical floor (`0.02 × IQR_train`).

### 4.2 Unsupervised Detection Framework and Model Suite

We deliberately chose an **unsupervised** detection paradigm. Public ICME and SIR catalogues are invaluable scientific references, yet they are neither exhaustive nor mutually identical (Richardson & Cane list 209 ICMEs in 2009–2020 while Nguyen et al. list 324 using broader automated criteria), and they omit uncatalogued magnetic discontinuities, heliospheric current sheet crossings, and minor transients. Training a supervised classifier by treating every uncatalogued hour as a verified negative would introduce severe label noise and suppress discovery of uncatalogued disturbances.

We compare six complementary unsupervised detectors along an interpretability ladder:
1. **Causal Rolling MAD (27 d):** Per-parameter trailing 648-hour median/MAD robust z-score (using the causal $\text{median}_k(|x_k - \text{med}_k|)$ approximation with a Train-only IQR floor), composite $\max_i |z_{\text{rob},i}|$.
2. **Global Robust Modified Z-Score:** Per-parameter train-fitted median/MAD on the same log-stabilized five core variables.
3. **Classical Z-Score (Mean/SD):** Train-fitted mean/SD on raw physical units, included specifically to measure heavy-tail sensitivity.
4. **Isolation Forest (Multivariate Primary):** 300 trees, `max_samples=512`, fitted on `RobustScaler`-normalized 18-feature Train rows.
5. **Local Outlier Factor (Novelty Mode):** `n_neighbors=35` local density contrast fitted on a deterministic 25,000-row Train subsample.
6. **PCA Reconstruction Error:** 5-component linear subspace fitted on Train (capturing 72.3% of scaled variance), scored by root-mean-square (RMSE) reconstruction error $\sqrt{\frac{1}{d}\sum_{j=1}^d (x_j - \hat{x}_j)^2}$.

### 4.3 Blocked Validation and Operating-Point Calibration

All scalers, global statistics, and multivariate models were fitted **strictly on Train (2009–2016, 70,128 h)**. To compare all six detectors fairly without tuning on the test set, each detector's threshold was calibrated solely on **Validation (2017–2018, 16,776 h)** to match a fixed **5.0% flagged-hour budget** (~437 hours/year), then frozen and evaluated once on **Held-out Test (2019–2020, 16,800 h)** across 31-day purge gaps. Point flags were merged into continuous anomalous intervals using configured rules (`min_duration = 3 h`, `max_gap_bridge = 3 h`), where `min_duration` applies to the bridged interval span (so two flagged hours separated by a 1–3 h bridged gap form a 3–5 h interval), and matched one-to-one against reference catalogues within **±12 hours**. Because 2019–2020 falls at deep solar minimum, we also conducted a **5-fold blocked leave-two-years-out cross-cycle validation** across 2009–2018 (with 31-day purge gaps around each fold); unlike the main split (which calibrates thresholds on Validation), cross-cycle folds calibrate each detector's 5% threshold strictly on the fold's Train split to test realistic deployment without target-period calibration.

---

## 5. Model Comparison, Sensitivity, and Cross-Cycle Generalization

Comparing the Validation and Held-out Test results shows complementary strengths across model families: **multivariate models improve recovery of multi-parameter ICMEs, whereas adaptive local statistics remain more stable for SIR detection during solar minimum.**

### Table 1: Validation (2017–2018) and Held-Out Test (2019–2020) Performance (Frozen 5% Validation Thresholds)

| Detector | Split | Flagged (%) | Intervals | RC ICME Recall | SIR Recall | All Cat. Recall | Cat. Match Rate | Unmatched / yr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rolling MAD (27 d)** | Val 2017–18 | 5.00% | 92 | 58.8% (10/17) | 57.0% (49/86) | 53.3% | 62.0% | 18.3 |
| **Global Robust Z** | Val 2017–18 | 5.05% | 66 | 35.3% (6/17) | 43.0% (37/86) | 38.3% | 62.1% | 13.1 |
| **Classical Z-Score** | Val 2017–18 | 5.06% | 94 | 41.2% (7/17) | **64.0%** (55/86) | 57.0% | 64.9% | 17.2 |
| **Isolation Forest** | Val 2017–18 | 5.00% | 87 | 70.6% (12/17) | 60.5% (52/86) | **57.0%** | **70.1%** | **13.6** |
| **Local Outlier Factor** | Val 2017–18 | 5.00% | 97 | **82.4%** (14/17) | 52.3% (45/86) | 52.3% | 57.7% | 21.4 |
| **PCA Recon. Error** | Val 2017–18 | 5.00% | 93 | **82.4%** (14/17) | 57.0% (49/86) | 55.1% | 63.4% | 17.8 |
| **Rolling MAD (27 d)** | **Test 2019–20** | 6.49% | 89 | 63.6% (7/11) | **58.8%** (40/68) | **52.5%** | 58.4% | 19.3 |
| **Global Robust Z** | **Test 2019–20** | 1.74% | 33 | 54.5% (6/11) | 16.2% (11/68) | 21.2% | 63.6% | 6.3 |
| **Classical Z-Score** | **Test 2019–20** | 1.77% | 42 | 54.5% (6/11) | 35.3% (24/68) | 31.3% | **73.8%** | 5.7 |
| **Isolation Forest** | **Test 2019–20** | 3.72% | 66 | 81.8% (9/11) | 47.1% (32/68) | 42.4% | 63.6% | 12.5 |
| **Local Outlier Factor** | **Test 2019–20** | 5.68% | 108 | **90.9%** (10/11) | 52.9% (36/68) | 51.5% | 47.2% | 29.7 |
| **PCA Recon. Error** | **Test 2019–20** | 3.99% | 77 | 72.7% (8/11) | 41.2% (28/68) | 43.4% | 55.8% | 17.7 |

*Note: "Cat. Match Rate" is the fraction of detected intervals overlapping a catalogued ICME, SIR, or sheath within ±12 h. Unmatched intervals represent open-world unknown candidates rather than verified false positives.*

![Detector comparison and pairwise Jaccard agreement heatmap](figures/fig04_detector_comparison_agreement.png)
*Figure 4. Left: Event-level recall across Richardson & Cane ICMEs, Nguyen et al. SIRs, and combined catalogues at the frozen 5% validation threshold. Right: Pairwise point-level Jaccard similarity across all 105,192 hours (2009–2020).*

Three findings stand out clearly:

1. **Multivariate context dramatically boosts ICME recovery:** Because ICMEs often combine moderate speed with elevated $|B|$, southward $B_z$, and depressed $T_p / T_{\text{exp}}$, no single variable captures them cleanly. On Validation, Isolation Forest lifts RC ICME recall from 35.3% (Global Robust Z) and 58.8% (Rolling MAD) to **70.6%** while achieving the highest overall catalogue match rate (**70.1%**). On Held-out Test, Isolation Forest recovers **81.8%** of ICMEs and LOF reaches **90.9%** (though LOF generates more than twice as many unmatched candidates per year: 29.7 vs. 12.5).
2. **Engineered physical features drive the ML gain (with an ICME-vs-SIR trade-off):** In our feature ablation study (`reports/tables/ablation_study.csv`), stripping Isolation Forest down to only the 5 core raw physical parameters drops Validation RC ICME recall from **70.6% to 47.1%** and lowers catalogue match rate from **70.1% to 58.9%**. Leave-one-parameter-out ablations reveal a clear physical trade-off: removing $T_p$- or $|B|$-derived features raises the combined catalogue F1 proxy from `0.629` to `0.653` and `0.670` by boosting SIR recall (`60.5% -> 64.0% / 66.3%`), but at the cost of dropping RC ICME recall from `70.6%` to `58.8%`; conversely, dropping $B_z$-derived features nudges RC ICME recall up to `76.5%` while sharply reducing SIR recall (`60.5% -> 50.0%`) and combined catalogue recall (`57.0% -> 46.7%`). Retaining all five parameter groups preserves balanced sensitivity to both ICMEs and SIRs.
3. **Solar-cycle non-stationarity exposes static thresholds:** When solar activity drops to deep minimum in 2019–2020, Global Robust Z and Classical Z-Score see their flagged-hour rates collapse from 5.0% to 1.7%, slashing SIR recall to 16.2% and 35.3%. By contrast, **Causal Rolling MAD (27 d)** continuously re-centers to the quieter solar-minimum wind, keeping SIR recall steady at **58.8%** on Test. Pairwise point-level Jaccard agreement between detectors is modest (`0.13` to `0.43`, highest between Isolation Forest and PCA at `0.43`), confirming that the methods surface genuinely complementary subsets of solar-wind departures rather than redundant copies.

![Alert-rate sensitivity curve and blocked cross-cycle generalization](figures/fig05_threshold_sensitivity_ablation.png)
*Figure 5. Left: Combined catalogue recall across 2%–10% validation alert budgets. Right: Blocked leave-two-years-out cross-cycle generalization across Solar Cycle 24 (2009–2018), illustrating higher global-model recall near solar maximum (2011–2016) and stronger Rolling MAD stability at solar minimum (2009–2010, 2017–2018).*

---

## 6. Physical Interpretation, Case Studies, and Geomagnetic Association

Applying the validation-calibrated **Isolation Forest** detector with our configured intervalization rule (`min_duration = 3 h` bridged span, `max_gap_bridge = 3 h`) across 2009–2020 yields a master catalogue of **523 continuous anomalous intervals** (`outputs/anomalous_intervals.csv`, median duration 7.0 h): **366** in Train (2009–2016), **87** in Validation (2017–2018), **65** in Held-out Test (2019–2020), and **5** in the 31-day purge gaps (4 in `purge_1`, plus 1 boundary-straddling interval `SW-20190131-458` spanning `2019-01-31 12:00` to `2019-02-01 11:00 UTC` whose mode split is `purge_2` in the continuous series and whose second half forms the 66th Test interval in Table 1). Grading each interval transparently against reference catalogues and physical signatures gives:

- **Catalogue matched:** **465 intervals (88.9%)**, overlapping a Richardson & Cane ICME or Nguyen et al. ICME, Sheath, or SIR within ±12 h (202 involving ICMEs/sheaths; 263 SIR/HSS).
- **Signature consistent:** **3 intervals (0.6%)**, with no catalogue match within ±12 h, yet displaying clear multi-parameter ICME-like or SIR/compression-like signatures.
- **Ambiguous / mixed:** **51 intervals (9.8%)**, representing multi-detector departures without a single canonical ICME/SIR signature (frequently low-field/low-density quiet-wind excursions or weak compressions).
- **No support found:** **4 intervals (0.8%)**, consisting of brief isolated excursions with neither catalogue overlap nor canonical structure.

*Protocol note on Table 1 vs. full-catalogue match rate:* The 88.9% catalogue-matched share above is higher than Table 1's `Cat. Match Rate` (70.1% on Validation, 63.6% on Test) for three deliberate protocol reasons: (1) Table 1 enforces strict **one-to-one** greedy matching against Nguyen et al. alone so multiple sub-intervals within one long storm cannot claim the same catalogue record, whereas master-catalogue grading uses **many-to-one** overlap attribution; (2) master-catalogue grading checks **both** Richardson & Cane and Nguyen et al. catalogues; and (3) the full 12-year catalogue includes the ICME-rich Train period (2009–2016) near solar maximum.

### 6.1 Continuous and Categorical Dst Association

To quantify temporal co-occurrence between detected solar-wind anomalies and depressions in Earth's ring current while accounting for temporal autocorrelation and multi-day storm recovery, we applied **7-day block bootstrap resampling** (`n = 627` calendar-week blocks across 2009–2020, 1,000 resamples):

- **Continuous Hourly Association (Full Cycle & Out-of-Sample):** Across all 12 years, hours flagged by Isolation Forest have a mean Final Dst of **−29.94 nT**, compared with **−9.28 nT** during unflagged hours (mean depression **−20.66 nT**, 95% CI **[−24.02, −17.79] nT**). Restricting strictly to the **out-of-sample Validation + Test period** (2017–2020, `n = 201` calendar-week blocks) confirms that this association is not driven solely by the Train period: flagged hours average **−20.80 nT** versus **−8.74 nT** unflagged (difference **−12.06 nT**, 95% CI **[−17.40, −6.79] nT**), with moderate storm prevalence (`Dst <= -50 nT`) remaining **22.03×** higher (`12.41%` vs. `0.56%`, 95% CI **[12.90, 36.06]**).
- **Categorical Storm Prevalence (Full Cycle):** Moderate geomagnetic storm hours ($\text{Dst} \le -50$ nT) occur in **25.38%** of flagged hours versus **1.00%** of unflagged hours, giving a relative risk of **25.43×** (95% CI **[20.62, 31.90]**).
- **Which Physical Driver Tracks Dst Most Tightly?** Across the 523 detected intervals, minimum Final Dst in `[start, end + 24h]` correlates most strongly with **peak rectified electric field $E_y^+$** (Spearman $\rho = -0.761$), **minimum GSM $B_z$** ($\rho = +0.711$), and **duration of southward $B_z \le -5$ nT** ($\rho = -0.710$), and much more weakly with peak proton density ($\rho = -0.140$) or bulk speed alone ($\rho = -0.451$).
- **Evidence Tiers & Preconditioning:** Catalogue-matched intervals reach a median $\text{Dst}_{\min}$ of **−42.0 nT** (39.8% moderate storms, 6.0% intense storms), whereas ambiguous/mixed intervals remain overwhelmingly quiet (median **−6.0 nT**, 3.9% moderate storms). Accounting for compound/overlapping sequences matters: 148 intervals that arrived within 48 hours of a prior interval or pre-disturbed ring current ($\text{Dst}_{\text{pre}} \le -30$ nT) reached deeper absolute minima (median **−45.0 nT**, 43.2% moderate storms) despite smaller incremental drops ($\Delta\text{Dst} = -20.5$ nT) than isolated intervals (375 events; median $\text{Dst}_{\min} = -36.0$ nT, $\Delta\text{Dst} = -32.0$ nT).

![Continuous Dst association scatter plot and evidence-tier boxplots](figures/fig06_dst_association.png)
*Figure 6. Left: Minimum Final Dst in `[start, end + 24h]` versus minimum GSM $B_z$ within each of the 523 detected intervals, colored by evidence grade. Right: Distribution of minimum Final Dst across physical evidence tiers.*

### 6.2 Four Contrasting Case Studies

Aggregate statistics hide the physical richness of individual events. Figure 7 examines four contrasting intervals (`outputs/case_studies.json`) with 24 hours of pre-event and 36 hours of post-event context:

![Four contrasting solar-wind case studies](figures/fig07_case_studies.png)
*Figure 7. Four representative case studies spanning intense geoeffective ICME, recurrent SIR/HSS, non-geoeffective northward-IMF compression, and an unmatched held-out test excursion. Red shading marks the Isolation Forest interval.*

1. **Case A: Intense Geoeffective ICME (`SW-20150317-280`, St. Patrick's Day Storm, 2015-03-17 05:00 to 2015-03-18 09:00 UTC, 29 h, 6/6 detectors):** A shock and compressed sheath raise $V_{\text{sw}}$ to 614 km/s and $|B|$ to 31.5 nT, followed by sustained southward $B_z$ reaching −18.6 nT. After an initial magnetopause compression (+45 nT), Final Dst drops to **−234.0 nT**, the strongest geomagnetic storm of Solar Cycle 24.
2. **Case B: Recurrent SIR / High-Speed Stream (`SW-20130816-207`, 2013-08-16 02:00 to 18:00 UTC, 17 h, 6/6 detectors):** An isolated, catalogue-matched SIR (`overlaps_prior_storm_48h = False`) in which coronal-hole fast wind accelerates to **770.0 km/s** behind a compressed stream interface (`|B|` peaking at **8.6 nT**) with Alfvénic southward fluctuations ($B_{z,\min} = -4.8$ nT). Final Dst drops cleanly from a quiet 24-hour pre-event median of −13.5 nT to **−41.0 nT** ($\Delta\text{Dst} = -27.5$ nT), illustrating typical weak-to-moderate SIR/HSS geomagnetic activity.
3. **Case C: Strong Solar-Wind Anomaly, Quiet Magnetosphere (`SW-20160311-337`, 2016-03-11 06:00 to 22:00 UTC, 17 h, 6/6 detectors):** All six detectors flag this strong SIR compression ($|B|$ reaches **22.9 nT** and $V_{\text{sw}}$ rises to 569 km/s). However, $B_z$ remains predominantly **northward** (peaking near +16 nT, with only a brief single-hour dip to −8.1 nT). Earth's magnetosphere compresses (+20 nT) and remains calm ($\text{Dst}_{\min} = -23.0$ nT), demonstrating that extreme solar-wind amplitude alone does not produce a geomagnetic storm without sustained southward IMF.
4. **Case D: Held-Out Test Unmatched Candidate (`SW-20200820-511`, 2020-08-20 08:00 to 13:00 UTC, 6 h, 5/6 detectors):** Located in the untouched 2019–2020 solar-minimum test set, this interval carries no catalogue match and exhibits slow wind (315 km/s) with an unusually depressed IMF ($|B|$ dipping below 1 nT) and quiet Dst (−1.0 nT). Unsupervised anomaly detectors flag both energetic transients and rare low-field quiet excursions, confirming that statistical rarity is broader than space-weather hazard.

---

## 7. Limitations and Constructive Next Steps

A careful retrospective study must be as clear about what its evidence does *not* support as about what it does:

1. **Hourly Averaging Smooths Sub-Hour Shocks:** The hourly OMNI2 record cleanly resolves sustained sheaths, magnetic clouds, and SIR compressions, but averages out minute-scale shock ramps and brief southward $B_z$ spikes. *Next step:* Pair this hourly screening catalogue with targeted 1-minute OMNI high-resolution case-study downloads for shock-onset timing.
2. **Bow-Shock Time-Shift Uncertainty:** OMNI2 propagates L1 spacecraft measurements to the nominal bow-shock nose using planar phase-front assumptions that carry tens of minutes of timing uncertainty, especially during tilted ICME fronts. We therefore avoided arbitrary lag-tuning against Dst and used a fixed `[start, end + 24h]` window.
3. **Incomplete & Divergent Reference Catalogues:** Richardson & Cane (209 ICMEs) and Nguyen et al. (324 ICMEs) use distinct physical criteria and boundary definitions. Catalogue match rates should be read as lower bounds on physical relevance, and unmatched intervals remain open candidates for manual review rather than confirmed false alarms.
4. **Solar-Cycle Non-Stationarity:** Static models trained largely on solar maximum (2009–2016) under-flag during deep solar minimum (2019–2020). *Next step:* Combine multivariate features with adaptive solar-cycle-normalized baselines (such as combining Isolation Forest scores with 27-day Rolling MAD) to preserve sensitivity across both solar maximum and minimum.
5. **Association vs. Causation:** Dst summarizes the ring current from four low-latitude stations and omits high-latitude auroral electrojet dynamics (captured by AE/AL). While our 7-day block bootstrap demonstrates robust temporal association between solar-wind anomalies and Dst depressions, single-point retrospective screening does not establish causal magnetospheric coupling.

---

## 8. Conclusions and Reproducibility

Across twelve years of Solar Cycle 24 observations, combining physically motivated causal features with unsupervised multivariate detection (Isolation Forest) reliably surfaces near-Earth ICMEs and geoeffective disturbances while reducing review load relative to raw statistical thresholds, whereas causal 27-day Rolling MAD provides vital resilience against solar-cycle baseline drift. Together with the interactive **Solar Wind Event Explorer** (`app/streamlit_app.py`), this framework turns raw spacecraft time series into an auditable, evidence-graded catalogue suitable for heliophysics case investigation. An interactive walkthrough video (`reports/demo/app_demo.mp4`), an animated preview (`reports/demo/app_walkthrough.gif`), and static screenshots of the running Streamlit application are included in `reports/demo/`.

Every table, figure, and dataset in this report can be reproduced from scratch in a clean Python environment:

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python -m solarwind.acquisition.pipeline
python -m solarwind.features.engineer
python -m solarwind.features.eda
python -m solarwind.detection.pipeline
python -m solarwind.interpretation.catalogue
streamlit run app/streamlit_app.py
```

---

## References

- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *ACM SIGMOD Record*, 29(2), 93–104. https://doi.org/10.1145/335191.335388
- Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., & Vasyliunas, V. M. (1994). What is a geomagnetic storm? *Journal of Geophysical Research: Space Physics*, 99(A4), 5771–5792. https://doi.org/10.1029/93JA02867
- Grandin, M., Aikio, A. T., & Kozlovsky, A. (2019). Properties and geoeffectiveness of solar wind high-speed streams and stream interaction regions during solar cycles 23 and 24. *Journal of Geophysical Research: Space Physics*, 124(6), 3871–3892. https://doi.org/10.1029/2018JA026396
- Huet, A., Navarro, J. M., & Rossi, D. (2022). Local evaluation of time series anomaly detection algorithms. *Proceedings of the 28th ACM SIGKDD Conference*, 635–645. https://doi.org/10.1145/3534678.3539339
- King, J. H., & Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research: Space Physics*, 110(A2), A02104. https://doi.org/10.1029/2004JA010649
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *IEEE ICDM 2008*, 413–422. https://doi.org/10.1109/ICDM.2008.17
- Lopez, R. E. (1987). Solar cycle invariance in solar wind proton temperature relationships. *Journal of Geophysical Research*, 92(A10), 11189–11194. https://doi.org/10.1029/JA092iA10p11189
- Nguyen, G., Bernoux, G., & Ferlin, A. (2025). Interplanetary solar events catalogs (Version 2.1) [Data set]. Recherche Data Gouv. https://doi.org/10.57745/BYC2WC
- Papitashvili, N. E., & King, J. H. (2020). OMNI Hourly Data Set [Data set]. NASA Space Physics Data Facility. https://doi.org/10.48322/1shr-ht18
- Richardson, I. G., & Cane, H. V. (2010). Near-Earth interplanetary coronal mass ejections during solar cycle 23 (1996–2009): Catalog and summary of properties. *Solar Physics*, 264(1), 189–237. https://doi.org/10.1007/s11207-010-9568-6 (Living archive: https://doi.org/10.7910/DVN/C2MHTH)
- World Data Center for Geomagnetism, Kyoto, Nose, M., Iyemori, T., Sugiura, M., Kamei, T., Matsuoka, A., Imajo, S., & Kotani, T. (2015). Geomagnetic Dst index [Data set]. https://doi.org/10.17593/14515-74000
