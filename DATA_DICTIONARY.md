# Data Dictionary

This dictionary documents every variable in the canonical hourly dataset (`data/processed/solar_wind_hourly.parquet`), the engineered feature table (`data/processed/solar_wind_features.parquet`), the reference event catalogue (`data/processed/reference_catalogues.parquet`), and the detected anomalous interval catalogue (`outputs/anomalous_intervals.csv`).

All timestamps are **UTC** (`datetime64[ns, UTC]`). Missing values are represented strictly as `NaN` (never zero-filled or silently interpolated across gaps).

---

## 1. Core Solar-Wind & Geomagnetic Variables (`solar_wind_hourly.parquet`)

| Column | Symbol | Unit | Coordinate System / Convention | Source & Original Word / Field | Fill Code Translated to `NaN` | Physical Meaning |
|---|---|---|---|---|---|---|
| `timestamp_utc` | $t$ | UTC | Hour bin start (`HH:00:00Z`) | OMNI2 Words 1–3; WDC Dst floored from `HH:29:30Z` | None | Start of the 1-hour averaging interval |
| `v_sw` | $V_{\text{sw}}$ | km/s | Bulk radial flow speed | OMNI2 Word 25 | `9999.` | Bulk speed of solar-wind plasma propagating past 1 AU |
| `n_p` | $N_p$ | cm⁻³ | — | OMNI2 Word 24 | `999.9` | Proton number density; spikes during shocks, sheaths, and SIR compressions |
| `t_p` | $T_p$ | K | — | OMNI2 Word 23 | `9999999.` | Proton kinetic temperature; elevated in sheaths/HSSs, depressed in expanding ICME ejecta |
| `b_mag` | $\|B\|$ | nT | Scalar average $\frac{1}{N}\sum \|B\|$ | OMNI2 Word 9 | `999.9` | Interplanetary magnetic field (IMF) magnitude |
| `b_z_gsm` | $B_z$ | nT | **GSM** (Geocentric Solar Magnetospheric) | OMNI2 Word 17 | `999.9` | North-south IMF component; sustained negative (southward) $B_z$ drives dayside magnetic reconnection |
| `b_vec_mag` | $\|\langle \mathbf{B}\rangle\|$ | nT | Magnitude of hourly vector average | OMNI2 Word 10 | `999.9` | Cross-check for `b_mag`; difference reflects intra-hour magnetic fluctuation |
| `b_x_gse_gsm`, `b_y_gsm` | $B_x, B_y$ | nT | GSM | OMNI2 Words 13, 16 | `999.9` | Remaining IMF vector components used to verify $\|B\|$ |
| `sigma_b_mag` | $\sigma_{|B|}$ | nT | — | OMNI2 Word 18 | `999.9` | RMS intra-hour variation in IMF magnitude |
| `flow_pressure` | $P_{\text{dyn}}$ | nPa | — | OMNI2 Word 29 | `99.99` | OMNI2 solar-wind dynamic pressure (includes alpha contribution when available) |
| `e_field` | $E_y$ | mV/m | GSM | OMNI2 Word 36 | `999.99` | OMNI2 dawn-dusk motional electric field $-V_{\text{sw}} B_z \times 10^{-3}$ |
| `plasma_beta` | $\beta$ | dimensionless | — | OMNI2 Word 37 | `999.99` | Ratio of thermal to magnetic pressure; low $\beta$ characterizes magnetic clouds |
| `sunspot_r` | $R$ | count | SILSO v2 | OMNI2 Word 40 | `999` | Daily/hourly sunspot number for solar-cycle phase context |
| `dst_nt` | $\text{Dst}$ | nT | Hourly mean, **Final** definitive | WDC Kyoto HAPI `hour_dst_final` | `99999` | Axially symmetric ring-current disturbance field from four low-latitude observatories |
| `dst_version_code` | — | code | `20` = Final | WDC Kyoto HAPI | None | Processing status code verifying definitive Final Dst |
| `dst_omni` | — | nT | Embedded Kyoto Dst | OMNI2 Word 41 | `99999` | Retained strictly to cross-check WDC Kyoto Final Dst alignment |
| `split` | — | category | `train`, `purge_1`, `validation`, `purge_2`, `test` | Derived | None | Blocked chronological validation partition with 31-day purge gaps |
| `core5_complete` | — | bool | — | Derived | None | `True` when all five core solar-wind parameters are simultaneously valid |

---

## 2. Engineered Causal Features (`solar_wind_features.parquet`)

All rolling features use strictly **trailing (causal)** windows with `min_periods = 50%` of window length.

| Column | Formula / Derivation | Unit | Physical / Statistical Role |
|---|---|---|---|
| `log10_n_p`, `log10_t_p`, `log10_b_mag` | $\log_{10}(x)$ for $x > 0$ | $\log_{10}(\text{unit})$ | Stabilizes heavy right-skewed positive distributions |
| `p_dyn_calc_npa` | $1.6726\times 10^{-6} N_p V_{\text{sw}}^2$ | nPa | Pure-proton dynamic pressure estimate (cross-checked against `flow_pressure`) |
| `e_y_gsm_calc_mvm`, `e_y_rect_mvm` | $-V_{\text{sw}} B_z \times 10^{-3}$; $\max(0, E_y)$ | mV/m | Rectified dawn-dusk electric field proxy for magnetospheric coupling |
| `bz_south_nt` | $\max(0, -B_z)$ | nT | Magnitude of southward IMF |
| `bz_south_dur_6h`, `bz_south_dur_12h` | Trailing count of hours with $B_z \le -5$ nT | hours | Sustained southward IMF duration |
| `bz_south_int_12h` | Trailing 12 h sum of $\max(0, -B_z)$ | nT·h | Integrated southward magnetic flux proxy |
| `t_exp_k`, `log10_t_ratio` | Lopez (1987) / Richardson & Cane (1995) $T_{\text{exp}}(V_{\text{sw}})$; $\log_{10}(T_p / T_{\text{exp}})$ | K; dex | Separates cold expanding ICME ejecta ($T_p/T_{\text{exp}} < 0.5$) from hot compressed sheaths/SIRs |
| `dv_sw_1h`, `dv_sw_3h`, `dlog10_n_p_1h`, `dlog10_b_mag_1h`, `db_z_gsm_1h` | Causal backward differences $x_t - x_{t-k}$ | native / h | Captures sharp shock fronts, stream interfaces, and sudden compressions |
| `*_roll24_mean`, `*_roll24_std` | Trailing 24 h mean & SD | native | Distinguishes turbulent sheaths/SIRs from smooth magnetic clouds |
| `rz27d_*` | $(x_t - \text{med}_{648\text{h}}) / \max(1.4826\,\text{MAD}_{648\text{h}},\,0.02\,\text{IQR}_{\text{train}})$ | dimensionless | Causal local robust deviation relative to the preceding 27-day Bartels solar rotation (using the fast causal approximation $\text{MAD}_t = \text{median}_k(\|x_k - \text{med}_k\|)$ with a Train-only IQR floor) |
| `ml_features_complete` | All 18 ML input features non-null | bool | Masks incomplete rows cleanly before multivariate model scoring |
