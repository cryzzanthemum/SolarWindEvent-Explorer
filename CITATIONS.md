# Data Sources, Register, and Citations

All external data sources used in this project are publicly available scientific archives verified directly against primary documentation prior to ingestion. Local checksums and exact retrieval timestamps are recorded automatically in `data/raw/manifest.json` during acquisition.

---

## Source Register

| Source | Owner / Archive | Access Method & URL | Coverage Used | Cadence | Coordinate System / Units | Missing / Fill Codes | License / Terms |
|---|---|---|---|---|---|---|---|
| **OMNI2 Hourly Dataset** | NASA / Space Physics Data Facility (SPDF), GSFC | Direct HTTPS ASCII files (`omni2_YYYY.dat`): `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/` (`omni2.text` format spec) | 2009-01-01 to 2020-12-31 UTC | 1 hour (bin start UTC) | `V_sw` (km/s), `N_p` (cm⁻³), `T_p` (K), `|B|` (nT), `B_z` (nT, **GSM**); bow-shock-nose time-shifted | Fortran `9`-filled by column width: `9999.` (`V_sw`), `999.9` (`N_p`, `|B|`, `B_z`), `9999999.` (`T_p`), `99.99` (`P_dyn`), `999.99` (`E_y`, `beta`) | Public domain (NASA/SPDF open science data; acknowledgement requested) |
| **Final Dst Geomagnetic Index** | World Data Center (WDC) for Geomagnetism, Kyoto | HAPI v3.3.1 API (`id=hour_dst_final`): `https://wdc.kugi.kyoto-u.ac.jp/hapi/` | 2009-01-01 to 2020-12-31 UTC | 1 hour (bin center `HH:29:30Z`, floored to hour start) | `Dst` (nT); `versionCode` (`2x` = final definitive) | `99999` | Open scientific use with mandatory DOI citation (`https://wdc.kugi.kyoto-u.ac.jp/wdc/Sec3.html`) |
| **Near-Earth ICME List** | I. G. Richardson & H. V. Cane (ACE Science Center / Caltech) | HTML table: `https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm` | 2009-01-01 to 2020-12-31 UTC (full list: 1996–present) | Event start/end (UTC) | Disturbance, ICME plasma start/end, `V_max`, `B_mean`, `Dst_min` | Blank / `...` | Public research catalogue; cite Richardson & Cane (2010) and Harvard Dataverse DOI |
| **Interplanetary Solar Events Catalogs (SIR, ICME, Sheath)** | G. Nguyen, G. Bernoux & A. Ferlin (ONERA / Recherche Data Gouv) | Dataverse API (`doi:10.57745/BYC2WC`, v2.1): `SIR_catalog_OMNI.tab`, `ICME_catalog_OMNI.tab`, `Sheath_catalog_OMNI.tab` | 2009-01-01 to 2020-12-31 UTC (full archive: 1995–2024) | Event start/end (UTC) | OMNI-aligned event intervals with provenance tag (`Chi`, `Grandin`, `Nguyen`, `Additional`) | None in valid rows | **Etalab 2.0** (Open License 2.0, `https://spdx.org/licenses/etalab-2.0.html`) |

---

## Primary Scientific References

1. **King, J. H., & Papitashvili, N. E. (2005).** Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research: Space Physics*, 110(A2), A02104. https://doi.org/10.1029/2004JA010649
2. **Papitashvili, N. E., & King, J. H. (2020).** OMNI Hourly Data Set [Data set]. NASA Space Physics Data Facility. https://doi.org/10.48322/1shr-ht18
3. **World Data Center for Geomagnetism, Kyoto, Nose, M., Iyemori, T., Sugiura, M., Kamei, T., Matsuoka, A., Imajo, S., & Kotani, T. (2015).** Geomagnetic Dst index [Data set]. World Data Center for Geomagnetism, Kyoto. https://doi.org/10.17593/14515-74000
4. **Richardson, I. G., & Cane, H. V. (2010).** Near-Earth interplanetary coronal mass ejections during solar cycle 23 (1996–2009): Catalog and summary of properties. *Solar Physics*, 264(1), 189–237. https://doi.org/10.1007/s11207-010-9568-6 (Living archive: https://doi.org/10.7910/DVN/C2MHTH)
5. **Nguyen, G., Bernoux, G., & Ferlin, A. (2025).** Interplanetary solar events catalogs (Version 2.1) [Data set]. Recherche Data Gouv. https://doi.org/10.57745/BYC2WC
6. **Grandin, M., Aikio, A. T., & Kozlovsky, A. (2019).** Properties and geoeffectiveness of solar wind high-speed streams and stream interaction regions during solar cycles 23 and 24. *Journal of Geophysical Research: Space Physics*, 124(6), 3871–3892. https://doi.org/10.1029/2018JA026396
7. **Gonzalez, W. D., Joselyn, J. A., Kamide, Y., Kroehl, H. W., Rostoker, G., Tsurutani, B. T., & Vasyliunas, V. M. (1994).** What is a geomagnetic storm? *Journal of Geophysical Research: Space Physics*, 99(A4), 5771–5792. https://doi.org/10.1029/93JA02867
8. **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008).** Isolation Forest. *2008 Eighth IEEE International Conference on Data Mining*, 413–422. https://doi.org/10.1109/ICDM.2008.17
9. **Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000).** LOF: Identifying density-based local outliers. *ACM SIGMOD Record*, 29(2), 93–104. https://doi.org/10.1145/335191.335388
10. **Huet, A., Navarro, J. M., & Rossi, D. (2022).** Local evaluation of time series anomaly detection algorithms. *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 635–645. https://doi.org/10.1145/3534678.3539339
