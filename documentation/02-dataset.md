# 02 — Dataset

**Source:** León-Ecay et al., *Data in Brief* 69 (2026) 113304, and the Zenodo record [doi:10.5281/zenodo.21639596](https://doi.org/10.5281/zenodo.21639596). The licence is CC BY-NC 4.0. The local copy lives in `Datasets/Burger-Dataset/` and is git-ignored. Its location can be overridden with `DIB_DATA_ROOT`.

## 1. Samples

| Group | Label | Code | Levels (% w/w) | Replicates | Patties |
|---|---|---|---|---|---|
| Control (pure beef) | C | 1 | 0 | 60 | 60 |
| Pea protein (80 %) | PP | 2 | 1, 2, 3, 4, 5, 6 | 10 per level | 60 |
| Soybean protein (100 %) | SP | 3 | 1, 2, 3, 4, 5, 6 | 10 per level | 60 |
| Chickpea protein (100 %) | CP | 4 | 1, 2, 3, 4, 5, 6 | 10 per level | 60 |
| **Total** | | | | | **240** |

- **Meat source:** a single 6.5 kg *longissimus lumborum* striploin from **one animal** (PGI Ternera de Navarra), aged at least 7 days.
- **Preparation:** the meat was trimmed, frozen at −25 °C, thawed overnight at 4 °C, and minced with a domestic grinder.
- **Patties:** each weighs 20 g, so a 3 % patty holds 0.6 g of protein. The protein was mixed in **by hand**.
- **Order:** sample preparation order was randomised across protein and level, according to the authors.

## 2. Instruments

| | microNIR (point) | HSI (imaging) |
|---|---|---|
| Device | VIAVI MicroNIR 1700 OnSite-W, linear variable filter, 128-px InGaAs | Xenics Xeva-1.7-320 + Specim ImSpector N17E, push-broom |
| Range | 908.1–1676.2 nm, 125 bands in the CSV, ~6.2 nm step | 900–1700 nm, 256 bands, ~3.14 nm step |
| Mode | Absorbance, normalised to 0–1 against a daily Spectralon 99 % white | Reflectance, normalised per day with dark and white (99 % tile) references |
| Acquisition | 5 scans per patty at random surface points, 100 scans averaged, 10.3 ms | Line scan at 8 mm/s, 40 cm distance, 4 × 28 W halogen, ~26 °C |
| Spatial | — | 320 columns × 0.75 mm/pixel; the row count depends on the patty |
| Face measured | One face of the patty | The same face as microNIR |

## 3. File layout

```
Datasets/Burger-Dataset/
├── README.txt
├── microNIR/
│   └── All_data.csv                      1,200 scans (240 patties × 5)
└── HSI/
    ├── 250122/ … 250205/                 8 acquisition-day folders (YYMMDD[_NN])
    │   ├── XXXXX-fhs.mat                 raw cube:    hsImage (rows, 320, 256) double, hsFilesList struct
    │   └── references/
    │       ├── Black01-fhs.mat           dark cube:   hsImage (151, 320, 256)
    │       ├── White01-fhs.mat           white cube:  hsImage (151, 320, 256)
    │       ├── Black-profile.mat         perfilMinimos (320, 256)
    │       └── White-profile.mat         perfilMaximos (320, 256)
    ├── cubes/XXXXX-nhs.mat               normalised reflectance cube: hsImage (rows, 320, 256) double
    ├── gtruth/XXXXX-gtruth.png           binary patty mask, mode L, values {0, 255}, size (rows, 320)
    ├── unfolded/XXXXX-2D.mat             unfoldedHypercube (n_pixels, 256) double
    └── meanSpectra/
        ├── XXXXX-mean.mat                meanSpectra (1, 256) double
        └── All_mean.mat                  allLabels (240,1), protein (240,1), percentage (240,1),
                                          hsAll (240,256), hsAllrec (240,224), wv (1,256), wvrec (1,224)
```

- **File format:** all `.mat` files are MATLAB v5 *(verified)*. `scipy.io.loadmat` reads them, and h5py is not needed.
- **Disk sizes:** the dataset is ~7.7 GB extracted. A normalised cube is ~22 MB on disk, and an unfolded matrix is ~2.8 MB.

## 4. Sample code

Every file name and CSV row starts with a 5-digit code **`P LL RR`**:

- `P` is the protein code: 1 = C, 2 = PP, 3 = SP, 4 = CP.
- `LL` is the level, 01–06.
- `RR` is the replicate, 01–10.
- Example: `20201` is the first replicate of 2 % pea.

> **Exception (verified):** the 60 controls are numbered **`10101`–`10160`**, so for `P = 1` the last four digits are just a running number 01–60. **Do not** parse `LL` for controls. Their level is always 0.

- In the microNIR CSV, `sample_code` is `XXXXX-r.sam`, where `r` = 1–5 is the scan number.
- In `All_mean.mat`, `allLabels` holds the codes as numbers.

## 5. Spectral axes

| Name | Bands | Range | Use |
|---|---|---|---|
| `wv` (HSI full) | 256 | 900.0–1700.0 nm, step 3.137 nm | stored in the cache |
| `wvrec` (HSI used) | 224 | 1000.39–1700.0 nm (`wv[32:]`) | **model input** |
| microNIR | 125 | 908.1–1676.2 nm | microNIR experiments |

- **Low-SNR bands:** the first 32 HSI bands have low SNR and are dropped. `hsAllrec == hsAll[:, 32:]` *(verified)*.
- **Discrepancy:** the Food Control paper says "the first 33 wavelengths". The released data drops 32. **We follow the data: 32.**
- **Header parsing:** the microNIR CSV wavelength headers use decimal commas, e.g. `"908,1"`.

## 6. Verified facts about the HSI files

These facts were checked against the files and must be encoded as tests ([07 §8](07-coding-standards.md#8-testing)):

1. **Pixel order.** The rows of `unfolded/XXXXX-2D.mat` equal `cube[mask]` in **NumPy row-major (C) order**. Here `mask = png > 0` and `cube` is the normalised cube. 99.3–99.6 % of rows are bit-identical. The rest are the dead or spike pixels repaired by the authors (see 3). Coordinates for maps are therefore `np.argwhere(mask)` in that same order. *(verified on 10101 and 30305)*
2. **Pixel counts.** The masks hold between **1,796 and 3,033** pixels per patty, with a median of 2,312. The total is **559,855** pixels. *(verified)*
3. **Repairs.** The authors treated a pixel as dead when more than 25 % of its band values were near 0. They treated a value as a spike when it lay beyond ±6 SD of the mean reflectance. Both were repaired by spatial interpolation **in the unfolded files only**. The cubes are not repaired.
4. **Mean spectra.** `meanSpectra` ≈ the mean of the **normalised cube** over the mask, with a maximum absolute difference of about 1e-4. `All_mean.mat/hsAll` rows equal the per-file means. *(verified)*
5. **Value ranges.** Normalised cubes can contain negative values (down to −0.28 in the background) and values up to 1.0. Masked pixels lie in about 0–0.65.
6. **Masks.** The masks came from an automatic pipeline: superpixels with Baddeley-metric contrast, Canny edges, Otsu thresholding and morphology (López-Molina et al.). We use them as ground truth.

## 7. Acquisition days and the day confound

The HSI raw cubes are stored in one folder per acquisition day. Tabulating their contents shows that **protein type is almost perfectly confounded with acquisition day** *(verified)*:

| Day folder | Patties | Content |
|---|---|---|
| `250122` | 29 | PP levels 1–3 |
| `250124` | 31 | PP levels 3–6 |
| `250128` | 34 | SP levels 1–4 |
| `250130` | 29 | SP levels 4–6 (26), CP level 1 (3) |
| `250131_01` | 29 | C `10101`–`10129` |
| `250131_02` | 29 | CP levels 4–6 |
| `250204` | 30 | CP levels 1–3, 6 (28), C `10130`–`10131` (2) |
| `250205` | 29 | C `10132`–`10160` |

These cells span more than one day *(verified)*:

| Cell | Days (patties) |
|---|---|
| `C-0` | `250131_01` (29), `250204` (2), `250205` (29) |
| `PP-3` | `250122` (9), `250124` (1) |
| `SP-4` | `250128` (4), `250130` (6) |
| `CP-1` | `250130` (3), `250204` (7) |
| `CP-6` | `250131_02` (9), `250204` (1) |

The microNIR timestamps show the same grouping by date *(verified)*:

- PP: 22 and 24 Jan.
- SP: 28 and 30 Jan.
- CP: 30–31 Jan and 4 Feb.
- C: 31 Jan and 4–5 Feb.

**Consequences:**

- A classifier can reach high "protein type" accuracy by recognising day-specific signatures, such as illumination, white-reference drift or meat ageing, rather than protein chemistry. The reference study does not address this.
- **Every class appears on at least two days.** That makes leave-one-day-out evaluation possible: each fold still trains on all four classes. This is our stress test (P3, [05 §4](05-evaluation-protocol.md#4-split-protocols)).
- The level structure is also day-dependent. For example, all of PP-1 and PP-2 come from `250122`. So under leave-one-day-out, level predictions for some days are extrapolations. They are reported only with that caveat.

The decision is recorded in [ADR-0003](adr/0003-acquisition-day-confound.md).

### Audit result (E0, 2026-12-04)

The completed run `runs/20261204-140257_audit_e0/` used the fixed protocol in
[ADR-0008](adr/0008-fixed-confound-audit-probe.md): 29 controls from `250131_01`
and 29 from `250205`, two PLS components, 5 × 5 stratified CV, and 1,000 label
permutations. RAW accuracy was **100.00%** (SD 0.00 percentage points), AUC
**1.0000**; B1 accuracy was **96.55%** (SD 0.00 percentage points), AUC
**0.9888 ± 0.0011**. Both accuracy permutation p-values were **1/1001 = 0.000999**.
The reporting trigger is met: every P1/P2 headline number must appear alongside
its P3 counterpart in the same table. These are acquisition-day predictions
among controls, not protein-classification results. They do not identify the
physical cause of the separation. White-reference relative RMS drift ranged
from 0.398% to 3.867% across days; this measures raw reference variation, not
residual normalisation error. The run contains the complete report, saved
randomisation, prediction tables and PCA/white-reference/permutation figures.
Reproduce with `python -m data_in_beef audit --config configs/audit.yaml`.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 8. microNIR CSV

`microNIR/All_data.csv` is semicolon-separated, uses decimal commas, and starts with a UTF-8 BOM. It has 1,200 data rows, followed by **5 empty rows that must be dropped** *(verified)*. One of those rows holds a single space in the `914,294` column. pandas therefore reads that column as text and skips the decimal-comma conversion, so the reader converts it after dropping the empty rows *(verified)*.

| Columns | Content |
|---|---|
| `sample_protein` | 1–4 |
| `sample_percentage` | 0–6 |
| `sample_code` | `XXXXX-r.sam` |
| 125 wavelength columns | absorbance, 908.1 … 1676.2 nm |
| last 5 | `Instrument Serial Number`, `Temperature` (mean 26.77 °C), `Notes` (empty), `Timestamp` (`DD/MM/YYYY hh:mm`), `Integration Time` |

To read it:

```python
pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig").dropna(subset=["sample_code"])
```

The reference study **averaged the 5 scans** per patty before modelling. This keeps 240 spectra. We keep all 5 scans as instances of the patty ([04 §10](04-method-psnet.md#10-micronir-variant)).

## 9. Limitations stated by the dataset authors

- The patties are a pilot batch containing only meat and protein, with no seasoning, binders or preservatives. They were hand-mixed.
- All meat came from **one animal**. The 240 patties are *not* 240 biologically independent samples.
- There is one instrument of each type, one laboratory configuration, and one measured face.
- **Splits must be made at the patty level**, never at the scan or pixel level.

Therefore no result from this project may be claimed to generalise to commercial products, other animals, or other instruments.
