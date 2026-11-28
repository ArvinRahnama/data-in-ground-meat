# 03 — Literature review

This review covers the 14 documents in `Docs/`. The PDFs are git-ignored, so the citations below are complete. The goal is not a general survey. It extracts what each work implies for **our** design decisions.

## 1. The reference study (same dataset)

**León-Ecay, López-Maestresalas, Arazuri, Insausti (2026).** *Rapid detection of pea, soybean and chickpea protein in beef patties using chemometrics: comparing hand-held NIR and NIR hyperspectral imaging.* Food Control 181, 111793. `Docs/25.pdf`.

| Aspect | What they did |
|---|---|
| Software | PLS_Toolbox 9.5 in MATLAB R2024a |
| Input | microNIR: mean of the 5 scans per patty (240 spectra). HSI: mean spectrum per patty, 224 bands. |
| Pre-processing | SG 1st/2nd derivative (15-point window), SNV, MSC, smoothing and mean centring, alone and combined |
| Models | PLS-DA (≤ 20 LV); LDA on PCA scores; a hierarchical model classifier (HMC) with node 1 = type (4 classes) and nodes 2 = per protein `<=3%` vs `>3%` |
| Validation | One random 70:30 split stratified by protein × level. For T1 that is 165 train / 75 test; for per-protein compliance models it is 81 / 39. Venetian-blinds CV, 10 splits. |
| Metrics | %CC (correctly classified), sensitivity, specificity |
| Maps | Mean-spectrum PLS-DA (7 LV) applied to the unfolded test pixels; displayed at 1248 nm |

Results relevant to us, all on the test set:

| Task | microNIR | HSI |
|---|---|---|
| T1 type, PLS-DA | 90.87–98.61 % | 84.72–97.42 % (best 2nd der + SNV + MC) |
| T1 type, LDA | 97.42–97.72 % | 100 % train / 94.64 % test (1st der + MC) |
| Compliance (C, `<=3%`, `>3%`) per protein | > 89 % overall; LDA 100 % for SP and CP | PP LDA 100 %; SP LDA 100 % (1st der + MC) |
| HMC (type then compliance) | > 94 % | > 83 %; node 1 = 94.67 % |

Informative bands (PCA loadings) are about 1019 and 1378 nm (N–H and C–H combinations), 1154 nm (C=C), and 1378–1450 nm (C–H, fat). In the PC2 scores, Control and CP were **not** significantly different (Tukey test).

**Gaps that we address:**

1. **Only one random split.** With 75 test patties, one misclassification is worth 1.3 points, so the reported ranges are noisy.
2. **The acquisition-day confound is not examined** ([02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound)).
3. **The models are trained on one mean spectrum per patty.** The ~2,300 pixel spectra per patty are used only for display.
4. **Maps apply a mean-spectrum model to pixels**, so pixel inputs are out of the training distribution.
5. **Several pre-processing variants are tried and the best is reported**, which biases the estimates optimistically.
6. **T1 and compliance need several separate models.**

## 2. Dataset descriptor

**León-Ecay, Insausti, Arazuri, López-Molina, López-Maestresalas (2026).** *Dataset of near-infrared hyperspectral images and 2D point-based spectra of beef patties with plant-based proteins added.* Data in Brief 69, 113304. `Docs/data set introduction.pdf`.

The descriptor is summarised in [02 — Dataset](02-dataset.md). Its key recommendations are:

- Split at the patty level.
- Treat the patties as one animal and one batch.
- Use the pixel matrices for deep learning and for visualisation.

## 3. Related work

| Ref. | Matrix / task | Sensor | Method | Validation | Best result | Implication for us |
|---|---|---|---|---|---|---|
| Kamruzzaman et al. 2016, *J Food Eng* 170:8–15, doi:10.1016/j.jfoodeng.2015.08.023 (`1.pdf`) | Chicken in minced beef, 0–50 % | VNIR 400–1000 nm | PLSR on R, A, KM spectra; stepwise band selection; pixel prediction maps | independent sets | R²p 0.97, RMSEP 2.45 % | Regression of level plus pixel maps is standard. Band selection keeps most accuracy. |
| Edwards et al. 2023, *Sensors* 23:697, doi:10.3390/s23020697 (`2.pdf`) | 800 beef patties, 4 regulatory categories | SWIR 952–2517 nm | LDA, PLS-DA, KNN, trees, RF, SVM; SNV, SNV + detrend | 70/30 + LOO-CV, grid search | LDA and SVM ≥ 97 % | On patties, linear models and linear-kernel SVM are as good as non-linear ones. A strong linear baseline is mandatory. |
| Achata et al. 2023, *Food Control* 153:109907, doi:10.1016/j.foodcont.2023.109907 (`3.pdf`) | Generic ground-beef adulteration models | VNIR 400–1000 nm | PLSR / PLS-DA + EMCVS band selection, AsLS + SNV | train on chicken/turkey, validate on pork, test on unseen lamb/duck | R²p 0.94–0.96 with 9–23 bands | Testing on a **held-out condition** reveals true robustness. This motivates our leave-one-day-out protocol. |
| Rady & Adedeji 2020, *Food Anal Methods*, doi:10.1007/s12161-020-01719-1 (`23.pdf`) | Plant and animal adulterants (incl. textured vegetable protein) in beef/pork | VNIR 400–1000 nm | FFNN, trees, KNN, LDA, PLS-DA, SVM, ensembles; PLSR for level | test set | type 83–100 %; level r 0.69–0.93 | Plant protein in meat is detectable, but level prediction is harder than type. |
| Jiang et al. 2021, *Spectrochim Acta A* 249:119307, doi:10.1016/j.saa.2020.119307 (`26.pdf`) | Lung offal in ground pork, 0–100 % | VNIR 400–1000 nm | PLSR; band selection by PC loadings, 2D-COS, regression coefficients | prediction set | R²p 0.98, LOD 7.58 %, maps | A limit of detection is a useful extra figure. Raw reflectance can suffice. |
| Ayaz et al. 2020, *Appl Sci* 10:7783, doi:10.3390/app10217783 (`29.pdf`) | Minced meat species | VNIR (Fx10) | Isosbestic band reduction + SG + 3D-CNN | 60 cubes | OA 94.0 % | Spectral–spatial 3D-CNNs need far more independent samples than 60, and we have 240. Spatial context adds little for homogeneous mince. |
| Campos et al. 2023, *Sensors* 23:7014, doi:10.3390/s23167014 (`13.pdf`) | Foreign materials on chicken | NIR 1000–1700 nm | Semi-supervised GAN with a 1D U-Net discriminator, **879 k pixel spectra** | pixel and object level | pixel F1 96.8 %, object 96.5 % | Pixel-level 1D networks train well on ~10⁵–10⁶ spectra in **our** spectral range. Object-level aggregation works. |
| Crichton et al. 2017, *Meat Sci* 129:20–27, doi:10.1016/j.meatsci.2017.02.005 (`17.pdf`) | Beef freshness (fresh, frozen-thawed, matured) | VNIR 500–1010 nm + CIELAB | discriminant models | — | CCR 0.92–1.00 | Freezing, thawing and ageing change spectra. That makes day-to-day meat state a plausible confound. |
| Kamruzzaman 2021, *Meat Muscle Biol* 5(3):2, doi:10.22175/mmb.12946 (`21.pdf`) | Review: HSI fraud detection in meat | — | — | — | — | HSI answers *what*, *how much* and *where*. Maps are part of the expected output. |
| Rady, Adedeji, Watson 2021, *J Agric Food Res* 6:100251, doi:10.1016/j.jafr.2021.100251 (`27.pdf`) | Adulterants in minced meat | RGB imaging | Bagging LDA, regression trees | test set | pure vs adulterated 99–100 %, **type 49–76 %** | Colour and texture can detect adulteration but cannot identify the adulterant. NIR spectral information is necessary for T1. |
| Zhang et al. 2027, *Spectrochim Acta A* 364:128524, doi:10.1016/j.saa.2026.128524 (`Quantitative detection…pdf`) | Chicken in lamb, 10–50 % | VIS-NIR | SPA (7 bands) + 1D-CNN with channel attention and multi-scale features; spectral augmentation; regularised domain transfer | stratified sample-level split | R²p 0.9967; domain transfer CCC 0.97 | 1D-CNNs with **channel attention** and **spectral augmentation** are the current best spectral regressors. Domain shift is a recognised problem. |
| Fan, Wang, Ma, Yang 2026, MDPI, "Visible–Near-Infrared Hyperspectral Imaging for Rapid Quantitative Detection and Visualization of Complex Multicomponent Adulteration in Beef" (`Visible–Near-Infrared…pdf`) | 2,322 samples, single, binary and ternary adulteration of beef | VNIR 400–1000 nm | DF-PLSR: a lightweight spectral CNN (multi-scale kernels + channel attention) feeding PLSR; CARS and SPA | prediction set | R²p 0.994 (chicken), RPD > 5; pixel maps with < 3 % error | Compact spectral CNNs beat PLSR when n is large. With n = 240 the margin must be **demonstrated**, not assumed. |

## 4. Synthesis: what this means for the design

1. **The linear chemometric baseline is strong on this kind of data.** The reference study, Edwards et al. and Rady & Adedeji all report linear models at or near the top. We therefore reproduce PLS-DA and PCA-LDA faithfully, and PSNet must beat them under identical splits ([05](05-evaluation-protocol.md)).
2. **The field's validation practice is weak.** Single random splits and no checks for acquisition batch or day effects are typical. Achata et al. is the exception that shows the value of held-out-condition tests. We add repeated patty-level CV (P1) and leave-one-day-out (P3).
3. **Pixel-level 1D networks are the right deep model here.** They scale to ~10⁶ spectra in the 1000–1700 nm range (Campos et al.), and channel attention helps (Zhang et al., Fan et al.). A 3D spectral–spatial CNN is not justified for homogeneous mince with 240 independent patties (Ayaz et al.). → [ADR-0001](adr/0001-psnet-primary-algorithm.md)
4. **Spectral augmentation and small models are needed** when the number of independent samples is small (Zhang et al.). → [04 §6](04-method-psnet.md#6-training)
5. **Level is harder than type**, and regression of level followed by thresholding is the common route (Kamruzzaman, Rady & Adedeji, Fan). → we predict level by regression, and derive compliance from it.
6. **Band importance is expected**, because it motivates cheaper multispectral sensors. The usual tools are SPA, CARS, EMCVS and stepwise selection. We use model-agnostic occlusion importance, which works for both PSNet and the baselines. → [04 §9](04-method-psnet.md#9-band-importance)
7. **Pixel maps are expected output** (Kamruzzaman 2016, 2021; Jiang; Fan). Our maps come from a model trained on pixels, so they are in-distribution. → [04 §8](04-method-psnet.md#8-chemical-maps)
8. **The two instruments were never combined.** The reference study compared microNIR and HSI side by side, and microNIR scored higher. The dataset descriptor stresses that both measured identical patties. Late fusion is the cheapest untested lever for beating the published numbers. → [04 §14](04-method-psnet.md#14-instrument-fusion), [ADR-0006](adr/0006-late-fusion-of-instruments.md)
