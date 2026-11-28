# 0005 — Pixel cache: one memory-mapped float32 array with a CSV index

- Status: Accepted
- Date: 2026-11-28

## Context

- **Reading the source files is slow.** The source pixels sit in 240 `unfolded/*-2D.mat` files (double precision, ~2.8 MB each), and reading them repeatedly per fold would waste time.
- **The data fits in RAM.** There are 559,855 pixels × 256 bands, about 573 MB as float32.
- **Maps need coordinates.** Pixel coordinates come from the masks in row-major order ([02 §6](../02-dataset.md#6-verified-facts-about-the-hsi-files)).
- **No parquet support.** pyarrow is not installed.

## Decision

`python -m data_in_beef cache` builds the following files ([06 §10](../06-software-architecture.md#10-caches)):

| File | Content |
|---|---|
| `hsi_pixels_f32.npy` | `(559855, 256)` float32, rows grouped by patty in catalogue order, opened with `np.load(mmap_mode="r")` |
| `hsi_pixel_index.csv` | `code, start, stop` |
| `hsi_pixel_coords_i16.npy` | `(559855, 2)` int16, `(row, col)` |
| `hsi_means_f32.npy` | `(240, 256)` |
| `micronir_f32.npy` + `micronir_index.csv` | microNIR scans |
| `manifest.json` | builder version, source sizes and mtimes, SHA-256 of outputs |

- **All 256 bands are stored.** Band selection is a source parameter.
- **Pixels come from the authors' repaired unfolded files.**

## Consequences

- One sequential read when the cache is built, then zero-copy slicing per patty.
- **Integrity is verified on open.** A stale or tampered cache raises `CacheIntegrityError` and points to `cache --force`.
- **float32 halves the size.** Spectral precision is far below its resolution limit, so nothing measurable is lost.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Read the `.mat` files on the fly | Slow, and repeated for every fold |
| One `.npz` per patty | 240 files to manage; no memory-mapped random access across patties |
| HDF5 / zarr | Extra dependency for no benefit at this size |
| Parquet | pyarrow is not installed; the table is wide and numeric, which suits `.npy` |
