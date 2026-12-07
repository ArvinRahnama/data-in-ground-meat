# ADR-0015 — Parallel fold workers and process runtime settings

- Status: Accepted
- Date: 2026-12-07

## Context

The first complete `full-run` took over 18 hours and was still in the ladder confirmation when it was stopped ([known issues 10–11](../known-issues.md)). Measurements on this laptop (Intel i7-14700HX, 28 logical CPUs, 32 GB RAM, RTX 5070 Laptop GPU with 8 GB) showed four things:

- **The same work ran much slower inside `full-run`.** A PSNet HSI epoch takes 1.18 s in a foreground process. Inside `full-run`, the identical work ran at 2.07–7.9 s per epoch, with the GPU at 0–9% while about 7 CPU cores were busy. Windows was free to apply efficiency mode (EcoQoS) to the background console, and the laptop slept for 88 minutes.
- **A training step is limited by kernel launches.** Each step launches 531 small CUDA kernels, keeping the GPU busy 4.1 of 7.7 ms. Native CPU threads do not change this (1–20 threads: 1.36–1.50 s per epoch). Full fp32 precision is slower (10.1 ms per step).
- **Parallel folds scale only a little on this GPU.** Running folds in parallel processes raises throughput by 1.18× with 4 workers and 1.27× with 6, then flattens. Windows (WDDM) time-slices the GPU between processes, so the GPU, not the CPU, is the limit.
- **CPU-only models scale with cores.** The chemometric baselines have no GPU stage.

## Decision

1. **Folds run in parallel worker processes.**
   - `run_evaluation` runs each fold as an independent job, in-process (`workers = 1`) or in a `spawn` process pool.
   - Every fold keeps its derived seed, and results are assembled in fold order. The outputs therefore do not depend on the worker count; a test checks this.
   - `--workers N|auto` is available on `evaluate` and `full-run`. `auto` means 6 workers on a GPU, and a quarter of the logical CPUs otherwise. It never exceeds the number of folds.
2. **Workers share the cache instead of copying it.** A `DatasetCache` pickles as "reopen this directory", so workers share the memory-mapped pixel cache.
3. **Worker logs reach the run log.** Each worker sends its log records through a queue to the parent, which writes them to the run's log handlers.
4. **Workers do not oversubscribe the CPU.** Each worker's native thread pools (OpenMP, MKL, OpenBLAS, torch) are limited to `(CPUs − 1) / workers` threads, set through the environment before its libraries load. The main process uses 4 threads.
5. **Long commands run at full speed and keep the computer awake.** `full-run`, `evaluate`, `sensitivity`, `train-final`, `audit` and `menu` opt their processes out of Windows power throttling (`SetProcessInformation`, `ProcessPowerThrottling`). They also keep the computer awake (`SetThreadExecutionState`) until they finish. Workers opt out as well.
6. **Spawned workers do not re-run the command.** `__main__.py` guards its entry point, because `spawn` re-imports the main module.
7. **Replay rungs reference checkpoints instead of copying them.** Ensemble members restored from another run's checkpoint without refitting are stored as that file's path and SHA-256. Loading verifies the hash.

## Consequences

- **Speed:** a full run is no longer slowed by background throttling or sleep, the largest losses observed. Parallel folds add about 1.3× for PSNet and more for the baselines.
- **Results:** they are identical for any worker count. Numerics are unchanged: no change of precision, batch size or optimiser.
- **Memory:** 6 PSNet workers use about 4 GB of GPU memory and about 1 GB of RAM each.
- **Interruptions:** Ctrl+C stops the workers too. Completed stages and folds written before the stop remain, and the pipeline resumes at stage level.
- **Disk:** replay rungs (R2, R3's members 2–5) now take under 1 MB per fold instead of about 26 MB. Deleting an R1 run makes its dependent R2/R3 runs unloadable; the hash check reports this clearly.

## Alternatives considered

- **CUDA graphs or `torch.compile`.** These would cut launch overhead within one process. They were rejected for now: graph capture of the seeded augmentation RNG and the deterministic kernels is delicate, and Triton for `torch.compile` is not available on this Windows setup.
- **Threads in one process, with CUDA streams.** Rejected: the Python launch overhead holds the GIL, so threads would not overlap the CPU-side work.
- **Larger batches, fused AdamW, or fp32/fp16 precision changes.** Rejected: they change the trained models and therefore the method. They would need their own ADR and full re-runs.
- **Only re-prioritising the process.** Rejected: raising the priority class does not prevent efficiency mode or sleep.
