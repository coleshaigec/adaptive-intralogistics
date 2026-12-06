---
name: performance-engineering
description: Design and verify throughput and bounded memory in Autonomy at Scale simulation, sampling, trajectories, planning, and persistence.
---

# Performance engineering

## Computational work and memory

- Remove unnecessary work first. Avoid global ticks without a model requirement and prefer
  event-driven transitions and lazy continuous-time trajectory evaluation where appropriate.
  Avoid unnecessary full-world scans, all-pairs operations, allocation, deep copies, and serialization.
  Choose data structures, numerical representations, and indexes for the measured workload.
  Evaluate vectorization, concurrency, compiled kernels, native acceleration, or alternative
  languages only when evidence justifies the change.
- Account separately for live simulation state, transient working sets, and historical data.
  Keep historical memory bounded using bounded buffers and batched columnar persistence where
  appropriate. Ensure canceled and obsolete events cannot accumulate indefinitely in the calendar.
- Measure memory scaling across increasing executed event counts while keeping active state,
  pending event population, and other workload characteristics approximately constant. Exercise
  cancellation and obsolescence under sustained load. Measure peak resident memory where native
  allocations matter, alongside any Python allocation measurements.

## Recording and downstream consumers

Run headlessly and persist versioned data contracts. Reconstruct visualization and animation
from recorded state transitions and trajectory segments rather than frame-rate snapshots.
Implement recording profiles only when specified. Verify that recording changes preserve logical
simulation outcomes for the same inputs and random variates.

## Performance verification

1. Define a reproducible workload and measure a baseline.
2. Profile the workload and identify measured bottlenecks.
3. Implement a justified optimization and verify mathematical and behavioral equivalence.
4. Repeat comparable measurements and record the workload, platform, container limits, numerical
   backends, thread settings, and instrumentation.

Report wall-clock and CPU time, peak resident memory, throughput, peak pending event count,
artifact sizes, and memory scaling as applicable. Label theoretical complexity, synthetic
benchmark behavior, and research workload performance separately. Derive any thresholds from
meaningful baselines and approved requirements.

## Resource management

P0.1 observed eight logical CPUs and about 3.82 GiB of Docker VM memory on the reference host.
The default service had no per-container CPU or memory cap. A Compose override verified that
both limits can be set. NumPy and SciPy loaded separate OpenBLAS pthread pools.
`OPENBLAS_NUM_THREADS` set before import controlled both pools. PyArrow CPU and I/O capacities
responded to `OMP_NUM_THREADS` and `ARROW_IO_THREADS` at startup or to their respective runtime
setters. macOS bind mounts cross a VM filesystem boundary and can add I/O overhead. Recheck
these environment observations for each benchmark.

Prefer independent experiment-level parallelism before adding concurrency inside the event
kernel. Budget workers against measured per-worker memory, effective CPU quota and affinity,
and each worker's native thread pools. Keep P0.2 resource defaults unchanged.
