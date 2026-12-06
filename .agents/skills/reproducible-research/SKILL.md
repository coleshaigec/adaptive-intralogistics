---
name: reproducible-research
description: Specify, run, compare, and report reproducible Autonomy at Scale experiments, including randomness, provenance, and validity of research claims.
---

# Reproducible research

- Preserve the resolved configuration, unique run identifier, and artifact schema version for
  each run. Record the Git revision and working-tree state, dependency and environment identity,
  platform, native numerical backends, and relevant execution settings. Record root seed provenance,
  replication and scenario identifiers, named random streams, and the rules used to derive them.
- Separate exogenous inputs from events caused by simulated decisions. Compare architectural
  variants on matched exogenous scenarios using common random numbers where appropriate. Use
  stable identifier-addressable variates where draws must survive different event or request orders.
  Keep randomness independent of incidental iteration order, worker scheduling, or unrelated draws.
  Preserve legitimate model-defined causal ordering.
- Keep calibration, policy development, and evaluation data separate where applicable. Document
  scenario design, assumptions, limitations, comparison metrics, exclusion rules, and uncertainty.
  Account for incomplete and failed runs alongside successful runs. Report exclusions and missing
  outcomes to avoid selective reporting and survivorship bias.
- Preserve raw evidence and record the input artifact identifiers, code revision, configuration,
  and transformations behind each derived result. Label synthetic smoke tests as infrastructure
  evidence. Limit research claims to what the experimental design and observations support.
- Define the required reproduction fidelity. Use justified numerical tolerances or statistical
  agreement across hardware, native libraries, or execution environments where needed. Claim
  bitwise-identical floating-point results across platforms only when verified.
