---
name: architecture-discipline
description: Review Autonomy at Scale implementation boundaries, modeled information access, and portability before changing architecture or interfaces.
---

# Architecture discipline

- Follow the research authority in the root AGENTS.md. Surface consequential uncertainties and
  seek researcher decisions on unspecified mechanisms. Use the smallest abstraction that serves
  an approved use case. Do not select unapproved solvers, protocols, domain models, or optimization
  policies. Prefer pure mathematical primitives where explicit inputs and outputs improve testing.
- Define interfaces among simulation, planning mechanisms, persistence, experiment execution,
  and downstream consumers. Document consequential decisions with the approved assumption,
  interface or invariant affected, rationale, and verification evidence.
- Hold simulator ground truth inside the simulation boundary. Give each modeled decision-maker
  only the observations and messages permitted by the approved specification. Prevent leakage
  between centralized and decentralized variants through shared state, caches, logs, or interfaces.
  Verify information access at the decision interface.
- Keep implementation mechanisms separate from modeled operational behavior. Event processing,
  buffering, and worker scheduling must preserve approved event semantics and information access.
  Keep simulation wall time separate from modeled time and the specified computation and
  communication delays.

## Execution-environment portability

The primary verified environment is Docker on native Linux ARM64. Linux AMD64 and university HPC
execution are desirable and unverified.

- Accept explicit configuration and output locations. Avoid hardcoded host paths.
- Keep simulation entrypoints headless and noninteractive, independent of Compose and batch
  schedulers. Each experiment replication must be independently executable.
- Keep scheduler-specific adapters outside the simulation and research core. Record platform and
  numerical-backend provenance. Portability does not authorize SCC deployment, cluster dependencies,
  or changes to container architecture in P0.2.
