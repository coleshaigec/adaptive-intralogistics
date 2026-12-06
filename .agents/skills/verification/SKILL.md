---
name: verification
description: Define and execute acceptance checks for Autonomy at Scale, including mathematical, stochastic, configuration, and failure-path verification.
---

# Verification

- Translate the approved requirements into observable acceptance criteria with an expected result.
  Identify specification gaps before choosing an expected behavior. For mathematical code, state
  conventions and assumptions such as units, time boundaries, indexing, tie-breaking, and numerical
  tolerances where relevant. Use analytically tractable special cases when available.
- Execute checks through normal entry points. Use unit tests for primitives, integration tests for
  interfaces, regression tests for known failures, and property-based tests for general invariants
  where appropriate. Exercise boundary conditions and failure paths. Verify configuration claims
  by observing the resulting behavior under the relevant configuration.
- Use deterministic test seeds and record the seed or reproduction input for failures. For stochastic
  assertions, justify sample size and tolerances using the expected distribution, sampling variation,
  and an acceptable false-failure risk. Retain the rationale so results can be reproduced.
- Record the command, platform, relevant configuration, observed result, and evidence for each
  criterion. Mark failures, specification deviations, unverified requirements, and proposed future
  capabilities explicitly. Never weaken tests or change criteria merely to make a check pass.
- Report mathematical implementation verification against the approved specification separately
  from empirical research model validation against observations or other justified external evidence.
  A passing implementation test establishes only the behavior covered by that test.
