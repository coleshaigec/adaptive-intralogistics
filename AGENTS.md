# Repository instructions

## Research authority

The human researcher retains authority over research questions and objectives, mathematical
formulations and assumptions, domain semantics, facility topology, planning and optimization
algorithms, information and communication structures, safety, reservation and execution protocols,
adaptive coordination policies, and interpretation of research results.

Implement research behavior from researcher-approved specifications. Implementation authorization
does not authorize inventing unspecified research mechanisms. Identify material uncertainties and
blockers explicitly. Ask for clarification when a decision requires research authority, and continue
independent authorized work where possible. Use the minimum abstraction needed for the approved
scope. Avoid speculative general-purpose frameworks.

## Work-package acceptance and Git

1. Implement the authorized scope and preserve all unrelated and pre-existing user work.
2. Execute verification against observable acceptance criteria.
3. Submit a completion report with commands, results, deviations, and unverified requirements.
4. Await explicit human review and acceptance.
5. Obtain separate, explicit Git authorization for the specific approved changes and operations.
6. Stage and commit only the approved changes after both gates are satisfied.

Agents must never autonomously stage, commit, amend, tag, push, or otherwise alter Git history.
Do not request Git authorization before submitting the completion report. Implementation approval,
passing verification, and work-package acceptance do not authorize Git changes. Authorization is
limited to the specified changes and operations and grants no standing permission for later work.

## Architectural invariants

- Keep simulation independent of analysis, visualization, animation, and deployment or job
  scheduling. Versioned, persisted experiment artifacts are the downstream interface. Analysis
  and presentation must work without access to live simulation state.
- Treat throughput and bounded memory as first-class requirements. Prevent unbounded accumulation
  of historical simulation data in memory.
- Keep simulator wall-clock performance distinct from modeled operational time, planning computation
  delays, and communication latency. Preserve mathematical and logical semantics when optimizing.
- Support experimental claims with reproducible evidence.

## Engineering register

Consult [the engineering register](docs/engineering-register.md) before making
architectural changes. Update relevant entries when obligations are verified or new ones
are discovered. The register does not authorize work outside the approved package.

## Repository skills

- [Verification](.agents/skills/verification/SKILL.md) applies when defining acceptance checks,
  implementing or reviewing behavior, or preparing a verification report.
- [Reproducible research](.agents/skills/reproducible-research/SKILL.md) applies when specifying,
  running, comparing, or reporting experiments and when designing sampling or provenance.
- [Architecture discipline](.agents/skills/architecture-discipline/SKILL.md) applies when changing
  interfaces, information boundaries, modeled mechanisms, or execution environments.
- [Performance engineering](.agents/skills/performance-engineering/SKILL.md) applies to
  performance-critical implementation, profiling, memory scaling, and resource budgeting.
