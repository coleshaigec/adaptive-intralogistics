# Asynchronous decentralized hierarchical economic MPC

## Policy and authority

The normative full-information, non-clairvoyant SMDP remains
\[
V^*(x)=\inf_{u\in\mathcal U(x)}
\mathbb E[G_k+e^{-\rho\tau_k}V^*(X_{k+1})\mid X_k=x,U_k=u].
\]
The decentralized implementation has one recipient and decision clock per
robot. Its joint policy is \(U_t=(\pi_r(I_t^r))_{r\in R}\), where \(I_t^r\)
is the permitted history. Within a decision, all remote intentions are
fixed. Their predicted clearance times, completion times and costs are
recomputed for each own alternative. The DES executes callbacks
serially but makes no joint economic decision for D. Common production
transactions and the physical arbiter remain authoritative.

| Information or authority | Centralized C | Decentralized D |
| --- | --- | --- |
| ERP releases, updates and deadline revisions | Immediate accepted ERP path | Separate delayed transactions per recipient |
| Robot pose, load and protected commitments | Delayed per-robot reports | Own immediate, remote delayed |
| Local geometry | Common local safety controller | Same controller, with recoverable sensed robot pose corrections to local forecast |
| Economic sequencing decision | Compatible joint precedence candidate | One own voluntary hold candidate |
| Route substitution | Complete single-robot neighborhood across fleet | Complete own current-leg catalog neighborhood |
| Assignment | Common greedy proposals over central view | Own claims only, using common priority and distance |
| Authority over physical resources | Common arbiter | Same arbiter |

The experiment compares these architectural bundles. It does not
separately identify the causal effect of communication, decision authority
or observation latency. No runtime architecture switch exists.

## Recipient projection and latency

Each accepted state message contains source, recipient, stream, generation
time, delivery time and sequence. The payload is an immutable plain-data
snapshot carrying pose, directed edge coordinate, load, assignment, own
execution reporting state, protected geometry, tentative directed edge IDs,
and issued-intention generation. Hold metadata gives the relevant edge and
expiration. Messages are published on changed snapshots and at the common
configured 10-second cadence. Every remote robot has a separate Erlang
delivery channel. ERP and production-completion transactions also use
separate recipient channels. The workday fixture uses shape 2 and mean 1 s.
The existing sequence-aware transport discards obsolete state deliveries.
Communication has no synchronized barrier.

For an observation generated at \(t_g\), its report age is \(t-t_g\).
The projection holds delayed poses as estimates, while using every
recipient's own fresh pose. If a remote robot is sensed within the
approved sensing disk and its actual position maps to the reported edge
or a facility vertex, the projection substitutes the sensed position and
velocity. It preserves the old timestamp for the packet's other fields.
Geometry that disagrees with the old edge drops the incompatible
commitment metadata when a replacement anchor can be formed. Where
the fresh coordinates cannot be mapped to a usable anchor, the
implementation retains the earlier estimate. Sensing does not infer
remote assignment or job economics. A sensed robot without a delivered
report is handled by the physical controller, but it is not added as a
detailed forecast motion. Delayed remote buffer states are estimates, not
capacity entitlements. Own reported parking status uses the common
nominal exit portal when eligible for allocation.

The detached projection calls the common two-leg composer over the
recipient's reports and own job mirror. Physical intentions can be
represented even if the associated economic row is missing. That case
produces an estimate note and contributes physical interactions without
inventing a job term. Locally observed pedestrian crossing waits update
the invoking robot's phase-conditioned common delay estimator.
No planner reads the future event calendar or a complete authoritative
reservation table.

## Unilateral assignment and continuation

For each observed released eligible request, the common heuristic ranks
by descending anticipatory priority and stable request ID, then ranks
observed idle robots by nominal catalogue distance and stable robot ID.
A robot may only submit its own claim. When another observed robot wins
the distance comparison, the invoking robot can defer once per locally
available request for \(\Delta_{\min}\), then reconsider and claim itself.
A failed authoritative claim makes the local request belief unavailable
until a new production transaction changes it. A review permits at most
one successful claim. Stale proposals are ordinary operation and cannot
grant load or reservation ownership.

A pre-pickup robot applies the common exact retain-versus-switch
counterfactual to its own assignment, considering stable IDs. Switching
requires benefit \(B=J_{\rm retain}-J_{\rm switch}>20\) in the fixture,
plus authoritative eligibility. Pickup, loaded movement and drop-off
remain non-preemptive obligations. On acceptance the same execution
bridge initiates nominal motion or logical buffer exit without waiting
for the next economic call. Unassigned robots use the accepted mandatory
parking process under the common local execution bridge.

## Cooperative restricted objective

For candidate \(a_r\) and fixed received intentions \(\hat a_{-r}\), robot
\(r\) evaluates
\[
 \widehat J_r(a_r,\hat a_{-r}) =
 \sum_{j\in\mathcal J_t^r}
 \left[h_j(\widehat C_j-t)+
 \Phi_j((\widehat C_j-d_j)^+)-\Phi_j((t-d_j)^+)\right]
 + \eta\sum_{s\in\mathcal R_t^r}\widehat D_s .
\]
The common capped exponential primitive \(\Phi_j\) removes incurred
lateness and uses the observed deadline only. Each represented parent
job is counted once, future distance includes both load states and no
historical expenditure is charged. Forecast travel includes the own and
available remote two-leg representation. The 120-second detailed horizon
uses the common nominal terminal continuation and explicit unresolved
blockage handling. Its nominal post-horizon completion is not a
prediction of guaranteed physical resumption.

The candidate algorithm prepares immutable conflict relationships for
the incumbent, enumerates only own current-leg catalogue substitutions
at the next revisable vertex, and preserves both the protected prefix
and the other leg. It solves the common deterministic schedule for
each distinct alternative. It retains the incumbent within \(10^{-9}\)
of the smallest evaluable exact objective, otherwise stable ordering
breaks ties. An unevaluable set retains its incumbent or nominal
execution fallback. The minimum is over that restricted local set.
Different recipients can optimize different observed job sets.
\(F_j(t,\mathbb E[C_j])\) generally differs from
\(\mathbb E[F_j(t,C_j)]\); deterministic economic evaluation does not
solve the normative Bellman equation.

## Voluntary yielding

The common Smith candidate generator considers incompatible, overlapping
nominal resource spans, excluding protected occupancies and infeasible
wait sites. Its ordering score is \(\chi_{r,b}=\widehat p_{j(r)}/
\widehat{\tau}_{r,b}\), with stable robot ID ties. The simplified
weighted-completion-time derivation and its single-resource restrictions
are given in the centralized model. D keeps at most one applicable
gate for which it is the follower. The predicted predecessor clearance
must fall within 10 s of the decision. Candidate scoring uses exact
nonlinear economics, not an unconditional ranking. A selected gate can
be installed only for an applicable own command and a received
predecessor intention.

For the selected contest, the comparison uses a neutral incumbent
whose nominal order sorts the two span-entry times and breaks a tie by
robot identity, as the common arbiter would for contemporaneous
requests. The successor task is constrained by the predecessor's
predicted clearance. If that order already equals the Smith order,
the candidate is omitted. Unrelated conflict continuations retain
the common treatment. This avoids pricing the neutral two-robot
contention as if both robots waited until the horizon. The added
constraint is forecast-only, and applies to the incumbent, not the
authoritative arbiter or route-substitution neighborhood.

An installed hold is tied to own command generation and remote
intention generation, and expires no later than decision time plus
10 s. A new intent that supersedes the predecessor invalidates it.
Every accepted predecessor report checks the hold, even when the
intention generation is unchanged. A delivered report showing the
predecessor entering the named edge also permits release. At
installation the robot cancels its own revocable pending request,
rechecks its local drive command and preserves any active physical
commitment. An already applicable own hold is included in the
incumbent forecast when the same span conflict is represented. Clearance and admission remain physical, so
releasing the voluntary hold does not authorize movement. Each own
assignment/edge can install at most one such hold, suppressing renewal
on message arrival alone. This bound is conservative for routes that
revisit an edge. Predicted timing never writes a physical reservation.
The nominal workday did not generate a voluntary candidate. A controlled
contention fixture verifies exact economic adoption and rejection,
deliberate waiting, release on communicated occupancy, expiration
and supersession. See the [verification review](../p3.4-v.md).

## Asynchronous clocks

For stable index \(i\), routine opportunities are
\(i\Delta_D/N+k\Delta_D\) with \(\Delta_D=60\) s. Each robot uses a
separate pending epoch \(t_{\mathrm{due}}^r=
\max(t_{\mathrm{request}}^r,t_{\mathrm{last}}^r+10)\).
A single applicable pending event retains coalesced reasons. A routine
opportunity with no own motion problem can skip the optimizer.
Initial assignment, reassignment, relevant deadline revision,
route exhaustion, and own 15-second unexpected blockage request an
exceptional opportunity. Deliberate holds issue no arbiter request
and therefore are not counted as unexpected blockage. The physical
blockage token cancels stale episodes upon progress.

Delivered state triggers a conflict review only when the intention
signature changes and the own candidate route and received route have
an indexed geometric incompatibility. This is a cheap geometry check;
it can trigger without simultaneous predicted occupation.
Each robot has at most 480 routine opportunities and 2,880 calls on the
half-open eight-hour window. An actual optimizer call never waits for
another recipient and no measured host time enters simulated physics.

## Computation and limitations

There are \(N(N-1)\) directed pose channels, at most \(N-1\) latest pose
snapshots per recipient, a mirror of observed active obligations, bounded
claim and hold state for applicable work, and one pending optimization
epoch per robot. One shared immutable catalogue serves all recipients.
Candidate storage is transient. Candidate cost scales with the number
of own alternatives and retained observable resource interactions;
timing is recomputed candidate-by-candidate. The representative workday
had five robots and low aggregate movement utilization. The benchmark
uses actual geometry and complete fixture reports across 5, 10 and
20 robots. Measurement is serial host processing, distinct from
hypothetical independent robot processors.

Forecasts retain the common upstream waiting, buffer-transition and
longitudinal merge limitations. Information is delayed, incomplete and
can disagree across robots. Candidate revisions can interact
adversely. Unilateral improvement establishes neither global
monotonic improvement nor convergence. Reactive pedestrian control has
conditional protections; observed footprint overlaps remain adverse
scientific outcomes. No general liveness, consensus, global optimum or
stochastic Bellman optimum is established. The [developmental review](../p3.4.md)
reports measured times, outcomes and evidence limitations.

The measured locked five-robot workday took 36.35 s on the development
host, with 1.875 s in optimization and 147,232 KiB peak RSS. Native host
benchmark median individual latencies were 8.88, 16.83 and 61.95 ms
for 5, 10 and 20 robots. These fixtures differ in workload and execution
environment from the locked workday.
