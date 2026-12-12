# Centralized hierarchical economic MPC

## Normative problem and implemented approximation

At decision epoch $k$, the normative full-information non-clairvoyant SMDP
has state $X_k$, admissible action $U_k$, holding time $\tau_k$, discount
rate $\rho$, and within-transition discounted cost $G_k$. Its Bellman
equation remains

$$V^*(x)=\inf_{u\in U(x)}
  \mathbb E[G_k+e^{-\rho\tau_k}V^*(X_{k+1})\mid X_k=x,U_k=u].$$

The centralized kernel maps its delivered information $I_k^C$ to an
approximate state $\widehat X_k^C=\Psi_C(I_k^C)$. Each implemented candidate
submits future route intentions or deliberate local holds. Neither the
future state law nor the optimal value function is evaluated. The forecast
uses an undiscounted deterministic point evaluation, in the accepted units
of holding, lateness, and distance. This keeps candidate comparison
consistent with the common interval economic kernel and avoids pretending
that the deterministic schedule supplies stochastic transition probabilities.

For forecast completion $C_j$ and observed deadline $d_j$, the objective is

$$\widehat J(a)=
\sum_j\left[h_j(C_j-t)+\Phi_j((C_j-d_j)^+)-\Phi_j((t-d_j)^+)\right]
+\eta\sum_r\widehat D_r.$$

The existing capped exponential interval formula removes accrued lateness.
Parent IDs are deduplicated by the common evaluator. The inputs carry
future empty and loaded motion. Loaded movement after an uncompleted
pickup enters as a nominal catalogue distance and downstream duration
when the assigned robot and both endpoints are observed. Subsequent
production work uses the existing conditional or nominal mean.
Known current route and protected remaining prefix enter as scheduled
distance. Past physical distance is absent from all forecasts. Detailed
future motion interactions beyond pickup on that not-yet-active loaded
leg are not yet jointly optimized. The nominal continuation is replaced
with a real loaded route when pickup completes. This is an explicit
gap relative to a detailed two-leg forecast.

The criterion satisfies $F_j(t,\mathbb E[C_j])\ne\mathbb E[F_j(t,C_j)]$
in general. Exact nonlinear evaluation of a deterministic forecast does
not solve the stochastic Bellman problem. The empirical ledger computes
realized costs from authoritative physical distance and production
events, independently of optimizer evaluation.

## Information and authoritative coordination

The trusted DES composition layer publishes immutable per-robot reports
on existing replaceable-state channels. Reports are generated on observed
execution transitions and every configured publication interval. The
representative fixture uses a 10 s period and Erlang shape 2, mean 1 s
for physical communication. Source-addressed streams, sequence
freshness, independent communication draws and actual delivery events
come from the accepted information transport. Central projection reads
the delivered physical report, never the source pose, velocity, load or
authoritative reservations. Delayed positions are held as estimates.
Unavailable geometry is represented by a structured forecast outcome.

Job release, operation completion and deadline revisions use ideal ERP
event delivery at their authoritative epoch. Physical transport completion
and pedestrian crossing observations use the delayed transaction channel.
The central mirror stores only released jobs and applies generation
freshness. An earlier delayed transport update cannot resurrect a
completed job. A separately received deadline revision changes only
deadline knowledge, without making stale physical or progress information
fresh. Authoritative acceptance of a proposed assignment updates the
central mirror's knowledge of that assignment, while physical load and
pose still arrive through the configured report channel. The optimizer
does not receive future events, arrival regimes, actual service-end draws,
or latent pedestrian state.

The execution bridge reads authority only for local work continuation,
report generation and authoritative admission of a submitted command.
An issued command records robot, assignment, generation, starting
routing anchor, endpoint and edges. The local dispatch event validates
the assignment, load phase and revisable anchor before applying the
command. No extra simulated latency was added to the existing command
path. Issuance and admission are distinct same-epoch DES actions.
Only a legally uncommitted pending request can be superseded on
command application. Future motion on an active commitment begins at
its actual clearance point.

## Hierarchical execution and reoptimization

The production system remains FIFO and non-preemptive. At an observed
allocation opportunity, common priority-first allocation ranks requests,
then chooses the nearest observed admissible idle robot via catalogue
distance. The common two-order counterfactual can recommend a pre-pickup
switch strictly above the configured threshold. The authority validates
both request stages before changing ownership atomically, retaining the
previously executed distance and active commitment. A stale proposal is
an ordinary rejection. Physical continuations are driven by the actual
current assignment, clearance and handling events.

The bridge follows this event procedure:

1. On authoritative release or operation finish, publish the allowed ERP
   message. On transport completion, publish the delayed physical message.
   Start the next eligible FIFO workstation operation.
2. When accepted notices or robot availability transitions become
   observable, run allocation review. Following accepted ownership,
   construct and issue a nominal route without waiting for economic search.
3. On actual motion clearance, submit the next applicable route edge or
   start handling at the proper dock. On pickup completion, retrieve the
   nominal loaded continuation. This proceeds even during optimization
   cooldown rather than waiting for the next routine epoch.
4. At an eligible economic epoch, project delivered information, evaluate
   the restricted candidate family, and issue only changed legal route
   commands or deliberate holds. The common arbiter retains all ownership,
   resource ordering, safety and actual release authority.

Routine opportunities occur at $t_0+n\Delta_C$, with $\Delta_C=60$ s
and a half-open observation horizon. Exceptional requests follow accepted
assignments and switches, observed deadline revisions, delivered persistent
blockage, or exhausted route continuation. A movement end, periodic pose
message or local stop does not itself request an optimization. The routine
schedule does not drift. For a pending request at $s$,

$$t_{\rm due}=\max(s,t_{\rm last}+\Delta_{\min}),\qquad \Delta_{\min}=10\,\mathrm s.$$

At most one optimization event is pending. Further requests coalesce
into its bounded reason set. At due time consume the set; update
$t_{\rm last}$ only on actual optimization. When no revisable nonempty
route exists the due event has no motion search to perform. The half-open
28,800 s workday has 480 routine opportunities and at most 2,880 actual
calls under the default spacing. Neither the 120 s forecast horizon nor
the 60 s routine interval terminates a live route.

Unexpected blockage timers are local. Start one episode when an
authoritative waiting or stopped state begins and an episode is not
active. A report becomes eligible at $t_b+15$ s if the token still
matches. The report is delayed before affecting central decisions.
Physical release from the waiting state re-arms the mechanism. A
deliberate planner hold does not create an arbiter blocked request.
The forecast model receives phase-conditioned crossing sample means,
including zero-delay completed crossings. Samples enter the central
accumulator only after their physical reports arrive. The attribution
uses the local controller's pedestrian-stop reason on the exposed edge.

## Candidate optimization and access control

Given the incumbent routes $(\gamma_1^0,\dots,\gamma_N^0)$ and unchanged
protected prefixes, enumerate the incumbent and every distinct catalogue
route substitution for exactly one revisable robot. For robot $r$ with
$K_r$ legal distinct options including its incumbent, the count is
$1+\sum_r(K_r-1)$. The horizon, initial projected state and objective
are the same for all evaluations. The current-batch geometric pair
preparation is reused for unchanged paths. Schedules, operational
continuation and economic costs are recomputed for each candidate.

The Smith candidate keeps all incumbent spatial routes. Identify
pairs of future revisable incompatible spans with overlapping unsequenced
nominal intervals within $H$. For contenders $r$, rank
$\chi_{r,b}=\widehat p_{j(r)}/\widehat\tau_{r,b}$ descending, with
identity as the stable tie-breaker. For two simultaneously ready,
fixed-weight jobs on one resource, swapping orders changes weighted
completion cost by $p_B\tau_A-p_A\tau_B$. That is the simplified
basis for the ratio; network coupling, varying weights and unequal
availability invalidate the general exact result. A proposed follower
hold must be supported by a legal waiting vertex at span entry. Combine
applicable pairs into one candidate. Duplicates are omitted and common
schedule infeasibility rejects cycles. The final ranking still compares
the full nonlinear forecast objective.

Existing valid gates retain their generations and expiry and are carried
into the incumbent and compatible alternatives. The candidate minimum is
selected over evaluable plans. The incumbent wins an objective tie within
absolute $10^{-9}$ cost units; remaining ties use route IDs and order
identities. If none evaluates, retain physical execution and the legal
incumbent. No arbitrary candidate-count limit or iterative pass applies.
Enumeration guarantees this restricted minimum only.

A binding gate defers the follower's immediate request until the
predecessor enters its identified movement or the gate invalidates.
The arbiter then still requires actual physical clearance. A gate is
bound to both command generations and expires at most one horizon after
installation. Repeated evaluations do not renew an unchanged gate.
Superseding a command invalidates its dependent holds. Forecast dates
do not travel as not-before commands, so early clearance can permit
early entry unless a still-binding precedence forbids it. Actual late
clearance remains authoritative. A short phase delay between a future
policy decision and local command application does not preempt already
accepted motion.

## Operational blockage and terminal continuation

The accepted longitudinal prediction provides the initial stop time
and coordinate under the observed geometry and protective separation.
The forecast first checks the DAG, including explicitly imposed access
orders. A structural invalidity or positive-duration precedence cycle
produces no finite objective. For a following stop, a moving known
leader with a finite predicted authorized clearance can provide a
restart estimate. An explicitly supplied detached, nominal safe
clearance estimate may serve the same function. This is a prediction,
not an actual future resource release lookup. Let $s$ be the predicted
stop and $r$ the supported nominal resumption epoch relative to $t$.
The retained movement task receives delay $\max(0,r-s)$. When no
finite restart is known within $H$, set $r=H$. The physical point
forecast retains the stop coordinate through the detailed interval and
uses the unfinished travel beyond that boundary. For unordered
operational sweep conflicts, move affected flexible entry stages to
the horizon before recomputing the schedule, with no in-horizon
traversal of the conflicting spans. Protected occupancies remain fixed.
Conflicting fixed occupancies remain unevaluable. Remaining work and
cost are preserved past the horizon.

The horizon-end rule is deliberately optimistic about productivity
after the horizon. It is neither a physical restart guarantee nor a
reason to release authority. The controller counts continued candidates,
selected continuation, finite restarts, statuses and fallbacks. The
observed frequency in the fixture is reported alongside economic
outcomes.

## Computational limits and measurements

Route enumeration is linear in emitted alternatives plus plan-reference
assembly. Incumbent geometric pair relationships are shared; only
changed route relationships need fresh geometry. A candidate DAG is
evaluated by the accepted topological scheduler. Horizon continuation
can require a second timing pass. Time-dependent conflicts and future job
completions are never cached across candidates. Only current commands,
generations, pending holds, delivered state, and bounded counters remain
in the controller. Economic selection records, when enabled, are
incrementally persisted through the execution artifact.

The [technical review](../p3.3.md) contains raw-fixture results,
five-, ten- and twenty-robot timing evidence and the eight-hour
realization. Parameter values are synthetic. Wall time is measured as
diagnostic data, without simulated computation delays. Remaining
limitations include future same-edge merge and logical buffer prediction,
nominal post-pickup travel prior to the pickup event, finite release
coverage, out-of-date observations, full production workflow extrapolation,
and deterministic pedestrian delays. The run evidence establishes no
general collision avoidance, liveness, global MAPF optimum, economic
superiority or stochastic Bellman optimality.

## Offline operational replay

P3.3-D renders the completed run through the P2.2 artifact reader. The
original execution ledger supplies cycle detection times. A replay-only
observer copies the wait-for state after the existing cycle update and
the relevant execution state after each DES step. Its sidecar includes
the cycle token, blocker IDs, request edges, active commitment spans,
named resource owners and deliberate hold flags. The observer runs
outside the repository simulation source and does not affect dispatch,
ownership, event scheduling or RNG consumption. For the seed-570
workday, the locked replay matched all eight original persisted Parquet
tables exactly. The diagnostic renderer evaluates original trajectories
at frame epochs and displays the latest observed execution state.
Cycle arrows represent waiter-to-blocker dependencies. Requested edges
and protected spans are geometry overlays; positions come from actual
trajectory records.

## P3.3b operating corrections

The original seed-570 realization initialized service-dock occupancy
and never connected idle execution to logical parking. At Receiving
dock 2 two loaded robots blocked each other's access geometry despite
an empty exclusive-owner ledger. Dispatch dock 2 also remained
obstructed by an idle robot. P3.3b activates common logical parking,
guards occupied dock egress and defers conflicting approaches at the
current upstream position. [Common execution](robot-execution.md)
specifies the authoritative geometry, capacity and transition rules.

The centralized bridge consumes the same delivered reports. Parked
robots are eligible using their nominal observed exit portal as the
route anchor. Accepted assignments trigger physical exit. After
drop-off and allocation review the execution bridge continues an
accepted job or asks the common parking mechanism for a slot.
A pre-pickup forecast now compiles both the unloaded and subsequent
loaded route around pickup handling, and then drop-off. It replaces the
original nominal loaded-tail approximation at those epochs. See the
[two-leg forecasting model](planning-forecast.md) for schedule,
continuation and candidate restrictions.

The corrected developmental workload is not a comparative experiment.
The original obstruction has a direct regression. The workday
comparison is matched on recorded exogenous realizations. Contacts in
the corrected run are adverse outcomes and limit any physical-safety
interpretation, even where production throughput improves.
