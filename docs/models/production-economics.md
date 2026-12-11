# Production lifecycle and economics

P2.4b is the production part of the requested P2.4 package. P2.4a remains the
accepted information infrastructure. Production receives immutable, caller-
specified routes with ordered station operations and explicit transport legs,
including final dispatch where required. There is no production route catalogue
or approved sampling parameter set in the committed baseline. Operations,
handling law parameters, terminal access vertices and job attributes are
therefore inputs. The production model does not define a new arrival law.
Future arrivals remain a hidden-regime MMPP (ENG-024). Test harness jobs and
rates are synthetic fixtures.

A job identity is assigned by the release source and released in increasing
identity order, independent of coordination. It owns one active operation or
logical transport request at a time. Each request has a separate monotone
identity. Processing initiation is an explicit caller decision among eligible
operations and each configured station vertex is a single service resource.
Transport states are unassigned, assigned, pickup, loaded, drop-off and completion.
Only an assigned pre-pickup request can be unassigned. Service starts schedule
a single phase-30 completion. Simulator-side authorization of geometric or
reservation feasibility is a separate commitment problem. Callers supply
admissible physical actions and discrete service starts. Completion credits
the next production step exactly once. Completed history is streamed in
the optional production Parquet table, without an in-memory archive.

For each released unfinished (j) let (d_j(t)) be its current absolute
deadline. Running cost is
[
c(t)=sum_{j,mathrm{unfinished}}
 [h_j+w_jmathbf1_{tge d_j(t)}min(e^{eta(t-d_j(t))},M)]
 +etasum_r|dot x_r(t)|.
]
With (L_*=log(M)/eta),
(Phi_j(L)=w_joperatorname{expm1}(eta L)/eta) for
(Lle L_*), and (Phi_j(L)=w_j(M-1)/eta+w_jM(L-L_*))
after the cap. Integrate holding as (h_j(e-b)) and lateness as
(Phi_j((e-d)_+)-Phi_j((b-d)_+)). The code integrates the curved
part directly as (w_j e^{eta v}[-operatorname{expm1}(-eta(v-u))]/eta)
over ([u,v]) below the cap and the remainder linearly. Observation starts
at the engine start or release, whichever is later. A deadline revision
settles the old interval first. Retired trajectories and load-transition
cuts integrate executed distance at constant velocity. The load flag
starts at pickup completion and ends at drop-off completion. Abandoned
pre-pickup distance remains unloaded travel and the assignment cancellation
row provides a join point for future attribution. Energy is an incremental
distance proxy under unlimited endurance. No impulse penalties are charged.

For explicit synthetic generation, (B_j) sums expected processing and
nominal uninterrupted transport and handling. Deadline (d_j=a_j+alpha_jB_j)
uses the configured empty distance but no dispatch wait or inflation.
Exogenous revision clips to (min(d_j,t_s+alpha_{m rush}B_{m remaining})),
or clips to an explicit absolute replacement. An unavailable target logs a
skip. An eligible no-change shock also logs its outcome. Authorized
deadline updates are queued through the attached information transport.
The authoritative state changes at revision, and recipient state changes
at delivery.

Mean residual for active Erlang service of shape (k), rate (lambda),
and elapsed (a) is
[
rac{sum_{n=0}^{k-1}(k-n)(lambda a)^n/n!}
     {lambdasum_{n=0}^{k-1}(lambda a)^n/n!}.
]
This follows by conditioning the phase-count Poisson process on
(N(a)<k). Terms are scaled at the largest retained term. A stale report
uses the residual at its observation timestamp minus its age, floored at
zero. This is an explicit point approximation to uncertain service state.
Known present activity requires a current confirmation. Estimators never
take a sampled finish time. Queue workload uses caller-supplied preceding
workload and active residual. Future queue allowances are explicit inputs.

Nominal transport time is
(	heta_{m dispatch}+ar D_{m empty}/v_{m nom}
+kappa_{m tr}D_G/v_{m nom}+mu_{m pick}+mu_{m drop}).
Assigned requests replace dispatch and repositioning with explicit remaining
pickup distance. Pickup and drop-off in progress take observed residual inputs.
Loaded requests use explicit remaining loaded distance and drop-off only.
Completed requests contribute zero. The shock estimate uses residual
handling or service where active, removes completed stages, and retains
full nominal leg distance until a loaded-distance observation is available.
Distances come from a cached directed graph computation. Unreachable
destinations are explicit errors. The estimator composes remaining service,
queueing, transport and handling terms without querying physical state.

Realized marginal cost uses (t,d_j(t)). Anticipatory priority evaluates the
same curve at (widehat C=t+widehat R) and observed deadline (d_{m obs}).
Slack (widehat S=d_{m obs}-widehat C). This is a nonlinear point
approximation, not an expected cost. Use the parent job's observed parameters
for each request. Projected slack does not mutate deadlines.

Service innovations derive from the production seed, the phase-specific
stream production.service.processing, production.service.pickup, or
production.service.dropoff, and the pair (job ID, immutable step index).
Changing unrelated event schedules does not change semantically matched draws.
Policy differences that prevent a stage from ever starting change which draws
are realized, not their keyed values. Production calibration, dispatch,
commitment, safety, switching and availability inference remain outside scope.

A production fixture with an attached facility uses actual dock vertex IDs for
handling and shortest directed robot routes. Handling starts require a
stationary robot at the specified dock. Motion replacement during handling
fails before changing the installed trajectory. Geometry-free analytical
fixtures assert readiness externally. The first violation is detected during
settlement and stores its effective crossing time in the detail field. An
initial overdue job counts from observation start. A completion exactly at its
deadline can leave a first-violation marker for the threshold reached at the
completion boundary, with zero elapsed lateness.

The optional version-1 production ledger stores time (seconds), outcome,
logical IDs, station/OD endpoints, original and current absolute deadline,
release, holding and lateness totals and rates, processing queue wait and
per-robot loaded/unloaded metres. Detail is typed by outcome: sampled service
duration for service start, prior deadline for revision, effective crossing
time for first violation, and motion cost for terminal totals. It is offline
evidence and does not expose sampled durations to estimators. For multi-job
revision publication, configure a transactional channel and consume events
into job-keyed observations. A replaceable channel is suitable for the
test-local one-job case. The fixed nominal shadow estimate of an in-flight
loaded leg uses full planned distance when no trusted progress estimate is
provided. No production policy consumes that approximation in this package.
