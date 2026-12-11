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

For each released unfinished \(j\), \(d_j(t)\) is its current absolute
deadline. The running cost is
\[
c(t)=\sum_{j\ \mathrm{unfinished}}
 [h_j+w_j\mathbf{1}_{t\ge d_j(t)}\min(e^{\beta(t-d_j(t))},M)]
 +\eta\sum_r\|\dot x_r(t)\|.
\]
With \(L_*=\log(M)/\beta\),
\[
\Phi_j(L)=
\begin{cases}
(w_j/\beta)\operatorname{expm1}(\beta L),&0\le L\le L_*,\\
(w_j/\beta)(M-1)+w_j M(L-L_*),&L>L_*.
\end{cases}
\]
Integrate holding as \(h_j(e-b)\) and lateness as
\(\Phi_j((e-d)_+)-\Phi_j((b-d)_+)\).
The curved part on \([u,v]\) below the cap is computed directly as
\(w_j e^{\beta v}[-\operatorname{expm1}(-\beta(v-u))]/\beta\).
The tail is linear. Observation starts at simulation start or release,
whichever is later. Settle the old deadline before changing it. Executed
motion is integrated over retired piecewise-linear trajectories and at
load transitions. The robot is loaded from pickup completion through
drop-off completion. Abandoned pre-pickup travel remains unloaded
travel. Distance is a traction-energy proxy under unlimited endurance.
No impulse penalties are charged.

The nominal baseline \(B_j\) comprises expected service, handling and
uninterrupted travel. Synthetic deadlines are \(d_j=a_j+\alpha_jB_j\).
The configured empty distance is included with no dispatch or inflation.
At an exogenous shock use
\[
d_{\mathrm{new}}=\min(d_{\mathrm{old}}, t_s+\alpha_{\mathrm{rush}}B_{\mathrm{remaining}})
\]
or clip to an explicit absolute replacement. An unavailable target and an
eligible no-change shock each log their outcomes. An authorized update
goes through the information transport. Authority changes at revision;
recipient state changes at delivery.

For Erlang shape \(k\), rate \(\lambda\), and elapsed activity \(a\),
the mean residual is
\[
\frac{\sum_{n=0}^{k-1}(k-n)(\lambda a)^n/n!}
     {\lambda\sum_{n=0}^{k-1}(\lambda a)^n/n!}.
\]
Condition the phase-count Poisson process on \(N(a)<k\). Scale the terms
at the largest retained term. A stale observation uses its conditional
residual minus its age, floored at zero. This point approximation avoids
assuming the report confirms that the service is still active. No sampled
finish time is used. Queue workload uses observed preceding operations and
active residual. Future queue allowances are explicit inputs.

Nominal transport time is
\[
\theta_{\mathrm{dispatch}}+
\frac{\bar D_{\mathrm{empty}}+\kappa_{\mathrm{tr}}D_G}{v_{\mathrm{nom}}}
+\mu_{\mathrm{pick}}+\mu_{\mathrm{drop}}.
\]
Assigned requests use explicit remaining empty travel in place of dispatch
and repositioning. Pickup and drop-off use observed residuals. Loaded
requests include remaining loaded travel and drop-off. Completion contributes
zero. The shock estimate keeps full nominal loaded distance without a
trusted progress estimate. Distances come from the directed graph cache;
unreachable destinations are explicit errors.

Realized marginal cost uses \(t,d_j(t)\). Anticipatory priority evaluates the
same curve at \(\widehat C=t+\widehat R\) and observed deadline
\(d_{\mathrm{obs}}\), with slack \(\widehat S=d_{\mathrm{obs}}-\widehat C\).
This is a nonlinear point approximation, not an expected cost. Use the
parent job's observed parameters for a request. Priority cannot mutate a
deadline.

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
fixtures assert readiness externally. Strict overdue status is
\(t>d_j(t)\). Settlement at a strictly later epoch confirms that the
boundary was crossed while unfinished and records the effective boundary
and the confirmation timestamp. Completion exactly at \(d_j\) is on time.
The running cost curve at equality is unchanged. An already-past revised
deadline can be confirmed at the shock, with effective time no earlier
than that revision. No epsilon-time or periodic event is introduced.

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
