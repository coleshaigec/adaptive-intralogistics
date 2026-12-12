# Common planning and deterministic forecast

P3.2 supplies common offline routing, greedy task allocation, reassignment
comparison and deterministic schedule evaluation. P3.3 orchestration remains
a separate package. Its approved starting configuration is a 60 s routine
interval, 120 s detailed horizon and 10 s minimum interval between joint
optimizations, with exceptional event opportunities. The approved candidate
family retains the incumbent, substitutes one legal individual route per
candidate, and can include a Smith-inspired sequencing candidate. P3.2
does not construct a routine optimization loop or a Smith ordering policy.

## Offline catalogue

Let $G_0=(V,E)$ be the directed robot facility graph with weight
$w(u,v)=L_{uv}>0$ equal to the accepted geometric edge length.
$G_1$ deletes every edge in the accepted narrow-passage edge set and $G_2$
deletes every edge in the accepted exposed edge set. A whole routing edge is
removed when it contains an excluded movement. For instance, both narrow
directions also occur in the exposure set. This is a route-generation
restriction and makes no change to the authority or geometry of P3.1b.

In each variant, in lexicographic vertex order, initialize diagonal
$D^{(0)}_{ii}=0$, available directed arcs $D^{(0)}_{ij}=L_{ij}$, and other
entries $+\infty$. The implemented recurrence is

$$D^{(k)}_{ij}=\min\{D^{(k-1)}_{ij},D^{(k-1)}_{ik}+D^{(k-1)}_{kj}\}.$$

A strict representable improvement copies the first hop toward $k$.
Exact ties retain the original route, which is deterministic under sorted
vertices and edges. There is no approximate tie threshold. For each reachable
ordered pair, repeatedly follow the successor for the target and recover
the original edges. Positive edge lengths make cycles in shortest routes
unnecessary. Reconstruction also explicitly rejects a cyclic result.
A zero-length self route has a node and no edge. Unreachable distances
are infinite and route queries return an absent route.

Identical edge sequences are interned across variants **within each ordered
pair**. Stable integer ID allocation iterates sorted source, destination and
variant in that order. A variant bitmask records provenance. The compact NPZ
contains source/destination/variant route indices, route offsets, flattened
edge indices, cumulative lengths, provenance, catalogue schema version,
variant conventions and the accepted deterministic facility fingerprint. The
fingerprint is checked against the selected facility on load. Schema and
array shape/offset/index checks are explicit. Artifact generation is
exclusive-create. Its schema version is independent of the facility version.
Records returned by a route query are immutable and can be shared by
reference for all candidate evaluations.

Per-edge encounter metadata is computed once from accepted passage,
crossing and infrastructure labels and indexed by edge identifier.
Route lookup materializes ordered entries and clearance offsets from
packed path lengths and those shared labels. Crossing delays may refer
to a common crossing name across directions. Catalogue entries identify
physical routing edge endpoints. They do not assert that a multi-edge
protected commitment clears at its first checkpoint. The caller includes
the further accepted continuation when representing a protected span or
its precedence constraint. The catalogue currently materializes a route
on request rather than retaining every Python route object in memory.

Construction uses $O(3|V|^3+P)$ time and dense $O(|V|^2)$ working matrices,
where $P$ is total reconstructed path length. Stored offsets, route indices
and packed path data take $O(|V|^2+P)$ space. Distance lookup is constant time
and a route query takes time linear in the returned path length. Simulation
and planning lookups perform no shortest-path search. The production
distance dependency accepts the same distance interface, so a caller
can reuse the catalogue instead of constructing a second distance matrix.

For an interior origin $s$ metres along $e=(u,v)$, the next legally revisable
vertex is $v$ and the residual distance is $L_e-s+D_i(v,d)$. If a protected
prefix continues farther, supply its next revisable vertex, residual
length and duration explicitly. A motion substitution replaces only the
route beginning at that vertex. The shared prefix and destination remain
intact. The caller supplies the duration of an interior prefix separately
when it uses the time forecast; the interior constructor alone computes
distance only.

## Common allocation and reassignment

For each available observed request $a$, with parent $j$, the accepted
P2.4 projection is $\widehat C_j=t+\widehat R_j$ and priority is
$h_j+w_j 1_{\{\widehat C_j\ge d_j\}}\min(e^{\beta(\widehat C_j-d_j)},M)$.
Sort request IDs by decreasing priority and then increasing request ID.
For the next request, minimize the lexicographic pair
$(D_0(r,\operatorname{pickup}(a)),\operatorname{id}(r))$ over observed
eligible idle unassigned robots. Submit one proposal via the binding
authority. Only an accepted proposal consumes the candidate robot. A stale
rejection leaves the material and ownership transitions to the authority
and the rule proceeds to the next request. The production FIFO entry point
selects the smallest (ready timestamp, job ID) among currently eligible
operations. Existing explicit service actions remain available for accepted
scripted fixtures and service remains non-preemptive.

For reassignment, require the observed robot to own $a$ before pickup and
$b$ to be observed available. For order $(a,b)$, the first drop-off is
$t+p+(D_0(v,p_a)+D_0(p_a,d_a))/v_r+\mu_p+\mu_d$ with protected remaining
duration $p$ to revisable vertex $v$. Add travel from $d_a$ via $p_b$ to
$d_b$ and expected handling for the second drop-off. Add each job's
downstream estimate once, after its drop-off. Compare the reversed order
using the same equations. The remaining prefix distance enters both
orders. Historical executed distance is not an input. Same-parent requests
are excluded explicitly because the simple sequential counterfactual does
not represent within-job operation precedence. Unreachable orders produce
a structured exclusion.

For distinct parents compare $B=J_{\rm retain}-J_{\rm switch}$ and
recommend only if $B>\theta_{\rm switch}$ with a nonnegative threshold.
The rule assumes the same robot eventually serves both obligations; it
does not forecast allocation responses from other robots. A recommendation
is separate from any atomic authoritative change of request ownership.

## Information and schedule

The forecast is a pure consumer of detached, caller-authorized records.
The DES retains physical ground truth, commitments, active sampled durations
and production events. The accepted P3.1b planner port and information
transport provide authorized own/sensed or delivered snapshots. An
integration caller maps those into observed obligations with observation
timestamps, released requests, lifecycle eligibility, estimated origins, holds
and route references. The common functions cannot look up a hidden request,
read the event calendar or advance physical randomness. They do not infer
a current pose from stale telemetry. Caller-supplied fixed intervals,
downstream mean durations and starts are estimates unless independently
confirmed. A caller may use the accepted P2.4 conditional residual service
or nominal estimates and must omit or mark unavailable inputs rather than
read private draws. There is no automatic universal view builder.

A route compilation creates start variables for the protected prefix,
each remaining route edge and a terminal handling task. It puts a fixed
start on the prefix and an earliest initiation bound on the flexible tasks.
Nominal edge duration is length/speed with a single explicitly provided
pedestrian allowance for its crossing encounter, when the free-flow entry is
within $H$. Each sequential constraint is $T_{k+1}\ge T_k+\delta_k$.
A caller can provide additional stage or following-separation constraints and
fixed protected physical occupancy. For example exclusive resource order
$A\prec B$ is $T_B\ge T_A+\delta_A$. If $A$ spans several stages, use its
actual forecast clearance stage on the left. Access order is a candidate
input, without authority over real reservations.

For each DAG node in stable topological order, propagate
$T_v=\max(b_v,\max_{u\to v}(T_u+\delta_{uv}))$. A fixed start is
accepted only if at least as late as the required bound. A ready heap selects
deterministically between independent tasks. Cycles are rejected, including
zero-lag cycles; there is no iterative repair or implicit cycle ordering.
This pass is the exact earliest schedule **of its fixed DAG constraints**.
It is not the exact earliest schedule of the physical problem.

The optional protected conflict index precomputes pairwise segment
distances for accepted crossings, protected accesses, narrow approaches
and junction geometry. Two uses with overlapping half-open intervals in the
detailed horizon and conflicting sweeps produce blocked status unless
the supplied precedence produces a separation. Optional resource
capacity declarations check simultaneous modeled occupancy with clearance
processed before entry at equality. This catches declared dock and buffer
capacity violations, without inferring future abstract parking occupancy.
Ordinary primary and bypass segments are not modeled as exclusive.
The straight-edge following primitive advances a follower at nominal speed
up to a first boundary, then holds it. For initial spacing $d$ and speeds
$v_f>v_l$, the stop epoch relative to segment start is
$\min(H,(d-D_{RR})/(v_f-v_l))$; otherwise advance through $H$. This is a
conservative no-resumption estimate for that fixed interaction. Conversion of
all observed arbitrary longitudinal movements into a complete set of joint
following constraints is not implemented. Candidate integrations needing
them must supply the applicable bounds explicitly.

The physical horizon clips detailed resource checks. Free-flow travel
and a caller-supplied terminal tail continue past $H$. Forecast crossing
delays are assigned from free-flow stage offsets, so a delayed encounter
shifted across the horizon is not reclassified; explicit access-order
constraints may remain conservative beyond $H$. A blocked result has no
finite reported objective and does not imply zero future cost. Invalid
structure, infeasible precedence, blockage and numerical error have
separate statuses. There is no penalty constant or mutation of the incumbent.

The DAG pass costs $O((N+A)\log N)$ including deterministic ready ordering,
where $N$ counts tasks and $A$ counts imposed constraints. Protected overlap
validation is worst-case quadratic in detailed resource uses. Capacity
verification sorts its interval endpoints and requires linear working space
in the declarations. Offline conflict construction is quadratic in facility
edge count in the worst case. Forecast results are returned without retention
of prior candidates by the evaluator.

## Observed crossing delay and economics

For a completed and authorized crossing encounter in phase $\sigma$, include
the observed pedestrian-induced wait $w$ even when zero. The finite
configured table accumulates $(n_{c\sigma},S_{c\sigma})\leftarrow
(n_{c\sigma}+1,S_{c\sigma}+w)$. Use $S_{c\sigma}/n_{c\sigma}$ when positive
count and the configured nominal initialization otherwise. Callers distinguish
the P3.1b pedestrian stop reason from contention or deliberate waiting.
This is an attribution proxy based on stop reasons. The accumulator does not
subscribe automatically to all robots or retrieve any hidden or past history.
Its memory is bounded by known crossing/phase keys. There is no robust
reachability predictor, stochastic rollout or hidden-regime forecast.

For predicted completion $C_j\ge t$ and fixed observed deadline $d_j$,

$$F_j(t,C_j)=h_j(C_j-t)+\Phi_j((C_j-d_j)^+)-\Phi_j((t-d_j)^+).$$

Use the existing stable `Economics.lateness_between` implementation of the
capped exponential. Its cap time is $\log(M)/\beta$, with constant marginal
lateness $w_jM$ beyond the cap. Completions use the latest specified terminal
constraint for each parent. Distinct tails must describe distinct unfinished
work; do not include transport in a tail already represented in the route.
Adding a duplicate identical parent constraint does not alter its cost.
The fleet objective is $\sum_j F_j(t,C_j)+\eta\sum_r \widehat D_r$;
every future meter contributes regardless of load. A delay propagated to an
unchanged route can therefore affect its parent cost. No fixed term is
cancelled from candidate comparisons. Finished and unreleased obligations
are outside the supply of this deterministic point forecast.

This is an undiscounted deterministic lookahead surrogate for the frozen
discounted SMDP. Generally $F_j(t,\mathbb E[C_j])\ne\mathbb E[F_j(t,C_j)]$.
The capped nonlinear function is evaluated exactly at a point prediction
within floating-point precision. That does not recover stochastic Bellman
costs or stochastic optimal decisions. The route set is static and restricted.
Future service, travel, contention and crossing delays are simplified.
Neither operational feasibility of every forecast nor general liveness is
guaranteed.

# P3.2b integrated realization

This section supersedes the detached forecast-integration description above
where the capabilities now differ. The earlier P3.2a algorithms and formulas
remain available and retain their original meanings.

## Permitted reports and the approximate state

Let $\mathcal I_i(t)$ be the authorized information received by planner $i$
by time $t$. A local P3.1b port offers a current own execution report and
the existing local sensing interface. A central port offers its own issued
tentative routes and the observations delivered by its configured channels.
It cannot request an instantaneous own-robot or fleet physical report.
An ERP observation can be delivered immediately at the same authoritative
epoch through the accepted ideal-latency channel. Physical robot and
transport observations may be carried on delayed channels. The integration
does not configure publication schedules or bypass the information transport.
The caller must use channels with the authorized latency and payloads.
A trusted publication endpoint may construct plain-data execution reports
and ERP reports without reading private records. An ERP snapshot gives
job economics, route obligations, expected remaining processing and
conditional service information. It omits sampled end times, live robot
assignment identities, and physical pickup/drop-off states. Publishing a
complete ERP snapshot after a physical transport completion on an ideal
channel would reveal that completion. Trusted integration must send that
update via the permitted delayed channel; the current package does not
enforce stage-specific publication schedules itself.

For each configured source and stream, select the latest delivered report.
For duplicate entities select the latest generation epoch, preferring the
local current own report at equality. The planner's own issued route may
overlay a previously delivered intention if that robot also has a permitted
pose report. A route lacking observations does not imply a current pose or
an available commitment. Delayed physical coordinates are held at the
reported position and marked estimated; they are never extrapolated from
future events. The stage, pose and remaining span are observations at
their generation epoch. Noncontiguous or inconsistent spans, out-of-range
coordinates, unreachable destinations, and stopped protected movements
without a supplied departure model yield structured unavailable status.
Explicitly missing configured streams also yield unavailable status. Streams
outside the configured information context are never filled from truth.

The observed quantities are robot identity, position, velocity, assignment,
load, tentative route, current edge and longitudinal coordinate, along
with any reported commitment target, occupied edges and continuation.
Nonphysical buffer members may yield logical occupancy observations
without fabricated poses. Robot report velocity is projected onto the
approved edge direction and its transverse residual is checked. Job reports
are transformed into observed parent economics and eligible requests. The
local robot's physical handling stage rules out pre-pickup reassignment
during pickup and drop-off. Active observed production service uses the
accepted conditional Erlang residual. For a stale service report $s<t$,
use $\max(0,\widehat R(s)-(t-s))$ plus explicitly subsequent work. Physical
handling without a timed observation uses nominal service means; future
work is represented by the explicit downstream estimate.

An ordinary routing anchor at a vertex uses that vertex. On an edge, the
protected movement and authorized continuation remain fixed, then the
nominal continuation extends forward to the next existing routing vertex
if the observed authorized movement stops at an interior position. The
compiler does not create a new graph vertex. A committed prefix proposal
specifies its distance and nominal duration. A tentative suffix matching
a catalogue route remains the incumbent. An observed suffix outside the
catalogue returns unavailable instead of silently replacing a known route.
Other routes attach at the next revisable vertex and terminate at the
known destination. Assigned unloaded robots forecast the route to pickup
then expected pickup, loaded travel and drop-off. Loaded robots forecast
the route to drop-off then expected drop-off. Both add subsequent
production work. If a job lacks a robot trajectory it retains the ERP
nominal continuation. The forecast is approximate, especially if delayed
observations do not establish that a physical service still remains active.

## Longitudinal and protected resource compilation

For each reported ordinary directed edge, sort robots by descending
$s_r$ and stable ID. Compare each trailing robot to its nearest leader.
A stopped or waiting robot has speed zero. A moving kinematic prediction
follows the reported speed until the authorized target or terminal edge
coordinate, clipped to $H$. For the common moving interval, if
$c=v_f-v_l>0$, use

$$\tau=\min\left(H_{\rm overlap},
\frac{s_l-s_f-D_{RR}}{c}\right),\qquad
s_f(\tau)=s_f+v_f\tau.$$

If the leader stops before the follower's horizon, apply the same formula
to the remaining interval with leader speed zero. A newly constrained
follower's capped motion becomes the next robot's leader. An initial
spacing less than $D_{RR}$ signals inconsistent input. A boundary reached
before the intended movement stops the follower; the forecast returns
blocked, exposes the stop coordinate and assigns no economic objective.
It does not assume unobserved resumption. This conservative no-resumption
model covers initially observed same-edge interactions. It does not
project detailed future same-edge merge, octant or turning dynamics,
nor establish following constraints for arbitrary future entries.
Compatible robots on the same edge can move concurrently.

The observed protected prefix is a fixed task. Its reported occupied
geometry remains one span until nominal clearance of the entire remaining
commitment. Every planned accepted checkpoint traversal uses one grouped
span from the first requested member to the immediate departure edge.
A narrow span includes the next accepted edge with a clearance point
outside the passage polygon by more than one robot radius. Its reservation
is forecast as a single half-open interval. Given a span $a$ with first
task $f_a$ and last task $\ell_a$, its interval is
$[T_{f_a},T_{\ell_a}+\delta_{\ell_a})$. For a conflict ordered $a$ before
$b$, insert $T_{f_b}\ge T_{\ell_a}+\delta_{\ell_a}$. Active protected
prefixes take precedence over conflicting flexible spans. Two overlapping
fixed or unordered conflicting spans are reported blocked. Timing and
economic costs are recomputed for each plan. No forecast releases a real
resource or updates the event calendar.

Other sweep spans use routing edge geometry, so two ordinary edges lack
exclusive conflict merely because their edge IDs coincide. An ordinary
edge can conflict with a protected sweep. Some geometric forecasts use
the entire current edge for an interior ordinary prefix, which is a
conservative resource footprint. The current input verifies known
buffer occupancy against static capacity. It does not infer future logical
buffer admissions or departure times from external connector routes.
For accepted capacity-one docks, same-dock uses conflict and the span
extends from its final access edge through the terminal expected handling
task. When service starts at the dock, the interval begins with the
terminal task. The allocated handling duration is removed from the job
tail, so it is charged once. The end marks nominal service clearance and
does not assert a physical departure after handling. Declared interval
capacity constraints remain available in the P3.2a lower-level evaluator.

## Bounded geometric reuse

Given two robot routes, the independent reference scans their ordered edge
pairs and tests membership in the symmetric precomputed incompatibility
relation. The optimized method maps a left edge to its incompatible right
edges, then maps those to ordered locations on the right. This preserves
the exact reference order and pair set. An incumbent preparation stores
each pair's geometric result once, keyed by both immutable edge sequences
and robot IDs. Reusing a fixed pair requires both sequences to remain
equal. Under a single-robot substitution at most $N-1$ robot pairs are
rebuilt. The integrated span cache extends this to the edge-to-span index;
it reuses already compiled spans for unchanged routes. The cache belongs
to one observation object and one static conflict definition and is
discarded with that planning batch. No starts, waits, costs, or forecasts
are cached across candidates.

The reference worst case is $O(KN^2\bar L^2)$ pair checks for $K$ candidates.
The optimized constructor pays the incumbent pair cost once and processes
$O(KN)$ changed-robot pairs plus output traversal. An indexed pair comparison
touches route edges and their statically possible conflicting neighbors
rather than every edge cross-product. As conflicts may be dense, output
size can still grow quadratically. Temporal scheduling remains the
candidate-specific topological pass described above. The end-to-end
sequence is authorized reports → approximate state → immutable route and
prefix references → geometric and following forecast constraints →
schedule → parent completion and future distance → exact nonlinear
holding, lateness and distance cost. Crossing sample means enter eligible
route legs once. The detailed applicability and terminal approximation
remain those defined above.

Measurements, explicit forecast examples and limitations appear in
[P3.2b review](../p3.2b.md). Capacity reporting, controlled fixture order,
information cadence, indefinite blockage and no-resumption approximations
do not provide a general liveness or optimality guarantee.

## Detailed loaded continuation in P3.3b

The centralized projection enables `two_leg` for currently observed
pre-pickup assignments. A detached motion references two immutable
routes, with the loaded route looked up from the observed pickup to the
observed drop-off. The candidate family substitutes the current route
only and retains its nominal loaded route. A later planning epoch can
vary the loaded route once it becomes the current route.

The common scheduler compiles the sequence

$$ P\to(U_1,\ldots,U_k)\to S_{\mathrm{pick}}\to(L_1,\ldots,L_m)\to S_{\mathrm{drop}}. $$

For sequential tasks $i,j$, it imposes $T_j\ge T_i+\tau_i$.
Travel uses $\tau_i=\ell_i/v$ plus a historical pedestrian delay at an
applicable encounter whose nominal start is inside $H$. Pickup and
drop-off durations are the available means. The two legs use separate
task keys, so a directed edge shared by the two legs contributes
twice as executed future travel should. Both legs compile the same
geometric intersection, crossing and narrow-passage spans. Dock
capacity-one spans cover approach plus handling and, for pickup, the
first downstream departure span. Predicted conflicts are assessed
within the detailed horizon; continuation retains the full scheduled
distance, plus any remaining production work, beyond that horizon.
Only the final drop-off task anchors the parent completion, followed by
the nominal downstream production estimate. The old nominal loaded
distance and time terms are removed on this path.

This is an approximate deterministic forecast. Existing longitudinal
prediction uses currently reported shared-edge occupants; it does not
infer every future merge on the loaded leg. The forecast does not
schedule logical buffer transitions. Main detailed forecasts resume
when an external pose is delivered; an observed parked robot can be
considered for allocation from its nominal exit portal. Dock approach
constraints approximate physical waiting and clearance and do not
forecast the common admission rule's exact upstream stopping state.
Smith execution support does not turn a future, phase-qualified loaded
span into a binding current approach hold.
