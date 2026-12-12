# Common robot execution

P3.1 implements a single authoritative execution arbiter in the DES. The arbiter decides physical admissibility. Economic assignment, route choice and switching remain separate. The facility geometry, pedestrian stochastic model and economic running-cost function use the accepted specifications.

## Authoritative state and interfaces

`Fleet(engine, graph, control)` attaches before dispatch. `enlist(robot)` registers a stationary external or parked robot already registered in the DES. `assign(robot, request)`, `reassign(request, robot)` and `release_assignment(request)` delegate to authoritative production. A pre-pickup transfer removes the old assignment and registers the new one within the same transition. It leaves both trajectories and their occupancy alone. Production rejects transfers during pickup, while loaded and during drop-off. Handling remains non-preemptive.

`tentative(robot, edges)` validates directed connectivity and stores a route. `submit(robot, Movement(edge, distance=None))` requests a single immediate directed movement. An omitted distance requests the remaining edge. Planned route edits do not alter active motion. `status(robot)` reports current authoritative pose, velocity, projected longitudinal position, active commitment, local reservation identifiers, blocking epoch, assignment, parent job and load status. `sense(robot)` returns immutable contemporaneous observations. Production operations provide pickup and drop-off service. The existing buffer API retains logical capacity and emergence state.

Trusted composition calls `planner_port(recipient, robot=None, request_streams=())`. The port exposes `capture()` for delivered information, `requests()` for immediate ERP request IDs at central and previously delivered or own request IDs locally, and `assign(request, robot, reassign=False)` for authorized proposals. A local port can propose only its own assignment to an ID it knows. Cross-robot transfer requires central authority and remains pre-pickup only. The local port's `own_state()`, `local_pedestrians()` and `own_notices()` provide only the robot's own execution state and current locally sensed pedestrians. Notices store the latest occurrence by category and include admission, denial, resource change, stop, resume, actual clearance and handling completion. Ordinary central observations come through the configured information transport. No new publication schedule is assumed. `tentative(robot, edges)`, `submit(robot, movement)` and `cancel(robot)` are bounded commands. Cancel clears only queued or blocked requests. The port exposes neither an engine operation nor future event, hidden draw or undelivered message. Python-private attributes are an API boundary within a replication. They are not an isolation sandbox for untrusted code.

## Kinematics and local sensing

On edge $e=(u,v)$, let $L=\lVert q_v-q_u\rVert$ and $\hat d=(q_v-q_u)/L$. For an external robot on this edge,

$$q(t)=q_u+s(t)\hat d,\qquad \dot s(t)\in\{v_{\rm nom},0\}.$$

The DES installs piecewise-linear trajectories. Stops keep the realized position obtained from the preceding trajectory. Endpoint arrival checks the authorized target with a $10^{-9}\,\mathrm m$ tolerance. Trajectory retirement drives distance and loaded/unloaded accounting. Clearances use actual arrival with the authoritative trajectory generation. A replacement trajectory invalidates its old predicted finish. Safety uses instantaneous braking.

The closed sensing disk includes centers satisfying $\lVert q_o-q_r\rVert\le R_s$. A snapshot includes current center, velocity, identity and radius. It gives no access to unprocessed pedestrian events. The DES computes range-entry and range-exit roots over current valid segments using

$$\lVert \Delta q+\Delta v h\rVert^2-R_s^2=0.$$

Root intervals clipped to the current segment are computed analytically. Future observations remain unavailable until the physical state reaches the sensed range. Segment replacement recomputes affected predictions. Control events carry a robot and token, and obsolete entries are rejected before clock advancement. Close or crossing encounters use P1.2 minimum separation and first contact on the common realized prediction domain, with radius

$$D_{\rm safe}=r_r+r_o+\epsilon_s.$$

A robot stops before entry into the open region $\lVert\Delta q\rVert<D_{\rm safe}$. Contact with the protective boundary while the radial derivative is nonnegative allows motion if the local check finds no approaching encounter. Sustained equality at the boundary is permitted. A spatial comparison uses $10^{-9}\,\mathrm m$ to resolve roundoff when classifying a nonclosing pair. The independent physical diagnostic thresholds remain the accepted facility thresholds.

## Commitment and reservations

The arbiter stores at most one commitment per robot. It captures its authoritative start epoch and path, target, token and resource class. Ordinary primary and bypass edges allow concurrent longitudinal occupancy. The geometry check permits an interior stopping point and rejects turns from an interior point onto a different edge. Projecting the authoritative position onto the directed line yields longitudinal position without integrating a second coordinate.

Junction, turn and protected access movements use finite swept centerline segments as reservation geometry. A protected movement conflicts with another active envelope when centerline distance is below $2r_r+\epsilon_s$. It checks the requested sweep and terminal clearance against other currently installed robot paths. Full path separation for protected segments is conservative because it can reject overlapping sweeps traversed at different times. Disjoint sweeps can proceed concurrently. The interval ends at the authorized endpoint. No other edge in the tentative route is acquired. Docks use the protected endpoint occupancy check and the production handling precondition, while the accepted buffer subsystem owns logical capacity. The narrow passage uses a single owner across its constituent edges. Facility-backed release requires a completed authorized movement with the robot disk outside the passage polygon. Interrupted commitments retain their envelope and passage ownership. For each accepted crossing traversal, a full request on its approach or exposed leg includes the remaining legs up to its immediate departure vertex. The same commitment and swept resource survive intermediate checkpoints. An ordinary prefix ending strictly before the checkpoint retains ordinary occupancy. The resource is kept through actual clearance, including across a safety stop. The accepted bidirectional narrow passage requires a caller-supplied outgoing edge on the tentative route that clears the passage polygon by more than the body radius; the arbiter acquires that connector with the traversal. Missing or incompatible clearance is a correctable request rejection. The existing abstract buffer operations own parking capacity. Entry requires a robot clear of an active commitment at the portal; emergence checks both current separation and reserved sweeps. External access edges use the common protected movement logic. Internal parking geometry is still abstract.

Requests in one arbitration batch are sorted by original request time and robot identity. A rejected request does not enter the commitment registry. A relevant availability change can put a previously denied request back into batch arbitration using its original timestamp. Identical retries while blocked are coalesced. The kernel's phase order remains safety 0, physical completion 10, exogenous physical changes 20, resource handling 30, information delivery 40 and dispatch 50. When a newly caused same-time event's normal phase has passed, its dispatch is clamped to the current phase and retains deterministic sequence ordering. No callback rewinds the authoritative event clock.

## Pedestrian crossing control

P3.1b supersedes the P3.1 worst-case full-traversal certificate. P3.1 required the distance from every sensed pedestrian and every potential spawn origin to the expanded swept segment to exceed $v_{p,\max}(\tau_{\rm clear}+\epsilon_t)$, with a sensing radius large enough to cover that entire envelope. P3.1b applies no full-traversal sensing constraint and does not query inactive origins or hidden pedestrian event epochs. Compatibility fields for the old temporal margin and physical maximum speed remain on `Control`, but the temporal margin no longer drives admission. The sensing check requires $R_s>\max(D_{RR},D_{RP})$ under instantaneous, closed-disk sensing.

For a currently observed center $q_p$ and velocity $v_p$, a robot at $q_r$ proposes forward velocity $v_r$ for one authorized straight kinematic leg of duration $H$. The controller uses

$$r=q_p-q_r,\qquad u=v_p-v_r,\qquad g(h)=\lVert r+hu\rVert^2-D_{RP}^2,\quad 0\le h\le H.$$

The accepted P1.2 minimum-separation and first-contact calculations select the first boundary leading into a strict violation. An initial strictly closing boundary stops motion immediately. A future boundary allows only the preceding safe portion to execute uninterrupted. A nominally tangent encounter or equal nonclosing protective spacing does not force a stop. The $10^{-9}\,\mathrm m$ spatial comparison deals with exact-boundary roundoff. The forecast horizon is capped by the commanded leg and by retesting at earlier actual trajectory changes and analytical sensing boundaries. The safety query constructs the pedestrian prediction from its observed position and velocity only. An internal infrastructure predictor uses authoritative segment validity to place sensing events, while the controller still obtains only current observations at those events.

At a stop, authoritative position, load, assignment and the reserved sweep remain intact. While pedestrian-stopped, the controller tests the *proposed* continuation for predicted conflict over the remaining leg before restarting. For a putative restart after delay $s$, the condition is equivalent to testing whether $r+s v_p$ is within $D_{RP}$ of the finite segment $[0,-Hu]$. The analytical capsule-exit root places a reconsideration event when the current observed motion supports one. The numerical wake root uses an expanded radius by $10^{-9}\,\mathrm m$ and the next representable time so that the retry is on the separating side. Admission and continuation still use the original protective threshold. A new activation or a change in observed velocity invalidates the previous prediction. A stationary obstacle can wait without periodic polling. Robot-following resumption retains actual robot change and stationary-disk events.

An exogenous pedestrian can reach a stopped robot. Braking neither changes pedestrian motion nor establishes an escape trajectory. A robot interrupted inside a crossing can continue to hold its occupied resource, and other swept movements still conflict with that reserved path. Results establish modeled resource consistency and the fixture outcomes under instantaneous sensing and braking. They do not establish unconditional pedestrian avoidance, robust recursive feasibility, or productive liveness.

The independent monitor retains the accepted P2.1c geometric contact thresholds and schemas. Each episode counts whether a stationary and/or moving robot participated. The flags can overlap for an episode, and an optional execution row records `stationary`, `moving` or `mixed`. These thresholds include the accepted separation margins and should not be interpreted as literal body overlap. If forward contact exists, endpoint contact fails and time reversal loses a floating-point root, bounded bisection brackets the exit after the minimum of the convex squared-separation function. The forward episode remains recorded with the existing point predicate and threshold. The differential root regression reproduces the observed numerical case. The general numerical stress obligation remains open.

## Operational progress and performance

For a blocked motion, the wait-for graph holds a directed dependency on every reported robot blocker. Resource changes and blocked-request replacement update the affected dependencies. Reachability-based cycle detection records a persistent cycle once the configured threshold has elapsed, provided the cycle remains current. Geometrically admissible progress can replace a request even when its robot belongs to a cycle. Admission rejects acquisitions already incompatible with an occupied or reserved footprint. There is no prospective cycle-safety theorem or separate hypothetical-allocation algorithm. A cycle remains a nonfatal outcome, including at the experiment horizon. Persistent blockage timestamps, retry suppression, completed clearance counters and optional execution rows provide review evidence. The system records each sustained horizon blockage passing the configured persistent-wait threshold and flags the first coalesced repeated request since progress. These are indicators of possible starvation and livelock, without conclusions about service fairness or moving nonproductive loops.

The calendar stores bounded current predictions and commitment identities plus obsolete heap entries. Selective robot-control compaction is triggered by obsolete prediction counts, with threshold $64+2N_r$. Fleet work is driven by physical changes and predicted boundaries. There are no time steps. The current-range implementation still scans external agents and a physical segment update can induce repeated scans across the fleet. Cycle detection searches the current dependency graph from the blocked robots. These costs and the compaction threshold need profiling beyond eight robots. Per-robot current status and accumulated counters replace historical state. `execution.parquet` version 1 stores incremental rows with seconds timestamp, outcome string, nullable robot and commitment IDs, nullable edge ID and nullable reason. The existing writer finalizes it under the same completion protocol as other enabled tables.

## Future decision problem

Assignment actions have unique ownership and stop being reversible when pickup starts. Tentative route revision affects only future proposals. An admitted physical action may be stopped by the common safety kernel, and a denied action may wait while other DES processes continue. Useful future decision epochs include observed assignment or completion notifications, movement clearance, a blockage notification and subsequent resource availability. These restrictions apply to all coordination architectures. The future SMDP and policy-visible notification semantics are open. Perfect sensing, exact physical bounds, instantaneous stopping, current sweep granularity and lack of arbitrary external physical interference are modeling assumptions. Neither universal liveness, recursive feasibility, unconditional pedestrian collision avoidance nor industrial safety follows from the fixtures.

## Dock egress and common parking execution in P3.3b

The common fleet indexes every dock vertex's directly outgoing
centreline segments. For an incoming request the index retains only
docks for which the final position of the relevant edge could lie
within protective distance of a departure segment. At admission the
fleet uses the final point of the actual protected span, including any
accepted continuation. A robot counts as an occupant if its
contemporaneous physical position equals the dock vertex within the
existing $10^{-9}\,\mathrm{m}$ tolerance or its active commitment
terminates at that vertex. The rule uses the first applicable departure
edge in the occupant's current route. When there is no applicable
route, it considers every directly outgoing dock segment.

Let $q$ denote the proposed stopping point, $E_b$ the chosen set of
departure centrelines and $\epsilon_s$ the common protective margin.
Reject the approach if

$$\min_{\ell\in E_b}\operatorname{dist}(q,\ell) < 2r+\epsilon_s.$$

This compares centre geometry using the two robot radii once. The
route from a dock is exempt from guarding that same dock's egress.
Ordinary safety and swept-motion checks remain in force. Dock deferrals
return the occupant as a blocker even if the exclusive-owner ledger is
empty. Existing dependency notifications cause retries at actual
commitment clearance. The first request remains registered at its
current upstream position. Compatible approaches and ordinary shared
segments acquire no new exclusive ownership.

This local rule prevents the observed incoming east-side stop while
Receiving dock 2 remains occupied. It does not create new waiting bays,
relocate a robot that is already stopped, or guarantee that the
upstream routing checkpoint admits deliberate waiting. In particular,
many actual junction/checkpoint vertices have the deliberate-wait flag
disabled. This implementation can defer a request at such a checkpoint
and still lacks general legal upstream placement. Two approach robots
may obstruct each other elsewhere. No new recovery rule is applied.

### Park, activate, serve and vacate

The shared `Parking` mechanism uses the existing logical DES service
and membership state. Start from the sorted buffer list and allocate
one slot per buffer per layer in that order. Compute the entire
placement before registration. Insufficient capacity raises a
configuration error. Registration consumes a logical slot at time zero
and creates no physical body, service delay or motion expenditure.

Let $U_b$ be the DES count of parked, exiting and entering robots and
$A_b$ the number of provisional approach claims. A new claim requires
$U_b+A_b<C_b$; the selected pair is the lexicographic minimum of
$(D(v,b_{\mathrm{in}}),b)$ over reachable buffers satisfying this
constraint, where $v$ is the current legally revisable vertex.
Claims are authoritative within the common parking mechanism and
remain reserved while travelling. On entry admission the DES replaces
the approach claim with its own entry slot. Entry starts at the
recorded entrance vertex, retains a stationary footprint during
handling, and removes that footprint on completion. An assigned
parked robot requests exit and retains its logical slot until physical
emergence at the recorded exit vertex. Exit congestion defers
emergence under the existing portal checks. A detected, cleared portal
can request the strictly later representable retry required by the DES.

Accepted production assignments supersede parking intent where the
current lifecycle permits. An executing commitment stays protected.
An already queued entry request is allowed to reach DES admission
before subsequent activation. A full parking pool leaves the robot
in its current physical state. No new capacity or travel charge is
created. The standard executed-distance integrator prices parking
motion at the same $\eta$; a retirement-side diagnostic counts its
distance separately.

No approved numerical buffer-service parameters were found in the
facility model. The integration fixture explicitly supplies shape 2
and rate $2\,\mathrm{s}^{-1}$ for both entry and exit. Samples use the
named independent parking stream keyed by robot, action kind and
per-action draw ordinal. These numbers are not nominal scientific
calibration. The centralized bridge invokes the shared mechanism after
its normal observed allocation opportunity and on actual buffer or
commitment events. A parked robot's observed buffer exit is the
allocation distance anchor; it is not a physical observation of a
robot at that portal.
