# Schedule-driven finite-population pedestrian dynamics

## Nominal synthetic experimental configuration

The researcher accepted P2.3b and froze the existing configuration below
as the nominal synthetic experimental baseline. This freeze covers workforce
size and initialization, the timetable, OD rules and departure rates, the
CTMC, walking-speed distribution, and behavioral rates. The parameters remain
configurable for explicitly identified sensitivity analyses. Record any
variation in experiment provenance. The nominal values are synthetic and
retain their documented calibration limitations.

## Approved structure and defaults

Time \(t\) is elapsed seconds from 07:00. The factory operates throughout breaks.
The schedule governs pedestrian initiation independently of production or robot
state. Workforce is conserved without persistent employee identities. Surges
redistribute this workforce. Pedestrians use a separate graph and have absolute
right of way. The timetable is half-open \([60a,60b)\), with bounds in minutes.

| \(a\) | \(b\) | Regime |
| ---: | ---: | --- |
| 0 | 10 | Shift arrival |
| 10 | 120 | Ordinary production |
| 120 | 125 | Coffee outbound |
| 125 | 135 | Coffee break |
| 135 | 140 | Break return |
| 140 | 240 | Ordinary production |
| 240 | 245 | Lunch outbound |
| 245 | 270 | Lunch break |
| 270 | 275 | Break return |
| 275 | 360 | Ordinary production |
| 360 | 365 | Coffee outbound |
| 365 | 375 | Coffee break |
| 375 | 380 | Break return |
| 380 | 470 | Ordinary production |
| 470 | 480 | Shift departure |

The horizon \(480\cdot60=28{,}800\) excludes initiation. Active trips survive
boundaries unchanged. Define \(W=\{\mathrm{receiving},A,B,C,D,\mathrm{dispatch}\}\),
\(b=\mathrm{break\_room}\), \(e=\mathrm{staff\_entrance}\).
Set \(n_b(0)=\lfloor(N_W+5)/10\rfloor\), \(n_e(0)=N_W-n_b(0)\),
\(n_i(0)=0\) for \(i\in W\), and \(\mathcal A(0)=\varnothing\).
The default \(N_W=48\) places 5 and 43 at \(b,e\).
Conservation is \(\sum_i n_i(t)+|\mathcal A(t)|=N_W\).
Accepted initiation decrements \(n_i\) and inserts a trip into \(\mathcal A\).
Arrival at \(j\) removes that active trip and increments \(n_j\) exactly once.
Rejection leaves workforce unchanged. The horizon can leave workers in transit
or at work locations.

For eligible \(i\), \(p_{ij}=\mathbf 1_{\{j\in S_i\}}/|S_i|\).
Unlisted origins have \(h_i=0\) and empty support. Self-trips are excluded.

| Regime | Eligible origin | \(S_i\) | \(h_i\) in \(\mathrm{s}^{-1}\) |
| --- | --- | --- | --- |
| Shift arrival | \(b,e\) | \(W\) | \(-\ln(1-0.98)/600\) |
| Ordinary production | \(i\in W\) | \(W\setminus\{i\}\) | \(1/1800\) |
| Ordinary production, straggler recovery | \(b,e\) | \(W\) | \(1/60\) |
| Coffee outbound | \(W\) | \(\{b\}\) | \(-\ln(1-0.85)/300\) |
| Lunch outbound | \(W\) | \(\{b\}\) | \(-\ln(1-0.95)/300\) |
| Coffee or lunch break | \(i\in W\cup\{b\}\) | \((W\cup\{b\})\setminus\{i\}\) | \(1/3600\) |
| Break return | \(b\) | \(W\) | \(-\ln(1-0.98)/300\) |
| Shift departure | \(W\cup\{b\}\) | \(\{e\}\) | \(-\ln(1-0.98)/600\) |

The rate \(h=-\ln(1-p)/T\) gives reference participation \(1-e^{-hT}=p\)
for a continuously eligible, unmodulated worker. Ordinary recovery lets
stragglers depart without forced relocation. Pre-break assignments are absent.

## Modulation and thinning

For \(Z(t)\) quiet (0) or busy (1),
\[
Q=\begin{pmatrix}-1/120&1/120\\1/60&-1/60\end{pmatrix},\quad
\pi=(2/3,1/3),\quad c=(0.7,1.6).
\]
Draw \(Z(0)\) from \(\pi\). The defaults satisfy \(\pi Q=0\),
\(\sum_z\pi_z=1\) and \(\pi c=1\). Holding times are exponential at rates
\(-Q_{zz}\), with expected durations 120 and 60 seconds. The generator and
state space remain fixed across the workday, including timetable changes.
The CTMC modulates initiation only (ENG-013).

For timetable regime \(\sigma(t)\),
\[
\lambda_{ij}=n_i h_i(\sigma)p_{ij}(\sigma)c_z,\quad
\Lambda=c_z\sum_i n_i h_i(\sigma),\quad
\bar\Lambda=N_W c_z\max_i h_i(\sigma).
\]
Conditional Poisson candidates use piecewise constant intensity
\(\bar\Lambda\) on the joint CTMC/timetable intervals. Conservation gives
\(\sum_i n_i\le N_W\), so \(0\le\Lambda\le\bar\Lambda\) regardless of
completions between candidates. At execution, read current populations.
Accept using a uniform variate and probability \(\Lambda/\bar\Lambda\).
Given acceptance, the origin has weight \(n_i h_i\), and the destination
is uniform on \(S_i\). The resulting mark intensity is
\(\bar\Lambda(\Lambda/\bar\Lambda)(n_i h_i/\sum_k n_k h_k)p_{ij}=\lambda_{ij}\).
Zero bound generates no candidates and zero actual intensity rejects before OD sampling.

## Configuration and implementation conventions

Headcount, initial counts, departure rates, timetable, generator, multipliers,
and stationary initial distribution are configurable. Exact integer arithmetic
implements half-up initial rounding. The acceptance fraction cancels the
common multiplier and normalizes weights by the maximum eligible rate.
The normalized fraction tolerates at most four binary64 ULPs above one before
raising an arithmetic error. The origin draw walks the cumulative positive
weights in OD-rule insertion order. Any last-bit deficit falls to the final
positive origin. Within-support destination draws use uniform integer indices.
The timetable starts at zero and uses contiguous finite intervals. Two-state
stationarity uses relative flow-balance tolerance \(10^{-12}\); the default
unit mean multiplier is verified, while calibrated multipliers can change it.
The accepted P1.3 sampler rejects unrepresentable rates or nonadvancing
timestamps. Very disparate finite rates can underflow in binary64.

A caller owns the replication streams. P1.3 derives them from a root seed
and optional stable replication substream identifiers. Stable names are
pedestrian.modulation, pedestrian.candidates, pedestrian.acceptance,
pedestrian.origin and pedestrian.destination. Initialization and evolution
share the modulation stream. The caller processes each candidate once.
Physical completion at a timestamp must update availability before a same-time
candidate. The population owns no clock or completed-trip archive.

Routes minimize \(\sum_{a\in r}\ell_a\) on the directed pedestrian graph.
The accepted static shortest-distance routine selects the first lexically
ordered compatible outgoing edge at each step, within its \(10^{-10}\) m absolute path-distance tolerance.
The 56 routes are computed once per model construction.

## Implemented individual PDMP

Modes are WALKING and PAUSED. Draw
\(s\sim\operatorname{Triangular}(0.6,1.3,2.0)\,\mathrm{m/s}\).
The rates \(q_{\rm refresh}=1/15,\ q_{\rm pause}=1/120,\ q_{\rm resume}=1/4\)
are in inverse seconds. Walking has \(\dot x=s\hat u_{\rm edge}\) on the
directed edge, and paused motion has \(\dot x=0\). Refresh and resumption
each draw a new speed. Intermediate waypoints retain speed and change direction.
Final arrival removes the pedestrian and credits the workforce trip.
An exponential pause has unbounded support, so there is no deterministic
crossing-clearance deadline. There is no lateral motion, backward deviation,
pedestrian interaction or robot-induced behavior. Lifecycle and applicable motion generation are validated as described below (ENG-017).

## Computational realization

For pedestrian \(p\), the physical state is
\(X_p(t)=(x_p(t),e_p(t),g_p,m_p(t),s_p(t))\), with directed edge \(e_p\),
destination \(g_p\), behavioral mode \(m_p\), and last sampled speed \(s_p\).
A new trip installs generation zero at the exact origin vertex, begins
WALKING, and draws \(s_p\). The triangular law has
\(\mathbb E[S]=1.30\), \(\operatorname{Var}(S)=0.08166666666666667\),
and under the symmetric defaults \(\mu_4=0.7^4/15\). Units are m/s for
speed and \((\mathrm{m/s})^2\) for variance. Configuration satisfies
\(0<s_{\min}\le s_{\mathrm{mode}}\le s_{\max}\le2\).
A degenerate configured speed uses its constant value.

While walking, \(q_W=q_{\rm refresh}+q_{\rm pause}=0.075\,\mathrm{s}^{-1}\).
Draw \(D\sim\operatorname{Exp}(q_W)\) and independently mark REFRESH with
probability \(q_{\rm refresh}/q_W=8/9\), or PAUSE with \(q_{\rm pause}/q_W=1/9\).
This reproduces the minimum and type of competing exponentials. In PAUSED
mode draw \(D\sim\operatorname{Exp}(q_{\rm resume})\). A configured zero
total hazard yields no deadline. On refresh/resume, \(x_p(t)\) is evaluated
from the current authoritative segment. The next waypoint time is
\(t+\|x_{\rm target}-x_p(t)\|/s_p\). Velocity is \(s_p\hat u_e\) on the
remaining edge. On pausing, the installed velocity is zero until resumption
or horizon. A waypoint uses a maximum \(10^{-9}\) m position discrepancy
before canonicalizing and changing direction. It retains the same speed and
absolute behavioral deadline and type, without stochastic draws.

Motion completions use precedence 10. Behavioral transitions and trip
candidates use precedence 20. The calendar's insertion sequence breaks
same-precedence ties. At an intermediate waypoint tie, the behavioral
transition acts on the new edge. At final arrival the physical identity is
removed and the corresponding trip credits \(n_{g_p}\) immediately, so
a same-time candidate uses the new count. Candidates have one-item lookahead
and unchanged P2.3a candidate/acceptance/mark streams. Rejections use normal
DES boundaries and do not create a physical identity.

Physical installation increments the trajectory generation, invalidating
previous waypoint predictions. A separate monotonically increasing
behavioral token validates the pending deadline and type. Ordinary waypoints
do not change the token. Retired pedestrians are detected by bounded
monotonic identity allocation. Obsolete tokens and retired events are checked
before changing time or consuming randomness. Trip identity and physical
pedestrian identity are joined by the active behavior state and recorded
explicitly in the workforce ledger.

For root seed \(r\) with replication key \(k\) and stable trip \(j\),
P1.3 constructs streams from \((r,\mathrm{name},k\mathbin{\|}(j))\).
Names are pedestrian.walking_speed, pedestrian.walking_behavior and
pedestrian.pause_duration. Each instance is retained for the trip and
released at actual completion. Other entity events, diagnostics, recording,
waypoints and stale events use no variates from these streams.

The terminal clock is inclusive for physical arrivals and the timetable
end excludes new initiation. A walking or paused trip still active at
the horizon is censored and does not credit its destination. All retirements,
including supersessions, pauses and horizon truncation, flow through the
existing trajectory artifact. The optional workforce table v1 records
initial, initiation, completion and horizon observations in dispatch order.
Its time is float64 seconds, observation is a string, IDs are nullable int64,
origin and destination are nullable strings, and active and destination counts
are nonnullable int64 persons. Initial and horizon rows have null trip fields.
There are no workforce observations from rejected candidates.

## Continuous crossing exposure

For crossing \(c\), form \(C_c\) from the finite exposed robot centreline
segments designated by the facility crossing's robot-edge IDs. The narrow-spine
case uses the full associated passage edges. Geometric exposure is
\(I_c(t)=\mathbf1\{\exists p:d(x_p(t),C_c)\le R_{RP}\}\).
For a segment of length \(L\), in the segment's local frame intersect the
linear pedestrian trajectory with \(0\le x\le L,\ |y|\le R_{RP}\),
then with each endpoint disk. Disk intersections use the projection along
the pedestrian velocity and the perpendicular distance to the line of motion.
Clip to each recorded realized interval, then take the sorted union of
overlapping or touching intervals from all segments and pedestrians.
The original facility geometry is unchanged. Calculations use binary64 and
no threshold padding. Exposure fractions integrate \(I_c\) over the respective
workday or timetable windows. Exposure measures potential geometric
obstruction and does not define robot crossing unavailability.

## Scientific limitations

Facility and pedestrian parameters are synthetic, without empirical estimation.
OD rules are phenomenological. Workforce location is independent of production
requirements and robot behavior. Aggregate counts do not describe individual
assignments, break-room congestion or room capacity. Pedestrian-to-pedestrian
interactions are omitted. Unmodulated participation calibrates reference rates
and is no guarantee under modulation or changing eligibility. The accepted
process is not a conventional unconstrained MMPP. Matched pedestrian
configurations, initial counts, exogenous streams and physical completion
histories are required for exact replay. Different motion behavior can change
availability and acceptance. Traffic severity and crossing blockage still
require further calibration. Instantaneous changes of speed or direction,
phenomenological location rules, and aggregate accounting limit the model's
description of real workforce clustering and specialized labor assignments.
The controlled default run at seed 570 accepted 922 of 19,195 candidates
and ended with one active trip and 47 at the staff entrance. These are
synthetic calibration observations, without empirical validation. The
technical report and calibration artifact provide phase-specific exposure and
replication statistics.
