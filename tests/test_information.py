from dataclasses import asdict, fields
from math import isfinite
from statistics import mean, variance
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop
from typing import cast

import pyarrow.parquet as pq
import pytest

from autonomy_at_scale.des import DESEngine, EventKind
from autonomy_at_scale.facility import build_facility
from autonomy_at_scale.information import (
    Channel,
    ErlangLatency,
    IdealLatency,
    InformationTransport,
    MessageKind,
    Observation,
    RecipientObservations,
    TransactionCapacityError,
)
from autonomy_at_scale.pedestrian_calibration import script_robots
from autonomy_at_scale.pedestrian_execution import PedestrianEngine
from autonomy_at_scale.pedestrian_trips import PedestrianTrips, Workforce
from autonomy_at_scale.persistence import RunRecorder
from autonomy_at_scale.physical_diagnostics import DiagnosticMode
from autonomy_at_scale.random_streams import make_rng

PROBE = 900
OFF = DiagnosticMode.OFF


class Probe(DESEngine):
    def __init__(self, horizon=30):
        super().__init__(0, horizon, diagnostic_mode=OFF)
        self.actions = {}

    def at(self, time, action, phase=20):
        key = len(self.actions)
        self.actions[key] = action
        self._schedule(time, phase, PROBE, key)

    def _dispatch(self, event):
        if event.kind == PROBE:
            self.actions[event.payload]()
        else:
            super()._dispatch(event)


def channel(recipient="A", stream="pose", *, source="source", transaction=False, ideal=False):
    return Channel(
        source,
        recipient,
        stream,
        MessageKind.TRANSACTION if transaction else MessageKind.STATE,
        IdealLatency() if ideal else ErlangLatency(4, 2),
    )


def setup(monkeypatch, delays, channels=None):
    engine = Probe()
    transport = InformationTransport(
        engine, (channel(),) if channels is None else channels, seed=570
    )
    scripted = iter(delays)
    monkeypatch.setattr(
        transport,
        "_delay",
        lambda route: 0 if isinstance(route.latency, IdealLatency) else next(scripted),
    )
    return engine, transport


def read(transport, recipient="A"):
    return transport.capture(recipient).latest("source", "pose")


def test_t01_delivery_causality(monkeypatch):
    engine, transport = setup(monkeypatch, [3])
    observed = []
    engine.at(10, lambda: transport.publish("source", "A", "pose", 4))
    engine.at(12.999, lambda: observed.append(read(transport)), 50)
    engine.at(13, lambda: observed.append(read(transport)), 50)
    engine.run()
    assert observed[0] == Observation(None, None)
    assert observed[1].message is not None and observed[1].message.payload == 4
    print("T01", observed)


def test_t02_observation_age(monkeypatch):
    engine, transport = setup(monkeypatch, [3])
    ages = []
    engine.at(10, lambda: transport.publish("source", "A", "pose", 4))
    for time in (13, 17):
        engine.at(time, lambda: ages.append(read(transport).age), 50)
    engine.run()
    assert ages == [3, 7]
    print("T02", ages)


def test_t03_missing_observation():
    engine = Probe()
    transport = InformationTransport(engine, (channel(),), seed=570)
    assert read(transport) == Observation(None, None)
    print("T03", read(transport))


def test_t04_snapshot(monkeypatch):
    engine, transport = setup(monkeypatch, [3])
    source = {"pose": [4]}
    engine.at(10, lambda: transport.publish("source", "A", "pose", source))
    engine.at(11, lambda: source["pose"].__setitem__(0, 9))
    engine.run()
    message = read(transport).message
    assert message is not None and message.payload == {"pose": (4,)}
    with pytest.raises(TypeError):
        message.payload["pose"] = (9,)  # pyright: ignore[reportIndexIssue,reportOptionalSubscript]
    print("T04", message.payload, source)


def test_t05_out_of_order(monkeypatch):
    engine, transport = setup(monkeypatch, [5, 1])
    observed = []
    engine.at(10, lambda: transport.publish("source", "A", "pose", 1))
    engine.at(11, lambda: transport.publish("source", "A", "pose", 2))
    engine.at(12, lambda: observed.append(read(transport)), 50)
    engine.at(16, lambda: observed.append(read(transport)), 50)
    engine.run()
    assert [record.message.payload for record in observed] == [2, 2]
    assert observed[-1].age == 5 and transport.counters.stale_state == 1
    print("T05", observed)


def test_t06_generation_tie(monkeypatch):
    engine, transport = setup(monkeypatch, [5, 1])
    engine.at(10, lambda: transport.publish("source", "A", "pose", 1))
    engine.at(10, lambda: transport.publish("source", "A", "pose", 2))
    engine.run()
    message = read(transport).message
    assert message is not None and (message.sequence, message.payload) == (1, 2)
    print("T06", message, transport.counters.stale_state)


def test_t07_transactions(monkeypatch):
    engine, transport = setup(monkeypatch, [5, 1], (channel(transaction=True),))
    engine.at(10, lambda: transport.publish("source", "A", "pose", "job A"))
    engine.at(11, lambda: transport.publish("source", "A", "pose", "job B"))
    engine.run()
    observed = transport.take_transactions("A")
    assert [message.payload for message in observed] == ["job B", "job A"]
    assert transport.take_transactions("A") == ()
    print("T07", observed)


def test_t08_recipient_isolation():
    engine = Probe()
    transport = InformationTransport(
        engine, (channel(ideal=True), channel("B", ideal=True)), seed=570
    )
    transport.publish("source", "A", "pose", 4)
    engine.step()
    assert read(transport).message is not None and read(transport, "B").message is None
    print("T08", read(transport), read(transport, "B"))


def test_t09_erp_asymmetry(monkeypatch):
    routes = (channel("coordinator", ideal=True), channel("robot"))
    engine, transport = setup(monkeypatch, [2], routes)
    observed = []
    for recipient in ("coordinator", "robot"):
        engine.at(20, lambda r=recipient: transport.publish("source", r, "pose", "completion"))
    for time in (20, 22):
        engine.at(
            time,
            lambda: observed.append(tuple(read(transport, r) for r in ("coordinator", "robot"))),
            50,
        )
    engine.run()
    assert observed[0][0].age == 0 and observed[0][1].message is None
    assert observed[1][1].age == 2
    assert observed[1][1].message is not None and observed[1][1].message.sequence == 0
    print("T09", observed)


def test_t10_ideal_information():
    engine = Probe()
    transport = InformationTransport(engine, (channel(ideal=True),), seed=570)
    results = []
    engine.at(10, lambda: transport.publish("source", "A", "pose", 8))
    engine.at(10, lambda: results.append(read(transport)), 50)
    engine.run()
    assert results[0].age == 0 and results[0].message.payload == 8
    print("T10", results)


def test_t11_erlang_distribution():
    rng = make_rng(570, "communication.latency.distribution_fixture")
    latency = ErlangLatency(4, 2)
    samples = [latency.sample(rng) for _ in range(100000)]
    observed = mean(samples), variance(samples)
    assert all(isfinite(x) and x > 0 for x in samples)
    assert observed[0] == pytest.approx(2, rel=0.01)
    assert observed[1] == pytest.approx(1, rel=0.03)
    print("T11", observed, min(samples), max(samples))


def test_t12_invalid_parameters():
    for shape, mu in (
        (4, 0),
        (4, -1),
        (0, 2),
        (-1, 2),
        (1.5, 2),
        (True, 2),
        (float("inf"), 2),
        (4, float("nan")),
        (4, float("inf")),
    ):
        with pytest.raises(ValueError):
            ErlangLatency(cast(int, shape), mu)
    with pytest.raises(ValueError):
        Channel("source", "A", "pose", MessageKind.STATE, cast(IdealLatency, 0))
    print("T12", "10 rejected, explicit IdealLatency accepted by T10")


def workload(seed, transactional=False):
    engine = Probe(100)
    transport = InformationTransport(
        engine, tuple(channel(r, transaction=transactional) for r in "ABC"), seed=seed
    )
    emitted = [transport.publish("source", "ABC"[i % 3], "pose", i) for i in range(1000)]
    delivered = []
    while (event := engine.step()) is not None:
        delivered.append(event.payload)
    consumed = tuple(transport.take_transactions(r) for r in "ABC")
    views = () if transactional else tuple(read(transport, r) for r in "ABC")
    return emitted, delivered, consumed, transport.counters, views


def test_t13_seed_replay():
    first = workload(570)
    assert first == workload(570)
    assert first[0] != workload(571)[0]
    print("T13", len(first[0]), len(first[1]), first[3], [m.sequence for m in first[1][:5]])


def mixed_run(path, communication_seed):
    facility = build_facility()
    horizon = 180
    recorder = RunRecorder(
        path,
        run_id=path.name,
        root_seed=570,
        facility_id="accepted",
        configuration={"communication_seed": communication_seed, "diagnostic_mode": "off"},
        simulation_start=0,
        intended_end=horizon,
        facility=facility,
        enabled_tables=("trajectories", "buffer_events", "workforce", "communication"),
    )
    engine = PedestrianEngine(
        horizon, facility, root_seed=570, diagnostic_mode=OFF, recorder=recorder
    )
    engine.attach_workforce(PedestrianTrips(facility), Workforce())
    script_robots(engine, facility, mixed=True)
    transport = (
        None
        if communication_seed is None
        else InformationTransport(engine, (channel(), channel("B")), seed=communication_seed)
    )
    start()
    tick = perf_counter()
    count = 0
    while (event := engine.step()) is not None:
        if (
            transport is not None
            and event.kind != EventKind.INFORMATION_MESSAGE
            and engine.current_time < 170
        ):
            # Publish from trusted generation code after processing this physical epoch.
            transport.publish("source", "AB"[count % 2], "pose", {"fixture": count})
            count += 1
    elapsed = perf_counter() - tick
    _, peak = get_traced_memory()
    stop()
    rows = {
        name: pq.read_table(path / f"{name}.parquet").to_pylist()
        for name in ("trajectories", "workforce", "communication")
    }
    return rows, elapsed, peak, transport.counters if transport is not None else None


def test_t14_rng_independence(tmp_path):
    original = mixed_run(tmp_path / "baseline", None)[0]
    records_a = mixed_run(tmp_path / "seed_a", 2)[0]
    records_b = mixed_run(tmp_path / "seed_b", 3)[0]
    for table in ("trajectories", "workforce"):
        assert original[table] == records_a[table] == records_b[table]
    assert records_a["communication"] != records_b["communication"]
    rng = make_rng(570, "pedestrian.walking_speed", (42,))
    expected = make_rng(570, "pedestrian.walking_speed", (42,)).random(128).tolist()
    workload(1)
    assert rng.random(128).tolist() == expected
    print(
        "T14",
        len(original["trajectories"]),
        len(original["workforce"]),
        len(records_a["communication"]),
        len(records_b["communication"]),
        128,
    )


def test_t15_nonanticipativity(monkeypatch):
    engine, transport = setup(monkeypatch, [3])
    hidden = {"latent_regime": "busy"}
    engine.at(20, lambda: hidden.update(latent_regime="quiet"))
    transport.publish("source", "A", "pose", {"authorized": 4})
    earlier = transport.capture("A")
    assert earlier.latest("source", "pose") == Observation(None, None)
    assert {f.name for f in fields(RecipientObservations)} == {"time", "_state"}
    assert list(earlier._state.values()) == [None] and not hasattr(earlier, "__dict__")
    for name in ("_engine", "calendar", "latent_regime", "pending", "future", "rng"):
        assert not hasattr(earlier, name)
    engine.step()
    message = read(transport).message
    assert message is not None and message.payload == {"authorized": 4}
    assert earlier.latest("source", "pose").message is None
    print("T15", earlier, transport.capture("A"))


def test_t16_simultaneous_phases():
    def run():
        engine = Probe()
        transport = InformationTransport(engine, (channel(ideal=True),), seed=570)
        values = []

        def capture():
            m = read(transport).message
            values.append(m.payload if m is not None else None)

        engine.at(10, lambda: transport.publish("source", "A", "pose", 4), 20)
        engine.at(10, capture, 40)  # Already queued before the generated delivery.
        engine.at(10, capture, 50)
        engine.at(10, lambda: transport.publish("source", "A", "pose", 9), 50)
        engine.at(10, capture, 50)  # Already queued before the same-phase delivery.
        engine.run()
        return values, read(transport).message

    actual = run()
    assert actual == run()
    assert actual[0] == [None, 4, 4]
    assert actual[1] is not None and actual[1].payload == 9
    print("T16", actual)


def test_t17_reliable_accounting():
    emitted, delivered, consumed, counts, _ = workload(570, transactional=True)
    assert len(set(delivered)) == len(delivered) == len(emitted) == 1000
    assert set(delivered) == set(emitted) == {item for group in consumed for item in group}
    assert [len(group) for group in consumed] == [334, 333, 333]
    assert (counts.generated, counts.delivered, counts.pending, counts.transactions_taken) == (
        1000,
        1000,
        0,
        1000,
    )
    print("T17", counts, [len(group) for group in consumed])


def test_t18_horizon_censoring(monkeypatch):
    engine = Probe(10)
    transport = InformationTransport(engine, (channel(),), seed=570)
    monkeypatch.setattr(transport, "_delay", lambda _: 3)
    engine.at(9, lambda: transport.publish("source", "A", "pose", 4))
    engine.run()
    assert engine.current_time == 10 and read(transport).message is None
    assert (
        transport.counters.generated,
        transport.counters.delivered,
        transport.counters.pending,
    ) == (1, 0, 1)
    print("T18", transport.counters)


def test_t19_bounded_retention(monkeypatch):
    engine = DESEngine(0, 101000, diagnostic_mode=OFF)
    transport = InformationTransport(
        engine, tuple(channel(stream=str(i), ideal=True) for i in range(10)), seed=570
    )
    monkeypatch.setattr(transport, "_delay", lambda channel: 1.0)
    measurements = []
    start()
    for i in range(100000):
        transport.publish("source", "A", str(i % 10), i)
        engine.step()
        assert engine.calendar_size == 0
        if i + 1 in (10000, 50000, 100000):
            measurements.append((i + 1, *get_traced_memory(), len(transport._state["A"])))
    stop()
    assert len(transport.capture("A")._state) == 10
    assert len(transport._inboxes["A"]) == 0 and not transport._rngs
    assert transport.counters.delivered == 100000 and transport.counters.peak_pending == 1
    assert engine.current_time == 100000
    print("T19", measurements, transport.counters)


def test_t20_mixed_performance(tmp_path):
    mixed_run(tmp_path / "warmup", None)
    for index in range(3):
        a, base_elapsed, base_memory, _ = mixed_run(tmp_path / f"baseline-{index}", None)
        b, info_elapsed, info_memory, counts = mixed_run(tmp_path / f"communication-{index}", 570)
        assert a["trajectories"] == b["trajectories"] and a["workforce"] == b["workforce"]
        assert counts is not None and counts.pending == 0
        assert len(b["communication"]) == counts.generated + counts.delivered
        print(
            "T20",
            {
                "baseline_s": base_elapsed,
                "communication_s": info_elapsed,
                "baseline_peak_bytes": base_memory,
                "communication_peak_bytes": info_memory,
                "counts": asdict(counts),
                "pedestrian_and_robot_trajectories": len(a["trajectories"]),
                "workforce_rows": len(a["workforce"]),
            },
        )


def test_transaction_capacity_refuses_before_generation():
    engine = Probe()
    transport = InformationTransport(
        engine, (channel(transaction=True, ideal=True),), seed=570, transaction_capacity=1
    )
    transport.publish("source", "A", "pose", "first")
    engine.step()
    with pytest.raises(TransactionCapacityError):
        transport.publish("source", "A", "pose", "second")
    assert transport.counters.generated == 1
    assert [m.payload for m in transport.take_transactions("A")] == ["first"]
    transport.publish("source", "A", "pose", "second")
    engine.run()
    assert [m.payload for m in transport.take_transactions("A")] == ["second"]


def test_communication_record_failure_aborts_run(monkeypatch, tmp_path):
    from autonomy_at_scale.des import SimulatorIntegrityError

    directory = tmp_path / "failed"
    recorder = RunRecorder(
        directory,
        run_id="failed",
        root_seed=570,
        facility_id="fixture",
        configuration={},
        simulation_start=0,
        intended_end=10,
        enabled_tables=("communication",),
    )
    engine = DESEngine(0, 10, diagnostic_mode=OFF, recorder=recorder)
    transport = InformationTransport(engine, (channel(ideal=True),), seed=570)

    def fail(record):
        raise OSError("injected recording failure")

    monkeypatch.setattr(recorder, "record_communication", fail)
    with pytest.raises(OSError, match="injected"):
        transport.publish("source", "A", "pose", 4)
    with pytest.raises(SimulatorIntegrityError):
        engine.run()
    assert not (directory / "COMPLETE.json").exists()
