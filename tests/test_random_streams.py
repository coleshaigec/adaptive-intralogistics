import json
import os
import subprocess
import sys
from hashlib import sha256
from typing import cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from autonomy_at_scale.random_streams import _encode_identity, make_rng
from autonomy_at_scale.stochastic import sample_erlang


def evidence(test: str, **values: object) -> None:
    print("P13_EVIDENCE " + json.dumps({"test": test, **values}, sort_keys=True))


def raw_evidence(values: list[int]) -> dict[str, object]:
    return {
        "first_five": values[:5],
        "sha256": sha256(b"".join(value.to_bytes(8, "big") for value in values)).hexdigest(),
    }


def test_p1_3_t01_reconstruct_stream() -> None:
    args = (570, "pedestrian_arrivals", (12, 3))
    first, second = make_rng(*args), make_rng(*args)
    assert first is not second
    left = first.bit_generator.random_raw(100).tolist()
    first.bit_generator.random_raw(10)
    right = second.bit_generator.random_raw(100).tolist()
    assert left == right
    # Pin the v1 raw-bit contract so a shared derivation change cannot pass by reconstruction alone.
    first_evidence = raw_evidence(left)
    assert (
        first_evidence["sha256"]
        == "de4d3b3d447c439fecd5822dd6d22dbc784b5b8d38e7f6b8449ba94d109f32d4"
    )
    evidence("T01", first=first_evidence, second=raw_evidence(right))


def test_p1_3_t02_distinct_framed_identities() -> None:
    identities = [
        ("ab", (1, 23)),
        ("ab", (12, 3)),
        ("ab1", (23,)),
        ("ab", (1, 2, 3)),
        ("ab", ()),
        ("ab", (0,)),
        ("áb", (1, 23)),
    ]
    frames = [_encode_identity(*identity) for identity in identities]
    digests = [sha256(frame).hexdigest() for frame in frames]
    sequences = [
        tuple(make_rng(570, *identity).bit_generator.random_raw(100).tolist())
        for identity in identities
    ]
    assert len(set(frames)) == len(set(digests)) == len(set(sequences)) == 7
    for identity, expected in zip(identities, sequences, strict=True):
        actual = make_rng(570, *identity).bit_generator.random_raw(100).tolist()
        assert tuple(actual) == expected
    evidence(
        "T02",
        frames=[frame.hex() for frame in frames],
        digests=digests,
        sequence_digests=[raw_evidence(list(seq))["sha256"] for seq in sequences],
    )


def test_p1_3_t03_construction_and_consumption_order() -> None:
    first = {name: make_rng(570, name) for name in "ABC"}
    expected = first["A"].bit_generator.random_raw(100).tolist()
    other = {name: make_rng(570, name) for name in "CAB"}
    observed = []
    for _ in range(100):
        other["B"].bit_generator.random_raw()
        observed.append(int(other["A"].bit_generator.random_raw()))
        other["C"].bit_generator.random_raw()
    assert observed == expected
    evidence("T03", original=raw_evidence(expected), interleaved=raw_evidence(observed))


def test_p1_3_t04_independent_processes() -> None:
    script = (
        "import json; from autonomy_at_scale.random_streams import make_rng; "
        "print(json.dumps(make_rng(570, 'pedestrian_arrivals', (12, 3))"
        ".bit_generator.random_raw(100).tolist()))"
    )
    results = [
        json.loads(
            subprocess.check_output(
                [sys.executable, "-c", script],
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
        )
        for seed in ("1", "912")
    ]
    assert len(results[0]) == 100 and results[0] == results[1]
    evidence("T04", hash_seed_1=raw_evidence(results[0]), hash_seed_912=raw_evidence(results[1]))


def test_p1_3_t05_keyed_service() -> None:
    keys = [(job, operation) for job in (10, 20, 30) for operation in (0, 1)]
    assert len({_encode_identity("workstation_service", key) for key in keys}) == 6
    forward = {key: sample_erlang(make_rng(570, "workstation_service", key), 3, 2) for key in keys}
    reverse = {
        key: sample_erlang(make_rng(570, "workstation_service", key), 3, 2)
        for key in reversed(keys)
    }
    assert forward == reverse
    evidence("T05", forward=list(forward.items()), reverse=list(reverse.items()))


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((-1, "test", ()), ValueError),
        ((True, "test", ()), TypeError),
        ((0.5, "test", ()), TypeError),
        ((0, "", ()), ValueError),
        ((0, "test", (-1,)), ValueError),
        ((0, "test", (True,)), TypeError),
        ((0, "test", (0.5,)), TypeError),
    ],
)
def test_p1_3_t06_bad_stream_arguments(args: tuple[object, ...], error: type[Exception]) -> None:
    seed, name, ids = cast(tuple[int, str, tuple[int, ...]], args)
    with pytest.raises(error):
        make_rng(seed, name, ids)
    assert make_rng(0, "test", (0,)).bit_generator.random_raw() == (
        make_rng(0, "test", (0,)).bit_generator.random_raw()
    )


def test_p1_3_t07_erlang_matches_numpy() -> None:
    rng, reference = np.random.default_rng(570), np.random.default_rng(570)
    observed = np.array([sample_erlang(rng, 3, 2) for _ in range(100)])
    expected = np.array([reference.gamma(3, 0.5) for _ in range(100)])
    np.testing.assert_array_equal(observed, expected)
    assert np.all(np.isfinite(observed) & (observed > 0))
    evidence("T07", matching=len(observed), first_five=observed[:5].tolist())


@settings(derandomize=True)
@given(
    name=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=1),
    identifiers=st.lists(st.integers(min_value=0), max_size=8).map(tuple),
)
def test_stream_frame_round_trip(name: str, identifiers: tuple[int, ...]) -> None:
    frame = _encode_identity(name, identifiers)
    prefix = b"autonomy-at-scale.stream.v1\x00"
    assert frame.startswith(prefix)
    data = frame[len(prefix) :]
    name_size = int.from_bytes(data[:8], "big")
    assert data[8 : 8 + name_size].decode("utf-8") == name
    remainder = data[8 + name_size :]
    assert int.from_bytes(remainder[:8], "big") == len(identifiers)
    position = 8
    for identifier in identifiers:
        size = int.from_bytes(remainder[position : position + 8], "big")
        position += 8
        assert int.from_bytes(remainder[position : position + size], "big") == identifier
        position += size
    assert position == len(remainder)
