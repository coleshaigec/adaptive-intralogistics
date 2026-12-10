"""Versioned, identity-addressable NumPy random streams."""

from hashlib import sha256
from numbers import Integral

from numpy.random import PCG64, Generator, SeedSequence


def _nonnegative_integer(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{label} must be an integer")
    value = int(value)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _encode_identity(stream_name: str, substream_ids: tuple[int, ...]) -> bytes:
    if not isinstance(stream_name, str):
        raise TypeError("stream name must be a string")
    if not stream_name:
        raise ValueError("stream name must be nonempty")
    if not isinstance(substream_ids, tuple):
        raise TypeError("substream identifiers must be a tuple")
    name = stream_name.encode("utf-8")
    identity = bytearray(b"autonomy-at-scale.stream.v1\x00")
    identity.extend(len(name).to_bytes(8, "big"))
    identity.extend(name)
    identity.extend(len(substream_ids).to_bytes(8, "big"))
    for value in substream_ids:
        identifier = _nonnegative_integer(value, "substream identifier")
        data = identifier.to_bytes(max(1, (identifier.bit_length() + 7) // 8), "big")
        identity.extend(len(data).to_bytes(8, "big"))
        identity.extend(data)
    return bytes(identity)


def make_rng(root_seed: int, stream_name: str, substream_ids: tuple[int, ...] = ()) -> Generator:
    """Construct a fresh PCG64 generator. Reusing an identity restarts its stream."""
    seed = _nonnegative_integer(root_seed, "root seed")
    digest = sha256(_encode_identity(stream_name, substream_ids)).digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, len(digest), 4)]
    return Generator(PCG64(SeedSequence([seed, *words])))
