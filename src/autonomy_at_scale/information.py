"""Policy-independent delivery and recipient-scoped observation snapshots."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING

from autonomy_at_scale.des import EventKind, Precedence
from autonomy_at_scale.random_streams import _nonnegative_integer, make_rng
from autonomy_at_scale.stochastic import sample_erlang

if TYPE_CHECKING:
    from numpy.random import Generator

    from autonomy_at_scale.des import DESEngine
    from autonomy_at_scale.event_calendar import Event

type Value = None | bool | int | float | str | tuple[Value, ...] | Mapping[str, Value]


def snapshot(value: object) -> Value:
    """Copy admitted data recursively without carrying source objects or aliases."""
    if isinstance(value, (bool, int, str)) and type(value) in (bool, int, str):
        return value
    if value is None:
        return None
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(snapshot(item) for item in value)
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return MappingProxyType({key: snapshot(item) for key, item in value.items()})
    raise ValueError("observation payload must contain finite, plain data and string keys")


@dataclass(frozen=True, slots=True)
class IdealLatency:
    """Explicit zero-delay control or authorized immediate observation."""


@dataclass(frozen=True, slots=True)
class ErlangLatency:
    shape: int
    mean: float

    def __post_init__(self) -> None:
        if isinstance(self.shape, bool) or not isinstance(self.shape, Integral) or self.shape <= 0:
            raise ValueError("Erlang latency shape must be a positive integer")
        if isinstance(self.mean, bool) or not isfinite(self.mean) or self.mean <= 0:
            raise ValueError("Erlang latency mean must be finite and positive")
        try:
            rate = self.shape / self.mean
            scale = 1 / rate
        except (OverflowError, ZeroDivisionError) as error:
            raise ValueError("Erlang latency parameters are not representable") from error
        if not isfinite(rate) or not isfinite(scale) or scale <= 0:
            raise ValueError("Erlang latency parameters are not representable")

    def sample(self, rng: Generator) -> float:
        return sample_erlang(rng, self.shape, self.shape / self.mean)


class MessageKind(StrEnum):
    STATE = "state"
    TRANSACTION = "transaction"


@dataclass(frozen=True, slots=True)
class Channel:
    source: str
    recipient: str
    stream: str
    kind: MessageKind
    latency: IdealLatency | ErlangLatency

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source, self.recipient, self.stream

    def __post_init__(self) -> None:
        if any(type(name) is not str or not name for name in self.key):
            raise ValueError("channel identifiers must be nonempty strings")
        if not isinstance(self.kind, MessageKind) or not isinstance(
            self.latency, (IdealLatency, ErlangLatency)
        ):
            raise ValueError("channel requires a message kind and explicit latency configuration")


@dataclass(frozen=True, slots=True)
class Message:
    source: str
    recipient: str
    stream: str
    kind: MessageKind
    sequence: int
    generated: float
    available: float
    payload: Value


@dataclass(frozen=True, slots=True)
class Observation:
    message: Message | None
    age: float | None


@dataclass(frozen=True, slots=True)
class RecipientObservations:
    """Detached read-only decision-epoch data, with no DES or transport reference."""

    time: float
    _state: Mapping[tuple[str, str], Message | None]

    def latest(self, source: str, stream: str) -> Observation:
        message = self._state[source, stream]
        return Observation(message, None if message is None else self.time - message.generated)


@dataclass(frozen=True, slots=True)
class CommunicationCounters:
    generated: int
    delivered: int
    pending: int
    peak_pending: int
    stale_state: int
    transactions_taken: int


class TransactionCapacityError(RuntimeError):
    """Publication was refused before generation. No existing event was lost."""


class InformationTransport:
    """Trusted DES integration boundary. Give decision-makers only captured views."""

    def __init__(
        self,
        engine: DESEngine,
        channels: tuple[Channel, ...],
        *,
        seed: int,
        transaction_capacity: int = 1024,
    ) -> None:
        if type(transaction_capacity) is not int or transaction_capacity <= 0:
            raise ValueError("transaction capacity must be a positive integer")
        seed = _nonnegative_integer(seed, "communication seed")
        self._channels = {channel.key: channel for channel in channels}
        if len(self._channels) != len(channels):
            raise ValueError("duplicate information channel")
        # Keep distinct random sequences even if activity on another channel changes.
        self._rngs = {
            channel.key: make_rng(
                seed, "communication.latency:" + json.dumps(channel.key, ensure_ascii=True)
            )
            for channel in channels
            if isinstance(channel.latency, ErlangLatency)
        }
        self._engine = engine
        self._source_sequence = dict.fromkeys(self._channels, 0)
        self._state: dict[str, dict[tuple[str, str], Message | None]] = {
            channel.recipient: {} for channel in channels
        }
        for channel in channels:
            if channel.kind is MessageKind.STATE:
                self._state[channel.recipient][channel.source, channel.stream] = None
        self._inboxes: dict[str, deque[Message]] = {recipient: deque() for recipient in self._state}
        self._reserved = dict.fromkeys(self._state, 0)
        self._capacity = transaction_capacity
        self._generated = self._delivered = self._peak = self._stale = self._taken = 0
        engine._attach_information(self)

    @property
    def counters(self) -> CommunicationCounters:
        return CommunicationCounters(
            self._generated,
            self._delivered,
            self._generated - self._delivered,
            self._peak,
            self._stale,
            self._taken,
        )

    def capture(self, recipient: str) -> RecipientObservations:
        return RecipientObservations(
            self._engine.current_time, MappingProxyType(dict(self._state[recipient]))
        )

    def take_transactions(self, recipient: str) -> tuple[Message, ...]:
        """Transfer this recipient's delivered notifications to the authorized consumer."""
        inbox = self._inboxes[recipient]
        messages = tuple(inbox)
        inbox.clear()
        self._reserved[recipient] -= len(messages)
        self._taken += len(messages)
        return messages

    def _delay(self, channel: Channel) -> float:
        if isinstance(channel.latency, IdealLatency):
            return 0.0
        return channel.latency.sample(self._rngs[channel.key])

    def publish(self, source: str, recipient: str, stream: str, payload: object) -> Message:
        """Publish an authorized observation at the current authoritative epoch."""
        engine = self._engine
        engine._require_active()
        channel = self._channels[source, recipient, stream]
        transaction = channel.kind is MessageKind.TRANSACTION
        if transaction and self._reserved[recipient] >= self._capacity:
            raise TransactionCapacityError(f"transaction backlog full for {recipient}")
        frozen = snapshot(payload)
        delay = self._delay(channel)
        now = engine.current_time
        available = now + delay
        if (
            not isfinite(delay)
            or delay < 0
            or not isfinite(available)
            or (delay and available <= now)
        ):
            raise ValueError("unrepresentable information availability time")
        message = Message(
            source,
            recipient,
            stream,
            channel.kind,
            self._source_sequence[channel.key],
            now,
            available,
            frozen,
        )
        phase = Precedence.INFORMATION_DELIVERY
        precedence = max(phase, engine._precedence or phase) if delay == 0 else phase
        engine._schedule(available, precedence, EventKind.INFORMATION_MESSAGE, message)
        self._source_sequence[channel.key] += 1
        self._generated += 1
        self._peak = max(self._peak, self._generated - self._delivered)
        if transaction:
            self._reserved[recipient] += 1
        self._record(message, "generated")
        return message

    def _deliver(self, event: Event) -> None:
        message = event.payload
        if not isinstance(message, Message) or message.available != self._engine.current_time:
            raise ValueError("invalid information delivery event")
        disposition = "delivered"
        if message.kind is MessageKind.TRANSACTION:
            self._inboxes[message.recipient].append(message)
        else:
            state = self._state[message.recipient]
            key = message.source, message.stream
            current = state[key]
            if current is None or (message.generated, message.sequence) > (
                current.generated,
                current.sequence,
            ):
                state[key] = message
            else:
                self._stale += 1
                disposition = "delivered_stale"
        self._delivered += 1
        self._record(message, disposition)

    def _record(self, message: Message, disposition: str) -> None:
        recorder = self._engine._recorder
        if recorder is not None:
            try:
                recorder.record_communication(
                    {
                        "source": message.source,
                        "recipient": message.recipient,
                        "stream": message.stream,
                        "kind": message.kind.value,
                        "sequence": message.sequence,
                        "generated": message.generated,
                        "available": message.available,
                        "observation": disposition,
                    }
                )
            except BaseException:
                self._engine._failed = True
                with suppress(Exception):
                    recorder.abort()
                raise
