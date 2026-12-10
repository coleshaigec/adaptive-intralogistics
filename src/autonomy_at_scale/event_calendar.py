"""Future-event storage for one sequential simulation replication."""

from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from math import isfinite


@dataclass(frozen=True, order=True, slots=True)
class Event:
    """An event ordered by absolute seconds, precedence, and insertion sequence.

    Callers supply data-only payloads with no callbacks or mutable domain entity
    references. The event stores the payload as supplied.
    """

    time: float
    precedence: int
    sequence_id: int
    kind: int = field(compare=False)
    payload: object = field(compare=False)


class EventCalendar:
    """Store future events and expose the physical heap population."""

    def __init__(self) -> None:
        self._heap: list[Event] = []
        self._next_sequence_id = 0

    def schedule(self, time: float, precedence: int, kind: int, payload: object) -> Event:
        """Insert an event and assign the next sequence identifier."""
        if not isfinite(time):
            raise ValueError("event time must be finite and nonnegative")
        time = float(time)
        if time < 0:
            raise ValueError("event time must be finite and nonnegative")
        if not isinstance(precedence, int) or isinstance(precedence, bool):
            raise TypeError("event precedence must be an integer")
        if not isinstance(kind, int) or isinstance(kind, bool):
            raise TypeError("event kind must be an integer")

        event = Event(
            time, int.__int__(precedence), self._next_sequence_id, int.__int__(kind), payload
        )
        heappush(self._heap, event)
        self._next_sequence_id += 1
        return event

    def peek(self) -> Event:
        """Return the earliest event, raising IndexError if empty."""
        return self._heap[0]

    def pop(self) -> Event:
        """Remove and return the earliest event, raising IndexError if empty."""
        return heappop(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def compact(self, retain_predicate: Callable[[Event], bool]) -> int:
        """Remove rejected events and return the number removed.

        Predicate evaluation order is unspecified. The predicate must be free
        of side effects on this calendar.
        """
        retained = [event for event in self._heap if retain_predicate(event)]
        removed = len(self._heap) - len(retained)
        heapify(retained)
        self._heap = retained
        return removed
