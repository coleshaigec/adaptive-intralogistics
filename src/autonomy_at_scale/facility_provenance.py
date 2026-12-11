"""Versioned static facility export for recorded runs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from shapely import normalize, to_wkb
from shapely.geometry.base import BaseGeometry

if TYPE_CHECKING:
    from autonomy_at_scale.facility import Facility

FACILITY_FINGERPRINT_VERSION = 1

# Unordered inventories of string IDs. Directional traversal sequences stay ordered.
_UNORDERED_IDS = {
    "Destination": frozenset({"docks"}),
    "NarrowPassage": frozenset({"entrances", "edges"}),
    "Crossing": frozenset({"robot_edges", "pedestrian_edges", "approaches", "exits"}),
}


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical(value: object) -> object:
    if isinstance(value, BaseGeometry):
        return {"wkb_le_hex": to_wkb(normalize(value), hex=True, byte_order=1)}
    if is_dataclass(value) and not isinstance(value, type):
        unordered = _UNORDERED_IDS.get(type(value).__name__, frozenset())
        return {
            field.name: (
                sorted(getattr(value, field.name))
                if field.name in unordered
                else _canonical(getattr(value, field.name))
            )
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=_json)
    if isinstance(value, tuple):
        items = [_canonical(item) for item in value]
        # Record inventories are unordered. Coordinates and directional traversals are ordered.
        return sorted(items, key=_json) if all(isinstance(item, dict) for item in items) else items
    return value


def facility_export(facility: Facility) -> bytes:
    """UTF-8 sorted compact JSON with normalized little-endian geometry WKB."""
    return _json(
        {"version": FACILITY_FINGERPRINT_VERSION, "facility": _canonical(facility)}
    ).encode("utf-8")


def facility_export_fingerprint(export: bytes) -> str:
    """Compute the fingerprint of the exact versioned facility export bytes."""
    return sha256(export).hexdigest()


def facility_fingerprint(facility: Facility) -> str:
    return facility_export_fingerprint(facility_export(facility))
