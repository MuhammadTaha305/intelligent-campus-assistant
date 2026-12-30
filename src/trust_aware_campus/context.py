"""Adapters that connect Assignment 3 to the Smart University Campus artefacts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Tuple


@dataclass(frozen=True)
class SlotContext:
    day: str
    period: str
    scheduled_enrolment: int
    session_count: int
    locations: Tuple[str, ...]

    @property
    def high_scheduled_load(self) -> bool:
        return self.scheduled_enrolment >= 120

    @property
    def peak_period(self) -> bool:
        return self.period in {"P1", "P2", "P4"} and self.session_count >= 2

    @property
    def load_band(self) -> str:
        if self.scheduled_enrolment >= 120:
            return "high"
        if self.scheduled_enrolment >= 60:
            return "moderate"
        return "low"


class CampusContext:
    """Read the actual Assignment 2 timetable and Assignment 1 context snapshot."""

    def __init__(self, timetable_csv: str | Path, context_json: str | Path):
        self.timetable_csv = Path(timetable_csv)
        self.context_json = Path(context_json)
        if not self.timetable_csv.exists():
            raise FileNotFoundError(self.timetable_csv)
        if not self.context_json.exists():
            raise FileNotFoundError(self.context_json)

        self.metadata = json.loads(self.context_json.read_text(encoding="utf-8"))
        self.rows = self._load_timetable()
        self._slots = self._aggregate_slots()

    @classmethod
    def from_project_root(cls, project_root: str | Path) -> "CampusContext":
        root = Path(project_root)
        return cls(root / "data" / "timetable_full_campus.csv", root / "data" / "campus_context.json")

    def slot(self, day: str, period: str) -> SlotContext:
        key = (day, period)
        if key in self._slots:
            return self._slots[key]
        return SlotContext(day=day, period=period, scheduled_enrolment=0, session_count=0, locations=tuple())

    def active_slots(self) -> Tuple[SlotContext, ...]:
        return tuple(sorted(self._slots.values(), key=lambda s: (self._day_index(s.day), int(s.period[1:]))))

    def timetable_priors(self) -> Dict[str, float]:
        """Derive root priors from the five-day, five-period Assignment 2 schedule."""

        all_slots = [self.slot(day, f"P{period}") for day in ("Mon", "Tue", "Wed", "Thu", "Fri") for period in range(1, 6)]
        return {
            "p_high_scheduled_load": sum(slot.high_scheduled_load for slot in all_slots) / len(all_slots),
            "p_peak_period": sum(slot.peak_period for slot in all_slots) / len(all_slots),
        }

    def initial_occupancy_distribution(self, slot: SlotContext) -> Dict[str, float]:
        """Map scheduled enrolment to an HMM prior for the next teaching period."""

        if slot.load_band == "high":
            return {"Low": 0.04, "Moderate": 0.20, "High": 0.49, "Critical": 0.27}
        if slot.load_band == "moderate":
            return {"Low": 0.18, "Moderate": 0.46, "High": 0.28, "Critical": 0.08}
        return {"Low": 0.64, "Moderate": 0.26, "High": 0.08, "Critical": 0.02}

    def describe_integration(self) -> Dict[str, object]:
        return {
            "campus": self.metadata["campus_name"],
            "locations": self.metadata["assignment_1_locations"],
            "directed_connections": self.metadata["assignment_1_directed_connections"],
            "timetable_sessions": len(self.rows),
            "active_slots": len(self._slots),
            "highest_load": max((s.scheduled_enrolment for s in self._slots.values()), default=0),
            "highest_load_slots": [
                f"{s.day} {s.period}"
                for s in self._slots.values()
                if s.scheduled_enrolment == max(x.scheduled_enrolment for x in self._slots.values())
            ],
        }

    def _load_timetable(self) -> List[Mapping[str, str]]:
        with self.timetable_csv.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _aggregate_slots(self) -> Dict[Tuple[str, str], SlotContext]:
        totals: Dict[Tuple[str, str], Dict[str, object]] = {}
        for row in self.rows:
            key = (row["day"], row["period"])
            bucket = totals.setdefault(key, {"enrolment": 0, "count": 0, "locations": []})
            bucket["enrolment"] = int(bucket["enrolment"]) + int(row["size"])
            bucket["count"] = int(bucket["count"]) + 1
            locations = bucket["locations"]
            assert isinstance(locations, list)
            locations.append(row["campus_location"])

        return {
            key: SlotContext(
                day=key[0],
                period=key[1],
                scheduled_enrolment=int(value["enrolment"]),
                session_count=int(value["count"]),
                locations=tuple(sorted(set(value["locations"]))),
            )
            for key, value in totals.items()
        }

    @staticmethod
    def _day_index(day: str) -> int:
        return {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4}.get(day, 99)
