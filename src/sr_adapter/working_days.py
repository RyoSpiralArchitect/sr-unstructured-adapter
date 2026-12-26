"""Count local civil working days against explicit, bounded regional calendars."""
from datetime import date, timedelta
import json

from .knowledge import sha256
from .tables import canonical_json

_UK_PARTS = ("england-and-wales", "northern-ireland", "scotland")


def _date(value):
    if type(value) is not str or len(value) != 10:
        raise ValueError("Supply a local YYYY-MM-DD date")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Supply a local YYYY-MM-DD date")
    return parsed


def _mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate calendar field")
        result[key] = value
    return result


def uk_bank_holidays(data):
    """Select the three published divisions, retaining Scotland-only closures.

    Coverage is the intersection of calendar years present in all divisions.
    This checks structure, not whether a publisher omitted an individual date.
    Pin the official snapshot separately before using it as a policy input.
    """
    if type(data) is not bytes or not 0 < len(data) <= 1024 * 1024:
        raise ValueError("Supply up to 1 MiB of UK bank-holiday JSON")
    raw = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_mapping)
    if type(raw) is not dict or set(raw) != set(_UK_PARTS):
        raise ValueError("All three UK bank holiday divisions are required")
    regions, years = {}, []
    for key in _UK_PARTS:
        part = raw[key]
        if (type(part) is not dict or part.get("division") != key or type(part.get("events")) is not list
                or not part["events"]):
            raise ValueError("Invalid bank holiday division")
        dates = set()
        for event in part["events"]:
            if type(event) is not dict:
                raise ValueError("Invalid bank holiday")
            day = _date(event.get("date"))
            if day in dates:
                raise ValueError("Duplicate bank holiday within a division")
            dates.add(day)
        regions[key] = [d.isoformat() for d in sorted(dates)]
        years.append({d.year for d in dates})
    shared = set.intersection(*years)
    if not shared or max(shared) - min(shared) + 1 != len(shared):
        raise ValueError("Require continuous common calendar years")
    return {"holidays": regions, "valid_from": f"{min(shared):04d}-01-01",
            "valid_through": f"{max(shared):04d}-12-31", "source_sha256": sha256(data)}


def _closed_dates(holidays, source_sha256=None):
    if source_sha256 is not None and (
            type(source_sha256) is not str or len(source_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in source_sha256)):
        raise ValueError("Invalid calendar source digest")
    if type(holidays) is not dict or not 1 <= len(holidays) <= 64:
        raise ValueError("Supply the complete set of holiday regions")
    closed = {}
    for key, days in holidays.items():
        if (type(key) is not str or not key.strip() or len(key) > 96 or type(days) is not list
                or len(days) > 4096):
            raise ValueError("Supply regional lists of local dates")
        closed[key] = {_date(d) for d in days}
        if len(days) != len(closed[key]):
            raise ValueError("Duplicate holiday within a region")
    return closed


def working_day_window(start, count, *, holidays, valid_from, valid_through, source_sha256=None):
    """Count the first eligible day on or after start, plus the following working day.

    A weekend or a holiday in any supplied region closes a date. No default
    region, implicit time zone or extension beyond supplied dates is assumed.
    """
    day, lower, upper = map(_date, (start, valid_from, valid_through))
    closed = _closed_dates(holidays, source_sha256)
    if not lower <= day <= upper or type(count) is not int or not 1 <= count <= 366:
        raise ValueError("Choose 1..366 working days starting within the calendar")
    counted, skipped = [], []
    while True:
        regions = sorted(key for key, dates in closed.items() if day in dates)
        if day.weekday() >= 5 or regions:
            skipped.append({"date": day.isoformat(), "weekend": day.weekday() >= 5, "regions": regions})
        elif len(counted) < count:
            counted.append(day.isoformat())
        else:
            break
        if day >= upper:
            raise ValueError("Calendar coverage ends before the following working day")
        if len(skipped) > 3660:
            raise ValueError("Calendar traversal exceeds the supported bound")
        day += timedelta(days=1)
    identity = {"from": valid_from, "through": valid_through, "holidays": {k: sorted(v) for k, v in holidays.items()}}
    return {"calendar_id": sha256(canonical_json(identity)), "source_sha256": source_sha256,
            "start": start, "working_days": counted,
            "last_working_day": counted[-1], "next_working_day": day.isoformat(), "skipped": skipped}
