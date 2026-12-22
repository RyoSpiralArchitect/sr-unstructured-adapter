"""UTC instants shared by approval events and source-bound grants."""
from datetime import datetime, timezone
import re

_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                        r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])")


def instant(value):
    """Require an explicit, known offset. Reject precision that datetime would truncate."""
    if type(value) is not str or not _TIMESTAMP.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Use a timestamp with seconds and Z or a known UTC offset")
    try:
        timestamp = value.replace("Z", "+00:00")
        if "." in timestamp:
            # Python 3.10 accepts only three or six fractional digits.
            timestamp = timestamp[:20] + timestamp[20:-6].ljust(6, "0") + timestamp[-6:]
        return datetime.fromisoformat(timestamp).astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid or out-of-range approval timestamp") from exc


def utc(value):
    return value.isoformat().replace("+00:00", "Z")
