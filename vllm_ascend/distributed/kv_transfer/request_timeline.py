# SPDX-License-Identifier: Apache-2.0
"""When the engine reached the points of one request's path."""


class RequestTimeline:
    """When the engine reached the points of one request's path.

    A connector marks these points for every request, on the prefiller and
    on the decoder, and logs them in one line per request. A run then shows
    where a request's time went. The times are ``time.time()`` values in
    seconds: the two sides run on different machines, and their lines have
    to be put on one timeline.

    A point keeps the first time it is reached at. The scheduler looks a
    request up again when its first allocation fails, and the first lookup
    is the one the request waited for.

    On the prefiller, the worker hands a step's output back only once the
    push of that step is over (``wait_for_save``), so the scheduler sees a
    request finish after its KV was pushed. The last point of a prefiller's
    line is therefore the end of the computing and of the pushing together.
    """

    DECODER = "decoder"
    PREFILLER = "prefiller"

    # For each side, the points in order: the earlier point, the later
    # point, a name for the step, and what the step's time is measured from.
    _STEPS = {
        DECODER: (
            ("seen", "lookup", "lookup", ""),
            ("lookup", "allocated", "allocated", " after the lookup"),
            ("allocated", "kv ready", "kv ready", " after the allocation"),
            ("kv ready", "first step", "first step", " after that"),
        ),
        PREFILLER: (
            ("seen", "lookup", "lookup", ""),
            ("lookup", "allocated", "allocated", " after the lookup"),
            ("allocated", "finished", "compute and push finished", " after the allocation"),
        ),
    }

    def __init__(self, side: str, seen_at: float) -> None:
        self.side = side
        self.points: dict[str, float] = {"seen": seen_at}

    def mark(self, point: str, now: float) -> None:
        """Record that the engine reached ``point`` at ``now``."""
        self.points.setdefault(point, now)

    def milliseconds(self, earlier: str, later: str) -> int | None:
        """Whole milliseconds from ``earlier`` to ``later``, or None when one is missing."""
        if earlier not in self.points or later not in self.points:
            return None
        return round((self.points[later] - self.points[earlier]) * 1000)

    def describe(self) -> str:
        """The points reached so far, as the text of the request's log line.

        Each step's time is counted from the point before it. A point the
        request has not reached is named and said to be missing.
        """
        parts = [f"seen at {self.points['seen']:.3f}"]
        steps = self._STEPS[self.side]
        for earlier, later, name, measured_from in steps:
            milliseconds = self.milliseconds(earlier, later)
            if milliseconds is None:
                parts.append(f"{name} not reached")
            else:
                parts.append(f"{name} {milliseconds} ms{measured_from}")
        total = self.milliseconds("seen", steps[-1][1])
        if total is not None:
            parts.append(f"in all {total} ms")
        return "; ".join(parts)
