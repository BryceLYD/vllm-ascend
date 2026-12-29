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

    A prefiller's line has one more item after its total: when the KV pool
    stored the request. The pool stores a request after it has finished, in
    a thread of the worker, so the worker reports when that happened and
    the scheduler adds it to the line. It says how long after the store was
    queued the request was in the pool, how long the store itself took, and
    how much of that was waiting behind the stores of other requests.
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
        # When the KV pool stored the request on the prefiller, as the worker
        # reported it: queued at, started at, done at, and whether it succeeded.
        self.stored: tuple[float, float, float, bool] | None = None

    def mark(self, point: str, now: float) -> None:
        """Record that the engine reached ``point`` at ``now``."""
        self.points.setdefault(point, now)

    def mark_stored(self, queued_at: float, started_at: float, done_at: float, succeeded: bool) -> None:
        """Record when the KV pool stored the request, as the worker reported it."""
        self.stored = (queued_at, started_at, done_at, succeeded)
        self.points.setdefault("stored", done_at)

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
        return "; ".join(parts) + self.describe_store()

    def describe_store(self) -> str:
        """The store of the request into the KV pool, as the end of a prefiller's line.

        Nothing on a decoder, and nothing before the request has finished.
        Once it has, the line says when the pool stored it; a store the
        worker has not reported is said to be missing.
        """
        if self.side != self.PREFILLER or "finished" not in self.points:
            return ""
        if self.stored is None:
            return "; stored into the pool not reported"
        queued_at, started_at, done_at, succeeded = self.stored
        waited = max(round((started_at - queued_at) * 1000), 0)
        took = max(round((done_at - started_at) * 1000), 0)
        in_pool = max(round((done_at - queued_at) * 1000), 0)
        return (
            f"; stored into the pool {in_pool} ms after the store was queued"
            f" (the store itself took {took} ms, {waited} ms of it waiting behind other stores"
            f"{'' if succeeded else ', failed'})"
        )
