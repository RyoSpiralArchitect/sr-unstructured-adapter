"""Bounded positive coverage requirements for fixed recovery offers."""

from datetime import timedelta


class Coverage:
    """An alternative enumeration for explicitly required sets of job IDs.

    Each group is a slot with at most one selection. Any completion of a
    prefix uses only later groups. A clause requires one ID in its list.
    All clauses must hold. Never infer a clause from previous outcomes.
    """

    state_limit = 32768

    def __init__(self, clauses, groups, actions, impacts, start, release, deadline):
        self.clauses = [frozenset(c) for c in clauses]
        if set().union(*self.clauses) - actions.keys():
            raise ValueError("Requirements must name offered recovery actions")
        self.elapsed = {
            k: (max(when, release) - start) // timedelta(microseconds=1) for k, (when, _) in actions.items()
        }
        self.effort = {k: effort for k, (_, effort) in actions.items()}
        self.impacts = impacts
        self.late_release = release > deadline

        def priority(group):
            covers = [i for i, c in enumerate(self.clauses) if not c.isdisjoint(group)]
            return (min(covers, default=len(self.clauses)), -len(covers))

        # Put related groups near one another and try broader offers first.
        # The caller restores chronological order before evaluating a trial.
        self.groups = sorted(groups, key=priority)
        self.available = [frozenset()] * (len(groups) + 1)
        for n in reversed(range(len(groups))):
            self.available[n] = self.available[n + 1].union(self.groups[n])
        self.visited = self.uncovered = self.dominated = 0

    def _bound(self, keys, missing, frontier, best_count):
        # Packing disjoint unmet clauses provides a lower bound on the
        # additional jobs. Counting overlapping clauses would be unsound.
        count = len(keys)
        used = set()
        for group in sorted(missing, key=len):
            if used.isdisjoint(group):
                used.update(group)
                count += 1
        if count <= best_count:
            return False  # Even an inferior cost vector can be a minimum-count tie.

        def least_possible(values):
            floor = max((values[k] for k in keys), default=0)
            for clause in missing:
                floor = max(floor, min(values[k] for k in clause))
            return floor

        elapsed = least_possible(self.elapsed)
        peak = least_possible(self.effort)
        touched = len(set().union(*(self.impacts[k] for k in keys)))
        for plan in frontier:
            cost = plan["cost"]
            if (
                cost["changes"] < count
                and cost["elapsed_us"] <= elapsed
                and cost["peak_minutes"] <= peak
                and cost["impact_count"] <= touched
            ):
                return True
        return False

    def branch(self, keys, offset, size, frontier, minimum):
        """Return a subtree skip count and which next actions help unmet clauses."""
        self.visited += 1
        if not keys and self.late_release:
            # A release after the last possible deadline rules out all work.
            # Record the root deadline conflict without a domain call.
            return 0, set()
        missing = [c & self.available[offset] for c in self.clauses if c.isdisjoint(keys)]
        if any(not c for c in missing):
            self.uncovered += size
            return size, None
        if minimum and self._bound(keys, missing, frontier, len(minimum[0])):
            self.dominated += size
            return size, None
        if missing:
            self.uncovered += 1
            return 1, set().union(*missing)
        return 0, set()

    def stats(self):
        return {
            "state_limit": self.state_limit,
            "visited": self.visited,
            "uncovered": self.uncovered,
            "dominated": self.dominated,
        }
