"""Phase-zero, open-loop quiet windows for the one-worker tuning fixture."""

from dataclasses import dataclass

from arena_hearing.team_schedule import NS

FIXED = "fixed_quiet_period"
PERIOD = 10 * NS
COUNT = 30
HORIZON = COUNT * PERIOD
TICK = 33_300_000  # FlatSim Box2D clock step, in ns


@dataclass(frozen=True)
class QuietPlan:
    budget_ns: int
    reference: str

    def __post_init__(self) -> None:
        if type(self.budget_ns) is not int or not 0 <= self.budget_ns <= HORIZON:
            raise ValueError("expected a one-worker budget in [0, 300] seconds")
        if not self.reference.strip():
            raise ValueError("missing closed_form reference")

    @property
    def dwell(self) -> int:
        if not self.budget_ns:
            return 0
        quantum = COUNT * TICK
        ticks = max(1, (self.budget_ns + quantum // 2) // quantum)
        return min(PERIOD, ticks * TICK) if self.budget_ns < HORIZON else PERIOD

    def windows(self, start: int) -> tuple[tuple[int, int], ...]:
        if not self.dwell:
            return ()
        if self.dwell == PERIOD:
            return ((start, start + HORIZON),)
        return tuple((t, t + self.dwell) for t in range(start, start + HORIZON, PERIOD))
