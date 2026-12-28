"""Translate observed team state and closed-form decisions into executor actions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from arena_hearing.closed_form import Decision, Detection, Listener, Pause, Room, Settings, TeamBelief, Worker, decide
from arena_hearing.doorway_belief import XY
from arena_hearing.fixed_quiet import FIXED, PERIOD, QuietPlan
from arena_hearing.observed_rooms import Grid, ObservedRooms, fuse
from arena_hearing.team_schedule import NS, Action, ListeningWindow

POLICY = "closed_form"


@dataclass
class GuardedPause:
    action: Action
    windows: tuple[ListeningWindow, ...]
    accepted: bool = False
    interrupted: bool = False


@dataclass
class Schedule:
    episode: int
    start: int
    conf: Settings
    resolution: float
    occupied: int
    belief: TeamBelief = field(init=False)
    geometry: ObservedRooms | None = None
    local_geometry: dict[str, tuple[int, ObservedRooms]] = field(default_factory=dict, init=False)
    found: int = 0
    sequence: int = 0
    last: int = -1
    revisions: tuple[tuple[str, int], ...] = ()
    goals: dict[str, XY] = field(default_factory=dict)
    recent: dict[str, list[XY]] = field(default_factory=dict)
    pending: dict[str, int | None] = field(default_factory=dict)
    listen_actions: dict[str, Action] = field(default_factory=dict)
    guarded_pauses: dict[str, GuardedPause] = field(default_factory=dict)
    cues: tuple[str, ...] = ()
    pauses: tuple[Pause, ...] = ()
    role_intents: dict[str, str] = field(default_factory=dict)
    paused_from: dict[str, int] = field(default_factory=dict)
    paused_ns: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.belief = TeamBelief(self.conf)

    fixed: QuietPlan | None = None

    @property
    def policy(self) -> str:
        return FIXED if self.fixed else POLICY

    def quiet_actions(self, robots: list[str], worker: str) -> list[Action]:
        if self.fixed is None:
            return []
        actions = []
        for left, right in self.fixed.windows(self.start):
            # Reserve braking time before the absolute window. Never slide
            # a late window to line up with detections or Nav2 callbacks.
            brake = max(self.start, left - min(NS, PERIOD - self.fixed.dwell))
            for name in sorted(robots):
                actions.append(self.action(name, "listen", brake, right, "fixed team quiet", duration_ns=right-brake))
            actions.append(self.action(worker, "pause", left, right, "fixed team quiet", duration_ns=right-left))
        return actions

    def action(self, actor: str, kind: str, now: int, expiry: int, reason: str, **fields: object) -> Action:
        self.sequence += 1
        return Action.parse(dict(episode_id=self.episode, sequence=self.sequence, action_id=f"{self.sequence:08d}", policy=self.policy, actor=actor, at_ns=now, expires_ns=expiry, kind=kind, reason=reason, **fields))

    def seen_event(self, event: dict[str, object]) -> None:
        if event.get("episode_id") != self.episode:
            return
        who, stamp = event.get("actor"), event.get("sim_ns")
        if not isinstance(who, str) or type(stamp) is not int:
            return
        if event.get("event") == "worker_applied":
            if event.get("working") is False:
                self.paused_from.setdefault(who, stamp)
                ids = event.get("pause_ids")
                if isinstance(ids, list):
                    for request in self.guarded_pauses.values():
                        if request.action.actor == who and request.action.request_id in ids:
                            request.accepted = True
            elif who in self.paused_from:
                self.paused_ns[who] = self.paused_ns.get(who, 0) + max(0, stamp - self.paused_from.pop(who))
        if event.get("policy") != self.policy:
            return
        action_id = event.get("action_id")
        if event.get("kind") == "pause" and isinstance(action_id, str) and (pause := self.guarded_pauses.get(action_id)) is not None:
            if event["event"] in ("acknowledged", "applied"):
                pause.accepted = True
            elif event["event"] == "interrupted" and event.get("detail") == "listen_window_lost":
                pause.interrupted = True
            elif event["event"] in ("rejected", "ended"):
                self.guarded_pauses.pop(action_id)
        if event.get("kind") == "listen" and who in self.pending and action_id == self.listen_actions[who].action_id:
            if event.get("detail") == "stationary":
                self.pending[who] = stamp
            elif event["event"] in ("ended", "rejected", "interrupted"):
                self.pending.pop(who)
                self.listen_actions.pop(who)
        if event.get("kind") == "role" and event.get("event") in ("applied", "rejected", "ended"):
            self.role_intents.pop(who, None)
        if event.get("kind") == "goal" and event.get("event") in ("nav_terminal", "rejected"):
            if event.get("detail") not in ("canceled", "superseded"):
                self.goals.pop(who, None)

    def budget(self, now: int) -> dict[str, float]:
        names = self.paused_ns.keys() | self.paused_from.keys()
        return {name: (self.paused_ns.get(name, 0) + max(0, now - self.paused_from.get(name, now))) / NS for name in sorted(names)}

    def listening_for(self, action: Action) -> tuple[ListeningWindow, ...]:
        pause = self.guarded_pauses.get(action.action_id)
        return pause.windows if pause is not None else ()

    def _resume_interrupted(self, now: int, deadline: int) -> list[Action]:
        actions = []
        for key, pause in list(self.guarded_pauses.items()):
            end = min(deadline, pause.action.expires_ns)
            if now >= end:
                del self.guarded_pauses[key]
            elif pause.interrupted and pause.accepted:
                actions.append(self.action(pause.action.actor, "resume", now, end, "worker pause lost its listening window", pause_id=pause.action.request_id))
                del self.guarded_pauses[key]
        return actions

    def step(
        self,
        now: int,
        remaining: int,
        maps: dict[str, tuple[int, Grid]],
        listeners: tuple[Listener, ...],
        workers: tuple[Worker, ...],
        detections: tuple[Detection, ...],
    ) -> tuple[list[Action], dict[str, object] | None]:
        if remaining <= 0:
            return [], None
        deadline = now + remaining
        actions = self._resume_interrupted(now, deadline)
        if not listeners:
            return actions, None
        if self.pending and all(stamp is not None for stamp in self.pending.values()) and (self.pauses or self.cues):
            active = {name: ListeningWindow(self.listen_actions[name], stamp) for name, stamp in self.pending.items() if stamp is not None}
            for name in self.cues:
                if name in active and active[name].end_ns - now > self.conf.answer_delay * NS:
                    actions.append(self.action(name, "call_out", now, min(deadline, now + NS), "closed-form cue at stationary listen"))
            for pause in self.pauses:
                start = now + int(pause.start * NS)
                windows = tuple(active[name] for name in pause.listeners if name in active)
                end = min(deadline, now + int(pause.end * NS), max((window.end_ns for window in windows), default=now))
                if end - start > NS // 10:
                    action = self.action(pause.worker, "pause", start, end, "pause aligned to predicted call or cue answer", duration_ns=end - start)
                    self.guarded_pauses[action.action_id] = GuardedPause(action, windows)
                    actions.append(action)
            self.pauses, self.cues = (), ()
            return actions, None
        if self.last >= 0 and now - self.last < NS:
            return actions, None
        self.last = now
        revisions = tuple(sorted((name, revision) for name, (revision, _) in maps.items()))
        if revisions != self.revisions or self.geometry is None:
            self.revisions = revisions
            joined = fuse(tuple(maps[name][1] for name, _ in revisions), self.resolution, self.occupied)
            old = self.geometry
            if joined is not None and (old is None or old.grid.origin != joined.origin or not np.array_equal(old.grid.data, joined.data)):
                self.geometry = ObservedRooms(joined, old)
                self.belief.set_graph(self.geometry.graph)
            elif joined is None:
                self.geometry = None
        geometry = self.geometry
        if geometry is None:
            return actions, None
        nav = {r.name: geometry.distances(r.xy) for r in listeners}
        missing = self.belief.update(now / NS, listeners, workers, detections)
        decision = decide(geometry, self.belief, self.found, now / NS, remaining / NS, listeners, workers, nav, rank_only=self.fixed is not None) if not self.pending else Decision((), (), (), ())
        diagnostics: dict[str, object] = dict(
            event=f"{self.policy}_decision",
            policy=self.policy,
            episode_id=self.episode,
            sim_ns=now,
            remaining_callers=max(self.conf.caller_prior - self.found, 0),
            period_s=self.belief.period,
            room_mass=geometry.graph.room_mass(np.log(np.maximum(self.belief.intensity(self.found), 1e-300))),
            rooms=[dict(room=row.name, mass=row.mass, distance_m=row.distance, savings_s=row.savings) for row in decision.rooms],
            candidates=decision.scores,
            audio_dropout=missing,
            arm=self.conf.arm,
            bearings_used=self.belief.history.used if self.belief.history else 0,
            bearings_skipped=self.belief.history.skipped if self.belief.history else 0,
            observed_doors=len(geometry.door_approaches),
            listener_eligibility=decision.listener_eligibility,
            map_revisions=dict(revisions),
        )
        if self.pending:
            diagnostics["reason"] = "listen_in_progress"
            return actions, diagnostics
        assigned = {stop.robot for stop in decision.stops}
        safe_approaches = geometry.approach_cells & (geometry.clearance >= self.conf.clearance)
        staging = sorted(
            (float(np.min(nav[robot.name][safe_approaches], initial=np.inf)), robot.role != "listener", robot.name)
            for robot in listeners if robot.name not in assigned
        )
        if self.fixed is None:
            assigned.update(name for _, _, name in staging[: max(0, len(listeners) - 1 - len(assigned))])
        roles = {robot.name: "listener" if robot.name in assigned else "searcher" for robot in listeners}
        diagnostics["roles"] = roles
        for robot in listeners:
            role = roles[robot.name]
            if robot.role != role and robot.name not in self.role_intents:
                self.role_intents[robot.name] = role
                actions.append(self.action(robot.name, "role", now, min(deadline, now + 2 * NS), "maintain a searcher while listeners stage at openings", role=role))
        for stop in decision.stops:
            length = int(stop.dwell * NS)
            self.pending[stop.robot] = None
            action = self.action(stop.robot, "listen", now, min(deadline, now + length + 3 * NS), f"positive marginal gain at {stop.door}", duration_ns=length)
            self.listen_actions[stop.robot] = action
            actions.append(action)
        self.cues = tuple(stop.robot for stop in decision.stops if stop.cue)
        self.pauses = decision.pauses
        if decision.stops:
            diagnostics["reason"] = "positive_stop_gain"
            return actions, diagnostics
        diagnostics["reason"] = "drive_or_observed_frontier"
        if remaining <= NS:
            return actions, diagnostics
        claims = list(self.goals.values())
        for robot in listeners:
            if not robot.ready or robot.name in self.goals:
                continue
            target = self._target(geometry, nav[robot.name], robot.name, claims, decision.rooms, stage=roles[robot.name] == "listener")
            if target is None and robot.name in maps and not np.any(np.isfinite(nav[robot.name])):
                local = self._local_map(robot.name, *maps[robot.name])
                if local is not None:
                    target = self._target(local, local.distances(robot.xy), robot.name, claims, (), stage=False)
            if target is None:
                continue
            self.goals[robot.name] = target
            self.recent.setdefault(robot.name, []).append(target)
            claims.append(target)
            yaw = math.atan2(target[1] - robot.xy[1], target[0] - robot.xy[0])
            actions.append(self.action(robot.name, "goal", now, min(deadline, now + 3 * NS), "observed frontier or ranked room", target=[*target, yaw]))
        return actions, diagnostics

    def _local_map(self, name: str, revision: int, grid: Grid) -> ObservedRooms | None:
        cached = self.local_geometry.get(name)
        if cached is not None and cached[0] == revision:
            return cached[1]
        joined = fuse((grid,), self.resolution, self.occupied)
        if joined is None:
            return None
        previous = cached[1] if cached is not None else None
        if previous is None or previous.grid.origin != joined.origin or not np.array_equal(previous.grid.data, joined.data):
            previous = ObservedRooms(joined, previous)
        self.local_geometry[name] = revision, previous
        return previous

    def _target(self, geometry: ObservedRooms, lengths: np.ndarray, name: str, claims: list[XY], rooms: tuple[Room, ...], *, stage: bool) -> XY | None:
        points = geometry.graph.positions
        valid = np.isfinite(lengths) & (lengths >= 0.55) & (geometry.clearance >= self.conf.clearance)
        for point in (*claims, *self.recent.get(name, [])[-12:]):
            valid &= np.linalg.norm(points - point, axis=1) >= 0.55
        if stage:
            # Prefer a goal inside the listen radius to allow for Nav2's goal tolerance.
            for approaches in (geometry.inner_approach_cells, geometry.approach_cells):
                if np.any(valid & approaches):
                    index = int(np.argmin(np.where(valid & approaches, lengths, np.inf)))
                    return float(points[index, 0]), float(points[index, 1])
        if np.any(valid & geometry.frontier):
            index = int(np.argmin(np.where(valid & geometry.frontier, lengths, np.inf)))
            return float(points[index, 0]), float(points[index, 1])
        for room in rooms:
            candidates = valid & (geometry.graph.room_names[:-1] == room.name)
            if np.any(candidates):
                index = int(np.argmax(np.where(candidates, self.belief.log_mass[:-1], -np.inf)))
                return float(points[index, 0]), float(points[index, 1])
        return None
