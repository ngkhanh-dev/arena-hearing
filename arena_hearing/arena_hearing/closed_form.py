"""Online team belief and closed-form listening decisions, with no ROS inputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
from scipy.special import expit, logsumexp

from arena_hearing.doorway_belief import XY, DoorwayGraph, RouteField
from arena_hearing.observed_rooms import ObservedRooms
from arena_hearing.room_likelihood import BearingHistory


@dataclass(frozen=True)
class Settings:
    speed: float = 0.5
    braking: float = 1.0
    pause_cost: float = 0.25
    call_db: float = 60.0
    ambient_db: float = 40.0
    ego_db: float = 55.0
    worker_db: float = 75.0
    door_loss_db: float = 8.0
    midpoint_db: float = 4.0
    width_db: float = 4.0
    moving_gate_db: float = 4.0
    tau: float = 35.0
    caller_prior: int = 2
    answer_delay: float = 1.0
    call_window: float = 2.0
    clearance: float = 0.27
    allow_cue: bool = True
    arm: str = ""


@dataclass(frozen=True)
class Detection:
    robot: str
    xy: XY
    bearing: float
    stamp: float
    event_id: str


@dataclass(frozen=True)
class Listener:
    name: str
    xy: XY
    stationary: bool
    audio: bool
    ready: bool = True
    role: str = "searcher"
    silence_coverage: tuple[float, float] | None = None


@dataclass(frozen=True)
class Worker:
    name: str
    xy: XY
    working: bool | None


def margin(field: RouteField, xy: XY, moving: bool, workers: tuple[Worker, ...], quiet: frozenset[str], conf: Settings) -> np.ndarray:
    # Unknown state is treated as potentially working. Configured stationary noise is ambient.
    noise = 10 ** (conf.ambient_db / 10) + (10 ** (conf.ego_db / 10) if moving else 0.0)
    for worker in workers:
        if worker.name not in quiet and worker.working is not False:
            distance = max(math.dist(xy, worker.xy), conf.clearance)
            noise += 10 ** (conf.worker_db / 10) / distance**2
    return conf.call_db - 20 * np.log10(np.maximum(field.distance_m, 1)) - field.openings * conf.door_loss_db - 10 * math.log10(noise)


def probability(margin_db: np.ndarray, moving: bool, conf: Settings) -> np.ndarray:
    return expit((margin_db - conf.midpoint_db - (conf.moving_gate_db if moving else 0.0)) / conf.width_db)


class TeamBelief:
    def __init__(self, conf: Settings) -> None:
        self.conf = conf
        self.history = BearingHistory(conf.arm) if conf.arm else None
        self.graph: DoorwayGraph | None = None
        self.log_mass = np.zeros(1)
        self.last_time: float | None = None
        self.last_call: float | None = None
        self.gaps: list[float] = []
        self.seen: set[tuple[str, float, str]] = set()

    @property
    def period(self) -> float:
        return float(np.mean(self.gaps[-12:])) if len(self.gaps) >= 2 else 15.0

    def set_graph(self, graph: DoorwayGraph) -> None:
        self.log_mass = graph.migrate(self.graph, self.log_mass) if self.graph is not None else np.full(len(graph.room_names), -math.log(len(graph.room_names)))
        self.graph = graph

    def update(self, now: float, listeners: tuple[Listener, ...], workers: tuple[Worker, ...], detections: tuple[Detection, ...]) -> list[str]:
        graph = self.graph
        if graph is None:
            return []
        previous = self.last_time if self.last_time is not None else now
        elapsed = now - previous
        self.last_time = now
        prior = -math.log(len(self.log_mass))
        carry = math.exp(-elapsed / self.conf.tau)
        self.log_mass = carry * self.log_mass + (1 - carry) * prior
        heard: set[str] = set()
        for row in sorted(detections, key=lambda d: (d.stamp, d.robot, d.event_id)):
            key = row.robot, row.stamp, row.event_id
            if key in self.seen:
                continue
            self.seen.add(key)
            heard.add(row.robot)
            # Multiple independent bearings still contribute to the same call.
            if self.last_call is None or row.stamp - self.last_call >= 0.5:
                if self.last_call is not None:
                    self.gaps.append(row.stamp - self.last_call)
                self.last_call = row.stamp
            if self.history is not None:
                self.history.update(graph, row, self.log_mass)
                continue
            field, _ = graph.routes(row.xy, self.conf.door_loss_db)
            p = probability(margin(field, row.xy, False, workers, frozenset(), self.conf), False, self.conf)
            valid = np.isfinite(field.heading_rad)
            valid[-1] = False  # unknown receives its prior until further space is observed
            wrap = (row.bearing - field.heading_rad[valid] + math.pi) % (2 * math.pi) - math.pi
            self.log_mass[valid] += np.log(np.maximum(p[valid], 1e-12)) + np.log(0.05 + np.exp(-0.5 * (wrap / 0.45) ** 2))
        dropouts = []
        for listener in listeners:
            if not listener.audio or elapsed > 1.5:
                dropouts.append(listener.name)
            elif listener.stationary and listener.name not in heard and listener.silence_coverage is not None:
                start, end = listener.silence_coverage
                covered = min(now, end) - max(previous, start)
                if covered <= 0.0:
                    continue
                field, _ = graph.routes(listener.xy, self.conf.door_loss_db)
                p = probability(margin(field, listener.xy, False, workers, frozenset(), self.conf), False, self.conf)
                p[-1] = 0.0
                self.log_mass -= p * covered / self.period
        self.log_mass -= cast(float, logsumexp(self.log_mass))
        return dropouts

    def intensity(self, found: int) -> np.ndarray:
        return max(self.conf.caller_prior - found, 1e-3) * np.exp(self.log_mass)


@dataclass(frozen=True)
class Room:
    name: str
    mass: float
    distance: float
    savings: float


def rank_rooms(names: np.ndarray, intensity: np.ndarray, distances: np.ndarray, speed: float) -> tuple[Room, ...]:
    ordered = []
    for name in sorted(set(names)):
        mask = (names == name) & np.isfinite(distances)
        weight = intensity[mask]
        mass = float(intensity[names == name].sum())
        if weight.sum() > 0:
            distance = max(0.05, float(np.average(distances[mask], weights=weight)))
            ordered.append((name, mass, distance))
    result, travelled = [], 0.0
    for name, mass, distance in sorted(ordered, key=lambda row: (-row[1] / row[2], row[0])):
        result.append(Room(name, mass, distance, 2 * travelled / speed))
        travelled += distance
    return tuple(result)


def utility(rooms: tuple[Room, ...], hearing: np.ndarray, drive: np.ndarray, cost: float) -> tuple[float, float, float]:
    value = float(np.dot([r.mass * r.savings for r in rooms], hearing - drive))
    return value, cost, value - cost


@dataclass(frozen=True)
class Stop:
    robot: str
    door: str
    dwell: float
    due: float
    cue: bool


@dataclass(frozen=True)
class Pause:
    worker: str
    start: float
    end: float
    listeners: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    stops: tuple[Stop, ...]
    pauses: tuple[Pause, ...]
    scores: tuple[dict[str, object], ...]
    rooms: tuple[Room, ...]
    listener_eligibility: dict[str, str] = field(default_factory=dict)


def decide(
    geometry: ObservedRooms,
    belief: TeamBelief,
    found: int,
    now: float,
    remaining: float,
    listeners: tuple[Listener, ...],
    workers: tuple[Worker, ...],
    nav: dict[str, np.ndarray],
    *, rank_only: bool = False,
) -> Decision:
    conf, graph = belief.conf, geometry.graph
    mass = belief.intensity(found)
    ranked_from = [nav[r.name] for r in listeners if r.role == "searcher" and np.any(np.isfinite(nav[r.name]))]
    if not ranked_from:
        ranked_from = list(nav.values())
    if not ranked_from:
        return Decision((), (), (), ())
    known = np.min(ranked_from, axis=0)
    unknown_entry = float(np.min(known[geometry.frontier], initial=np.inf))
    distances = np.append(known, unknown_entry)
    rooms = rank_rooms(graph.room_names, mass, distances, conf.speed)
    if rank_only or not rooms:
        return Decision((), (), (), rooms)
    masks = [(graph.room_names == row.name) for row in rooms]
    fields = {r.name: graph.routes(r.xy, conf.door_loss_db)[0] for r in listeners}
    poses = {r.name: r.xy for r in listeners}
    horizon = min(remaining, 6.0)
    period = belief.period
    probabilities: dict[tuple[str, bool, frozenset[str]], np.ndarray] = {}
    driving_workers = tuple(replace(worker, working=True) for worker in workers)

    def rates(name: str, moving: bool, quiet: frozenset[str]) -> np.ndarray:
        key = name, moving, quiet
        if key not in probabilities:
            margins = margin(fields[name], poses[name], moving, driving_workers if moving else workers, quiet, conf)
            means = []
            for mask in masks:
                valid = mask & np.isfinite(margins) & (mass > 0)
                means.append(float(np.average(margins[valid], weights=mass[valid])) if np.any(valid) else -np.inf)
            probabilities[key] = probability(np.asarray(means), moving, conf) / period
        return probabilities[key]

    empty: frozenset[str] = frozenset()
    drive_rate = {r.name: rates(r.name, True, empty) for r in listeners}
    drive = -np.expm1(-horizon * sum(drive_rate.values(), start=np.zeros(len(rooms))))

    def score(stops: tuple[Stop, ...], pauses: tuple[Pause, ...]) -> tuple[float, float, float]:
        hazard = horizon * sum(drive_rate.values(), start=np.zeros(len(rooms)))
        for stop in stops:
            hazard -= stop.dwell * drive_rate[stop.robot]
            # Split exposure at the boundaries of any worker pause.
            edges = sorted({stop.due, stop.dwell, *(edge for pause in pauses for edge in (pause.start, pause.end) if stop.due < edge < stop.dwell)})
            for start, end in zip(edges[:-1], edges[1:], strict=True):
                quiet = frozenset(pause.worker for pause in pauses if pause.start <= start < pause.end)
                hazard += (end - start) * rates(stop.robot, False, quiet)
        cost = sum(s.dwell + conf.speed / conf.braking for s in stops) + conf.pause_cost * sum(pause.end - pause.start for pause in pauses)
        return utility(rooms, -np.expm1(-hazard), drive, cost)

    natural = max(0.0, period - (now - belief.last_call)) if belief.last_call is not None else period
    candidates = []
    eligibility: dict[str, str] = {}
    for r in sorted(listeners, key=lambda item: (item.role, item.name)):
        index = geometry.index(r.xy)
        if not r.ready:
            eligibility[r.name] = "unavailable"
            continue
        if not r.audio:
            eligibility[r.name] = "audio_stale"
            continue
        if index < 0 or geometry.clearance[index] < conf.clearance:
            eligibility[r.name] = "unsafe_pose"
            continue
        eligibility[r.name] = "no_nearby_observed_door"
        for door, approach in geometry.door_approaches.items():
            if index not in approach or math.dist(r.xy, geometry.doors[door]) > geometry.listen_radius:
                continue
            if eligibility[r.name] != "scored":
                eligibility[r.name] = "no_listening_window"
            for dwell in (2.0, 4.0, 6.0):
                if dwell + conf.speed / conf.braking > remaining:
                    continue
                for due, cue in ((natural, False), (conf.answer_delay, True)):
                    if due < dwell and (conf.allow_cue or not cue):
                        candidates.append(Stop(r.name, door, dwell, due, cue))
                        eligibility[r.name] = "scored"

    chosen: tuple[Stop, ...] = ()
    pauses: tuple[Pause, ...] = ()
    scores: list[dict[str, object]] = []
    base = 0.0
    while candidates and len(chosen) < max(1, len(listeners) - 1):
        best, gain, best_row = None, 1e-9, None
        for candidate in candidates:
            v, c, u = score((*chosen, candidate), pauses)
            row: dict[str, object] = dict(kind="listen", actor=candidate.robot, door=candidate.door, dwell_s=candidate.dwell, due_s=candidate.due, cue=candidate.cue, value_s=v, cost_s=c, gain_s=u - base, selected=False, reason="nonpositive_gain" if u - base <= 1e-9 else "lower_marginal_gain")
            scores.append(row)
            if u - base > gain:
                best, gain, best_row = candidate, u - base, row
        if best is None or best_row is None:
            break
        best_row["selected"] = True
        best_row["reason"] = "maximum_positive_marginal_gain"
        chosen = (*chosen, best)
        base += gain
        candidates = [item for item in candidates if item.robot != best.robot and item.door != best.door]
    workers_left = [w.name for w in sorted(workers, key=lambda item: item.name) if w.working is True]
    while chosen and workers_left:
        best_pause, gain, best_row = None, 1e-9, None
        for worker in workers_left:
            for start, end in sorted({(item.due, min(item.dwell, item.due + conf.call_window)) for item in chosen}):
                listeners_covering_pause = tuple(sorted(stop.robot for stop in chosen if stop.due <= start and stop.dwell >= end))
                pause = Pause(worker, start, end, listeners_covering_pause)
                v, c, u = score(chosen, (*pauses, pause))
                pause_row: dict[str, object] = dict(kind="pause", actor=worker, due_s=start, dwell_s=end - start, value_s=v, cost_s=c, gain_s=u - base, selected=False, reason="nonpositive_gain" if u - base <= 1e-9 else "lower_marginal_gain")
                scores.append(pause_row)
                if u - base > gain:
                    best_pause, gain, best_row = pause, u - base, pause_row
        if best_pause is None or best_row is None:
            break
        best_row["selected"] = True
        best_row["reason"] = "maximum_positive_marginal_gain"
        pauses = (*pauses, best_pause)
        base += gain
        workers_left.remove(best_pause.worker)
    return Decision(chosen, pauses, tuple(scores), rooms, eligibility)
