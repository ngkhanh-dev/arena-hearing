"""Online adapters for the fixed-pose H1 room likelihoods (V6B through V8D)."""

import heapq
import math
from collections import defaultdict
from statistics import median

import numpy as np

from arena_hearing.doorway_belief import UNKNOWN

ARMS = ("v6b", "v6c", "v7a", "v7b", "v8a", "v8b", "v8c", "v8d")


def circular(samples):
    z = sum(w * complex(math.cos(a), math.sin(a)) for a, w in samples)
    return math.atan2(z.imag, z.real) if abs(z) > 1e-10 else samples[-1][0]


def possible_paths(graph, start):
    """Enumerate simple paths. Keep all paths within one extra hop of shortest."""
    paths = defaultdict(list)
    queue = [(start, (start,), (), 0.0)]
    for node, visited, doors, length in queue:
        for neighbor, center in graph[node]:
            if neighbor in visited:
                continue
            trail = doors + (tuple(center),)
            if paths[neighbor] and len(trail) > len(paths[neighbor][0][0]) + 1:
                continue
            dist = length + (math.dist(doors[-1], center) if doors else 0)
            paths[neighbor].append((trail, dist))
            queue.append((neighbor, visited + (neighbor,), trail, dist))
    return paths


def direction(xy, door):
    return math.atan2(door[1] - xy[1], door[0] - xy[0])


def normalize(scores):
    if not scores:
        return {UNKNOWN: 1.0}
    total = sum(scores.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Bad likelihood")
    return {k: v / total for k, v in scores.items()}


def gap(a, b):
    return abs(math.remainder(a - b, math.tau))


def robust_heading(angles):
    """Circular medoid followed by a bounded-influence local mean."""
    center = min(angles, key=lambda a: sum(min(gap(a, b), 1) for b in angles))
    return circular([(a, 1 / (1 + (gap(a, center) / 0.12) ** 2)) for a in angles])


def spread_odds(angles, center, distance):
    """Tempered evidence for secondary transmission. No amplitude input."""
    if len(angles) < 2:
        return 1.0
    # Bearings are independent across events in V6A. Reject very large
    # deviations when interpreting jitter, not when scoring trials.
    sample = [math.remainder(h - center, math.tau) for h in angles if gap(h, center) < 0.1]
    if len(sample) < 2:
        return 1.0
    offset = median(sample)
    scatter = math.degrees(1.4826 * median(abs(a - offset) for a in sample))
    pivot = 0.15 * max(distance, 1.0) ** 0.5
    raw = math.log((scatter + 0.03) / (pivot + 0.03))
    confidence = min(1.0, (len(sample) - 1) / 3)
    return math.exp(confidence * max(-1.2, min(1.2, raw)))


class Routes:
    def __init__(self, graph, poses):
        self.xy = {room: graph.positions[idx] for room, idx in graph._room_members.items()}
        self.poses = poses
        self.start = {lid: graph.room_names[graph._cell_index[graph._cell_at(xy)]] for lid, xy in poses.items()}
        adjacency = defaultdict(list)
        self.frontier = graph.frontier_rooms
        for door in graph.observed_doors:
            sides = door["observed_room_ids"]
            if len(sides) == 2:
                a, b = sides
                adjacency[a].append((b, door["center_xy_m"]))
                adjacency[b].append((a, door["center_xy_m"]))
        self.paths = {lid: possible_paths(adjacency, room) for lid, room in self.start.items()}
        self.direct = {}
        self.trails = {}
        for lid, paths in self.paths.items():
            origin = self.poses[lid]
            cells = self.xy[self.start[lid]] - origin
            x, y = cells.T
            self.direct[lid] = np.arctan2(y, x)[x * x + y * y > 1e-10]
            for room, alternatives in paths.items():
                self.trails[lid, room] = [
                    (direction(origin, doors[0]), math.dist(origin, doors[0]), len(doors), length)
                    for doors, length in alternatives
                ]

    def evidence(self, lid, angles, use_spread):
        center = robust_heading(angles)
        # A single source in the listener's room can occupy any observed cell.
        local = self.direct[lid]
        residual = (local - center + math.pi) % math.tau - math.pi
        ray = float(np.sum(1 / (1 + (residual / 0.10) ** 2))) / max(1, len(local))
        scores = {UNKNOWN: 0.045, self.start[lid]: 0.018 + ray}
        for room in self.xy:
            if room == self.start[lid]:
                continue
            paths = self.trails.get((lid, room), ())
            if not paths:
                # Missing edges carry weak, uninformative support.
                scores[room] = 0.05
                continue
            weighted = total = 0.0
            for bearing, distance, hops, between in paths:
                err = gap(bearing, center)
                sigma = math.hypot(math.radians(5), math.atan2(0.35, distance))
                # Diffuse tail covers coherent reflection errors. A long
                # listener-to-door segment gives more angular selectivity.
                angular = 0.012 + 0.14 / sigma / (1 + (err / sigma) ** 2)
                w = math.exp(-min(80, (distance + between) / 4))
                depth = math.exp(-0.24 * (hops - 1) * max(1.0, distance))
                if use_spread and hops > 1:
                    depth *= spread_odds(angles, center, distance)
                weighted += w * angular * depth
                total += w
            scores[room] = weighted / total
        return normalize(scores)

    def localize(self, events, use_spread=False):
        readings = defaultdict(list)
        for e in events:
            if e["listener"] in self.paths and math.isfinite(e["projected"]):
                readings[e["listener"]].append(e["projected"])
        if not readings:
            return {UNKNOWN: 1.0}, {}
        independent = {k: self.evidence(k, v, use_spread) for k, v in readings.items()}
        return normalize({room: math.prod(r[room] for r in independent.values()) for room in (*self.xy, UNKNOWN)}), independent


def readings(model, events):
    for lid in model.poses:
        angles = [e["projected"] for e in events if e["listener"] == lid]
        if angles:
            center = robust_heading(angles)
            spread = median(gap(a, center) for a in angles)
            yield lid, center, spread, len(angles)


def joint_paths(model, events, frontier):
    """V7A. Integrate alternative routes with a weak path prior and shared endpoints."""
    scores = dict.fromkeys([*model.xy, UNKNOWN], 1.0)
    depth = {room: [] for room in model.xy}
    for lid, center, spread, count in readings(model, events):
        scores[UNKNOWN] *= 0.05
        for room in model.xy:
            if room == model.start[lid]:
                scores[room] *= model.evidence(lid, [center], False)[room]
                continue
            paths = model.trails.get((lid, room), ())
            if not paths:
                scores[room] *= 0.05
                continue
            best = 0.0
            for angle, distance, hops, length in paths:
                sigma = math.hypot(0.08, math.atan2(0.3, distance))
                angular = 0.01 + 0.15 / sigma / (1 + (gap(center, angle) / sigma) ** 2)
                penalty = -0.08 * distance
                if count >= 2:
                    penalty += max(-1, min(1, math.log((spread + 0.0005) / 0.003)))
                value = angular * math.exp((hops - 1) * penalty)
                if value > best:
                    best, steps = value, hops
            scores[room] *= best
            depth[room].append(steps)
    if not events:
        return {UNKNOWN: 1.0}
    # Multiple aligned two-hop routes converging on a common endpoint.
    for room, hops in depth.items():
        if len(hops) >= 2 and min(hops) > 1:
            scores[room] *= math.exp(0.2)
    return normalize(scores)


def frontier_mixture(model, events, frontier):
    """V7B. Mix V6 route evidence with an explicit unseen continuation."""
    mass, _ = model.localize(events, True)
    views = list(readings(model, events))
    if len(views) < 2:
        return mass
    support = []
    scatter = []
    for lid, center, spread, count in views:
        exits = {
            room
            for (listener, room), paths in model.trails.items()
            if listener == lid and any(gap(angle, center) < math.radians(7) for angle, _, _, _ in paths)
        }
        support.append(exits)
        if count >= 3:
            scatter.append(math.degrees(spread))
    common = set.intersection(*support)
    if frontier and not common and max(mass.values()) < 0.4:
        mass[UNKNOWN] += 0.5
    if len(scatter) == len(views) and min(scatter) > 0.16:
        deeper = {room for room in common if all(min(p[2] for p in model.trails[lid, room]) >= 2 for lid, *_ in views)}
        if deeper:
            for room in deeper:
                mass[room] *= 2
        elif common & frontier and len(set(model.start.values())) == 1:
            mass[UNKNOWN] += 1.0
    return normalize(mass)


class Portal:
    evidence = Routes.evidence
    localize = Routes.localize

    def __init__(self, graph, poses):
        self.xy = {room: graph.positions[idx] for room, idx in graph._room_members.items()}
        self.start, self.poses, self.paths, self.direct = {}, {}, {}, {}
        self.trails = defaultdict(list)
        self.frontier = set()
        for lid, xy in poses.items():
            cell = graph._cell_at(xy)
            if cell is None or graph.occupancy[cell] != 0:
                continue
            start = graph.room_names[graph._cell_index[cell]]
            if start not in self.xy:
                continue
            self.start[lid], self.poses[lid] = start, xy
            x, y = (self.xy[start] - xy).T
            self.direct[lid] = np.arctan2(y, x)[x * x + y * y > 1e-10]
            seeds = {i: d for i, hops, d, _ in graph._listener_paths(xy) if not hops}
            self.paths[lid] = seeds
            for i, distance in seeds.items():
                door = graph.openings[i]
                if door.frontier:
                    self.frontier.add(start)
                    continue
                # Keep a separate shortest path for each first crossing.
                queue = [(0.0, 1, door.partner)]
                seen, endpoints = set(), set()
                while queue:
                    length, hops, node = heapq.heappop(queue)
                    target = graph.openings[node]
                    if node in seen or target.room == start:
                        continue
                    seen.add(node)
                    if target.frontier:
                        self.frontier.add(target.room)
                        continue
                    if target.room not in endpoints:
                        endpoints.add(target.room)
                        self.trails[lid, target.room].append((direction(xy, door.xy), distance, hops, float(length)))
                    for j, cost, crosses in graph._opening_edges[node]:
                        if j not in seen:
                            heapq.heappush(queue, (length + cost, hops + crosses, j))


def score(graph, poses, events, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    model = (Portal if arm.startswith("v8") else Routes)(graph, poses)
    if arm in ("v6b", "v6c", "v8a", "v8b"):
        return model.localize(events, arm in ("v6c", "v8b"))[0]
    method = joint_paths if arm in ("v7a", "v8c") else frontier_mixture
    return method(model, events, model.frontier)


class BearingHistory:
    """Condition each new observation on recent bearings at the same pose."""

    def __init__(self, arm):
        self.arm = arm
        self.views = {}
        self.used = 0
        self.skipped = 0

    def update(self, graph, row, log_mass):
        self.views = {
            name: (pose, samples)
            for name, (pose, samples) in self.views.items()
            if row.stamp - samples[-1][0] <= 25 and self.valid(graph, pose)
        }
        if not self.valid(graph, row.xy):
            self.skipped += 1
            return
        pose, samples = self.views.get(row.robot, (row.xy, []))
        if math.dist(pose, row.xy) > 0.10:
            pose, samples = row.xy, []
        # Separate distinct acoustic directions for the two-caller mission.
        samples = [(stamp, angle) for stamp, angle in samples if row.stamp - stamp <= 25 and gap(angle, row.bearing) <= 0.10]
        self.views[row.robot] = pose, samples
        # Simultaneous onsets on other robots supply a second view.
        poses = {
            name: xy
            for name, (xy, history) in self.views.items()
            if name == row.robot or abs(history[-1][0] - row.stamp) <= 0.5
        }
        events = [{"listener": name, "projected": angle} for name in poses for _, angle in self.views[name][1]]
        prior = score(graph, poses, events, self.arm) if events else {}
        samples.append((row.stamp, row.bearing))
        events.append({"listener": row.robot, "projected": row.bearing})
        posterior = score(graph, poses, events, self.arm)
        for room, probability in posterior.items():
            likelihood = max(probability, 1e-12) / max(prior.get(room, 1.0), 1e-12)
            log_mass[graph.room_names == room] += math.log(likelihood)
        self.used += 1

    @staticmethod
    def valid(graph, xy):
        cell = graph._cell_at(xy)
        return (
            cell is not None and graph.occupancy[cell] == 0 and graph.room_names[graph._cell_index[cell]] in graph._room_members
        )
