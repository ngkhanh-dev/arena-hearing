"""Room localization from timestamped bearings and an observed map."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, cast

import attrs
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit, logsumexp

if TYPE_CHECKING:
    from arena_hearing.doorway_evaluation import Bearing, Snapshot

UNKNOWN = "unknown"
NS_PER_S = 1_000_000_000
EPS = 1e-12
INITIAL_CALL_PERIOD_S = 15.0
DOORWAY = ("doorway", "")
FREE_SPACE = ("free_space", "")

type XY = tuple[float, float]
type Cell = tuple[int, int]
type Interval = tuple[int, int]


@attrs.frozen
class HearingModel:
    margin_db: float
    width_db: float
    ambient_db: float
    opening_loss_db: float
    call_level_db: float = 60.0

    def __attrs_post_init__(self) -> None:
        if not all(math.isfinite(x) for x in attrs.astuple(self)) or self.width_db <= 0 or self.opening_loss_db < 0:
            raise ValueError("hearing model requires finite settings, positive width and non-negative opening loss")

    def probability(self, distance_m: np.ndarray, openings: np.ndarray) -> np.ndarray:
        margin = self.call_level_db - 20 * np.log10(np.maximum(distance_m, 1)) - openings * self.opening_loss_db - self.ambient_db
        return expit((margin - self.margin_db) / self.width_db)


@attrs.frozen
class BeliefSettings:
    hearing: HearingModel
    sigma_rad: float
    epsilon: float
    tau_s: float

    def __attrs_post_init__(self) -> None:
        if not (0 < self.sigma_rad <= math.pi and 0 < self.epsilon < 1 and 0 < self.tau_s < math.inf):
            raise ValueError("invalid belief settings")


def fit_hearing_model(margins_db: Iterable[float], heard: Iterable[bool], *, ambient_db: float, opening_loss_db: float) -> HearingModel:
    """Fit the stationary logistic hearing curve to independent calibration takes."""
    margins = np.asarray(tuple(margins_db), dtype=float)
    labels = np.asarray(tuple(heard), dtype=bool)
    if margins.shape != labels.shape or not np.all(np.isfinite(margins)):
        raise ValueError("calibration margins must be finite and aligned with labels")
    if not labels.any() or labels.all():
        raise ValueError("calibration requires both heard and missed playbacks")

    def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
        midpoint, log_width = params
        width = math.exp(log_width)
        logits = (margins - midpoint) / width
        residuals = expit(logits) - labels
        likelihood_loss = np.logaddexp(0, np.where(labels, -logits, logits)).sum()
        return float(likelihood_loss), np.asarray([-residuals.sum() / width, -np.dot(residuals, logits)])

    # Bounds keep the fit finite for perfectly separated calibration examples.
    result = minimize(
        loss,
        (float(np.median(margins)), math.log(5.0)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(float(margins.min() - 100), float(margins.max() + 100)), (math.log(0.1), math.log(100))],
    )
    if not result.success:
        raise ValueError(f"hearing calibration failed: {result.message}")
    return HearingModel(float(result.x[0]), math.exp(result.x[1]), ambient_db, opening_loss_db)


@attrs.frozen(eq=False)
class RouteField:
    heading_rad: np.ndarray
    distance_m: np.ndarray
    openings: np.ndarray


@attrs.frozen
class _Opening:
    room: str
    xy: XY
    anchor: Cell
    partner: int | None = None
    frontier: bool = False


@attrs.frozen(eq=False)
class _RoomGrid:
    cells: np.ndarray
    indices: np.ndarray
    adjacency: csr_matrix
    world_xy: np.ndarray
    resolution_m: float

    @classmethod
    def build(cls, cells: np.ndarray, shape: tuple[int, int], world_xy: np.ndarray, resolution_m: float) -> _RoomGrid:
        # A border lets us check neighbors without clipping to a different cell.
        indices = np.full((shape[0] + 2, shape[1] + 2), -1, dtype=np.int32)
        r, c = cells.T + 1
        indices[r, c] = np.arange(len(cells))
        source, target, length = [], [], []
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            neighbor = indices[r + dr, c + dc]
            valid = (neighbor >= 0) & (indices[r + dr, c] >= 0) & (indices[r, c + dc] >= 0)
            source.extend(np.flatnonzero(valid))
            target.extend(neighbor[valid])
            length.extend(np.full(np.count_nonzero(valid), resolution_m * math.hypot(dr, dc)))
        graph = csr_matrix((length, (source, target)), shape=(len(cells), len(cells)))
        return cls(cells, indices, graph, world_xy, resolution_m)

    def nearest(self, xy: XY) -> tuple[int, float]:
        distances = np.linalg.norm(self.world_xy - xy, axis=1)
        index = int(np.argmin(distances))
        return index, float(distances[index])

    def distances(self, anchor: Cell) -> np.ndarray:
        index = self.indices[anchor[0] + 1, anchor[1] + 1]
        return dijkstra(self.adjacency, indices=int(index))


def _angle(from_xy: XY, to_xy: XY) -> float:
    return math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0])


class DoorwayGraph:
    """Opening-side connectivity and route fields derived solely from observed cells."""

    def __init__(self, snapshot: Snapshot) -> None:
        with np.load(snapshot.occupancy) as source:
            self.occupancy = source["occupancy"]
        self._build(self.occupancy, snapshot.resolution_m, snapshot.origin_m, snapshot.rooms, snapshot.doors, snapshot.frontiers, snapshot.snapshot_id)

    @classmethod
    def from_observed(
        cls, occupancy: np.ndarray, resolution_m: float, origin_m: XY,
        rooms: tuple[Mapping[str, object], ...], doors: tuple[Mapping[str, object], ...], frontiers: tuple[Mapping[str, object], ...],
    ) -> DoorwayGraph:
        graph = cls.__new__(cls)
        graph._build(occupancy, resolution_m, origin_m, rooms, doors, frontiers, "online SLAM")
        return graph

    def _build(
        self, occupancy: np.ndarray, resolution_m: float, origin_m: tuple[float, ...],
        rooms: tuple[Mapping[str, object], ...], doors: tuple[Mapping[str, object], ...], frontiers: tuple[Mapping[str, object], ...], label: str,
    ) -> None:
        self.occupancy = occupancy
        # V6 and V7 use the observed room adjacency before portal anchoring.
        self.observed_doors = doors
        self.frontier_rooms = frozenset(str(row["room_id"]) for row in frontiers)
        if self.occupancy.ndim != 2 or not np.isin(self.occupancy, [-1, 0, 100]).all():
            raise ValueError(f"{label}: expected a 2D occupancy array with values -1, 0 and 100")
        self.resolution_m = resolution_m
        self.origin_m = np.asarray(origin_m, dtype=float)
        self.cells = np.argwhere(self.occupancy == 0)
        self.positions = self._xy(self.cells)
        self._cell_index = np.full(self.occupancy.shape, -1, dtype=np.int32)
        self._cell_index[tuple(self.cells.T)] = np.arange(len(self.cells))
        self.rooms: dict[str, _RoomGrid] = {}
        self._room_members: dict[str, np.ndarray] = {}
        self.room_names = np.full(len(self.cells) + 1, UNKNOWN, dtype=object)
        for row in rooms:
            name = str(row["room_id"])
            cells = self._observed_cells(row["cells_rc"])
            if not len(cells):
                continue
            indices = self._cell_index[tuple(cells.T)]
            if name == UNKNOWN or name in self.rooms or np.any(self.room_names[indices] != UNKNOWN):
                raise ValueError(f"{label}: duplicate, overlapping or reserved room ID {name!r}")
            self.room_names[indices] = name
            self._room_members[name] = indices
            self.rooms[name] = _RoomGrid.build(cells, self.occupancy.shape, self._xy(cells), self.resolution_m)

        openings = []
        for door in doors:
            x, y = cast(Iterable[float], door["center_xy_m"])
            xy = (float(x), float(y))
            cell = self._cell_at(xy)
            # Door labels by themselves do not establish that their aperture was observed.
            if cell is None or self.occupancy[cell] != 0:
                continue
            sides = []
            for room in dict.fromkeys(cast(Iterable[str], door["observed_room_ids"])):
                if room not in self.rooms:
                    continue
                grid = self.rooms[room]
                anchor, offset = grid.nearest(xy)
                if offset <= 3 * self.resolution_m:
                    sides.append(_Opening(room, xy, tuple(grid.cells[anchor])))
            if len(sides) == 2:
                a, b = sides
                openings.extend([attrs.evolve(a, partner=len(openings) + 1), attrs.evolve(b, partner=len(openings))])
            elif len(sides) == 1:
                openings.append(attrs.evolve(sides[0], frontier=True))
        for frontier in frontiers:
            room = str(frontier["room_id"])
            if room not in self.rooms:
                continue
            cells = self._observed_cells(frontier["cells_rc"])
            indices = self._cell_index[tuple(cells.T)]
            cells = cells[self.room_names[indices] == room]
            if len(cells):
                center = cells.mean(axis=0)
                anchor = cells[np.argmin(np.sum((cells - center) ** 2, axis=1))]
                openings.append(_Opening(room, tuple(self._xy(anchor)), tuple(anchor), frontier=True))
        self.openings = tuple(openings)
        self._opening_distances = tuple(self.rooms[opening.room].distances(opening.anchor) + np.linalg.norm(self._xy(np.asarray(opening.anchor)) - opening.xy) for opening in self.openings)
        self._opening_edges = self._build_edges()

    def _xy(self, rc: np.ndarray) -> np.ndarray:
        return self.origin_m + (rc[..., ::-1] + 0.5) * self.resolution_m

    def _cell_at(self, xy: XY) -> Cell | None:
        c, r = np.floor((np.asarray(xy) - self.origin_m) / self.resolution_m).astype(int)
        if 0 <= r < self.occupancy.shape[0] and 0 <= c < self.occupancy.shape[1]:
            return int(r), int(c)
        return None

    def _observed_cells(self, values: object) -> np.ndarray:
        cells = np.asarray(values, dtype=int).reshape(-1, 2)
        inside = ((cells >= 0) & (cells < self.occupancy.shape)).all(axis=1)
        cells = cells[inside]
        return np.unique(cells[self.occupancy[tuple(cells.T)] == 0], axis=0)

    def _build_edges(self) -> tuple[tuple[tuple[int, float, bool], ...], ...]:
        graph = []
        for i, opening in enumerate(self.openings):
            edges = []
            if opening.partner is not None:
                edges.append((opening.partner, 0.0, True))
            for j, other in enumerate(self.openings):
                if i == j or other.room != opening.room:
                    continue
                grid = self.rooms[other.room]
                index = grid.indices[other.anchor[0] + 1, other.anchor[1] + 1]
                distance = self._opening_distances[i][index] + np.linalg.norm(self._xy(np.asarray(other.anchor)) - other.xy)
                if math.isfinite(distance):
                    edges.append((j, float(distance), False))
            graph.append(tuple(edges))
        return tuple(graph)

    def _visible(self, xy: XY, distances: np.ndarray) -> np.ndarray:
        visible = np.zeros(len(self.positions), dtype=bool)
        subdivisions = np.maximum(1, np.ceil(distances / (0.5 * self.resolution_m)).astype(int))
        # Bound working arrays on large maps.
        for start in range(0, len(self.positions), 256):
            stop = min(start + 256, len(self.positions))
            steps = subdivisions[start:stop]
            fraction = np.minimum(np.arange(int(steps.max()) + 1) / steps[:, None], 1.0)
            samples = xy + (self.positions[start:stop, None, :] - xy) * fraction[..., None]
            cols, rows = np.floor((samples - self.origin_m) / self.resolution_m).astype(int).transpose(2, 0, 1)
            inside = (rows >= 0) & (rows < self.occupancy.shape[0]) & (cols >= 0) & (cols < self.occupancy.shape[1])
            clipped_rows = rows.clip(0, self.occupancy.shape[0] - 1)
            clipped_cols = cols.clip(0, self.occupancy.shape[1] - 1)
            visible[start:stop] = np.all(inside & (self.occupancy[clipped_rows, clipped_cols] == 0), axis=1)
        return visible

    def _listener_paths(self, xy: XY) -> Iterable[tuple[int, int, float, int | None]]:
        queue = []
        cell = self._cell_at(xy)
        if cell is None or self.occupancy[cell] != 0:
            return
        room = str(self.room_names[self._cell_index[cell]])
        if room not in self.rooms:
            return
        grid = self.rooms[room]
        distances = grid.distances(cell) + np.linalg.norm(self._xy(np.asarray(cell)) - xy)
        for index, opening in enumerate(self.openings):
            if opening.room == room:
                target = grid.indices[opening.anchor[0] + 1, opening.anchor[1] + 1]
                distance = distances[target] + np.linalg.norm(self._xy(np.asarray(opening.anchor)) - opening.xy)
                if np.isfinite(distance):
                    heapq.heappush(queue, (float(distance), index, 0, -1))
        visited = set()
        limit = sum(opening.partner is not None for opening in self.openings) // 2
        while queue:
            distance, index, crossings, first = heapq.heappop(queue)
            key = index, crossings
            if key in visited:
                continue
            visited.add(key)
            yield index, crossings, distance, None if first == -1 else first
            for target, length, crosses in self._opening_edges[index]:
                hops = crossings + crosses
                if hops <= limit and (target, hops) not in visited:
                    first_opening = index if crosses and first == -1 else first
                    heapq.heappush(queue, (distance + length, target, hops, first_opening))

    def routes(self, xy: XY, opening_loss_db: float) -> tuple[RouteField, RouteField]:
        """Return doorway and free-space fields on exactly the same candidate states."""
        delta = self.positions - xy
        distance = np.linalg.norm(delta, axis=1)
        heading = np.arctan2(delta[:, 1], delta[:, 0])
        distance_m = np.append(distance, np.inf)
        heading_rad = np.append(heading, np.nan)
        free_space = RouteField(heading_rad, distance_m, np.zeros(len(distance_m), dtype=int))
        visible = self._visible(xy, distance)
        direct = np.append(visible, False)
        field = RouteField(np.where(direct, heading_rad, np.nan), np.where(direct, distance_m, np.inf), np.zeros(len(distance_m), dtype=int))
        best = np.full(len(distance_m), np.inf)
        for index, count, length, first in self._listener_paths(xy):
            opening = self.openings[index]
            if first is not None:
                cells = self._room_members[opening.room]
                lengths = length + self._opening_distances[index]
                loss = 20 * np.log10(np.maximum(lengths, 1)) + count * opening_loss_db
                improve = (loss < best[cells]) & ~direct[cells]
                chosen = cells[improve]
                best[chosen] = loss[improve]
                field.heading_rad[chosen] = _angle(xy, self.openings[first].xy)
                field.distance_m[chosen] = lengths[improve]
                field.openings[chosen] = count
            if opening.frontier:
                loss = 20 * math.log10(max(length, 1)) + count * opening_loss_db
                if loss < best[-1]:
                    best[-1] = loss
                    field.heading_rad[-1] = _angle(xy, self.openings[first if first is not None else index].xy)
                    field.distance_m[-1] = length
                    field.openings[-1] = count
        return field, free_space

    def migrate(self, previous: DoorwayGraph, log_belief: np.ndarray) -> np.ndarray:
        """Carry evidence by map coordinates, giving newly observed cells the uniform prior."""
        prior = -math.log(len(previous.room_names))
        migrated = np.zeros(len(self.room_names))
        for index, position in enumerate(self.positions):
            cell = previous._cell_at(tuple(position))
            if cell is not None and (source := previous._cell_index[cell]) >= 0:
                if np.allclose(position, previous.positions[source], rtol=0, atol=1e-8):
                    migrated[index] = log_belief[source] - prior
        migrated[-1] = log_belief[-1] - prior
        return migrated - cast(float, logsumexp(migrated))

    def room_mass(self, log_belief: np.ndarray) -> dict[str, float]:
        probability = np.exp(log_belief)
        result = {name: float(probability[cells].sum()) for name, cells in self._room_members.items()}
        result[UNKNOWN] = float(probability[self.room_names == UNKNOWN].sum())
        return result


@attrs.frozen
class RoomPrediction:
    doorway: Mapping[str, float]
    free_space: Mapping[str, float]
    per_listener: Mapping[str, Mapping[str, float]]


def _observed_duration_s(intervals: Iterable[Interval], start_ns: int, stop_ns: int) -> float:
    return sum(max(0, min(stop_ns, stop) - max(start_ns, start)) for start, stop in intervals) / NS_PER_S


def _bearing_evidence(heading_rad: float, field: RouteField, probability: np.ndarray, settings: BeliefSettings) -> np.ndarray:
    angle = heading_rad - field.heading_rad
    error = np.arctan2(np.sin(angle), np.cos(angle))
    likelihood = probability * (settings.epsilon + np.exp(-0.5 * (error / settings.sigma_rad) ** 2))
    return np.log(np.where(np.isfinite(likelihood), np.maximum(likelihood, EPS), settings.epsilon))


def replay_room_beliefs(
    snapshots: Iterable[Snapshot],
    poses_xy: Mapping[str, XY],
    observed_intervals_ns: Mapping[str, tuple[Interval, ...]],
    bearings: Iterable[Bearing],
    checkpoints_ns: Iterable[int],
    settings: BeliefSettings,
) -> dict[int, RoomPrediction]:
    """Replay causal audio events on the observed map without caller or playback labels."""
    snapshots_by_time = {snapshot.stamp_ns: snapshot for snapshot in snapshots}
    checkpoints = set(checkpoints_ns)
    updates = defaultdict(list)
    for bearing in bearings:
        if bearing.listener_id in poses_xy and math.isfinite(bearing.heading_rad):
            updates[bearing.stamp_ns].append(bearing)
    last_onset = {}
    period_sum = defaultdict(float)
    period_count = defaultdict(int)
    time = min(snapshots_by_time)
    graph = None
    predictions = {}
    cache = {}
    beliefs: dict[tuple[str, str], np.ndarray] = {}
    for stamp in sorted(set(updates) | snapshots_by_time.keys() | checkpoints):
        if graph is not None:
            decay = math.exp(-(stamp - time) / NS_PER_S / settings.tau_s)
            prior = -math.log(len(graph.room_names))
            for key, belief in beliefs.items():
                beliefs[key] = decay * belief + (1 - decay) * prior
            for listener, (_, probabilities) in cache.items():
                duration = _observed_duration_s(observed_intervals_ns.get(listener, ()), time, stamp)
                period = period_sum[listener] / period_count[listener] if period_count[listener] else INITIAL_CALL_PERIOD_S
                for key, probability in zip((DOORWAY, FREE_SPACE, ("listener", listener)), (*probabilities, probabilities[0]), strict=True):
                    beliefs[key] -= probability * duration / period
            beliefs = {key: value - logsumexp(value) for key, value in beliefs.items()}
        if stamp in snapshots_by_time:
            next_graph = DoorwayGraph(snapshots_by_time[stamp])
            keys = (DOORWAY, FREE_SPACE, *(("listener", listener) for listener in poses_xy))
            if graph is None:
                beliefs = {key: np.full(len(next_graph.room_names), -math.log(len(next_graph.room_names))) for key in keys}
            else:
                beliefs = {key: next_graph.migrate(graph, beliefs[key]) for key in keys}
            graph = next_graph
            cache = {}
            for listener, xy in poses_xy.items():
                fields = graph.routes(xy, settings.hearing.opening_loss_db)
                probabilities = tuple(settings.hearing.probability(field.distance_m, field.openings) for field in fields)
                cache[listener] = fields, probabilities
        if graph is not None:
            for bearing in updates[stamp]:
                listener = bearing.listener_id
                fields, probabilities = cache[listener]
                door_evidence, ray_evidence = (_bearing_evidence(bearing.heading_rad, field, p, settings) for field, p in zip(fields, probabilities, strict=True))
                beliefs[DOORWAY] += door_evidence
                beliefs[FREE_SPACE] += ray_evidence
                beliefs["listener", listener] += door_evidence
            beliefs = {key: value - logsumexp(value) for key, value in beliefs.items()}
            if stamp in checkpoints:
                predictions[stamp] = RoomPrediction(
                    graph.room_mass(beliefs[DOORWAY]),
                    graph.room_mass(beliefs[FREE_SPACE]),
                    {listener: graph.room_mass(beliefs["listener", listener]) for listener in poses_xy},
                )
        for listener in {bearing.listener_id for bearing in updates[stamp]}:
            if listener in last_onset:
                period_sum[listener] += (stamp - last_onset[listener]) / NS_PER_S
                period_count[listener] += 1
            last_onset[listener] = stamp
        time = stamp
    return predictions
