"""Build H1 route geometry from the team's observed occupancy grids."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from arena_hearing.doorway_belief import XY, DoorwayGraph
from arena_hearing.search.frontiers import MapGrid, opening_regions

CROSS = ndimage.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class Grid:
    data: np.ndarray
    origin: XY
    resolution: float
    yaw: float = 0.0


def fuse(grids: tuple[Grid, ...], resolution: float, occupied: int) -> MapGrid | None:
    """Project known source cell centers to a fixed world lattice. Walls win conflicts."""
    points, values = [], []
    for grid in grids:
        rows, cols = np.where(grid.data >= 0)
        x, y = (cols + 0.5) * grid.resolution, (rows + 0.5) * grid.resolution
        c, s = math.cos(grid.yaw), math.sin(grid.yaw)
        points.append(np.floor(np.stack((grid.origin[0] + c * x - s * y, grid.origin[1] + s * x + c * y), axis=1) / resolution).astype(int))
        values.append(np.where(grid.data[rows, cols] >= occupied, 100, 0))
    if not points or not sum(map(len, points)):
        return None
    xy = np.concatenate(points)
    lower, upper = xy.min(axis=0) - 1, xy.max(axis=0) + 2
    width, height = upper - lower
    # Cap the dense lattice for fine maps and invalid/disjoint observations.
    if width * height > 250_000:
        return None
    cells = (xy - lower).T
    result = np.full((height, width), -1, dtype=np.int8)
    np.maximum.at(result, (cells[1], cells[0]), np.concatenate(values))
    return MapGrid(result, (float(lower[0] * resolution), float(lower[1] * resolution)), resolution, occupied)


class ObservedRooms:
    listen_radius = 0.75

    def __init__(self, grid: MapGrid, previous: ObservedRooms | None = None) -> None:
        self.grid = grid
        free = grid.free
        regions = opening_regions(grid, 0.6, 1.5, 0.9)
        interiors = free.copy()
        for rows, cols in regions:
            interiors[rows, cols] = False
        labels, count = cast(tuple[np.ndarray, int], ndimage.label(interiors, structure=CROSS))
        min_cells = max(2, math.ceil(1.0 / grid.resolution**2))
        cells_by_label = {index: np.argwhere(labels == index) for index in range(1, count + 1)}
        cells_by_label = {index: cells for index, cells in cells_by_label.items() if len(cells) >= min_cells}
        room_ids = self._room_ids(grid, cells_by_label, previous)
        rooms: list[dict[str, object]] = [{"room_id": room_ids[index], "cells_rc": cells} for index, cells in cells_by_label.items()]
        doors: list[dict[str, object]] = []
        self.doors: dict[str, XY] = {}
        self.door_sides: dict[str, tuple[str, str]] = {}
        for rows, cols in regions:
            region = np.zeros(free.shape, dtype=bool)
            region[rows, cols] = True
            adjacent = np.asarray(ndimage.binary_dilation(region, structure=CROSS), dtype=bool)
            sides = sorted(set(labels[adjacent]).intersection(room_ids))
            if len(sides) != 2:
                continue
            xy = grid.cells_to_world(rows, cols)
            x, y = map(float, xy[np.argmin(np.linalg.norm(xy - xy.mean(axis=0), axis=1))])
            a, b = sorted(room_ids[side] for side in sides)
            door = f"door:{math.floor(x / grid.resolution)}:{math.floor(y / grid.resolution)}"
            if previous is not None:
                matches = [(math.dist((x, y), reported), name) for name, reported in previous.doors.items() if previous.door_sides[name] == (a, b) and name not in self.doors]
                if matches and min(matches)[0] <= 2 * grid.resolution:
                    door = min(matches)[1]
            doors.append({"center_xy_m": (x, y), "observed_room_ids": [a, b]})
            self.doors[door] = (x, y)
            self.door_sides[door] = (a, b)
        edge = free & ndimage.binary_dilation(grid.unknown, structure=CROSS)
        frontiers = tuple({"room_id": room, "cells_rc": np.argwhere(edge & (labels == index))} for index, room in room_ids.items())
        self.graph = DoorwayGraph.from_observed(grid.data, grid.resolution, grid.origin, tuple(rooms), tuple(doors), frontiers)
        self.frontier = edge[tuple(self.graph.cells.T)]
        clearance = np.asarray(ndimage.distance_transform_edt(~grid.occupied, sampling=grid.resolution), dtype=float)
        self.clearance = clearance[tuple(self.graph.cells.T)]
        indices = np.full((free.shape[0] + 2, free.shape[1] + 2), -1, dtype=int)
        row, col = self.graph.cells.T + 1
        indices[row, col] = np.arange(len(row))
        self.indices = indices
        sources, targets, weights = [], [], []
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            neighbors = indices[row + dr, col + dc]
            valid = (neighbors >= 0) & (indices[row + dr, col] >= 0) & (indices[row, col + dc] >= 0)
            sources.extend(np.flatnonzero(valid))
            targets.extend(neighbors[valid])
            weights.extend(np.full(np.count_nonzero(valid), grid.resolution * math.hypot(dr, dc)))
        self.navigation = coo_matrix((weights, (sources, targets)), shape=(len(row), len(row))).tocsr()
        # Keep a reachable approach on either side of each observed doorway.
        self.door_approaches: dict[str, np.ndarray] = {}
        self.approach_cells = np.zeros(len(row), dtype=bool)
        self.inner_approach_cells = np.zeros(len(row), dtype=bool)
        for door, xy in sorted(self.doors.items()):
            index = self.index(xy)
            if index >= 0:
                # The actual robot pose can lie up to half a cell diagonal from its center.
                limit = self.listen_radius + grid.resolution / math.sqrt(2)
                near = dijkstra(self.navigation, indices=index, limit=limit)
                self.door_approaches[door] = np.flatnonzero(np.isfinite(near))
                self.approach_cells |= near <= self.listen_radius
                self.inner_approach_cells |= near <= self.listen_radius - 0.25

    @staticmethod
    def _room_ids(grid: MapGrid, regions: dict[int, np.ndarray], previous: ObservedRooms | None) -> dict[int, str]:
        matched: dict[int, str] = {}
        used: set[str] = set()
        if previous is not None:
            overlaps = []
            height, width = previous.grid.data.shape
            for label, rc in regions.items():
                xy = grid.cells_to_world(rc[:, 0], rc[:, 1])
                col, row = np.floor((xy - previous.grid.origin) / previous.grid.resolution).astype(int).T
                inside = (row >= 0) & (col >= 0) & (row < height) & (col < width)
                indices = previous.indices[row[inside] + 1, col[inside] + 1]
                names = previous.graph.room_names[indices[indices >= 0]]
                candidates, counts = np.unique(names, return_counts=True)
                overlaps.extend((-int(count), str(name), label) for name, count in zip(candidates, counts, strict=True) if name in previous.graph.rooms)
            for _, name, label in sorted(overlaps):
                if name not in used and label not in matched:
                    matched[label] = name
                    used.add(name)
        for label, rc in regions.items():
            if label not in matched:
                x, y = grid.cells_to_world(rc[:1, 0], rc[:1, 1])[0]
                name = f"room:{math.floor(x / grid.resolution)}:{math.floor(y / grid.resolution)}"
                if name in used:
                    name = f"{name}:{label}"
                matched[label] = name
                used.add(name)
        return matched

    def index(self, xy: XY) -> int:
        col, row = (math.floor((v - origin) / self.grid.resolution) for v, origin in zip(xy, self.grid.origin, strict=True))
        if 0 <= row < self.grid.data.shape[0] and 0 <= col < self.grid.data.shape[1]:
            return int(self.indices[row + 1, col + 1])
        return -1

    def distances(self, xy: XY) -> np.ndarray:
        anchor = self.index(xy)
        return dijkstra(self.navigation, indices=anchor) if anchor >= 0 else np.full(len(self.graph.cells), np.inf)
