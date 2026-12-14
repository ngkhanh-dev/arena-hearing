from __future__ import annotations

import math

import numpy as np
import pytest

from arena_hearing.doorway_belief import UNKNOWN, BeliefSettings, DoorwayGraph, HearingModel, fit_hearing_model, replay_room_beliefs
from arena_hearing.doorway_evaluation import Bearing, Snapshot

SETTINGS = BeliefSettings(HearingModel(25.0, 5.0, 25.0, 0.5), math.radians(5), 0.01, 30.0)


def _snapshot(tmp_path, rooms, doors=(), *, stamp=0, name="map", unknown=()):
    occupancy = np.full((15, 12), 100, dtype=np.int8)
    mapped = []
    for room_id, rows, cols in rooms:
        cells = [(r, c) for r in rows for c in cols]
        for r, c in cells:
            occupancy[r, c] = 0
        mapped.append({"room_id": room_id, "cells_rc": cells})
    openings = []
    for door_id, r, c, sides in doors:
        occupancy[r, c] = 0
        openings.append({"door_id": door_id, "center_xy_m": [c + 0.5, r + 0.5], "observed_room_ids": sides})
    for r, c in unknown:
        occupancy[r, c] = -1
    path = tmp_path / f"{name}.npz"
    np.savez(path, occupancy=occupancy)
    return Snapshot(name, stamp, path, "map", (0.0, 0.0), 1.0, tuple(mapped), tuple(openings), ())


def test_direct_and_occluded_headings_use_correct_opening_count(tmp_path):
    snapshot = _snapshot(
        tmp_path,
        [("left", range(5), range(3)), ("middle", range(5), range(4, 7)), ("right", range(5), range(8, 11))],
        [("west", 3, 3, ["left", "middle"]), ("east", 1, 7, ["middle", "right"])],
    )
    graph = DoorwayGraph(snapshot)
    routed, geometric = graph.routes((0.5, 0.5), 0.5)
    i, j, k = (graph._cell_index[cell] for cell in ((0, 2), (0, 5), (4, 9)))
    assert list(routed.openings[[i, j, k]]) == [0, 1, 2]
    assert routed.heading_rad[i] == pytest.approx(0.0)
    assert routed.heading_rad[j] == pytest.approx(math.pi / 4)
    assert routed.heading_rad[k] == pytest.approx(math.pi / 4)
    assert geometric.heading_rad[k] == pytest.approx(math.atan2(4, 9))
    closed = SETTINGS.hearing.probability(np.array([3.0, 3.0]), np.array([0, 2]))
    assert closed[0] > closed[1]
    assert routed.distance_m[k] > geometric.distance_m[k]


def test_doorway_fusion_avoids_the_room_where_free_space_rays_cross(tmp_path):
    snapshot = _snapshot(
        tmp_path,
        [
            ("left", range(3), range(4)),
            ("right", range(3), range(7, 11)),
            ("west", range(4, 11), range(2, 3)),
            ("east", range(4, 11), range(8, 9)),
            ("caller", range(12, 15), range(12)),
            ("decoy", range(6, 10), range(4, 7)),
        ],
        [
            ("west-entry", 3, 2, ["left", "west"]),
            ("east-entry", 3, 8, ["right", "east"]),
            ("west-exit", 11, 2, ["west", "caller"]),
            ("east-exit", 11, 8, ["east", "caller"]),
        ],
    )
    poses = {"a": (0.5, 0.5), "b": (10.5, 0.5)}
    bearings = [
        Bearing("world", "place", "a", 1_000_000_000, math.atan2(3, 2)),
        Bearing("world", "place", "b", 1_000_000_000, math.atan2(3, -2)),
    ]
    result = replay_room_beliefs((snapshot,), poses, {}, bearings, [1_000_000_000], SETTINGS)[1_000_000_000]
    assert max(result.doorway, key=result.doorway.get) == "caller"
    assert max(result.free_space, key=result.free_space.get) == "decoy"
    reverse = replay_room_beliefs((snapshot,), poses, {}, reversed(bearings), [1_000_000_000], SETTINGS)
    assert reverse[1_000_000_000].doorway == pytest.approx(result.doorway)


def test_one_listener_has_identical_individual_and_fused_doorway_posteriors(tmp_path):
    snapshot = _snapshot(tmp_path, [("north", range(2, 6), range(4)), ("south", range(2), range(4))])
    stamp = 1_000_000_000
    bearing = Bearing("world", "place", "doorway", stamp, math.pi / 2)
    result = replay_room_beliefs((snapshot,), {"doorway": (1.5, 0.5)}, {}, [bearing], [stamp], SETTINGS)[stamp]
    assert sum(result.doorway.values()) == pytest.approx(1.0)
    assert result.doorway == result.per_listener["doorway"]


def test_silence_counts_only_recorded_intervals_and_punishes_audible_rooms(tmp_path):
    snapshot = _snapshot(tmp_path, [("near", range(2), range(2)), ("far", range(2), range(2, 12))])
    stop = 12_000_000_000
    poses = {"a": (0.5, 0.5)}
    prior = replay_room_beliefs([snapshot], poses, {}, [], [0, stop], SETTINGS)
    gap = replay_room_beliefs([snapshot], poses, {"a": ((0, 4_000_000_000), (stop, stop + 1))}, [], [stop], SETTINGS)
    heard_nothing = replay_room_beliefs([snapshot], poses, {"a": ((0, stop),)}, [], [stop], SETTINGS)
    assert prior[0].doorway == pytest.approx(prior[stop].doorway)
    assert heard_nothing[stop].doorway["near"] < gap[stop].doorway["near"] < prior[stop].doorway["near"]


def test_map_updates_preserve_evidence_drop_walls_and_initialize_new_cells(tmp_path):
    before = _snapshot(tmp_path, [("near", range(1), range(4))], unknown=[(0, 4)])
    after = _snapshot(tmp_path, [("near", range(1), range(1, 5))], name="later", stamp=2)
    old, new = DoorwayGraph(before), DoorwayGraph(after)
    evidence_before = np.log([0.05, 0.75, 0.05, 0.05, 0.1])
    migrated = np.exp(new.migrate(old, evidence_before))
    assert migrated.sum() == pytest.approx(1.0)
    assert migrated[0] > migrated[3] > migrated[1]
    assert len(migrated) == 5


def test_unknown_and_unseen_door_do_not_expose_hidden_room_ids(tmp_path):
    snapshot = _snapshot(
        tmp_path,
        [("seen", range(2), range(2)), ("unseen", range(2), range(3, 5))],
        [("secret", 0, 2, ["seen", "unseen"])],
        unknown=[(0, 2), (0, 3), (0, 4), (1, 3), (1, 4)],
    )
    observed = DoorwayGraph(snapshot)
    assert not observed.openings
    assert list(observed.rooms) == ["seen"]
    assert UNKNOWN in observed.room_mass(np.full(len(observed.room_names), -math.log(len(observed.room_names))))


def test_calibration_is_monotone_and_rejects_only_one_outcome():
    model = fit_hearing_model([-10, 0, 10, 20], [False, False, True, True], ambient_db=25, opening_loss_db=0.5)
    p = model.probability(np.array([1.0, 10.0, 100.0]), np.zeros(3))
    assert p[0] > p[1] > p[2]
    with pytest.raises(ValueError, match="requires both heard and missed"):
        fit_hearing_model([-10, 0], [True, True], ambient_db=25, opening_loss_db=0.5)
