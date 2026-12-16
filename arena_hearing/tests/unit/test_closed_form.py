import math

import numpy as np
import pytest

from arena_hearing.closed_form import Detection, Listener, Pause, Room, Settings, TeamBelief, Worker, decide, margin, probability, rank_rooms, utility
from arena_hearing.doorway_belief import UNKNOWN, RouteField
from arena_hearing.observed_rooms import Grid, ObservedRooms, fuse
from arena_hearing.online_schedule import Schedule


def room_map() -> ObservedRooms:
    occupied = np.full((13, 23), -1)
    occupied[1:12, 1:22] = 0
    occupied[1:12, 11] = 100
    occupied[5:8, 11] = 0
    joined = fuse((Grid(occupied, (0.0, 0.0), 0.25),), 0.25, 50)
    assert joined is not None
    return ObservedRooms(joined)


def test_paper_two_room_example_and_gain_boundaries() -> None:
    rooms = rank_rooms(np.array(["near", "far", UNKNOWN]), np.array([0.7, 0.3, 0.1]), np.array([4.0, 8.0, np.inf]), 0.5)
    assert rooms == (Room("near", 0.7, 4, 0), Room("far", 0.3, 8, 16))
    drive = np.array([0.5, 0.2])
    heard = np.array([0.5, 0.6])
    assert utility(rooms, heard, drive, 1.75) == pytest.approx((1.92, 1.75, 0.17))
    assert utility(rooms, heard, drive, 1.92)[-1] == pytest.approx(0)
    assert utility(rooms, heard, drive, 2.0)[-1] < 0


def test_hearing_decreases_with_distance_doors_speed_and_worker_noise() -> None:
    field = RouteField(np.zeros(4), np.array([1.0, 5.0, 5.0, np.inf]), np.array([0, 0, 1, 0]))
    conf = Settings()
    worker = Worker("worker", (1.0, 0.0), True)
    workers = (worker,)
    loud = probability(margin(field, (0.0, 0.0), False, workers, frozenset(), conf), False, conf)
    quiet = probability(margin(field, (0.0, 0.0), False, workers, frozenset({"worker"}), conf), False, conf)
    moving = probability(margin(field, (0.0, 0.0), True, workers, frozenset({"worker"}), conf), True, conf)
    assert loud[0] > loud[1] > loud[2] > loud[3] == 0
    assert np.all(quiet[:3] > loud[:3])
    assert np.all(quiet[:3] > moving[:3])


def test_observed_door_connects_rooms_and_bearing_follows_the_opening() -> None:
    geometry = room_map()
    assert len(geometry.doors) == 1
    assert len(geometry.graph.rooms) == 2
    left = (1.125, 0.625)
    right = (4.625, 0.625)
    field, _ = geometry.graph.routes(left, 8.0)
    target = geometry.index(right)
    assert field.openings[target] == 1
    (door,) = geometry.doors.values()
    assert field.heading_rad[target] == pytest.approx(math.atan2(door[1] - left[1], door[0] - left[0]))
    assert np.isfinite(geometry.distances(left)[target])
    assert np.isinf(geometry.distances((-1.0, -1.0))).all()


def test_conflicting_maps_keep_walls_and_preserve_unknown() -> None:
    a = Grid(np.array([[0, -1, 0]]), (0.0, 0.0), 1.0)
    b = Grid(np.array([[100, -1]]), (0.0, 0.0), 1.0)
    result = fuse((a, b), 1.0, 50)
    assert result is not None
    assert list(result.data[1, 1:-1]) == [100, -1, 0]


def test_multiple_bearings_keep_mass_in_two_rooms_and_decay_after_dropout() -> None:
    geometry = room_map()
    belief = TeamBelief(Settings(tau=4.0))
    graph = geometry.graph
    belief.set_graph(graph)
    initial = np.exp(belief.log_mass)
    a, b = (1.125, 1.625), (4.625, 1.625)
    rows = (Detection("a", a, math.pi, 0.0, "one"), Detection("b", b, 0.0, 0.1, "one"))
    belief.update(1.0, (), (), rows)
    changed = np.exp(belief.log_mass)
    groups = [changed[graph.room_names == room].max() for room in graph.rooms]
    assert all(peak > initial[0] for peak in groups)
    assert belief.last_call == 0.0
    assert belief.intensity(1).sum() == pytest.approx(1.0)
    assert belief.intensity(2).sum() == pytest.approx(0.001)
    assert belief.update(17.0, (Listener("a", a, True, False),), (), rows) == ["a"]
    assert np.linalg.norm(np.exp(belief.log_mass) - initial) < np.linalg.norm(changed - initial)


def test_no_gain_or_unreachable_rooms_falls_back_without_an_acoustic_stop() -> None:
    geometry = room_map()
    belief = TeamBelief(Settings(speed=0.5, braking=0.001))
    belief.set_graph(geometry.graph)
    robot = Listener("a", (2.625, 1.625), True, True)
    nav = {"a": geometry.distances(robot.xy)}
    assert decide(geometry, belief, 0, 0.0, 20.0, (robot,), (), nav).stops == ()
    nav = {"a": geometry.distances((-1.0, -1.0))}
    assert decide(geometry, belief, 0, 0.0, 20.0, (robot,), (), nav).rooms == ()


def test_budget_integrates_source_ack_only_and_is_clipped_at_episode_end() -> None:
    policy = Schedule(1, 100, Settings(), 0.25, 50)
    for stamp, state in ((110, False), (120, False), (160, True), (170, False)):
        policy.seen_event(dict(episode_id=1, sim_ns=stamp, actor="worker", event="worker_applied", working=state))
    policy.seen_event(dict(episode_id=2, sim_ns=190, actor="worker", event="worker_applied", working=True))
    assert policy.budget(195) == {"worker": 75 / 1e9}


def test_greedy_selects_a_positive_stop_then_a_positive_worker_pause() -> None:
    geo = room_map()
    conf = Settings(speed=0.02, door_loss_db=2.0, pause_cost=0.001, ego_db=82.0, worker_db=65.0)
    belief = TeamBelief(conf)
    belief.set_graph(geo.graph)
    robot = Listener("a", (2.625, 1.625), True, True)
    worker = Worker("worker", (1.5, 1.625), True)
    distances = np.full(len(geo.graph.cells), 8.0)
    door, xy = next(iter(geo.doors.items()))
    distances[geo.index(xy)] = 0.5
    result = decide(geo, belief, 0, 0.0, 30.0, (robot,), (worker,), {"a": distances})
    assert len(result.stops) == 1 and result.stops[0].door == door
    assert result.pauses == (Pause("worker", result.stops[0].due, min(result.stops[0].dwell, result.stops[0].due + conf.call_window)),)
    selected = [row for row in result.scores if row["selected"]]
    assert [row["kind"] for row in selected] == ["listen", "pause"]
    assert all(float(row["gain_s"]) > 0.0 for row in selected)


def test_room_ids_follow_shared_cells_when_the_map_grows() -> None:
    first = room_map()
    changed = first.grid.data.copy()
    changed[0, 2:10] = 0
    second = ObservedRooms(type(first.grid)(changed, first.grid.origin, first.grid.resolution, first.grid.occupied_threshold), first)
    assert first.graph.rooms.keys() == second.graph.rooms.keys()
    assert first.doors.keys() == second.doors.keys()


def test_silence_uses_only_the_valid_stationary_subinterval() -> None:
    geo = room_map()
    config = Settings()
    a, b = TeamBelief(config), TeamBelief(config)
    for belief in (a, b):
        belief.set_graph(geo.graph)
        belief.update(10.0, (), (), ())
    listener = Listener("a", (1.125, 1.625), True, True, silence_since=10.75)
    a.update(11.0, (listener,), (), ())
    b.update(11.0, (Listener("a", listener.xy, True, False),), (), ())
    nearby = geo.index(listener.xy)
    assert a.log_mass[nearby] < b.log_mass[nearby]


def test_policy_issues_cue_and_worker_pause_after_the_executor_confirms_stationarity() -> None:
    policy = Schedule(1, 0, Settings(), 0.25, 50)
    duration = 4_000_000_000
    policy.pending = {"jackal": None}
    policy.dwell_targets = {"jackal": duration}
    policy.cues = ("jackal",)
    policy.pauses = (Pause("worker", 1.0, 3.0),)
    robot = Listener("jackal", (1.0, 1.0), True, True)
    worker = Worker("worker", (2.0, 1.0), True)
    assert policy.step(100_000_000, 10_000_000_000, {}, (robot,), (worker,), ())[0] == []
    policy.seen_event(dict(episode_id=1, sim_ns=200_000_000, actor="jackal", policy="closed_form", kind="listen", event="applied", detail="stationary"))
    actions, _ = policy.step(300_000_000, 10_000_000_000, {}, (robot,), (worker,), ())
    assert [(a.actor, a.kind) for a in actions] == [("jackal", "call_out"), ("worker", "pause")]
    assert actions[1].at_ns == 1_300_000_000
    assert actions[1].duration_ns == 2_000_000_000
    assert policy.step(400_000_000, 10_000_000_000, {}, (robot,), (worker,), ())[0] == []


def test_replanning_keeps_a_searcher_and_deduplicates_pending_role_updates() -> None:
    geo = room_map()
    grid = Grid(geo.grid.data, geo.grid.origin, geo.grid.resolution)
    policy = Schedule(1, 0, Settings(), geo.grid.resolution, 50)
    team = (Listener("jackal_1", (2.625, 1.625), True, False), Listener("jackal_2", (4.625, 1.625), True, False))
    actions, trace = policy.step(1_000_000_000, 20_000_000_000, {"jackal_1": (1, grid)}, team, (), ())
    assert trace is not None
    assert trace["roles"] == {"jackal_1": "listener", "jackal_2": "searcher"}
    assert [(a.actor, a.role) for a in actions if a.kind == "role"] == [("jackal_1", "listener")]
    actions, _ = policy.step(2_000_000_000, 19_000_000_000, {"jackal_1": (1, grid)}, team, (), ())
    assert all(a.kind != "role" for a in actions)
