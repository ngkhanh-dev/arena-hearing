import math

import numpy as np
import pytest

from arena_hearing.closed_form import Detection, Listener, Pause, Room, Settings, TeamBelief, Worker, decide, margin, probability, rank_rooms, utility
from arena_hearing.doorway_belief import UNKNOWN, RouteField
from arena_hearing.observed_rooms import Grid, ObservedRooms, fuse
from arena_hearing.online_schedule import Schedule
from arena_hearing.team_schedule import NS, Executor, Robot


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
    assert result.pauses == (Pause("worker", result.stops[0].due, min(result.stops[0].dwell, result.stops[0].due + conf.call_window), ("a",)),)
    selected = [row for row in result.scores if row["selected"]]
    assert [row["kind"] for row in selected] == ["listen", "pause"]
    assert all(float(row["gain_s"]) > 0.0 for row in selected)


def test_listener_stages_and_scores_at_a_safe_approach_to_a_narrow_door() -> None:
    geometry = room_map()
    conf = Settings(clearance=0.6)
    schedule = Schedule(1, 0, conf, 0.25, 50)
    schedule.belief.set_graph(geometry.graph)
    ((door, center),) = geometry.doors.items()
    assert geometry.clearance[geometry.index(center)] < conf.clearance

    start = (1.125, 1.625)
    target = schedule._target(geometry, geometry.distances(start), "a", [], (), stage=True)
    assert target is not None
    index = geometry.index(target)
    assert index in geometry.door_approaches[door]
    assert geometry.clearance[index] >= conf.clearance

    for pose, eligibility in ((target, "scored"), (center, "unsafe_pose"), (start, "no_nearby_observed_door")):
        listener = Listener("a", pose, True, True)
        decision = decide(geometry, schedule.belief, 0, 0.0, 30.0, (listener,), (), {"a": geometry.distances(pose)})
        assert decision.listener_eligibility == {"a": eligibility}
        assert bool(decision.scores) == (eligibility == "scored")


def test_map_disagreement_does_not_block_all_scoring_or_exploration() -> None:
    room = room_map()
    grid = room.grid
    own = Grid(grid.data, grid.origin, grid.resolution)
    searcher = Listener("searcher", (1.125, 1.625), True, True)
    listener = Listener("listener", (2.625, 1.625), True, True, role="listener")
    conflicting = grid.data.copy()
    col, row = np.floor((np.asarray(searcher.xy) - grid.origin) / grid.resolution).astype(int)
    conflicting[row, col] = 100
    other = Grid(conflicting, grid.origin, grid.resolution)
    schedule = Schedule(1, 0, Settings(braking=0.1), grid.resolution, 50)

    actions, diagnostic = schedule.step(
        NS, 30 * NS, {"searcher": (1, own), "listener": (1, other)}, (searcher, listener), (), (),
    )
    assert diagnostic is not None
    assert diagnostic["listener_eligibility"] == {"searcher": "unsafe_pose", "listener": "scored"}
    assert schedule.geometry is not None
    assert schedule.geometry.index(searcher.xy) == -1
    assert schedule.local_geometry["searcher"][1].index(searcher.xy) >= 0
    assert any(action.kind == "goal" and action.actor == "searcher" for action in actions)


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
    listener = Listener("a", (1.125, 1.625), True, True, silence_coverage=(10.75, 11.0))
    a.update(11.0, (listener,), (), ())
    b.update(11.0, (Listener("a", listener.xy, True, False),), (), ())
    nearby = geo.index(listener.xy)
    assert a.log_mass[nearby] < b.log_mass[nearby]


def test_policy_issues_cue_and_worker_pause_after_the_executor_confirms_stationarity() -> None:
    policy = Schedule(1, 0, Settings(), 0.25, 50)
    duration = 4_000_000_000
    policy.pending = {"jackal": None}
    listen = policy.action("jackal", "listen", 200_000_000, 6 * NS, "test", duration_ns=duration)
    policy.listen_actions = {"jackal": listen}
    policy.cues = ("jackal",)
    policy.pauses = (Pause("worker", 1.0, 3.0, ("jackal",)),)
    robot = Listener("jackal", (1.0, 1.0), True, True)
    worker = Worker("worker", (2.0, 1.0), True)
    assert policy.step(100_000_000, 10_000_000_000, {}, (robot,), (worker,), ())[0] == []
    policy.seen_event(dict(episode_id=1, sim_ns=200_000_000, actor="jackal", action_id=listen.action_id, policy="closed_form", kind="listen", event="applied", detail="stationary"))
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


@pytest.mark.parametrize("coverage", [(10.0, 10.6), (10.4, 11.0), (10.2, 10.8), (9.8, 10.6)])
def test_belief_charges_only_the_intersection_with_audio_coverage(coverage: tuple[float, float]) -> None:
    geo = room_map()
    observed, expected, missing = (TeamBelief(Settings()) for _ in range(3))
    for belief in (observed, expected, missing):
        belief.set_graph(geo.graph)
        belief.update(10.0, (), (), ())
    xy = (1.125, 1.625)
    observed.update(11.0, (Listener("a", xy, True, True, silence_coverage=coverage),), (), ())
    expected.update(10.6, (Listener("a", xy, True, True, silence_coverage=(10.0, 10.6)),), (), ())
    missing.update(11.0, (Listener("a", xy, True, True, silence_coverage=(9.0, 10.0)),), (), ())
    np.testing.assert_allclose(observed.log_mass, expected.log_mass)
    np.testing.assert_allclose(missing.log_mass, -math.log(len(missing.log_mass)))


class ListeningRun:
    def __init__(self) -> None:
        self.policy = Schedule(1, 0, Settings(), 0.25, 50)
        self.trace: list[dict[str, object]] = []
        self.wire: list[dict[str, object]] = []
        self.executor = Executor({"jackal": Robot()}, frozenset({"worker"}), self._trace, lambda *_: False, lambda *_: False, self.wire.append, lambda *_: False, NS // 2, 0.02, 0.05)
        self.executor.begin(1, 0, 0)
        listen = self.policy.action("jackal", "listen", 200_000_000, 6 * NS, "test", duration_ns=4 * NS)
        self.policy.pending = {"jackal": None}
        self.policy.listen_actions = {"jackal": listen}
        self.policy.pauses = (Pause("worker", 1.0, 3.0, ("jackal",)),)
        assert self.executor.submit(listen)
        self.tick(200_000_000)
        self.step(300_000_000)
        self.pause = next(iter(self.policy.guarded_pauses.values())).action

    def _trace(self, event: dict[str, object]) -> None:
        self.trace.append(event)
        self.policy.seen_event(event)

    def tick(self, now: int, speed: float = 0.0) -> None:
        self.executor.robots["jackal"].velocity = (now, speed, 0.0)
        self.executor.tick(now)

    def step(self, now: int) -> None:
        worker = Worker("worker", (2.0, 1.0), True)
        robot = Listener("jackal", (1.0, 1.0), True, True)
        actions, _ = self.policy.step(now, 10 * NS, {}, (robot,), (worker,), ())
        for action in actions:
            assert self.executor.submit(action, listening=self.policy.listening_for(action))


@pytest.mark.parametrize("interrupt", [400_000_000, 1_300_000_000])
def test_worker_pause_is_dropped_when_stationarity_is_lost_before_dispatch(interrupt: int) -> None:
    run = ListeningRun()
    run.tick(interrupt, speed=1.0)
    if interrupt < run.pause.at_ns:
        run.tick(run.pause.at_ns)  # A new stationary interval cannot validate the old pause.
    assert run.wire == []
    assert any(event["kind"] == "pause" and event["event"] == "rejected" and event["detail"] == "listen_window_lost" for event in run.trace)


def test_worker_pause_is_dropped_when_the_listener_velocity_is_stale() -> None:
    run = ListeningRun()
    run.executor.tick(run.pause.at_ns)
    assert run.wire == []
    assert any(event["kind"] == "pause" and event["detail"] == "listen_window_lost" for event in run.trace)


@pytest.mark.parametrize("source_proof", [False, True])
def test_acknowledged_pause_is_resumed_once_when_the_listener_moves(source_proof: bool) -> None:
    run = ListeningRun()
    run.tick(run.pause.at_ns)
    assert [command["operation"] for command in run.wire] == ["pause"]
    run.tick(1_400_000_000, speed=1.0)
    run.step(1_400_000_000)
    assert [command["operation"] for command in run.wire] == ["pause"]
    if source_proof:
        ack = dict(event="worker_applied", episode_id=1, worker="worker", working=False, pause_ids=[run.pause.request_id], applied_ns=1_400_000_000)
    else:
        ack = dict(event="command_ack", episode_id=1, accepted=True, request_id=run.pause.request_id)
    run.executor.audio_ack(ack, 1_500_000_000)
    actions, _ = run.policy.step(1_500_000_000, 10 * NS, {}, (), (), ())
    (resume,) = actions
    assert resume.kind == "resume" and resume.pause_id == run.pause.request_id
    assert run.executor.submit(resume)
    run.tick(1_510_000_000, speed=1.0)
    assert [command["operation"] for command in run.wire] == ["pause", "resume"]
    assert not run.policy.step(1_520_000_000, 10 * NS, {}, (), (), ())[0]


@pytest.mark.parametrize("arm", ("v6b", "v6c", "v7a", "v7b", "v8a", "v8b", "v8c", "v8d"))
def test_h1_room_update_uses_valid_views_once(arm: str) -> None:
    geo = room_map()
    belief = TeamBelief(Settings(arm=arm))
    belief.set_graph(geo.graph)
    rows = (
        Detection("a", (1.125, 1.625), 0, 1, "a1"),
        Detection("b", (4.625, 1.625), math.pi, 1.1, "b1"),
        Detection("a", (1.125, 1.625), 0.01, 5, "a2"),
        Detection("b", (0, 0), 0, 6, "missing"),
    )
    belief.update(7, (), (), rows)
    belief.update(7, (), (), rows)
    assert belief.history is not None
    assert belief.history.used == 3
    assert belief.history.skipped == 1
    assert np.ptp(belief.log_mass) > 0
    assert belief.intensity(0).sum() == pytest.approx(2)
