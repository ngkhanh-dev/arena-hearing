"""Exercise the team transport with ROS time, fake Nav2 and an audio peer."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from types import SimpleNamespace
from uuid import uuid4

import pytest

rclpy = pytest.importorskip("rclpy")
from arena_rclpy_mixins import ArenaMixinNode, qos
from arena_rclpy_mixins.testing import spin_until
from arena_robots_msgs.msg import SoundDetection
from arena_runtime_msgs.msg import EpisodeRecord, RobotFleet, RobotState
from geometry_msgs.msg import TransformStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionServer, CancelResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.parameter import Parameter
from rclpy.task import Future
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Bool, String

from arena_hearing.closed_form import Listener
from arena_hearing.team_schedule import NS
from arena_hearing.team_search_node import TeamSearchNode


def test_team_startup_stationary_listen_audio_and_reset(loop: asyncio.AbstractEventLoop) -> None:
    ns = f"/team_{uuid4().hex[:8]}"
    tg = f"{ns}/arena_env_node"

    class Scoped(ArenaMixinNode):
        def __init__(self, name: str) -> None:
            super().__init__(name, namespace=ns, parameter_overrides=[Parameter("use_sim_time", value=True)])

    class Team(TeamSearchNode, Scoped):
        pass

    async def build() -> Team:
        return Team()

    node = loop.run_until_complete(build())
    peer = rclpy.create_node("arena_env_node", namespace=ns)
    peer.declare_parameter("task.team_search.listen_only", "")
    goals, finishes = [], []

    async def execute(handle: ServerGoalHandle) -> NavigateToPose.Result:
        goals.append(handle)
        finish = Future()
        finishes.append(finish)
        return await finish

    server = ActionServer(
        peer, NavigateToPose, f"{tg}/jackal_1/navigate_to_pose", execute,
        cancel_callback=lambda _: CancelResponse.ACCEPT,
    )
    clock = peer.create_publisher(Clock, "/clock", qos.reliable(10))
    fleet = peer.create_publisher(RobotFleet, f"{tg}/state/robots", qos.latched())
    episodes = peer.create_publisher(EpisodeRecord, f"{tg}/state/episode", qos.latched())
    reset = peer.create_publisher(Bool, f"{tg}/state/resetting", qos.latched())
    action = peer.create_publisher(String, f"{tg}/team_search/action", qos.reliable(100))
    ack = peer.create_publisher(String, f"{tg}/usar/audio/ack", qos.reliable(100))
    odom = peer.create_publisher(Odometry, f"{tg}/jackal_1/odom", qos.reliable(10))
    grid = peer.create_publisher(OccupancyGrid, f"{tg}/jackal_1/map", qos.latched())
    detection = peer.create_publisher(SoundDetection, f"{tg}/jackal_1/hearing/bus/detections", qos.reliable(50))
    trace, observations, commands, maps = [], [], [], []
    peer.create_subscription(String, f"{tg}/team_search/trace", lambda msg: trace.append(json.loads(msg.data)), qos.reliable(100))
    peer.create_subscription(String, f"{tg}/team_search/observation", lambda msg: observations.append(json.loads(msg.data)), qos.latched())
    peer.create_subscription(String, f"{tg}/usar/audio/command", lambda msg: commands.append(json.loads(msg.data)), qos.reliable(100))
    peer.create_subscription(OccupancyGrid, f"{tg}/team_search/map/jackal_1", maps.append, qos.latched())

    def wait(predicate: Callable[[], bool]) -> None:
        spin_until(rclpy, [node, peer], predicate, timeout_sec=5.0)

    def advance(ns_time: int, *, speed: float | None = None) -> None:
        stamp = Time(nanoseconds=ns_time).to_msg()
        clock.publish(Clock(clock=stamp))
        wait(lambda: node.get_clock().now().nanoseconds == ns_time)
        if speed is not None:
            msg = Odometry()
            msg.header.stamp = stamp
            msg.twist.twist.linear.x = speed
            odom.publish(msg)
            wait(lambda: node._executor.robots["jackal_1"].velocity == (ns_time, speed, 0.0))

    def send(kind: str, sequence: int, at: int, actor: str = "jackal_1", **kwargs: object) -> None:
        action.publish(String(data=json.dumps(dict(episode_id=1, sequence=sequence, action_id=str(sequence), policy="integration", actor=actor, at_ns=at, expires_ns=4 * NS, kind=kind, reason="fixture", **kwargs))))
        wait(lambda: ("integration", sequence) in node._executor._seen)

    try:
        advance(NS)
        state = RobotState()
        state.descriptor.name = "jackal_1"
        state.descriptor.model = "jackal"
        state.descriptor.ns = f"{tg}/jackal_1"
        state.descriptor.frame = f"{ns.strip('/')}/jackal_1"
        fleet.publish(RobotFleet(robots=[state]))
        episodes.publish(EpisodeRecord(episode_id=1, outcome_state=EpisodeRecord.RUNNING, start_time=Time(nanoseconds=NS).to_msg()))
        wait(lambda: node._executor.episode_id == 1 and node._topics["jackal_1"].binding is not None and node._topics["jackal_1"].client.server_is_ready())
        wait(lambda: odom.get_subscription_count() > 0 and detection.get_subscription_count() > 0)
        t = TransformStamped()
        t.header.frame_id = "map"
        t.header.stamp = Time(nanoseconds=NS).to_msg()
        t.child_frame_id = node._topics["jackal_1"].binding.base_frame
        t.transform.translation.x = 2.0
        t.transform.rotation.w = 1.0
        node._tf_buffer.set_transform(t, "team_test")
        m = OccupancyGrid()
        m.header = t.header
        m.header.frame_id = t.child_frame_id
        m.info.width, m.info.height, m.info.resolution = 2, 1, 1.0
        m.info.origin.orientation.w = 1.0
        m.data = [0, -1]
        grid.publish(m)
        detection.publish(SoundDetection(header=m.header, robot="jackal_1", kind="onset", event_id="environment:caller_1", azimuth_rad=0.25))
        wait(lambda: node._topics["jackal_1"].pending_map is not None and bool(node._topics["jackal_1"].pending_detections))
        send("goal", 1, NS, target=[3.0, 2.0, 0.0])
        advance(1_100_000_000)
        wait(lambda: len(goals) == 1 and any(row.get("detail") == "nav_accepted" for row in trace))
        wait(lambda: bool(observations) and bool(maps))
        observed = observations[-1]["robots"]["jackal_1"]
        assert observed["pose"][0] == 2.0
        assert observed["detections"][-1]["bearing_rad"] == 0.25
        assert observed["detections"][-1]["event_id"] == "detection:1"
        assert maps[-1].header.frame_id == "map" and maps[-1].info.origin.position.x == 2.0
        assert list(maps[-1].data) == [0, -1]
        send("role", 2, 1_200_000_000, role="listener")
        send("listen", 3, 1_200_000_000, duration_ns=200_000_000)
        send("pause", 4, 1_200_000_000, actor="worker", duration_ns=400_000_000)
        advance(1_200_000_000)
        wait(lambda: goals[0].is_cancel_requested and len(commands) == 1 and node._executor.robots["jackal_1"].role == "listener")
        assert peer.get_parameter("task.team_search.listen_only").value == "jackal_1"
        ack.publish(String(data=json.dumps(dict(event="command_ack", episode_id=1, request_id=commands[0]["request_id"], accepted=True))))
        ack.publish(String(data=json.dumps(dict(event="worker_applied", episode_id=1, applied_ns=1_200_000_000, worker="worker", working=False, pause_ids=[commands[0]["request_id"]]))))
        advance(1_250_000_000)
        wait(lambda: any(row["event"] == "worker_applied" for row in trace))
        assert not any(row.get("detail") == "stationary" for row in trace)
        goals[0].canceled()
        finishes[0].set_result(NavigateToPose.Result())
        wait(lambda: node._executor.robots["jackal_1"].slot is None)
        advance(1_300_000_000, speed=0.0)
        advance(1_400_000_000)
        wait(lambda: any(row.get("detail") == "stationary" for row in trace))
        end = time.monotonic() + 0.25
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
            rclpy.spin_once(peer, timeout_sec=0.01)
        assert len(goals) == 1
        advance(1_700_000_000, speed=0.0)
        advance(1_800_000_000)
        wait(lambda: len(goals) == 2 and any(row.get("detail") == "nav_resumed" for row in trace))
        assert goals[0].request.pose.pose == goals[1].request.pose.pose
        reset.publish(Bool(data=True))
        wait(lambda: node._executor.episode_id is None and goals[1].is_cancel_requested)
        goals[1].canceled()
        finishes[1].set_result(NavigateToPose.Result())
        advance(1_900_000_000)
        wait(lambda: peer.get_parameter("task.team_search.listen_only").value == "" and not maps[-1].data and observations[-1]["episode_id"] is None)
        reset.publish(Bool(data=False))
        episodes.publish(EpisodeRecord(episode_id=2, outcome_state=EpisodeRecord.RUNNING, start_time=Time(nanoseconds=2 * NS).to_msg()))
        wait(lambda: node._executor.episode_id == 2)
        ack.publish(String(data=json.dumps(dict(event="worker_applied", episode_id=1, applied_ns=2 * NS, worker="worker", working=False, pause_ids=[]))))
        advance(2_100_000_000)
        wait(lambda: observations[-1]["episode_id"] == 2)
        assert observations[-1]["workers"] == {}
    finally:
        node.destroy_node()
        server.destroy()
        peer.destroy_node()


def test_closed_form_adapter_carries_both_ends_of_audio_coverage(loop: asyncio.AbstractEventLoop) -> None:
    class Scoped(ArenaMixinNode):
        def __init__(self, name: str) -> None:
            super().__init__(name, namespace=f"/coverage_{uuid4().hex[:8]}", parameter_overrides=[Parameter("team.policy", value="closed_form"), Parameter("hearing.frontend", value="call")])

    class Team(TeamSearchNode, Scoped):
        pass

    async def build() -> Team:
        return Team()

    node = loop.run_until_complete(build())
    received: list[Listener] = []

    def capture(now: int, remaining: int, maps: dict, listeners: tuple[Listener, ...], workers: tuple, bearings: tuple) -> tuple[list, None]:
        received.extend(listeners)
        return [], None

    try:
        now = 11 * NS
        node._now = lambda: now
        node._transform = lambda *_: (1.125, 1.625, 0.0, now)
        node._executor.begin(1, 9 * NS, now)
        node._executor.robots["jackal_1"].velocity = (now, 0.0, 0.0)
        topics = node._topics["jackal_1"]
        topics.binding = SimpleNamespace(base_frame="base")
        topics.still_from_ns = 10_200_000_000
        node._schedule = SimpleNamespace(step=capture, geometry=None, found=1, start=9 * NS)
        # A depth-one progress subscription can receive only the final count.
        node._closed_form_progress(String(data=json.dumps(dict(event="found_all", found_count=2, elapsed_s=2.0))))
        assert node._schedule.found == 2
        node._closed_form_audio("jackal_1", String(data=json.dumps([10 * NS, 10_600_000_000])))
        node._tick()
        listener, = received
        assert listener.audio and listener.stationary
        assert listener.silence_coverage == (10.2, 10.6)
    finally:
        node.destroy_node()
