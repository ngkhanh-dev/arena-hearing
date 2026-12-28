"""ROS adapter for the compared-schedule executor and its public observations."""

from __future__ import annotations

import copy
import functools
import json
import math
from dataclasses import dataclass, field

import numpy as np
import tf2_ros
from action_msgs.msg import GoalStatus
from arena_rclpy_mixins import ArenaMixinNode, qos
from arena_rclpy_mixins.transforms import ThreadedTransformListener
from arena_robots.fleet import RobotBinding, robot_bindings
from arena_robots_msgs.msg import SoundDetection
from arena_runtime_msgs.msg import EpisodeRecord, RobotFleet
from geometry_msgs.msg import Quaternion
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.parameter import Parameter
from rclpy.publisher import Publisher
from rclpy.qos import qos_profile_sensor_data
from rclpy.subscription import Subscription
from rclpy.task import Future
from rclpy.time import Time
from std_msgs.msg import Bool, String

from arena_hearing.closed_form import Detection, Listener, Settings, Worker
from arena_hearing.constants import MAP, NAVIGATE_TO_POSE, STATE_RESETTING, STATE_ROBOTS, TEAM_OBSERVATION, TEAM_TRACE, call_coverage, detections
from arena_hearing.observed_rooms import Grid
from arena_hearing.variant import ARM
from arena_hearing.fixed_quiet import FIXED, HORIZON, QuietPlan
from arena_hearing.online_schedule import POLICY, Schedule
from arena_hearing.params import Configuration, Frontend
from arena_hearing.team_schedule import NS, Action, Executor, Robot


def _json(data: dict[str, object]) -> String:
    return String(data=json.dumps(data, allow_nan=False))


def _object(data: str) -> dict[str, object]:
    decoded = json.loads(data)
    if not isinstance(decoded, dict):
        raise ValueError("expected a JSON object")
    return decoded


def _yaw(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


@dataclass
class _RobotTopics:
    client: ActionClient
    map_pub: Publisher
    binding: RobotBinding | None = None
    subs: list[Subscription] = field(default_factory=list)
    pending_map: OccupancyGrid | None = None
    map_stamp: int | None = None
    map_revision: int = 0
    observed: Grid | None = None
    audio_ns: tuple[int, int] | None = None
    still_from_ns: int | None = None
    detection_sequence: int = 0
    detections: dict[tuple[int, str], dict[str, object]] = field(default_factory=dict)
    pending_detections: dict[tuple[int, str], SoundDetection] = field(default_factory=dict)


class TeamSearchNode(ArenaMixinNode):
    def __init__(self) -> None:
        super().__init__("hearing_team_search")
        config = Configuration(self)
        team = config.Team
        self._tg = config.Hearing.TG_NODE.value
        self._frontend = config.Hearing.FRONTEND.value
        self._frame = config.Map.FRAME.value
        self._horizon = int(team.HORIZON_S.value * NS)
        self._policy_name = team.POLICY.value
        if self._policy_name not in ("external", POLICY, FIXED):
            raise ValueError(f"Unknown team.policy: {self._policy_name}")
        if self._policy_name in (POLICY, FIXED) and self._frontend is not Frontend.CALL:
            raise ValueError("team schedule requires the call frontend and its valid audio coverage")
        self._schedule: Schedule | None = None
        self._worker_frames: dict[str, str] = {}
        self._policy_resolution = team.CLOSED_FORM_RESOLUTION.value
        self._occupied = config.Map.OCCUPIED_THRESHOLD.value
        self._schedule_settings = Settings(
            arm=ARM, speed=team.CLOSED_FORM_SPEED.value, braking=team.CLOSED_FORM_BRAKING.value, pause_cost=team.CLOSED_FORM_PAUSE_COST.value,
            call_db=team.CLOSED_FORM_CALL_DB.value, ambient_db=team.CLOSED_FORM_AMBIENT_DB.value, ego_db=team.CLOSED_FORM_EGO_DB.value,
            worker_db=team.CLOSED_FORM_WORKER_DB.value, door_loss_db=team.CLOSED_FORM_DOOR_LOSS.value, midpoint_db=team.CLOSED_FORM_MIDPOINT.value,
            width_db=team.CLOSED_FORM_WIDTH.value, moving_gate_db=team.CLOSED_FORM_MOVING_GATE.value, tau=team.CLOSED_FORM_TAU.value,
            caller_prior=team.CLOSED_FORM_PRIOR.value, answer_delay=team.CLOSED_FORM_ANSWER_DELAY.value,
            call_window=team.CLOSED_FORM_CALL_WINDOW.value, clearance=team.CLOSED_FORM_CLEARANCE.value, allow_cue=team.CLOSED_FORM_CUE.value,
        )
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = ThreadedTransformListener(self._tf_buffer)
        self._latest_episode: EpisodeRecord | None = None
        self._resetting = False
        self._reset_floor: int | None = None
        self._last_tick: tuple[int, int | None] | None = None
        self._worker_updates: list[dict[str, object]] = []
        self._topics: dict[str, _RobotTopics] = {}
        self._handles: dict[int, ClientGoalHandle] = {}
        self._trace = self.create_publisher(String, self._topic(TEAM_TRACE), qos.reliable(100))
        self._observations = self.create_publisher(String, self._topic(TEAM_OBSERVATION), qos.latched())
        self._audio = self.create_publisher(String, self._topic("usar/audio/command"), qos.reliable(100))
        self._judge = self.create_client(SetParameters, self._topic("set_parameters"))
        names = sorted(set(team.ROBOTS.value.replace(",", " ").split()))
        workers = frozenset(team.WORKERS.value.replace(",", " ").split())
        if not names or workers.intersection(names):
            raise ValueError("team.robots must name search robots and be disjoint from team.workers")
        self._fixed = None
        if self._policy_name == FIXED:
            if len(names) != 2 or len(workers) != 1 or self._horizon != HORIZON:
                raise ValueError("fixed_quiet_period requires two searchers, one worker and 300 s")
            self._fixed = QuietPlan(team.FIXED_BUDGET.value, team.FIXED_REFERENCE.value)
        self._executor = Executor(
            {name: Robot(available=False) for name in names},
            workers,
            self._publish_trace,
            self._send,
            self._cancel,
            lambda data: self._audio.publish(_json(data)),
            self._set_roles,
            int(team.FRESH_S.value * NS),
            team.STILL_MPS.value,
            team.STILL_RADPS.value,
        )
        for name in names:
            self._topics[name] = _RobotTopics(
                ActionClient(self, NavigateToPose, self._topic(f"{name}/{NAVIGATE_TO_POSE}")),
                self.create_publisher(OccupancyGrid, self._topic(f"team_search/map/{name}"), qos.latched()),
            )
        self.create_subscription(RobotFleet, self._topic(STATE_ROBOTS), self._fleet, qos.latched())
        self.create_subscription(EpisodeRecord, self._topic("state/episode"), self._episode, qos.latched())
        self.create_subscription(Bool, self._topic(STATE_RESETTING), self._reset, qos.latched())
        self.create_subscription(String, self._topic("team_search/action"), self._action, qos.reliable(100))
        self.create_subscription(String, self._topic("usar/audio/ack"), self._ack, qos.reliable(100))
        if self._policy_name in (POLICY, FIXED):
            self.create_subscription(String, self._topic("team_search/progress"), self._closed_form_progress, qos.latched())
        self.create_timer(1.0 / team.RATE_HZ.value, self._tick)

    def destroy_node(self) -> None:
        self._executor.reset(self._now())
        self._tf_listener.close()
        super().destroy_node()

    def _topic(self, suffix: str) -> str:
        return self.resolve_topic_name(f"{self._tg}/{suffix}")

    def _now(self) -> int:
        return self.get_clock().now().nanoseconds

    def _fleet(self, msg: RobotFleet) -> None:
        bindings = {binding.name: binding for binding in robot_bindings(msg)}
        if self._policy_name in (POLICY, FIXED):
            self._worker_frames = {name: bindings[name].base_frame for name in self._executor.workers if name in bindings}
        for name, topics in self._topics.items():
            binding = bindings.get(name)
            if binding == topics.binding:
                continue
            for sub in topics.subs:
                self.destroy_subscription(sub)
            topics.subs.clear()
            topics.binding = binding
            self._clear_map(topics)
            topics.detection_sequence = 0
            topics.detections.clear()
            topics.pending_detections.clear()
            robot = self._executor.robots[name]
            self._executor.now_ns = self._now()
            self._executor.stop_robot(name)
            robot.available = binding is not None
            if binding is not None:
                scope = f"{name}/{MAP}"
                topics.subs = [
                    self.create_subscription(OccupancyGrid, self._topic(scope), functools.partial(self._map, name), qos.latched()),
                    self.create_subscription(SoundDetection, self._topic(detections(name, self._frontend)), functools.partial(self._detection, name), qos.reliable(50)),
                    *(self.create_subscription(Odometry, topic, functools.partial(self._odom, name), qos_profile_sensor_data) for topic in binding.odom_topics),
                ]

                if self._policy_name in (POLICY, FIXED):
                    topics.subs.append(self.create_subscription(String, self._topic(call_coverage(name)), functools.partial(self._closed_form_audio, name), qos.reliable(10)))

    def _episode(self, msg: EpisodeRecord) -> None:
        current = self._latest_episode
        if current is not None and (msg.episode_id < current.episode_id or (msg.episode_id == current.episode_id and msg.outcome_state < current.outcome_state)):
            return
        self._latest_episode = msg
        self._sync_episode()

    def _reset(self, msg: Bool) -> None:
        if msg.data and not self._resetting:
            # Wait for the next RUNNING record even if resetting goes false first.
            self._reset_floor = self._executor.episode_id if self._executor.episode_id is not None else self._reset_floor
        self._resetting = msg.data
        self._sync_episode()

    def _sync_episode(self) -> None:
        record = self._latest_episode
        if self._resetting or record is None or record.outcome_state != EpisodeRecord.RUNNING or record.episode_id == self._reset_floor:
            if self._executor.episode_id is not None:
                self._clear_episode()
            return
        if record.episode_id != self._executor.episode_id:
            self._clear_episode()
            self._executor.begin(record.episode_id, Time.from_msg(record.start_time).nanoseconds, self._now())
            if self._policy_name in (POLICY, FIXED):
                self._schedule = Schedule(record.episode_id, self._executor.start_ns, self._schedule_settings, self._policy_resolution, self._occupied, fixed=self._fixed)
                if self._fixed:
                    plan = self._fixed
                    self._publish_trace(dict(
                        event="fixed_quiet_period_plan", episode_id=record.episode_id,
                        arm=self._schedule_settings.arm, reference=plan.reference, start_ns=self._schedule.start,
                        budget_ns=plan.budget_ns, dwell_ns=plan.dwell, windows=plan.windows(self._schedule.start),
                    ))
                    for action in self._schedule.quiet_actions(list(self._executor.robots), next(iter(self._executor.workers))):
                        self._executor.submit(action)

    def _clear_episode(self) -> None:
        now = self._now()
        if self._schedule is not None:
            workers = self._schedule.budget(min(now, self._schedule.start + self._horizon))
            self._publish_trace(dict(event=f"{self._policy_name}_budget", start_ns=self._schedule.start, episode_id=self._schedule.episode, policy=self._policy_name, sim_ns=now, worker_seconds=workers, total_worker_seconds=sum(workers.values())))
            self._schedule = None
        self._executor.reset(now)
        self._worker_updates.clear()
        for topics in self._topics.values():
            self._clear_map(topics)
            topics.detection_sequence = 0
            topics.detections.clear()
            topics.pending_detections.clear()
        self._observations.publish(_json(dict(episode_id=None, sim_ns=self._now(), frame=self._frame, robots={}, workers={})))

    def _clear_map(self, topics: _RobotTopics) -> None:
        topics.pending_map = topics.observed = None
        topics.audio_ns = topics.still_from_ns = None
        if topics.map_stamp is not None:
            empty = OccupancyGrid()
            empty.header.frame_id = self._frame
            empty.header.stamp = self.get_clock().now().to_msg()
            topics.map_pub.publish(empty)
        topics.map_stamp = None
        topics.map_revision = 0

    def _action(self, msg: String) -> None:
        try:
            self._executor.now_ns = self._now()
            if self._policy_name in (POLICY, FIXED):
                raise ValueError("the team schedule owns the action ingress")
            self._executor.submit(Action.parse(_object(msg.data)))
        except (ValueError, OverflowError) as exc:
            self._publish_trace(dict(episode_id=self._executor.episode_id, sim_ns=self._now(), event="rejected", detail="invalid_action", error=str(exc)))

    def _ack(self, msg: String) -> None:
        try:
            data = _object(msg.data)
        except ValueError:
            return
        now = self._now()
        stamp = data.get("applied_ns")
        if data.get("event") == "worker_applied" and type(stamp) is int and stamp > now:
            if data.get("episode_id") == self._executor.episode_id and stamp <= now + self._executor.fresh_ns:
                self._worker_updates.append(data)
        else:
            self._executor.audio_ack(data, now)

    def _odom(self, name: str, msg: Odometry) -> None:
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        twist = msg.twist.twist
        linear, angular = math.hypot(twist.linear.x, twist.linear.y), abs(twist.angular.z)
        robot = self._executor.robots[name]
        if self._executor.valid_stamp(stamp, self._now() + self._executor.fresh_ns) and math.isfinite(linear) and math.isfinite(angular) and (robot.velocity is None or stamp > robot.velocity[0]):
            topics = self._topics[name]
            previous = robot.velocity
            if linear > self._executor.still_mps or angular > self._executor.still_radps:
                topics.still_from_ns = None
            elif topics.still_from_ns is None or previous is None or stamp-previous[0] > self._executor.fresh_ns:
                topics.still_from_ns = stamp
            robot.velocity = (stamp, linear, angular)

    def _map(self, name: str, msg: OccupancyGrid) -> None:
        topics = self._topics[name]
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        latest = topics.map_stamp if topics.pending_map is None else Time.from_msg(topics.pending_map.header.stamp).nanoseconds
        if self._executor.valid_stamp(stamp, self._now() + self._executor.fresh_ns) and (latest is None or stamp >= latest):
            topics.pending_map = msg

    def _detection(self, name: str, msg: SoundDetection) -> None:
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        topics = self._topics[name]
        key = stamp, msg.event_id
        if self._executor.valid_stamp(stamp, self._now() + self._executor.fresh_ns) and key not in topics.detections:
            topics.pending_detections[key] = msg

    def _transform(self, frame: str, time: Time) -> tuple[float, float, float, int] | None:
        frame = frame.strip("/")
        if frame == self._frame:
            return (0.0, 0.0, 0.0, time.nanoseconds)
        if not frame:
            return None
        try:
            tf = self._tf_buffer.lookup_transform(self._frame, frame, time)
        except tf2_ros.TransformException:
            return None
        return tf.transform.translation.x, tf.transform.translation.y, _yaw(tf.transform.rotation), Time.from_msg(tf.header.stamp).nanoseconds

    def _publish_map(self, topics: _RobotTopics) -> None:
        msg = topics.pending_map
        if msg is None:
            return
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds > self._now():
            return
        tf = self._transform(msg.header.frame_id, stamp)
        if tf is None:
            return
        x, y, yaw, _ = tf
        grid = copy.deepcopy(msg)
        grid.header.frame_id = self._frame
        origin = grid.info.origin
        ox, oy = origin.position.x, origin.position.y
        origin.position.x = x + math.cos(yaw) * ox - math.sin(yaw) * oy
        origin.position.y = y + math.sin(yaw) * ox + math.cos(yaw) * oy
        angle = yaw + _yaw(origin.orientation)
        origin.orientation.x = origin.orientation.y = 0.0
        origin.orientation.z, origin.orientation.w = math.sin(angle / 2), math.cos(angle / 2)
        topics.map_pub.publish(grid)
        if self._policy_name in (POLICY, FIXED) and grid.info.width and grid.info.height:
            topics.observed = Grid(np.asarray(grid.data).reshape(grid.info.height, grid.info.width), (origin.position.x, origin.position.y), grid.info.resolution, angle)
        topics.map_stamp = stamp.nanoseconds
        topics.map_revision += 1
        topics.pending_map = None

    def _heard(self, topics: _RobotTopics, now: int) -> list[dict[str, object]]:
        for key, msg in sorted(topics.pending_detections.items()):
            if key[0] > now:
                break
            # Detector accumulates 75 frames of 20 ms after the onset.
            allowance = 2 * NS if self._schedule is not None else 0
            if now - key[0] > self._executor.fresh_ns + allowance:
                del topics.pending_detections[key]
                continue
            frame = msg.header.frame_id
            map_heading = frame.strip("/") == self._frame and self._schedule is not None
            if map_heading and topics.binding is not None:
                frame = topics.binding.base_frame
            mic = self._transform(frame, Time.from_msg(msg.header.stamp))
            if mic is None:
                continue
            x, y, yaw, _ = mic
            if map_heading:
                yaw = 0.0
            bearing = math.remainder(yaw + msg.azimuth_rad, math.tau) if math.isfinite(msg.azimuth_rad) else None
            # The bus uses simulator source IDs for deduplication. Policy IDs
            # identify observations within one robot and episode only.
            topics.detection_sequence += 1
            topics.detections[key] = dict(stamp_ns=key[0], event_id=f"detection:{topics.detection_sequence}", kind=msg.kind, xy=[x, y], bearing_rad=bearing, level_db=msg.level_db if math.isfinite(msg.level_db) else None, confidence=msg.confidence if math.isfinite(msg.confidence) else None)
            del topics.pending_detections[key]
        keys = sorted(topics.detections)[-64:]
        topics.detections = {key: topics.detections[key] for key in keys}
        return [dict(topics.detections[key], age_ns=now - key[0]) for key in keys]

    def _closed_form_audio(self, name: str, msg: String) -> None:
        try:
            span = json.loads(msg.data)
        except ValueError:
            return
        topic = self._topics[name]
        if span is None:
            topic.audio_ns = None
        elif isinstance(span, list) and len(span) == 2 and all(type(x) is int for x in span):
            start, end = span
            if 0 <= start < end and self._executor.valid_stamp(end, self._now()+self._executor.fresh_ns):
                if topic.audio_ns is None or end > topic.audio_ns[1]:
                    topic.audio_ns = (max(self._executor.start_ns, start), end)

    def _closed_form_progress(self, msg: String) -> None:
        try:
            row = _object(msg.data)
        except ValueError:
            return
        schedule = self._schedule
        count, elapsed = row.get("found_count"), row.get("elapsed_s")
        if schedule is not None and row.get("event") in ("found", "found_all") and type(count) is int and isinstance(elapsed, (int, float)):
            if 0 <= elapsed <= (self._now()-schedule.start+self._executor.fresh_ns)/NS:
                schedule.found = max(schedule.found, count)

    def _publish_trace(self, data: dict[str, object]) -> None:
        if self._schedule is not None:
            self._schedule.seen_event(data)
        actor = data.get("actor")
        topics = self._topics.get(actor) if isinstance(actor, str) else None
        self._trace.publish(_json(dict(data, map_revision=topics.map_revision if topics is not None else None)))

    def _tick(self) -> None:
        now = self._now()
        episode = self._executor.episode_id
        if self._last_tick is not None and now < self._last_tick[0] and episode == self._last_tick[1]:
            self._reset_floor = episode
            self._clear_episode()
        self._last_tick = (now, self._executor.episode_id)
        pending = self._worker_updates
        self._worker_updates = []
        updates = []
        for update in pending:
            stamp = update.get("applied_ns")
            if type(stamp) is int:
                if stamp <= now:
                    updates.append((stamp, str(update.get("worker")), update))
                elif stamp <= now + self._executor.fresh_ns:
                    self._worker_updates.append(update)
        for _, _, update in sorted(updates, key=lambda item: item[:2]):
            self._executor.audio_ack(update, now)
        self._executor.tick(now)
        if self._executor.episode_id is None:
            return
        robots: dict[str, object] = {}
        listeners: list[Listener] = []
        bearings: list[Detection] = []
        maps: dict[str, tuple[int, Grid]] = {}
        for name, topics in self._topics.items():
            robot = self._executor.robots[name]
            if topics.binding is None:
                continue
            self._publish_map(topics)
            pose = self._transform(topics.binding.base_frame, Time())
            if pose is not None and not max(self._executor.start_ns, now - self._executor.fresh_ns) <= pose[3] <= now:
                pose = None
            vel = robot.velocity
            if vel is not None and (vel[0] > now or now - vel[0] > self._executor.fresh_ns):
                vel = None
            heard = self._heard(topics, now)
            if self._schedule is not None:
                if topics.observed is not None:
                    maps[name] = (topics.map_revision, topics.observed)
                if pose is not None and vel is not None:
                    span = topics.audio_ns
                    audio = span is not None and now-self._executor.fresh_ns <= span[1] <= now+self._executor.fresh_ns
                    still = vel[1] <= self._executor.still_mps and vel[2] <= self._executor.still_radps
                    ready = robot.listen is None and topics.client.server_is_ready()
                    coverage = (max(span[0], topics.still_from_ns) / NS, span[1] / NS) if span is not None and topics.still_from_ns is not None else None
                    listeners.append(Listener(name, (pose[0], pose[1]), still, audio, ready, robot.role, coverage))
                for row in heard:
                    xy, bearing, stamp = row["xy"], row["bearing_rad"], row["stamp_ns"]
                    if isinstance(xy, list) and isinstance(bearing, (float, int)) and type(stamp) is int and now-stamp <= 4 * NS:
                        bearings.append(Detection(name, (float(xy[0]), float(xy[1])), bearing, stamp/NS, str(row["event_id"])))
            robots[name] = dict(
                pose=pose, velocity=vel, nav=robot.navigation, role=robot.role, detections=heard, since_detection_ns=heard[-1]["age_ns"] if heard else None,
                map=dict(topic=topics.map_pub.topic_name, stamp_ns=topics.map_stamp, revision=topics.map_revision) if topics.map_stamp is not None else None,
            )
        remaining = max(0, self._horizon - (now - self._executor.start_ns))
        observation: dict[str, object] = dict(episode_id=self._executor.episode_id, sim_ns=now, start_ns=self._executor.start_ns, remaining_ns=remaining, frame=self._frame, robots=robots, workers=self._executor.worker_state)
        if self._schedule is not None:
            workers = []
            for name, frame in sorted(self._worker_frames.items()):
                pose = self._transform(frame, Time())
                if pose is not None and now-self._executor.fresh_ns <= pose[3] <= now:
                    state = self._executor.worker_state.get(name, {}).get("working")
                    workers.append(Worker(name, (pose[0], pose[1]), state if isinstance(state, bool) else None))
            actions, decision = self._schedule.step(now, remaining, maps, tuple(listeners), tuple(workers), tuple(bearings))
            if decision is not None:
                self._publish_trace(decision)
            for action in actions:
                self._executor.submit(action, listening=self._schedule.listening_for(action))
            if self._schedule.geometry is not None:
                mass = self._schedule.belief.intensity(self._schedule.found)
                observation["room_mass"] = self._schedule.geometry.graph.room_mass(np.log(np.maximum(mass, 1e-300)))
        self._observations.publish(_json(observation))

    def _send(self, name: str, token: int, action: Action) -> bool:
        robot = self._topics[name]
        if robot.binding is None or not robot.client.server_is_ready():
            return False
        x, y, yaw = action.target
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self._frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        future = robot.client.send_goal_async(goal)
        future.add_done_callback(functools.partial(self._goal_ack, name, token))
        return True

    def _goal_ack(self, name: str, token: int, future: Future) -> None:
        try:
            handle = future.result()
        except Exception as exc:
            # An uncertain delivery retains the slot until the server reports a terminal result.
            self.get_logger().error(f"{name}: Nav2 goal acknowledgement uncertain: {exc}")
            return
        if handle is None:
            self.get_logger().error(f"{name}: no Nav2 goal acknowledgement")
            return
        if not handle.accepted:
            self._executor.nav_terminal(name, token, "rejected", self._now())
            return
        self._handles[token] = handle
        handle.get_result_async().add_done_callback(functools.partial(self._result, name, token))
        self._executor.nav_accepted(name, token, self._now())

    def _cancel(self, name: str, token: int) -> bool:
        handle = self._handles.get(token)
        if handle is None:
            return False
        handle.cancel_goal_async().add_done_callback(functools.partial(self._cancel_ack, name, token))
        return True

    def _cancel_ack(self, name: str, token: int, future: Future) -> None:
        try:
            reply = future.result()
            if reply is not None and reply.goals_canceling:
                return
        except Exception as exc:
            self.get_logger().warning(f"{name}: Nav2 cancel acknowledgement uncertain: {exc}")
        self._executor.nav_cancel_rejected(name, token, self._now())

    def _result(self, name: str, token: int, future: Future) -> None:
        try:
            reply = future.result()
            if reply is None:
                return
            status = reply.status
        except Exception as exc:
            self.get_logger().error(f"{name}: Nav2 result unavailable: {exc}")
            return
        terminal = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_CANCELED: "canceled", GoalStatus.STATUS_ABORTED: "aborted"}.get(status)
        if terminal is not None:
            self._handles.pop(token, None)
            self._executor.nav_terminal(name, token, terminal, self._now())

    def _set_roles(self, roles: tuple[str, ...]) -> bool:
        if not self._judge.service_is_ready():
            return False
        param = Parameter("task.team_search.listen_only", value=",".join(roles))
        self._judge.call_async(SetParameters.Request(parameters=[param.to_parameter_msg()])).add_done_callback(self._role_ack)
        return True

    def _role_ack(self, future: Future) -> None:
        try:
            reply = future.result()
            results = [] if reply is None else reply.results
            accepted = bool(results) and all(result.successful for result in results)
        except Exception as exc:
            self.get_logger().warning(f"Team role acknowledgement unavailable: {exc}")
            accepted = False
        self._executor.role_ack(accepted, self._now())


def main() -> None:
    TeamSearchNode.run_main()
