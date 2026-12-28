"""Sim-time execution of policy actions, independent of ROS transport."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

NS = 1_000_000_000
AUDIO_KINDS = ("pause", "resume", "call_out")


@dataclass(frozen=True)
class Action:
    episode_id: int
    sequence: int
    action_id: str
    policy: str
    actor: str
    at_ns: int
    expires_ns: int
    kind: str
    reason: str
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    duration_ns: int = 0
    role: str = ""
    pause_id: str = ""

    @classmethod
    def parse(cls, data: dict[str, object]) -> Action:
        def integer(key: str) -> int:
            value = data.get(key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
            return value

        def string(key: str) -> str:
            value = data.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
            return value

        kind = string("kind")
        if kind not in ("goal", "listen", "role", "noop", *AUDIO_KINDS):
            raise ValueError("unknown action kind")
        at, expires = integer("at_ns"), integer("expires_ns")
        if expires <= at:
            raise ValueError("expires_ns must follow at_ns")
        duration = integer("duration_ns") if kind in ("listen", "pause") else 0
        if kind in ("listen", "pause") and duration == 0:
            raise ValueError("duration_ns must be positive")
        goal = (0.0, 0.0, 0.0)
        if kind == "goal":
            raw = data.get("target")
            if not isinstance(raw, list) or len(raw) != 3 or any(type(x) not in (float, int) or not math.isfinite(x) for x in raw):
                raise ValueError("target must be [x, y, yaw] in the observation frame")
            goal = (float(raw[0]), float(raw[1]), float(raw[2]))
        role = string("role") if kind == "role" else ""
        if role and role not in ("searcher", "listener"):
            raise ValueError("unknown role")
        return cls(integer("episode_id"), integer("sequence"), string("action_id"), string("policy"), string("actor"), at, expires, kind, string("reason"), goal, duration, role, string("pause_id") if kind == "resume" else "")

    @property
    def request_id(self) -> str:
        # Sequence is unique within the episode for this policy.
        return f"{len(self.policy)}:{self.policy}:{self.sequence}"


@dataclass
class GoalSlot:
    token: int
    action: Action
    accepted: bool = False
    cancel: bool = False
    retry_ns: int | float = 0


@dataclass
class Robot:
    available: bool = True
    role: str = "searcher"
    goal: Action | None = None
    goal_started: bool = False
    slot: GoalSlot | None = None
    listen: Action | None = None
    still_since: int | None = None
    brake_ns: int = 0
    listen_started: bool = False
    velocity: tuple[int, float, float] | None = None
    navigation: str = "idle"


@dataclass(frozen=True)
class ListeningWindow:
    action: Action
    start_ns: int

    @property
    def end_ns(self) -> int:
        return min(self.action.expires_ns, self.start_ns + self.action.duration_ns)


@dataclass
class AudioRequest:
    action: Action
    wire: dict[str, object]
    next_ns: int
    accepted: bool | None = None
    scheduled_ns: int | None = None
    applied_ns: int | None = None
    listening: tuple[ListeningWindow, ...] = ()
    sent: bool = False
    listen_lost: bool = False


@dataclass
class Executor:
    robots: dict[str, Robot]
    workers: frozenset[str]
    trace: Callable[[dict[str, object]], None]
    send: Callable[[str, int, Action], bool]
    cancel: Callable[[str, int], bool]
    audio: Callable[[dict[str, object]], None]
    set_roles: Callable[[tuple[str, ...]], bool]
    fresh_ns: int
    still_mps: float
    still_radps: float
    retry_ns: int = 250_000_000
    episode_id: int | None = field(init=False, default=None)
    start_ns: int = field(init=False, default=0)
    now_ns: int = field(init=False, default=0)
    _queue: list[Action] = field(init=False, default_factory=list)
    _listening: dict[tuple[str, str], tuple[ListeningWindow, ...]] = field(init=False, default_factory=dict)
    _seen: set[tuple[str, int]] = field(init=False, default_factory=set)
    _ids: set[tuple[str, str]] = field(init=False, default_factory=set)
    _audio: dict[str, AudioRequest] = field(init=False, default_factory=dict)
    worker_state: dict[str, dict[str, object]] = field(init=False, default_factory=dict)
    _role_queue: list[Action] = field(init=False, default_factory=list)
    _role_inflight: tuple[Action | None, tuple[str, ...]] | None = field(init=False, default=None)
    _judge_roles: tuple[str, ...] = field(init=False, default=())
    _token: int = field(init=False, default=0)

    def _event(self, action: Action, event: str, detail: str, **data: object) -> None:
        self.trace(dict(episode_id=action.episode_id, sequence=action.sequence, action_id=action.action_id, policy=action.policy, actor=action.actor, kind=action.kind, reason=action.reason, at_ns=action.at_ns, sim_ns=self.now_ns, event=event, detail=detail, **data))

    def begin(self, episode_id: int, start_ns: int, now_ns: int) -> None:
        if self.episode_id == episode_id:
            return
        self.reset(now_ns)
        self.episode_id, self.start_ns = episode_id, start_ns

    def reset(self, now_ns: int) -> None:
        self.now_ns = now_ns
        for action in (*self._queue, *self._role_queue):
            self._event(action, "ended", "episode_closed")
        for request in self._audio.values():
            self._event(request.action, "ended", "episode_closed")
        self.episode_id = None
        self._queue.clear()
        self._listening.clear()
        self._seen.clear()
        self._ids.clear()
        self._audio.clear()
        self.worker_state.clear()
        self._role_queue.clear()
        for name in sorted(self.robots):
            self.stop_robot(name)

    def stop_robot(self, name: str) -> None:
        robot = self.robots[name]
        for action in (robot.goal, robot.listen):
            if action is not None:
                self._event(action, "ended", "robot_stopped")
        robot.goal = robot.listen = None
        robot.goal_started = robot.listen_started = False
        robot.still_since = robot.velocity = None
        robot.navigation = "idle"
        robot.role = "searcher"
        self._cancel(name, robot)

    def valid_stamp(self, stamp: int, now: int) -> bool:
        return self.episode_id is not None and self.start_ns <= stamp <= now

    def submit(self, action: Action, *, listening: tuple[ListeningWindow, ...] = ()) -> bool:
        if action.episode_id != self.episode_id or action.at_ns < self.start_ns:
            self._event(action, "rejected", "stale_episode")
            return False
        seq, ident = (action.policy, action.sequence), (action.policy, action.action_id)
        if seq in self._seen or ident in self._ids:
            self._event(action, "rejected", "duplicate")
            return False
        self._seen.add(seq)
        self._ids.add(ident)
        self._queue.append(action)
        if listening:
            self._listening[ident] = listening
        return True

    def tick(self, now_ns: int) -> None:
        self.now_ns = now_ns

        def ready(action: Action) -> bool:
            # Queue short absolute windows on the audio timeline ahead of
            # time. The wire timestamp still specifies the start of silence.
            lead = NS if action.kind == "pause" and action.policy == "fixed_quiet_period" else 0
            return action.at_ns <= now_ns + lead

        due = sorted((action for action in self._queue if ready(action)), key=lambda a: (a.at_ns, a.actor, a.action_id, a.policy, a.sequence))
        self._queue[:] = [action for action in self._queue if not ready(action)]
        for action in due:
            self._dispatch(action, self._listening.pop((action.policy, action.action_id), ()))
        for name, robot in sorted(self.robots.items()):
            self._move(name, robot)
        self._roles()
        for ident, request in tuple(self._audio.items()):
            if now_ns >= request.action.expires_ns:
                # Allow delayed source ACKs, but never resend an expired command.
                if request.action.policy == "fixed_quiet_period" and now_ns < request.action.expires_ns + self.fresh_ns:
                    continue
                if request.accepted is None:
                    self._event(request.action, "rejected", "audio_ack_timeout")
                del self._audio[ident]
            elif request.accepted is not False and not request.listen_lost and request.listening and not any(self._supports_pause(window, request.action) for window in request.listening):
                if request.sent:
                    request.listen_lost = True
                    self._event(request.action, "interrupted", "listen_window_lost")
                else:
                    self._event(request.action, "rejected", "listen_window_lost")
                    del self._audio[ident]
            elif request.accepted is None and not request.listen_lost and now_ns >= request.next_ns:
                request.next_ns = now_ns + self.retry_ns
                request.sent = True
                self.audio(request.wire)

    def _dispatch(self, action: Action, listening: tuple[ListeningWindow, ...]) -> None:
        name = action.actor
        self._event(action, "requested", "policy_action")
        if self.now_ns >= action.expires_ns:
            self._event(action, "rejected", "expired")
        elif name not in (self.workers if action.kind in ("pause", "resume") else self.robots):
            self._event(action, "rejected", "unknown_actor")
        elif name in self.robots and not self.robots[name].available:
            self._event(action, "rejected", "robot_unavailable")
        elif action.kind in AUDIO_KINDS:
            wire: dict[str, object] = dict(request_id=action.request_id, episode_id=action.episode_id, operation=action.kind, actor=name, at_ns=action.at_ns)
            if action.kind == "pause":
                wire["duration_ns"] = action.duration_ns
            if action.kind == "resume":
                wire["pause_id"] = action.pause_id
            self._audio[action.request_id] = AudioRequest(action, wire, self.now_ns, listening=listening)
        elif action.kind == "role":
            self._role_queue.append(action)
        elif action.kind == "noop":
            self._event(action, "applied", "noop")
        else:
            robot = self.robots[name]
            if action.kind == "goal":
                if robot.goal is not None:
                    self._event(robot.goal, "ended", "superseded")
                robot.goal, robot.goal_started = action, False
                self._cancel(name, robot)
            else:
                if robot.listen is not None and self.now_ns >= robot.listen.expires_ns:
                    self._listen(name, robot, robot.listen)
                if robot.listen is not None:
                    self._event(action, "rejected", "listen_busy")
                    return
                robot.listen = action
                robot.brake_ns = self.now_ns
                self._cancel(name, robot)

    def _move(self, name: str, robot: Robot) -> None:
        if robot.slot is not None and robot.slot.cancel:
            self._cancel(name, robot)
        if robot.listen is not None:
            self._listen(name, robot, robot.listen)
        goal = robot.goal
        if goal is None or robot.slot is not None or robot.listen is not None:
            return
        if not robot.goal_started and self.now_ns >= goal.expires_ns:
            self._event(goal, "rejected", "nav_send_timeout")
            robot.goal = None
            return
        self._token += 1
        if self.send(name, self._token, goal):
            robot.slot = GoalSlot(self._token, goal)
            robot.navigation = "sending"

    def _stationary(self, robot: Robot) -> bool:
        velocity = robot.velocity
        return robot.slot is None and velocity is not None and max(robot.brake_ns, self.now_ns - self.fresh_ns) <= velocity[0] <= self.now_ns and velocity[1] <= self.still_mps and velocity[2] <= self.still_radps

    def _supports_pause(self, window: ListeningWindow, pause: Action) -> bool:
        robot = self.robots.get(window.action.actor)
        return (
            robot is not None and robot.available and robot.listen is window.action
            and robot.still_since == window.start_ns and self._stationary(robot)
            and self.now_ns < window.end_ns and pause.at_ns + pause.duration_ns <= window.end_ns
        )

    def _listen(self, name: str, robot: Robot, listen: Action) -> None:
        if self._stationary(robot):
            if robot.still_since is None:
                robot.still_since = self.now_ns
            if not robot.listen_started and self.now_ns < listen.expires_ns:
                robot.listen_started = True
                self._event(listen, "applied", "stationary")
            if robot.listen_started and self.now_ns - robot.still_since >= listen.duration_ns:
                self._event(listen, "ended", "dwell_complete")
                robot.listen = None
        elif robot.still_since is not None:
            robot.still_since = None
            self._event(listen, "interrupted", "stationarity_lost")
            if listen.policy == "fixed_quiet_period":
                robot.listen_started = False
        if robot.listen is not None and self.now_ns >= listen.expires_ns:
            self._event(listen, "ended" if robot.listen_started else "rejected", "listen_deadline")
            robot.listen = None
        if robot.listen is None:
            robot.listen_started = False
            robot.still_since = None
            if robot.slot is None:
                robot.navigation = "idle"
        elif robot.slot is None:
            robot.navigation = "listening" if robot.still_since is not None else "braking"

    def _cancel(self, name: str, robot: Robot) -> None:
        slot = robot.slot
        if slot is None:
            return
        if not slot.cancel:
            slot.cancel = True
            slot.retry_ns = self.now_ns
            self._event(slot.action, "cancel_requested", "release_navigation", token=slot.token)
        robot.navigation = "canceling"
        if slot.accepted and self.now_ns >= slot.retry_ns:
            slot.retry_ns = self.now_ns + self.retry_ns
            if self.cancel(name, slot.token):
                slot.retry_ns = math.inf

    def nav_cancel_rejected(self, name: str, token: int, now_ns: int) -> None:
        slot = self.robots[name].slot
        if slot is not None and slot.token == token:
            slot.retry_ns = now_ns + self.retry_ns

    def nav_accepted(self, name: str, token: int, now_ns: int) -> None:
        self.now_ns = now_ns
        robot = self.robots[name]
        slot = robot.slot
        if slot is None or slot.token != token:
            return
        slot.accepted = True
        if now_ns >= slot.action.expires_ns and not robot.goal_started:
            if robot.goal is slot.action:
                robot.goal = None
                self._event(slot.action, "rejected", "nav_ack_timeout")
            self._cancel(name, robot)
        elif slot.cancel:
            self._cancel(name, robot)
        else:
            self._event(slot.action, "applied", "nav_resumed" if robot.goal_started else "nav_accepted", token=token)
            robot.goal_started = True
            robot.navigation = "moving"

    def nav_terminal(self, name: str, token: int, status: str, now_ns: int) -> None:
        self.now_ns = now_ns
        robot = self.robots[name]
        slot = robot.slot
        if slot is None or slot.token != token:
            return
        robot.slot = None
        if robot.listen is not None:
            robot.brake_ns = now_ns
        robot.navigation = status
        self._event(slot.action, "nav_terminal", status, token=token)
        # A goal that completed before braking needs no resend.
        if robot.goal is slot.action and (not slot.cancel or status == "succeeded"):
            robot.goal = None
            robot.goal_started = False

    def _roles(self) -> None:
        if self._role_inflight is not None:
            return
        current = tuple(name for name, robot in sorted(self.robots.items()) if robot.role == "listener")
        if current != self._judge_roles:
            if self.set_roles(current):
                self._role_inflight = (None, current)
            return
        while self._role_queue:
            action = self._role_queue[0]
            if self.now_ns >= action.expires_ns:
                self._role_queue.pop(0)
                self._event(action, "rejected", "role_service_timeout")
                continue
            roles = set(current)
            (roles.add if action.role == "listener" else roles.discard)(action.actor)
            desired = tuple(sorted(roles))
            if self.set_roles(desired):
                self._role_inflight = (self._role_queue.pop(0), desired)
            return

    def role_ack(self, accepted: bool, now_ns: int) -> None:
        self.now_ns = now_ns
        if self._role_inflight is None:
            return
        action, roles = self._role_inflight
        self._role_inflight = None
        if accepted:
            self._judge_roles = roles
        if action is not None and action.episode_id == self.episode_id:
            if accepted and now_ns < action.expires_ns and self.robots[action.actor].available:
                self.robots[action.actor].role = action.role
                self._event(action, "applied", "judge_role_ack", role=action.role)
            else:
                self._event(action, "rejected", "judge_role_late_ack" if accepted else "judge_role_rejected")

    def audio_ack(self, data: dict[str, object], now_ns: int) -> None:
        self.now_ns = now_ns
        if self.episode_id is None or type(data.get("episode_id")) is not int or data["episode_id"] != self.episode_id:
            return
        if data.get("event") == "command_ack":
            ident = data.get("request_id")
            accepted = data.get("accepted")
            request = self._audio.get(ident) if isinstance(ident, str) else None
            if request is None or request.accepted is not None or (now_ns >= request.action.expires_ns and request.action.policy != "fixed_quiet_period") or type(accepted) is not bool:
                return
            request.accepted = accepted
            scheduled = data.get("scheduled_ns")
            request.scheduled_ns = scheduled if type(scheduled) is int else None
            error = data.get("reason", data.get("error"))
            self._event(request.action, "acknowledged" if request.accepted else "rejected", "audio_command_ack", request_id=ident, scheduled_ns=request.scheduled_ns, error=error if isinstance(error, str) else None)
            self._confirm_audio_application(request)
        elif data.get("event") == "worker_applied":
            stamp, worker = data.get("applied_ns"), data.get("worker")
            pauses = data.get("pause_ids")
            if type(stamp) is not int or not self.valid_stamp(stamp, now_ns) or not isinstance(worker, str) or worker not in self.workers or type(data.get("working")) is not bool or not isinstance(pauses, list) or any(not isinstance(p, str) for p in pauses):
                return
            previous = self.worker_state.get(worker)
            if previous is not None and stamp <= cast(int, previous["applied_ns"]):
                return
            self.worker_state[worker] = dict(working=data["working"], applied_ns=stamp, pause_ids=pauses)
            resume_ids = data.get("resume_request_ids", [])
            resumes = resume_ids if data["working"] and isinstance(resume_ids, list) and all(isinstance(ident, str) for ident in resume_ids) else []
            self.trace(dict(episode_id=self.episode_id, actor=worker, sim_ns=stamp, event="worker_applied", working=data["working"], pause_ids=pauses, resume_request_ids=resumes))
            previous_pauses = set(cast(list[str], previous["pause_ids"])) if previous is not None else set()
            newly_paused = set(cast(list[str], pauses)) - previous_pauses if not data["working"] else set()
            for kind, ids in (("pause", newly_paused), ("resume", set(resumes))):
                for ident in sorted(ids):
                    request = self._audio.get(ident)
                    if request is None or request.accepted is False or request.applied_ns is not None:
                        continue
                    action = request.action
                    if action.actor != worker or action.kind != kind or not action.at_ns <= stamp < action.expires_ns or (now_ns >= action.expires_ns and action.policy != "fixed_quiet_period"):
                        continue
                    request.applied_ns = stamp
                    self._confirm_audio_application(request)

    def _confirm_audio_application(self, request: AudioRequest) -> None:
        # Either ACK can arrive first. Only explicit evidence for this request
        # can turn accepted scheduling into an applied source transition.
        if request.accepted and request.applied_ns is not None:
            earliest = request.scheduled_ns if request.scheduled_ns is not None else request.action.at_ns
            if request.applied_ns >= earliest:
                self._event(request.action, "applied", "worker_source_ack", applied_ns=request.applied_ns, request_id=request.action.request_id)
