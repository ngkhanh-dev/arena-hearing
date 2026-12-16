from dataclasses import replace

import pytest

from arena_hearing.team_schedule import Action, Executor, Robot


class Harness:
    def __init__(self) -> None:
        self.trace: list[dict[str, object]] = []
        self.sends: list[tuple[str, int, Action]] = []
        self.cancels: list[tuple[str, int]] = []
        self.commands: list[dict[str, object]] = []
        self.roles: list[tuple[str, ...]] = []
        self.engine = Executor(
            {"jackal_1": Robot(), "jackal_2": Robot()}, frozenset({"worker"}), self.trace.append,
            lambda name, token, goal: self.sends.append((name, token, goal)) is None,
            lambda name, token: self.cancels.append((name, token)) is None,
            self.commands.append, lambda roles: self.roles.append(roles) is None, 30, 0.02, 0.05, 25,
        )
        self.engine.begin(7, 100, 100)

    def action(self, action_kind: str, seq: int, actor: str = "jackal_1", **fields: object) -> Action:
        data: dict[str, object] = dict(episode_id=7, sequence=seq, action_id=f"a{seq}", policy="fixture", actor=actor, at_ns=100, expires_ns=500, kind=action_kind, reason="test")
        data.update(fields)
        return Action.parse(data)

    def events(self, event: str) -> list[dict[str, object]]:
        return [row for row in self.trace if row["event"] == event]


def test_listen_waits_for_terminal_and_fresh_stationary_odometry_then_resumes() -> None:
    h = Harness()
    e = h.engine
    goal = h.action("goal", 1, target=[1, 2, 0])
    e.submit(goal)
    e.tick(100)
    token = h.sends[0][1]
    listen = h.action("listen", 2, at_ns=110, duration_ns=40)
    e.submit(listen)
    e.tick(110)
    assert h.cancels == []  # The goal is still awaiting the server's response.
    e.nav_accepted("jackal_1", token, 120)
    assert h.cancels == [("jackal_1", token)]
    e.robots["jackal_1"].velocity = (155, 0.0, 0.0)
    e.tick(155)
    assert h.events("applied") == []
    e.nav_terminal("jackal_1", token, "canceled", 160)
    e.tick(160)
    assert h.events("applied") == []
    e.robots["jackal_1"].velocity = (170, 0.05, 0.0)
    e.tick(170)
    assert h.events("applied") == []
    e.robots["jackal_1"].velocity = (180, 0.0, 0.0)
    for _ in range(10):
        e.tick(180)
    assert len(h.sends) == 1
    assert [row["sim_ns"] for row in h.events("applied")] == [180]
    e.robots["jackal_1"].velocity = (220, 0.0, 0.0)
    e.tick(220)
    assert len(h.sends) == 2
    assert h.sends[1][2] == goal
    assert h.events("ended")[-1]["detail"] == "dwell_complete"


def test_reset_keeps_pending_goal_slot_until_old_server_is_terminal() -> None:
    h = Harness()
    e = h.engine
    old = h.action("goal", 1, target=[1, 2, 0])
    e.submit(old)
    e.tick(100)
    old_token = h.sends[0][1]
    e.reset(110)
    e.begin(8, 120, 120)
    assert not e.submit(old)
    e.submit(replace(old, episode_id=8, at_ns=120))
    e.nav_accepted("jackal_1", old_token, 130)
    e.tick(140)
    assert len(h.sends) == 1 and h.cancels == [("jackal_1", old_token)]
    e.nav_cancel_rejected("jackal_1", old_token, 140)
    e.tick(165)
    assert len(h.cancels) == 2 and len(h.sends) == 1
    e.nav_terminal("jackal_1", old_token, "canceled", 170)
    e.tick(175)
    new_token = h.sends[1][1]
    e.nav_terminal("jackal_1", old_token, "canceled", 180)
    e.nav_accepted("jackal_1", new_token, 185)
    assert [row["episode_id"] for row in h.events("applied")] == [8]


def test_due_batch_has_stable_order_and_rejects_duplicate_producer_sequences() -> None:
    h = Harness()
    e = h.engine
    for action in (h.action("noop", 3, "jackal_2"), h.action("noop", 2), h.action("noop", 1), h.action("noop", 4, at_ns=115)):
        assert e.submit(action)
    assert not e.submit(h.action("noop", 2, action_id="new"))
    assert not e.submit(h.action("noop", 5, action_id="a2"))
    e.tick(115)
    assert [row["action_id"] for row in h.events("requested")] == ["a1", "a2", "a3", "a4"]


def test_worker_waits_for_source_ack_and_ignores_old_episode_or_out_of_order_acks() -> None:
    h = Harness()
    e = h.engine
    pause = h.action("pause", 1, "worker", duration_ns=60)
    e.submit(pause)
    e.tick(100)
    e.tick(124)
    assert len(h.commands) == 1
    e.tick(125)
    assert h.commands[0] == h.commands[1]
    ack = dict(event="command_ack", episode_id=7, request_id=pause.request_id, accepted=True, scheduled_ns=125)
    e.audio_ack(dict(ack, episode_id=6), 127)
    assert not h.events("acknowledged")
    e.audio_ack(ack, 130)
    assert h.events("acknowledged") and not h.events("applied")
    src = dict(event="worker_applied", episode_id=7, applied_ns=135, worker="worker", working=False, pause_ids=[pause.request_id])
    e.audio_ack(src, 140)
    e.audio_ack(dict(src, applied_ns=131, working=True, pause_ids=[]), 142)
    assert not e.worker_state["worker"]["working"]
    assert h.events("applied")[0]["applied_ns"] == 135
    e.reset(150)
    e.begin(8, 160, 160)
    e.audio_ack(dict(src, applied_ns=170), 170)
    assert e.worker_state == {}


def test_late_ack_at_expiry_has_no_effect_and_roles_require_judge_ack() -> None:
    h = Harness()
    e = h.engine
    call = h.action("call_out", 1, expires_ns=125)
    role = h.action("role", 2, role="listener")
    e.submit(call)
    e.submit(role)
    e.tick(100)
    assert e.robots["jackal_1"].role == "searcher"
    assert h.roles == [("jackal_1",)]
    e.audio_ack(dict(event="command_ack", episode_id=7, request_id=call.request_id, accepted=True), 125)
    e.tick(125)
    assert h.events("rejected")[-1]["detail"] == "audio_ack_timeout"
    e.role_ack(True, 130)
    assert e.robots["jackal_1"].role == "listener"
    assert h.events("applied")[-1]["detail"] == "judge_role_ack"
    e.reset(140)
    e.tick(140)
    assert h.roles[-1] == ()


@pytest.mark.parametrize("fields", [{"expires_ns": 100}, {"sequence": True}, {"target": [1, float("nan"), 0]}, {"target": ["1", 2, 0]}, {"kind": "hidden_ground_truth"}])
def test_invalid_wire_action_fails_closed(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Harness().action("goal", 1, **dict({"target": [1, 2, 0]}, **fields))


@pytest.mark.parametrize("ack", ["missing", "rejected", "late", "accepted_no_transition"])
def test_natural_worker_recovery_does_not_apply_a_resume_request(ack: str) -> None:
    h = Harness()
    e = h.engine
    resume = h.action("resume", 2, "worker", at_ns=150, pause_id="original-pause")
    e.audio_ack(dict(event="worker_applied", episode_id=7, worker="worker", applied_ns=120, working=False, pause_ids=[resume.pause_id]), 120)
    e.submit(resume)
    e.tick(150)
    reply = dict(event="command_ack", episode_id=7, request_id=resume.request_id, accepted=ack != "rejected", scheduled_ns=150, reason="test rejection")
    if ack in ("rejected", "accepted_no_transition"):
        e.audio_ack(reply, 155)
    e.audio_ack(dict(event="worker_applied", episode_id=7, worker="worker", applied_ns=200, working=True, pause_ids=[], resume_request_ids=[]), 200)
    e.tick(500)
    if ack == "late":
        e.audio_ack(reply, 510)
    assert e.worker_state["worker"]["working"] is True
    assert h.events("applied") == []
    expected = {
        "missing": ["audio_ack_timeout"],
        "rejected": ["audio_command_ack"],
        "late": ["audio_ack_timeout"],
        "accepted_no_transition": [],
    }
    assert [row["detail"] for row in h.events("rejected")] == expected[ack]


@pytest.mark.parametrize("source_first", [False, True])
def test_resume_trace_requires_both_matching_acks_in_either_order(source_first: bool) -> None:
    h = Harness()
    e = h.engine
    resume = h.action("resume", 2, "worker", at_ns=150, pause_id="original-pause")
    unrelated = h.action("resume", 3, "worker", at_ns=150, pause_id=resume.pause_id)
    e.audio_ack(dict(event="worker_applied", episode_id=7, worker="worker", applied_ns=120, working=False, pause_ids=[resume.pause_id]), 120)
    e.submit(resume)
    e.submit(unrelated)
    e.tick(150)
    command = dict(event="command_ack", episode_id=7, request_id=resume.request_id, accepted=True, scheduled_ns=150)
    source = dict(event="worker_applied", episode_id=7, worker="worker", applied_ns=170, working=True, pause_ids=[], resume_request_ids=[resume.request_id])
    e.audio_ack(dict(command, request_id=unrelated.request_id), 151)
    first, second = (source, command) if source_first else (command, source)
    e.audio_ack(first, 170)
    assert h.events("applied") == []
    e.audio_ack(second, 175)
    e.audio_ack(command, 176)
    e.audio_ack(source, 177)
    e.tick(500)
    assert [(row["action_id"], row["applied_ns"]) for row in h.events("applied")] == [(resume.action_id, 170)]
    assert h.events("rejected") == []
