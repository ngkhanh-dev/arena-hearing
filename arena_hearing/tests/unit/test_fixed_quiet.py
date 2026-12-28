import pytest

from arena_hearing.closed_form import Settings
from arena_hearing.fixed_quiet import COUNT, FIXED, HORIZON, PERIOD, TICK, QuietPlan
from arena_hearing.online_schedule import Schedule
from arena_hearing.team_schedule import NS, Executor, Robot


@pytest.mark.parametrize("budget", [-1, HORIZON + 1, True, 0.25])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        QuietPlan(budget, "reference")


def test_zero_and_full():
    with pytest.raises(ValueError):
        QuietPlan(0, "")
    assert QuietPlan(0, "control").windows(10) == ()
    assert QuietPlan(HORIZON, "full").windows(10) == ((10, 10 + HORIZON),)


@pytest.mark.parametrize("budget", [1, 899100000, 45 * NS, HORIZON - 1])
def test_phase_zero_constant_dwell(budget):
    plan = QuietPlan(budget, "fixture")
    windows = plan.windows(100)
    assert len(windows) == COUNT
    assert abs(plan.dwell * COUNT - budget) <= COUNT * TICK
    for i, (start, end) in enumerate(windows):
        assert start == 100 + i * PERIOD
        assert end == start + plan.dwell <= start + PERIOD


def test_two_brakes_one_future_pause_and_late_source_ack():
    plan = QuietPlan(COUNT * TICK, "reference")
    schedule = Schedule(1, 0, Settings(), 0.2, 65, fixed=plan)
    robots = {"jackal_1": Robot(), "jackal_2": Robot()}
    events, commands = [], []
    executor = Executor(robots, frozenset({"worker"}), events.append, lambda *_: False,
                        lambda *_: False, commands.append, lambda *_: False, NS, 0.02, 0.05)
    executor.begin(1, 0, 0)
    actions = schedule.quiet_actions(list(robots), "worker")
    assert len(actions) == COUNT * 3 and all(a.policy == FIXED for a in actions)
    for action in actions:
        executor.submit(action)
    for robot in robots.values():
        robot.velocity = (PERIOD - NS, 0.0, 0.0)
    executor.tick(PERIOD - NS)
    assert all(robot.listen_started for robot in robots.values())
    assert len(commands) == 1 and commands[0]["at_ns"] == PERIOD
    ident = commands[0]["request_id"]
    executor.audio_ack(dict(episode_id=1, event="command_ack", request_id=ident, accepted=True,
                            scheduled_ns=PERIOD), PERIOD - NS)
    executor.tick(PERIOD + TICK)
    assert all(robot.listen is None for robot in robots.values())
    assert not any(e["detail"] == "worker_source_ack" for e in events)
    executor.audio_ack(dict(episode_id=1, event="worker_applied", worker="worker", working=False,
                            applied_ns=PERIOD, pause_ids=[ident]), PERIOD + 2 * TICK)
    assert events[-1]["detail"] == "worker_source_ack"
    executor.reset(PERIOD + NS)
    executor.tick(2 * PERIOD)
    assert len(commands) == 1


def test_freeze_checks_source_evidence_arm_and_horizon(tmp_path):
    import json

    from arena_hearing.freeze_quiet import freeze
    from arena_hearing.variant import ARM

    fixture = tmp_path / "fixture.yaml"
    fixture.write_text("world: test")
    path = tmp_path / "reference.jsonl"
    rows = [
        dict(event="closed_form_decision", arm=ARM),
        dict(event="worker_applied", actor="worker", working=False, sim_ns=NS),
        dict(event="worker_applied", actor="worker", working=True, sim_ns=2 * NS),
        dict(event="found_all", elapsed_s=50),
        dict(event="closed_form_budget", total_worker_seconds=1, start_ns=0, sim_ns=HORIZON),
    ]

    def read():
        path.write_text("\n".join(map(json.dumps, rows)))
        return freeze(path, fixture)

    assert read().budget_ns == NS
    rows[-1]["sim_ns"] -= 1
    with pytest.raises(ValueError, match="horizon"):
        read()
    rows[-1]["sim_ns"] += 1
    rows[2]["sim_ns"] += 1
    with pytest.raises(ValueError, match="transitions"):
        read()
    rows[0]["arm"] = "wrong"
    with pytest.raises(ValueError, match="variant"):
        read()


@pytest.mark.parametrize("budget", [0, 899100000])
def test_frozen_launch_argument_survives_runner_filter(tmp_path, monkeypatch, budget):
    import sys
    from pathlib import Path

    import yaml

    from arena_hearing import freeze_quiet
    from arena_hearing.params import TeamGroup

    template = Path(__file__).parents[2] / "config/usar/fixed_quiet_period.contest.yaml"
    output = tmp_path / "contest.yaml"
    monkeypatch.setattr(freeze_quiet, "freeze", lambda *_: QuietPlan(budget, "reference"))
    monkeypatch.setattr(sys, "argv", ["freeze", "trace", "fixture", str(template), str(output)])
    freeze_quiet.main()
    args = yaml.safe_load(output.read_text())[0]
    raw = args["robot.hearing.team.fixed_quiet_period.budget_ns"]
    assert raw  # runner_plan skips falsey values
    assert TeamGroup.FIXED_BUDGET.coerce(raw) == budget
