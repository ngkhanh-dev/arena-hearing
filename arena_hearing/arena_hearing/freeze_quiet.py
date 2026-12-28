"""Generate a contest from one complete closed_form tuning trace."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from arena_hearing.fixed_quiet import HORIZON, QuietPlan
from arena_hearing.team_schedule import NS
from arena_hearing.variant import ARM


def freeze(trace: Path, fixture: Path) -> QuietPlan:
    raw = trace.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    budgets = [r for r in rows if r["event"] == "closed_form_budget"]
    terminals = [r for r in rows if r["event"] in ("found_all", "timeout")]
    if len(budgets) != 1 or len(terminals) != 1 or {r["arm"] for r in rows if "arm" in r} != {ARM}:
        raise ValueError("expected one completed closed_form episode on this variant")
    report = budgets[0]
    if "start_ns" in report:
        if report["sim_ns"] - report["start_ns"] < HORIZON:
            raise ValueError("audit horizon not reached")
    elif terminals[0]["elapsed_s"] != HORIZON / NS:
        raise ValueError("legacy trace lacks a complete audit")
    edges = [r for r in rows if r["event"] == "worker_applied"]
    if not edges or {r["actor"] for r in edges} != {"worker"}:
        raise ValueError("missing one-worker source evidence")
    end = report["start_ns"] + HORIZON if "start_ns" in report else report["sim_ns"]
    total = 0
    left = None
    for edge in edges:
        stamp = min(end, edge["sim_ns"])
        if not edge["working"] and left is None:
            left = stamp
        elif edge["working"] and left is not None:
            total += stamp - left
            left = None
    if left is not None:
        total += end - left
    if total != round(report["total_worker_seconds"] * NS):
        raise ValueError("source transitions disagree with the reported budget")
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    return QuietPlan(total, f"{trace.stem}/{hashlib.sha256(raw).hexdigest()}/{digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "fixture", "template", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan = freeze(args.trace, args.fixture)
    contest = yaml.safe_load(args.template.read_text())
    prefix = "robot.hearing.team.fixed_quiet_period."
    # Arena omits falsey launch arguments. Hearing coerces the string back to int.
    contest[0][prefix + "budget_ns"] = str(plan.budget_ns)
    contest[0][prefix + "reference"] = plan.reference
    with args.output.open("x") as stream:
        yaml.safe_dump(contest, stream, sort_keys=False)


if __name__ == "__main__":
    main()
