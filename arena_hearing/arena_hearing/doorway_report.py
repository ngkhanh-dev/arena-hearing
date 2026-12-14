"""Combine doorway hearing metrics and report the prespecified H1 comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import attrs
from scipy.stats import t

from arena_hearing.doorway_belief import BeliefSettings, HearingModel
from arena_hearing.doorway_evaluation import (
    DoorwayBearingMetrics,
    Manifest,
    Place,
    RecordingCoverage,
    RoomLocalizationMetrics,
    extract_bearings,
    match_playbacks,
    read_manifest,
    score_caller_rooms,
    score_doorway_bearings,
)

EXPECTED_PLACES = 48
ALPHA = 0.025


@attrs.frozen
class Comparison:
    comparison_id: str
    description: str
    threshold_pp: float


COMPARISONS = (
    Comparison("h1a_one_opening", "H1a · one opening: opening − caller", 10.0),
    Comparison("h1a_two_openings", "H1a · two openings: opening − caller", 0.0),
    Comparison("h1b_free_space", "H1b · doorway graph − free-space", 0.0),
    Comparison("h1b_per_listener", "H1b · doorway graph − belief per listener", 0.0),
)


@attrs.frozen
class PlaceEffect:
    building_id: str
    delta_pp: float
    trials: int


@attrs.frozen
class ComparisonResult:
    comparison: Comparison
    usable_places: int
    trials: int
    mean_pp: float | None
    lower_pp: float | None
    upper_pp: float | None
    p_greater: float | None
    status: str
    reason: str


@attrs.frozen
class PlaceEvaluation:
    bearing: DoorwayBearingMetrics
    room: RoomLocalizationMetrics
    coverage: tuple[RecordingCoverage, ...]


def summarize_comparisons(groups: Iterable[Iterable[PlaceEffect]]) -> tuple[ComparisonResult, ...]:
    """Use one delta per place and stop confirmatory testing at the first non-pass."""
    results = []
    stopped_at = None
    for comparison, group in zip(COMPARISONS, groups, strict=True):
        effects = tuple(group)
        values = [effect.delta_pp for effect in effects]
        n = len(values)
        mean = statistics.mean(values) if n else None
        se = statistics.stdev(values) / math.sqrt(n) if n >= 2 else 0.0
        lower = upper = p_greater = None
        if mean is not None and se > 0:
            radius = float(t.ppf(1 - ALPHA, n - 1)) * se
            lower, upper = mean - radius, mean + radius

        reason = ""
        if stopped_at is not None:
            status, reason = "descriptive_only", f"sequence stopped at {stopped_at}"
        elif n < EXPECTED_PLACES:
            status, reason = "insufficient_coverage", f"{n}/{EXPECTED_PLACES} usable places"
        elif se == 0:
            status, reason = "zero_variance", "all place deltas are equal"
        else:
            assert mean is not None and lower is not None and upper is not None
            p_greater = float(t.sf((mean - comparison.threshold_pp) / se, n - 1))
            if lower > comparison.threshold_pp:
                status = "supported"
            elif upper < comparison.threshold_pp:
                status = "below_threshold"
            else:
                status = "inconclusive"

        if stopped_at is None and status != "supported":
            stopped_at = comparison.comparison_id
        results.append(ComparisonResult(comparison, n, sum(effect.trials for effect in effects), mean, lower, upper, p_greater, status, reason))
    return tuple(results)


def read_belief_settings(path: Path) -> BeliefSettings:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError(f"{path}: expected belief settings schema version 1")
    try:
        return BeliefSettings(HearingModel(**data["hearing"]), math.radians(data["sigma_deg"]), data["epsilon"], data["tau_s"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid belief settings: {exc}") from exc


def evaluate_place(manifest: Manifest, place: Place, settings: BeliefSettings) -> PlaceEvaluation:
    bearings, coverage = extract_bearings(manifest, place)
    matches = match_playbacks(manifest, place, bearings)
    return PlaceEvaluation(score_doorway_bearings(place, matches), score_caller_rooms(manifest, place, bearings, coverage, settings), coverage)


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def _effect_groups(evaluations: Iterable[PlaceEvaluation]) -> list[list[PlaceEffect]]:
    groups: list[list[PlaceEffect]] = [[], [], [], []]
    for row in evaluations:
        bearing, room = row.bearing, row.room
        advantage = bearing.doorway_advantage
        if advantage is not None and bearing.opening_count in (1, 2):
            groups[bearing.opening_count - 1].append(PlaceEffect(bearing.building_id, 100 * advantage, len(bearing.trials)))
        room_advantages = room.doorway_advantages
        if room_advantages is not None:
            for group, delta in zip(groups[2:], room_advantages, strict=True):
                group.append(PlaceEffect(room.building_id, 100 * delta, len(room.trials)))
    return groups


def _write_csv(path: Path, columns: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _report_rows(results: Iterable[ComparisonResult]) -> list[tuple[object, ...]]:
    return [
        (
            result.comparison.comparison_id,
            result.comparison.description,
            EXPECTED_PLACES,
            result.usable_places,
            result.trials,
            _number(result.comparison.threshold_pp),
            _number(result.mean_pp),
            _number(result.lower_pp),
            _number(result.upper_pp),
            _number(result.p_greater),
            result.status,
            result.reason,
        )
        for result in results
    ]


def _write_summary(output: Path, results: tuple[ComparisonResult, ...], coverage: dict, recording_kind: str) -> None:
    columns = ("comparison", "description", "expected_places", "usable_places", "playback_trials", "threshold_pp", "mean_pp", "ci95_lower_pp", "ci95_upper_pp", "p_greater", "status", "reason")
    rows = _report_rows(results)
    _write_csv(output / "summary.csv", columns, rows)
    direct = coverage["direct_sound"]
    text = [
        "# Doorway hearing rehearsal",
        "",
        f"Input kind: {recording_kind}. Coverage target met: {'yes' if coverage['complete'] else 'no'}.",
        "Effects are in percentage points with one paired difference per place. Confidence intervals are two-sided 95% t intervals. The prespecified sequence uses a one-sided t-test against each threshold at alpha 0.025. Rows after the first non-pass report descriptive estimates without a p-value.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    text.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    text.extend(
        [
            "",
            "## Diagnostics",
            "",
            f"Zero openings: {direct['detected_playbacks']}/{direct['playbacks']} reference calls detected, {direct['measured_places']} places with angle measurements, place-mean direct bearing error {_number(direct['place_mean_error_deg']) or 'unavailable'} degrees.",
            f"H1b trials with the true room unobserved: {coverage['h1b_unobserved_trials']}. These trials carry zero credit for each method.",
            "",
            "H1a uses the reference listener and up to five measured bearings per one- or two-opening place. "
            "H1b uses preselected places and matched calls heard at two distinct doors. "
            "Both baselines use the same observed snapshots and bearings as the doorway graph. "
            "Top-room ties split credit. The hearing and replay parameters are frozen before evaluation.",
        ]
    )
    if recording_kind != "real":
        text.append("An end-to-end run on an original real recording is not established by this report.")
    (output / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def _write_details(output: Path, evaluations: tuple[PlaceEvaluation, ...], effects: list[list[PlaceEffect]]) -> dict:
    place_rows, bearing_rows, room_rows, recording_rows = [], [], [], []
    for row in evaluations:
        bearing, room = row.bearing, row.room
        advantages = room.doorway_advantages or (None, None)
        place_rows.append(
            (
                bearing.building_id,
                bearing.place_id,
                bearing.listener_id,
                bearing.opening_count,
                bearing.playback_count,
                bearing.detected_count,
                len(bearing.trials),
                bearing.caller_hits,
                bearing.opening_hits,
                None if bearing.doorway_advantage is None else 100 * bearing.doorway_advantage,
                None if bearing.mean_caller_error_rad is None else math.degrees(bearing.mean_caller_error_rad),
                bearing.exclusion_reason,
                len(room.trials),
                *(room.mean_scores or (None, None, None)),
                *(None if value is None else 100 * value for value in advantages),
                sum(not trial.true_room_observed for trial in room.trials),
                room.exclusion_reason,
            )
        )
        for trial in bearing.trials:
            bearing_rows.append(
                (
                    bearing.place_id,
                    bearing.listener_id,
                    trial.call_id,
                    math.degrees(trial.caller_error_rad),
                    None if trial.opening_error_rad is None else math.degrees(trial.opening_error_rad),
                    trial.near_caller,
                    None if trial.opening_error_rad is None else trial.near_opening,
                )
            )
        for trial in room.trials:
            room_rows.append((room.place_id, trial.call_id, trial.stamp_ns, trial.room_id, trial.true_room_observed, "|".join(trial.listener_ids), *trial.scores))
        for recording in row.coverage:
            recording_rows.append(
                (
                    bearing.place_id,
                    recording.listener_id,
                    recording.wav,
                    recording.sha256,
                    json.dumps(recording.recorded_intervals_ns),
                    json.dumps(recording.processed_intervals_ns),
                    recording.invalid_bearings,
                )
            )
    _write_csv(
        output / "place_metrics.csv",
        (
            "building_id",
            "place_id",
            "reference_listener",
            "opening_count",
            "playbacks",
            "detected_playbacks",
            "bearing_trials",
            "caller_hits",
            "opening_hits",
            "bearing_delta_pp",
            "mean_caller_error_deg",
            "bearing_exclusion",
            "room_trials",
            "doorway",
            "free_space",
            "per_listener",
            "doorway_minus_free_space_pp",
            "doorway_minus_per_listener_pp",
            "true_room_unobserved_trials",
            "room_exclusion",
        ),
        place_rows,
    )
    _write_csv(output / "bearing_trials.csv", ("place_id", "listener_id", "call_id", "caller_error_deg", "opening_error_deg", "near_caller", "near_opening"), bearing_rows)
    _write_csv(output / "playback_scores.csv", ("place_id", "call_id", "stamp_ns", "true_room", "true_room_observed", "listener_ids", "doorway", "free_space", "per_listener"), room_rows)
    _write_csv(output / "recording_coverage.csv", ("place_id", "listener_id", "wav", "sha256", "recorded_intervals_ns", "processed_intervals_ns", "invalid_bearings"), recording_rows)

    layouts = []
    for comparison, group in zip(COMPARISONS, effects, strict=True):
        by_building = defaultdict(list)
        for item in group:
            by_building[item.building_id].append(item.delta_pp)
        layouts.extend((comparison.comparison_id, building, len(values), statistics.mean(values)) for building, values in sorted(by_building.items()))
    _write_csv(output / "layout_effects.csv", ("comparison", "building_id", "usable_places", "mean_pp"), layouts)

    groups = Counter(row.bearing.opening_count for row in evaluations)
    direct = [row.bearing for row in evaluations if row.bearing.opening_count == 0]
    direct_errors = [math.degrees(value) for item in direct if (value := item.mean_caller_error_rad) is not None]
    h1b_groups = Counter(row.room.opening_count for row in evaluations if row.room.exclusion_reason != "not_selected_for_h1b")
    usable = {comparison.comparison_id: len(group) for comparison, group in zip(COMPARISONS, effects, strict=True)}
    return {
        "complete": dict(groups) == {0: EXPECTED_PLACES, 1: EXPECTED_PLACES, 2: EXPECTED_PLACES} and dict(h1b_groups) == {1: EXPECTED_PLACES // 2, 2: EXPECTED_PLACES // 2} and all(count == EXPECTED_PLACES for count in usable.values()),
        "places_by_opening_count": dict(sorted(groups.items())),
        "h1b_preselected_by_opening_count": dict(sorted(h1b_groups.items())),
        "usable_places": usable,
        "bearing_exclusions": {row.bearing.place_id: row.bearing.exclusion_reason for row in evaluations if row.bearing.exclusion_reason},
        "room_exclusions": {row.room.place_id: row.room.exclusion_reason for row in evaluations if row.room.exclusion_reason not in (None, "not_selected_for_h1b")},
        "h1b_unobserved_trials": sum(not trial.true_room_observed for row in evaluations for trial in row.room.trials),
        "direct_sound": {
            "playbacks": sum(item.playback_count for item in direct),
            "detected_playbacks": sum(item.detected_count for item in direct),
            "measured_places": len(direct_errors),
            "place_mean_error_deg": statistics.mean(direct_errors) if direct_errors else None,
        },
    }


def write_rehearsal(
    manifest_path: Path,
    settings_path: Path,
    output: Path,
    *,
    workers: int = 1,
    recording_kind: str = "unspecified",
) -> dict:
    """Score every place from the original WAVs and publish a complete report directory."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output directory already exists: {output}")
    manifest = read_manifest(manifest_path)
    settings = read_belief_settings(settings_path)
    inputs = attrs.evolve(manifest, places=())
    if workers == 1:
        evaluations = tuple(evaluate_place(inputs, place, settings) for place in manifest.places)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            evaluations = tuple(pool.map(evaluate_place, repeat(inputs), manifest.places, repeat(settings)))
    effects = _effect_groups(evaluations)
    results = summarize_comparisons(effects)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".doorway-rehearsal-", dir=output.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        coverage = _write_details(staging, evaluations, effects)
        _write_summary(staging, results, coverage, recording_kind)
        _write_json(staging / "coverage.json", coverage)
        frozen = settings_path.read_bytes()
        (staging / "belief_settings.json").write_bytes(frozen)
        snapshot_paths = sorted({snapshot.occupancy for place in manifest.places for snapshot in place.snapshots})
        _write_json(
            staging / "provenance.json",
            {
                "corpus_id": manifest.corpus_id,
                "recording_kind": recording_kind,
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": _file_hash(manifest_path),
                "belief_settings_sha256": hashlib.sha256(frozen).hexdigest(),
                "detector_calibration_sha256": _file_hash(manifest.calibration) if manifest.calibration else None,
                "occupancy_sha256": {str(path): _file_hash(path) for path in snapshot_paths},
                "wav_checksums": "recording_coverage.csv",
            },
        )
        staging.rename(output)
    return coverage
