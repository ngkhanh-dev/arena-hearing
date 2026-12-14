from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path

import attrs
import numpy as np
import pytest
import yaml
from scipy.io import wavfile
from scipy.signal import resample_poly

from arena_hearing import doorway_evaluation
from arena_hearing.call import FRAME, SAMPLE_RATE_HZ, Onset
from arena_hearing.doorway_evaluation import Bearing, angular_error_rad, extract_bearings, match_playbacks, read_manifest, score_doorway_bearings

EXAMPLE = Path(__file__).resolve().parents[2] / "tools/examples/doorway_manifest.yaml"


@pytest.fixture
def manifest_yaml(tmp_path):
    data = yaml.safe_load(EXAMPLE.read_text())
    np.savez(tmp_path / "occupancy.npz", occupancy=np.zeros((2, 2), dtype=np.int8))
    return data


def _write_manifest(tmp_path, data):
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _recording(rate, azimuth):
    """A repeatable two-second voiced signal arriving at four microphones."""
    rng = np.random.default_rng(1)
    t = np.arange(2 * rate) / rate
    voiced = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / k for k, f in enumerate((220, 440, 660, 880, 1320, 1760), start=1))
    signal = 0.02 * voiced * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t) ** 2)
    direction = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    mics = np.array([[0.19, 0.135, 0.22], [0.19, -0.135, 0.22], [-0.19, 0.135, 0.22], [-0.19, -0.135, 0.22]])
    delays = -(mics @ direction) / 343.0
    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), 1 / rate)
    audio = rng.normal(0, 0.001, (6 * rate, 4))
    audio[3 * rate : 5 * rate] += np.stack([np.fft.irfft(spectrum * np.exp(-2j * np.pi * freqs * delay)) for delay in delays], axis=1)
    return audio


def test_real_detector_reads_two_wavs_and_reports_map_frame_bearings(tmp_path, manifest_yaml):
    data = manifest_yaml
    recordings = data["places"][0]["recordings"]
    audio = _recording(SAMPLE_RATE_HZ, math.radians(60))
    float_path, pcm_path = tmp_path / "listener-a.wav", tmp_path / "listener-b.wav"
    wavfile.write(float_path, SAMPLE_RATE_HZ, audio[:, np.argsort(recordings[0]["channel_order"])].astype(np.float32))
    pcm = np.rint(resample_poly(audio, 3, 2, axis=0) * 32768).astype(np.int16)
    wavfile.write(pcm_path, 24000, pcm)
    checksums = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (float_path, pcm_path)]
    recordings[0]["sha256"] = checksums[0].upper()

    manifest = read_manifest(_write_manifest(tmp_path, data))
    place = manifest.places[0]
    bearings, coverage = extract_bearings(manifest, place)
    matches = match_playbacks(manifest, place, bearings)

    assert [(item.call_id, item.bearing.listener_id) for item in matches.matched] == [("call-01", "listener-a"), ("call-01", "listener-b")]
    for match, expected in zip(matches.matched, (150, 60), strict=True):
        error = (math.degrees(match.bearing.heading_rad) - expected + 180) % 360 - 180
        assert abs(error) < 5
        assert abs(match.bearing.stamp_ns - 13_000_000_000) < 100_000_000
    assert [entry.sha256 for entry in coverage] == checksums
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in (float_path, pcm_path)] == checksums
    assert coverage[0].processed_intervals_ns == ((10_000_000_000, 16_000_300_000),)
    assert coverage[1].processed_intervals_ns == ((10_005_000_000, 16_005_000_000),)


def test_bearings_are_reordered_and_gaps_split_replay_without_shifting_the_clock(tmp_path, manifest_yaml, monkeypatch):
    data = manifest_yaml
    data["places"][0]["recordings"] = data["places"][0]["recordings"][:1]
    del data["places"][0]["portal_routes"]["listener-b"]
    recording = data["places"][0]["recordings"][0]
    recording["missing_samples"] = [[320, 480]]
    # Mark a missing range whose placeholder audio must not be read by the detector.
    audio = np.tile(np.array([0.125, 0.25, -0.5, 0.75], dtype=np.float32), (807, 1))
    audio[320:480] = np.nan
    wavfile.write(tmp_path / "listener-a.wav", SAMPLE_RATE_HZ, audio)
    states = []

    class StubDetector:
        def __init__(self, mics, calibration):
            self.calls = []
            states.append(self)

        def push(self, stamp_ns, block, moving, yaw):
            np.testing.assert_array_equal(block, np.tile([-0.5, 0.125, 0.75, 0.25], (FRAME, 1)))
            assert not moving
            assert yaw == pytest.approx(math.pi / 2)
            self.calls.append(stamp_ns)
            return [Onset(stamp_ns, "stopped", 1.0, 0.0, math.nan if len(states) == 1 else yaw, 1, 1.0)]

    monkeypatch.setattr(doorway_evaluation, "Detector", StubDetector)
    manifest = read_manifest(_write_manifest(tmp_path, data))
    bearings, (coverage,) = extract_bearings(manifest, manifest.places[0])

    assert [state.calls for state in states] == [[10_000_000_000], [10_030_001_500]]
    assert [bearing.stamp_ns for bearing in bearings] == [10_030_001_500]
    assert coverage.invalid_bearings == 1
    assert coverage.recorded_intervals_ns == ((10_000_000_000, 10_020_001_000), (10_030_001_500, 10_050_440_022))
    assert coverage.processed_intervals_ns == ((10_000_000_000, 10_020_001_000), (10_030_001_500, 10_050_002_500))


def test_matching_keeps_earliest_per_listener_and_uses_half_open_windows(tmp_path, manifest_yaml):
    manifest = read_manifest(_write_manifest(tmp_path, manifest_yaml))
    place = manifest.places[0]
    a = "listener-a"
    b = "listener-b"
    observations = [Bearing("building-a", "caller-01", listener, stamp, 0.0) for listener, stamp in [(a, 13_100_000_000), (b, 15_069_999_999), (a, 12_980_000_000), (b, 15_070_000_000), (a, 12_979_999_999)]]
    result = match_playbacks(manifest, place, observations)
    assert [entry.bearing for entry in result.matched] == [observations[2], observations[1]]
    assert result.duplicate == (observations[0],)
    assert result.outside == (observations[4], observations[3])


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("frame_id", "odom", "does not match the manifest frame"),
        ("channel_order", [0, 0, 2, 3], "channel_order"),
        ("yaw_rad", float("nan"), "expected a finite number"),
        ("wav", "/somewhere/listener.wav", "relative to the manifest"),
        ("sha256", "bad-hash", "64-character hexadecimal digest"),
        ("clock", {"local_start_ns": 0, "global_start_ns": -1, "scale": 1}, "expected an integer"),
        ("clock", {"local_start_ns": 0, "global_start_ns": 1, "scale": 0}, "clock scale"),
        ("missing_samples", [[9, 12], [11, 13]], "non-overlapping"),
    ],
)
def test_recording_errors_have_place_listener_and_wav_context(tmp_path, manifest_yaml, field, value, match):
    data = manifest_yaml
    data["places"][0]["recordings"][0][field] = value
    with pytest.raises(ValueError, match=rf"caller-01.*listener-a.*wav.*{match}"):
        read_manifest(_write_manifest(tmp_path, data))


def test_manifest_rejects_overlapping_playback_windows(tmp_path, manifest_yaml):
    playbacks = manifest_yaml["places"][0]["playbacks"]
    playbacks.append(dict(playbacks[0], call_id="call-02", stamp_ns=15_000_000_000))
    with pytest.raises(ValueError, match="overlapping playback windows.*call-01.*call-02"):
        read_manifest(_write_manifest(tmp_path, manifest_yaml))


@pytest.mark.parametrize("field", ["listener_id", "snapshot_id", "call_id", "place_id"])
def test_manifest_rejects_duplicate_ids(tmp_path, manifest_yaml, field):
    place = manifest_yaml["places"][0]
    rows = {"listener_id": place["recordings"], "snapshot_id": place["snapshots"], "call_id": place["playbacks"], "place_id": manifest_yaml["places"]}[field]
    rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match=f"duplicate {field}"):
        read_manifest(_write_manifest(tmp_path, manifest_yaml))


@pytest.mark.parametrize("issue", ["missing", "truncated", "nonfinite", "stereo", "gap beyond eof", "checksum mismatch"])
def test_invalid_audio_fails_with_listener_context(tmp_path, manifest_yaml, issue):
    path = tmp_path / "listener-a.wav"
    if issue == "truncated":
        with wave.open(str(path), "wb") as wav:
            wav.setparams((4, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(800))
        path.write_bytes(path.read_bytes()[:-16])
    elif issue == "nonfinite":
        wavfile.write(path, SAMPLE_RATE_HZ, np.full((320, 4), np.nan, dtype=np.float32))
    elif issue == "stereo":
        wavfile.write(path, SAMPLE_RATE_HZ, np.zeros((320, 2), dtype=np.int16))
    elif issue == "gap beyond eof":
        wavfile.write(path, SAMPLE_RATE_HZ, np.zeros((320, 4), dtype=np.int16))
        manifest_yaml["places"][0]["recordings"][0]["missing_samples"] = [[320, 330]]
    elif issue == "checksum mismatch":
        wavfile.write(path, SAMPLE_RATE_HZ, np.zeros((320, 4), dtype=np.int16))
        manifest_yaml["places"][0]["recordings"][0]["sha256"] = "0" * 64
    manifest = read_manifest(_write_manifest(tmp_path, manifest_yaml))
    with pytest.raises(ValueError, match="building-a.*caller-01.*listener-a.*listener-a.wav"):
        extract_bearings(manifest, manifest.places[0])


@pytest.fixture
def doorway_place(tmp_path, manifest_yaml):
    def make_place(opening_deg=40, caller_deg=85, playback_count=1, opening_count=1):
        data = manifest_yaml
        row = data["places"][0]
        row["opening_count"] = opening_count
        route = row["portal_routes"]["listener-a"]
        route["portal_ids"] = [f"door-{i}" for i in range(opening_count)]
        row["recordings"][0].update(x_m=0.0, y_m=0.0)
        angle = math.radians(opening_deg)
        route["last_portal_xy_m"] = [math.cos(angle), math.sin(angle)] if opening_count else None
        angle = math.radians(caller_deg)
        playback = row["playbacks"][0]
        row["playbacks"] = [dict(playback, call_id=f"call-{i:02d}", stamp_ns=13_000_000_000 + i * 10_000_000_000, caller_xy_m=[3 * math.cos(angle), 3 * math.sin(angle)]) for i in range(playback_count)]
        manifest = read_manifest(_write_manifest(tmp_path, data))
        return manifest, manifest.places[0]

    return make_place


def _score_at(manifest, place, by_call_deg, listener_id="listener-a"):
    bearings = [Bearing(place.building_id, place.place_id, listener_id, place.playbacks[index].stamp_ns, math.radians(heading)) for index, heading in by_call_deg]
    return score_doorway_bearings(place, match_playbacks(manifest, place, bearings))


@pytest.mark.parametrize(
    ("opening", "caller", "bearing", "opening_hits", "caller_hits", "advantage"),
    [
        (40, 85, 48, 1, 0, 1.0),
        (40, 85, 60, 1, 0, 1.0),
        (40, 85, 85, 0, 1, -1.0),
        (40, 70, 55, 1, 1, 0.0),
        (40, 85, 140, 0, 0, 0.0),
        (179, 130, -179, 1, 0, 1.0),
    ],
)
def test_h1a_scores_opening_and_caller_hits_per_place(doorway_place, opening, caller, bearing, opening_hits, caller_hits, advantage):
    manifest, place = doorway_place(opening, caller)
    result = _score_at(manifest, place, [(0, bearing)])
    assert result.exclusion_reason is None
    assert result.opening_hits == opening_hits
    assert result.caller_hits == caller_hits
    assert result.doorway_advantage == advantage
    assert result.trials[0].call_id == "call-00"


def test_circular_error_wraps_across_180_degrees():
    assert math.degrees(angular_error_rad(math.radians(179), math.radians(-179))) == pytest.approx(2)


@pytest.mark.parametrize(("separation", "expected_reason"), [(19.99, "reference_headings_too_close"), (20, "reference_headings_too_close"), (20.01, None)])
def test_h1a_requires_reference_headings_more_than_twenty_degrees_apart(doorway_place, separation, expected_reason):
    manifest, place = doorway_place(40, 40 + separation)
    result = _score_at(manifest, place, [(0, 40)])
    assert result.exclusion_reason == expected_reason
    assert result.detected_count == 1
    if expected_reason:
        assert result.doorway_advantage is None


def test_h1a_uses_first_five_reference_detections_from_first_sixty_playbacks(doorway_place):
    manifest, place = doorway_place(playback_count=62)
    # Some events are missed. Detections beyond playback 59 do not affect evaluation.
    events = [(61, 40), (60, 40), (58, 40), (57, 40), (25, 40), (8, 85), (4, 85), (3, 40)]
    result = _score_at(manifest, place, events)
    assert result.playback_count == 60
    assert result.detected_count == 6
    assert [trial.call_id for trial in result.trials] == ["call-03", "call-04", "call-08", "call-25", "call-57"]
    assert result.doorway_advantage == pytest.approx(0.2)


def test_h1a_retains_misses_and_ignores_detections_from_other_listeners(doorway_place):
    manifest, place = doorway_place(playback_count=3)
    result = _score_at(manifest, place, [(1, 40)], listener_id="listener-b")
    assert result.exclusion_reason == "no_reference_bearings"
    assert result.playback_count == 3
    assert result.detected_count == 0
    assert result.detection_rate == 0.0
    assert result.doorway_advantage is None


def test_direct_sound_reports_detection_rate_and_all_detected_caller_errors(doorway_place):
    manifest, place = doorway_place(caller_deg=179, opening_count=0, playback_count=8)
    result = _score_at(manifest, place, [(index, -179) for index in range(1, 8)])
    assert result.exclusion_reason is None
    assert (result.detected_count, result.playback_count, len(result.trials)) == (7, 8, 7)
    assert result.detection_rate == pytest.approx(7 / 8)
    assert math.degrees(result.mean_caller_error_rad) == pytest.approx(2)
    assert result.opening_hits is None
    assert result.doorway_advantage is None


def test_each_place_returns_a_single_delta_even_when_detection_counts_differ(doorway_place):
    manifest, place = doorway_place(playback_count=5)
    one = _score_at(manifest, place, [(0, 40)])
    other = attrs.evolve(place, place_id="caller-02")
    five = _score_at(manifest, other, [(i, 85) for i in range(5)])
    assert [one.doorway_advantage, five.doorway_advantage] == [1, -1]
    assert (one.doorway_advantage + five.doorway_advantage) / 2 == 0


@pytest.mark.parametrize(
    ("caller_positions", "expected_reason"),
    [([], "no_playbacks"), ([(0.0, 0.0)], "undefined_caller_heading"), ([(1.0, 1.0), (1.0, 2.0)], "caller_position_changed")],
)
def test_h1a_records_unusable_caller_geometry(doorway_place, caller_positions, expected_reason):
    manifest, place = doorway_place(playback_count=3)
    playbacks = tuple(attrs.evolve(playback, caller_xy_m=xy) for playback, xy in zip(place.playbacks[: len(caller_positions)], caller_positions, strict=True))
    updated = attrs.evolve(place, playbacks=playbacks)
    result = _score_at(manifest, updated, [])
    assert result.exclusion_reason == expected_reason
    assert result.doorway_advantage is None


@pytest.mark.parametrize("same_door", [False, True])
def test_h1b_uses_two_distinct_doors_and_one_common_checkpoint(tmp_path, manifest_yaml, monkeypatch, same_door):
    from arena_hearing.doorway_belief import BeliefSettings, HearingModel, RoomPrediction

    data = manifest_yaml
    if same_door:
        data["places"][0]["recordings"][1]["door_id"] = data["places"][0]["recordings"][0]["door_id"]
    manifest = read_manifest(_write_manifest(tmp_path, data))
    place = manifest.places[0]
    stamp = place.playbacks[0].stamp_ns
    bearings = tuple(Bearing(place.building_id, place.place_id, row.listener_id, stamp, 0.0) for row in place.recordings)

    def replay(snapshots, poses, intervals, stream, checkpoints, settings):
        assert snapshots == place.snapshots
        assert not intervals
        assert stream == bearings
        (checkpoint,) = checkpoints
        assert checkpoint == stamp + place.playbacks[0].duration_ns + manifest.sync_tolerance_ns + manifest.max_propagation_ns - 1
        assert set(poses) == {"listener-a", "listener-b"}
        return {checkpoint: RoomPrediction({"room-01": 0.5, "other": 0.5}, {"room-01": 0.4, "other": 0.6}, {"listener-a": {"room-01": 1.0}, "listener-b": {"room-01": 0.1, "other": 0.9}})}

    monkeypatch.setattr(doorway_evaluation, "replay_room_beliefs", replay)
    metrics = doorway_evaluation.score_caller_rooms(manifest, place, bearings, (), BeliefSettings(HearingModel(20, 2, 25, 0.5), 0.2, 0.01, 30))
    if same_door:
        assert not metrics.trials
        assert metrics.exclusion_reason == "no_two_door_playbacks"
    else:
        assert metrics.mean_scores == pytest.approx((0.5, 0.0, 0.5))
        assert metrics.doorway_advantages == pytest.approx((0.5, 0.0))


def test_h1b_preserves_unobserved_true_room_as_zero_for_all_methods():
    from arena_hearing.doorway_belief import RoomPrediction

    trial = doorway_evaluation.RoomLocalizationTrial("call", 1, "hidden", ("a", "b"), RoomPrediction({"unknown": 1.0}, {"unknown": 1.0}, {"a": {"unknown": 1.0}, "b": {"unknown": 1.0}}))
    assert not trial.true_room_observed
    assert trial.scores == (0.0, 0.0, 0.0)


def test_rehearsal_cli_runs_original_wavs_and_reports_incomplete_coverage(tmp_path, manifest_yaml):
    script = EXAMPLE.parents[1] / "evaluate_doorway_hearing.py"
    audio = _recording(SAMPLE_RATE_HZ, math.radians(60))
    recordings = manifest_yaml["places"][0]["recordings"]
    checksums = {}
    for recording in recordings:
        wav = tmp_path / recording["wav"]
        wavfile.write(wav, SAMPLE_RATE_HZ, audio[:, np.argsort(recording["channel_order"])].astype(np.float32))
        checksums[wav] = hashlib.sha256(wav.read_bytes()).hexdigest()
    manifest = _write_manifest(tmp_path, manifest_yaml)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "hearing": {"ambient_db": 25, "opening_loss_db": 0.5, "margin_db": -19, "width_db": 4.6, "call_level_db": 60},
                "sigma_deg": 10,
                "epsilon": 0.05,
                "tau_s": 15,
            }
        )
    )
    results = tmp_path / "results"
    env = dict(os.environ)
    package_root = str(Path(doorway_evaluation.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_root, env.get("PYTHONPATH"))))
    command = [
        sys.executable,
        str(script),
        "--manifest",
        str(manifest),
        "--belief-settings",
        str(settings),
        "--output",
        str(results),
        "--recording-kind",
        "render",
        "--workers",
        "2",
    ]

    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=True)

    assert "incomplete coverage" in completed.stdout
    coverage = json.loads((results / "coverage.json").read_text())
    assert not coverage["complete"]
    assert coverage["h1b_unobserved_trials"] == 1
    assert coverage["usable_places"]["h1b_free_space"] == 1
    with (results / "summary.csv").open(newline="") as stream:
        rows = list(csv.reader(stream))
    markdown = (results / "summary.md").read_text()
    assert len(rows) == 5
    assert "insufficient_coverage" in rows[1]
    for row in rows:
        assert "| " + " | ".join(row) + " |" in markdown
    assert markdown.count("descriptive_only") == 3
    assert (results / "belief_settings.json").read_bytes() == settings.read_bytes()
    assert checksums == {wav: hashlib.sha256(wav.read_bytes()).hexdigest() for wav in checksums}
    assert subprocess.run(command, env=env, capture_output=True).returncode == 1
