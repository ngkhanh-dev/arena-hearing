"""Offline microphone-array recordings and bearing metrics for doorway evaluation."""

from __future__ import annotations

import hashlib
import math
import warnings
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from fractions import Fraction
from pathlib import Path

import attrs
import numpy as np
import yaml
from scipy.io import wavfile
from scipy.signal import resample_poly

from arena_hearing.call import FRAME, SAMPLE_RATE_HZ, Calibration, Detector, default_calibration, load_calibration
from arena_hearing.doorway_belief import BeliefSettings, RoomPrediction, replay_room_beliefs

CHANNELS = 4
NS_PER_S = 1_000_000_000
BEARING_TOLERANCE_RAD = math.radians(20.0)
MAX_PLAYBACKS = 60
MAX_BEARING_TRIALS = 5


@attrs.frozen
class ListenerRecording:
    listener_id: str
    door_id: str | None
    wav: Path
    # Each entry is the WAV column for the corresponding microphone in mics_m.
    channel_order: tuple[int, ...]
    mics_m: tuple[tuple[float, ...], ...]
    pose: tuple[float, float, float]
    local_start_ns: int
    # global_start_ns is the common-clock timestamp of local_start_ns.
    global_start_ns: int
    clock_scale: Fraction
    missing_samples: tuple[tuple[int, int], ...]
    provenance: str | None
    expected_sha256: str | None


@attrs.frozen
class Snapshot:
    snapshot_id: str
    stamp_ns: int
    occupancy: Path
    frame_id: str
    origin_m: tuple[float, ...]
    resolution_m: float
    rooms: tuple[Mapping[str, object], ...]
    doors: tuple[Mapping[str, object], ...]
    frontiers: tuple[Mapping[str, object], ...]


@attrs.frozen
class Playback:
    call_id: str
    stamp_ns: int
    duration_ns: int
    caller_xy_m: tuple[float, ...]
    room_id: str


@attrs.frozen
class PortalRoute:
    portal_ids: tuple[str, ...]
    last_portal_xy_m: tuple[float, ...] | None


@attrs.frozen
class Place:
    building_id: str
    place_id: str
    opening_count: int
    reference_listener_id: str
    include_h1b: bool
    recordings: tuple[ListenerRecording, ...]
    snapshots: tuple[Snapshot, ...]
    playbacks: tuple[Playback, ...]
    # Ordered source-to-listener portal IDs. The last one is the reference opening.
    portal_routes: Mapping[str, PortalRoute]


@attrs.frozen
class Manifest:
    corpus_id: str
    frame_id: str
    seed: int
    parameters_version: str
    calibration: Path | None
    sync_tolerance_ns: int
    max_propagation_ns: int
    places: tuple[Place, ...]


@attrs.frozen
class Bearing:
    building_id: str
    place_id: str
    listener_id: str
    stamp_ns: int
    heading_rad: float


@attrs.frozen
class RecordingCoverage:
    listener_id: str
    wav: Path
    sha256: str
    recorded_intervals_ns: tuple[tuple[int, int], ...]
    processed_intervals_ns: tuple[tuple[int, int], ...]
    invalid_bearings: int


@attrs.frozen
class MatchedBearing:
    call_id: str
    bearing: Bearing


@attrs.frozen
class PlaybackMatches:
    matched: tuple[MatchedBearing, ...]
    duplicate: tuple[Bearing, ...]
    outside: tuple[Bearing, ...]


@attrs.frozen
class DoorwayBearingTrial:
    call_id: str
    caller_error_rad: float
    opening_error_rad: float | None

    @property
    def near_caller(self) -> bool:
        return _within_bearing_tolerance(self.caller_error_rad)

    @property
    def near_opening(self) -> bool:
        return self.opening_error_rad is not None and _within_bearing_tolerance(self.opening_error_rad)


@attrs.frozen
class DoorwayBearingMetrics:
    """One place is one observational unit, independent of its number of detections."""

    building_id: str
    place_id: str
    listener_id: str
    opening_count: int
    playback_count: int
    detected_count: int
    trials: tuple[DoorwayBearingTrial, ...]
    exclusion_reason: str | None = None

    @property
    def detection_rate(self) -> float | None:
        return self.detected_count / self.playback_count if self.playback_count else None

    @property
    def caller_hits(self) -> int:
        return sum(trial.near_caller for trial in self.trials)

    @property
    def opening_hits(self) -> int | None:
        return sum(trial.near_opening for trial in self.trials) if self.opening_count else None

    @property
    def mean_caller_error_rad(self) -> float | None:
        return math.fsum(trial.caller_error_rad for trial in self.trials) / len(self.trials) if self.trials else None

    @property
    def doorway_advantage(self) -> float | None:
        """Opening hit rate minus caller hit rate as a fraction. Undefined for direct sound or an excluded place."""
        opening_hits = self.opening_hits
        return (opening_hits - self.caller_hits) / len(self.trials) if opening_hits is not None and self.trials else None


def _object(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("expected a mapping with string keys")
    return value


def _sequence(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected a sequence")
    return value


def _string(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a non-empty string, got {value!r}")
    return value


def _integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}, got {value!r}")
    return value


def _number(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return float(value)


def _point(value: object, size: int) -> tuple[float, ...]:
    point = tuple(_number(coordinate) for coordinate in _sequence(value))
    if len(point) != size:
        raise ValueError(f"expected {size} coordinates")
    return point


def _relative_file(root: Path, value: object) -> Path:
    path = Path(_string(value))
    if path.is_absolute():
        raise ValueError(f"{path}: expected a path relative to the manifest")
    return root / path


def _check_unique(ids: Iterable[str], label: str) -> None:
    seen = set()
    for value in ids:
        if value in seen:
            raise ValueError(f"duplicate {label} {value!r}")
        seen.add(value)


def _check_frame(row: Mapping[str, object], frame_id: str) -> None:
    if row["frame_id"] != frame_id:
        raise ValueError(f"frame_id {row['frame_id']!r} does not match the manifest frame {frame_id!r}")


def _read_recording(root: Path, frame_id: str, value: object) -> ListenerRecording:
    row = _object(value)
    listener = row.get("listener_id")
    try:
        _check_frame(row, frame_id)
        order = tuple(_integer(i) for i in _sequence(row["channel_order"]))
        if sorted(order) != list(range(CHANNELS)):
            raise ValueError("channel_order must be a permutation of [0, 1, 2, 3]")
        mics = tuple(_point(point, 3) for point in _sequence(row["mics_m"]))
        if len(set(mics)) != CHANNELS or len(mics) != CHANNELS:
            raise ValueError("mics_m must contain four distinct microphone positions")
        clock = _object(row["clock"])
        scale = _number(clock["scale"])
        if scale <= 0:
            raise ValueError("clock scale must be positive")
        gaps = []
        for pair in _sequence(row.get("missing_samples", [])):
            start, stop = [_integer(i) for i in _sequence(pair)]
            if start >= stop or (gaps and start < gaps[-1][1]):
                raise ValueError("missing_samples must be ordered, non-overlapping half-open intervals")
            gaps.append((start, stop))
        declared_hash = row.get("sha256")
        if declared_hash is not None and (not isinstance(declared_hash, str) or len(declared_hash) != 64 or any(c not in "0123456789abcdefABCDEF" for c in declared_hash)):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        provenance = row.get("provenance")
        return ListenerRecording(
            listener_id=_string(listener),
            door_id=None if row["door_id"] is None else _string(row["door_id"]),
            wav=_relative_file(root, row["wav"]),
            channel_order=order,
            mics_m=mics,
            pose=(_number(row["x_m"]), _number(row["y_m"]), _number(row["yaw_rad"])),
            local_start_ns=_integer(clock["local_start_ns"]),
            global_start_ns=_integer(clock["global_start_ns"]),
            clock_scale=Fraction(str(scale)),
            missing_samples=tuple(gaps),
            provenance=None if provenance is None else _string(provenance),
            expected_sha256=None if declared_hash is None else declared_hash.lower(),
        )
    except (KeyError, ValueError) as exc:
        raise ValueError(f"listener {listener!r}, WAV {row.get('wav')!r}: {exc}") from exc


def _read_snapshot(root: Path, frame_id: str, value: object) -> Snapshot:
    row = _object(value)
    _check_frame(row, frame_id)
    resolution = _number(row["resolution_m"])
    if resolution <= 0:
        raise ValueError("snapshot resolution must be positive")
    occupancy = _relative_file(root, row["occupancy"])
    if not occupancy.is_file():
        raise ValueError(f"missing snapshot file {occupancy}")
    return Snapshot(
        _string(row["snapshot_id"]),
        _integer(row["stamp_ns"]),
        occupancy,
        frame_id,
        _point(row["origin_m"], 2),
        resolution,
        tuple(_object(value) for value in _sequence(row["rooms"])),
        tuple(_object(value) for value in _sequence(row["doors"])),
        tuple(_object(value) for value in _sequence(row["frontiers"])),
    )


def _read_playback(value: object) -> Playback:
    row = _object(value)
    return Playback(_string(row["call_id"]), _integer(row["stamp_ns"]), _integer(row["duration_ns"], 1), _point(row["caller_xy_m"], 2), _string(row["room_id"]))


def _playback_windows(playbacks: Iterable[Playback], sync_tolerance_ns: int, max_propagation_ns: int) -> tuple[tuple[int, int, Playback], ...]:
    windows = []
    for playback in sorted(playbacks, key=lambda call: call.stamp_ns):
        start = playback.stamp_ns - sync_tolerance_ns
        stop = playback.stamp_ns + playback.duration_ns + max_propagation_ns + sync_tolerance_ns
        if windows and start < windows[-1][1]:
            raise ValueError(f"overlapping playback windows for {windows[-1][2].call_id!r} and {playback.call_id!r}")
        windows.append((start, stop, playback))
    return tuple(windows)


def _read_portal_route(value: object) -> PortalRoute:
    row = _object(value)
    portals = tuple(_string(portal) for portal in _sequence(row["portal_ids"]))
    last = row["last_portal_xy_m"]
    if bool(portals) != (last is not None):
        raise ValueError("last_portal_xy_m must be present exactly when the portal route is non-empty")
    return PortalRoute(portals, None if last is None else _point(last, 2))


def _read_place(root: Path, frame_id: str, value: object, tolerance_ns: int, propagation_ns: int) -> Place:
    row = _object(value)
    building, place = row.get("building_id"), row.get("place_id")
    try:
        recordings = tuple(_read_recording(root, frame_id, item) for item in _sequence(row["recordings"]))
        _check_unique((recording.listener_id for recording in recordings), "listener_id")
        listener_ids = {recording.listener_id for recording in recordings}
        reference = _string(row["reference_listener_id"])
        if reference not in listener_ids:
            raise ValueError(f"reference_listener_id {reference!r} is not in recordings")
        routes = {key: _read_portal_route(route) for key, route in _object(row["portal_routes"]).items()}
        if routes.keys() != listener_ids:
            raise ValueError("portal_routes must cover exactly the recorded listeners")
        opening_count = _integer(row["opening_count"])
        if opening_count not in (0, 1, 2) or opening_count != len(routes[reference].portal_ids):
            raise ValueError("opening_count must be 0, 1 or 2 and match the reference listener's portal route")
        include_h1b = row["include_h1b"]
        if not isinstance(include_h1b, bool):
            raise ValueError("include_h1b must be a boolean")
        snapshots = tuple(sorted((_read_snapshot(root, frame_id, item) for item in _sequence(row["snapshots"])), key=lambda snapshot: snapshot.stamp_ns))
        _check_unique((snapshot.snapshot_id for snapshot in snapshots), "snapshot_id")
        if not snapshots or len({snapshot.stamp_ns for snapshot in snapshots}) != len(snapshots):
            raise ValueError("snapshots must be non-empty with distinct timestamps")
        playbacks = tuple(sorted((_read_playback(item) for item in _sequence(row["playbacks"])), key=lambda call: call.stamp_ns))
        _check_unique((call.call_id for call in playbacks), "call_id")
        _playback_windows(playbacks, tolerance_ns, propagation_ns)
        return Place(_string(building), _string(place), opening_count, reference, include_h1b, recordings, snapshots, playbacks, routes)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"building {building!r}, place {place!r}: {exc}") from exc


def read_manifest(path: Path) -> Manifest:
    """Read schema v1 and validate IDs, coordinates, frame and scoring windows."""
    try:
        row = _object(yaml.safe_load(path.read_text(encoding="utf-8")))
        if _integer(row["schema_version"]) != 1:
            raise ValueError("expected schema_version 1")
        frame_id = _string(row["frame_id"])
        tolerance = _integer(row["sync_tolerance_ns"])
        propagation = _integer(row["max_propagation_ns"])
        calibration = None if row["calibration"] is None else _relative_file(path.parent, row["calibration"])
        if calibration is not None and not calibration.is_file():
            raise ValueError(f"missing calibration file {calibration}")
        places = tuple(_read_place(path.parent, frame_id, value, tolerance, propagation) for value in _sequence(row["places"]))
        if not places:
            raise ValueError("places must not be empty")
        _check_unique((place.place_id for place in places), "place_id")
        return Manifest(_string(row["corpus_id"]), frame_id, _integer(row["seed"]), _string(row["parameters_version"]), calibration, tolerance, propagation, places)
    except (KeyError, OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _read_audio(recording: ListenerRecording) -> tuple[int, np.ndarray, str]:
    with recording.wav.open("rb") as wav:
        digest = hashlib.file_digest(wav, "sha256").hexdigest()
        if recording.expected_sha256 is not None and digest != recording.expected_sha256:
            raise ValueError("WAV sha256 does not match the manifest")
        wav.seek(0)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Reached EOF prematurely.*", category=wavfile.WavFileWarning)
            rate, raw = wavfile.read(wav)
    if rate <= 0 or raw.ndim != 2 or raw.shape[1] != CHANNELS or not len(raw):
        raise ValueError(f"expected non-empty audio with four WAV channels and a positive sample rate, got shape {raw.shape} at {rate} Hz")
    audio = raw[:, recording.channel_order].astype(np.float64)
    if np.issubdtype(raw.dtype, np.integer):
        limits = np.iinfo(raw.dtype)
        scale = (limits.max - limits.min + 1) // 2
        if limits.min == 0:
            audio -= scale
        audio /= scale
    return rate, audio, digest


def _valid_segments(size: int, gaps: tuple[tuple[int, int], ...]) -> Iterable[tuple[int, int]]:
    start = 0
    for gap_start, gap_stop in gaps:
        if gap_stop > size:
            raise ValueError(f"missing_samples interval [{gap_start}, {gap_stop}) exceeds WAV length {size}")
        if gap_start > start:
            yield start, gap_start
        start = gap_stop
    if start < size:
        yield start, size


def _replay_recording(place: Place, recording: ListenerRecording, calibration: Calibration) -> tuple[list[Bearing], RecordingCoverage]:
    rate, audio, digest = _read_audio(recording)
    recorded, processed, bearings = [], [], []
    invalid = 0
    rate_ratio = Fraction(SAMPLE_RATE_HZ, rate)
    source_sample_ns = recording.clock_scale * Fraction(NS_PER_S, rate)
    target_sample_ns = recording.clock_scale * Fraction(NS_PER_S, SAMPLE_RATE_HZ)
    for start, stop in _valid_segments(len(audio), recording.missing_samples):
        segment = audio[start:stop]
        if not np.all(np.isfinite(segment)):
            raise ValueError(f"non-finite WAV sample in recorded interval [{start}, {stop})")
        offset = start * source_sample_ns
        stamp = recording.global_start_ns + round(offset)
        recorded.append((stamp, recording.global_start_ns + round(stop * source_sample_ns)))
        if rate != SAMPLE_RATE_HZ:
            segment = resample_poly(segment, rate_ratio.numerator, rate_ratio.denominator, axis=0)
        usable_samples = int((stop - start) * rate_ratio) // FRAME * FRAME
        if not usable_samples:
            continue
        detector = Detector(np.asarray(recording.mics_m), calibration)
        processed.append((stamp, recording.global_start_ns + round(offset + usable_samples * target_sample_ns)))
        for sample in range(0, usable_samples, FRAME):
            block_stamp = recording.global_start_ns + round(offset + sample * target_sample_ns)
            for onset in detector.push(block_stamp, segment[sample : sample + FRAME], moving=False, yaw=recording.pose[2]):
                if math.isfinite(onset.heading_rad):
                    bearings.append(Bearing(place.building_id, place.place_id, recording.listener_id, onset.stamp_ns, onset.heading_rad))
                else:
                    invalid += 1
    return bearings, RecordingCoverage(recording.listener_id, recording.wav, digest, tuple(recorded), tuple(processed), invalid)


def extract_bearings(manifest: Manifest, place: Place) -> tuple[tuple[Bearing, ...], tuple[RecordingCoverage, ...]]:
    """Replay stationary takes on the common clock, resetting the detector after each recording gap."""
    calibration = default_calibration() if manifest.calibration is None else load_calibration(manifest.calibration)
    bearings, coverage = [], []
    for recording in place.recordings:
        try:
            detections, recorded = _replay_recording(place, recording, calibration)
        except (OSError, ValueError, wavfile.WavFileWarning) as exc:
            raise ValueError(f"building {place.building_id!r}, place {place.place_id!r}, listener {recording.listener_id!r}, WAV {recording.wav}: {exc}") from exc
        bearings.extend(detections)
        coverage.append(recorded)
    return tuple(sorted(bearings, key=lambda bearing: (bearing.stamp_ns, bearing.listener_id))), tuple(coverage)


def match_playbacks(manifest: Manifest, place: Place, bearings: Iterable[Bearing]) -> PlaybackMatches:
    """Match bearings to half-open scoring windows, retaining the first per playback and listener."""
    windows = _playback_windows(place.playbacks, manifest.sync_tolerance_ns, manifest.max_propagation_ns)
    starts = [start for start, _, _ in windows]
    seen = set()
    matched, duplicate, outside = [], [], []
    listener_ids = {recording.listener_id for recording in place.recordings}
    for bearing in sorted(bearings, key=lambda bearing: (bearing.stamp_ns, bearing.listener_id)):
        if (bearing.building_id, bearing.place_id) != (place.building_id, place.place_id) or bearing.listener_id not in listener_ids:
            raise ValueError(f"bearing does not belong to a known listener in {place.building_id}/{place.place_id}: {bearing}")
        index = bisect_right(starts, bearing.stamp_ns) - 1
        if index < 0 or bearing.stamp_ns >= windows[index][1]:
            outside.append(bearing)
            continue
        playback = windows[index][2]
        key = (playback.call_id, bearing.listener_id)
        if key in seen:
            duplicate.append(bearing)
        else:
            seen.add(key)
            matched.append(MatchedBearing(playback.call_id, bearing))
    return PlaybackMatches(tuple(matched), tuple(duplicate), tuple(outside))


def angular_error_rad(first_rad: float, second_rad: float) -> float:
    """Unsigned distance between headings on the circle, within [0, pi]."""
    delta = first_rad - second_rad
    return abs(math.atan2(math.sin(delta), math.cos(delta)))


def _within_bearing_tolerance(error_rad: float) -> bool:
    return error_rad <= BEARING_TOLERANCE_RAD or math.isclose(error_rad, BEARING_TOLERANCE_RAD, rel_tol=0, abs_tol=1e-12)


def _heading_to(pose: tuple[float, float, float], point_xy: tuple[float, ...]) -> float | None:
    dx, dy = point_xy[0] - pose[0], point_xy[1] - pose[1]
    return None if dx == dy == 0 else math.atan2(dy, dx)


def score_doorway_bearings(place: Place, matches: PlaybackMatches) -> DoorwayBearingMetrics:
    """Score the reference listener for H1a, or describe direct bearings at zero openings."""
    playbacks = sorted(place.playbacks, key=lambda playback: playback.stamp_ns)[:MAX_PLAYBACKS]
    reference = next(recording for recording in place.recordings if recording.listener_id == place.reference_listener_id)
    heard = {detection.call_id: detection.bearing.heading_rad for detection in matches.matched if detection.bearing.listener_id == reference.listener_id and math.isfinite(detection.bearing.heading_rad)}
    detected = [(playback.call_id, heard[playback.call_id]) for playback in playbacks if playback.call_id in heard]
    metrics = DoorwayBearingMetrics(place.building_id, place.place_id, reference.listener_id, place.opening_count, len(playbacks), len(detected), ())
    if not playbacks:
        return attrs.evolve(metrics, exclusion_reason="no_playbacks")
    caller_positions = {playback.caller_xy_m for playback in playbacks}
    if len(caller_positions) != 1:
        return attrs.evolve(metrics, exclusion_reason="caller_position_changed")
    caller_heading = _heading_to(reference.pose, playbacks[0].caller_xy_m)
    if caller_heading is None:
        return attrs.evolve(metrics, exclusion_reason="undefined_caller_heading")

    opening_heading = None
    if place.opening_count:
        opening_xy = place.portal_routes[reference.listener_id].last_portal_xy_m
        opening_heading = _heading_to(reference.pose, opening_xy) if opening_xy is not None else None
        if opening_heading is None:
            return attrs.evolve(metrics, exclusion_reason="undefined_opening_heading")
        if _within_bearing_tolerance(angular_error_rad(caller_heading, opening_heading)):
            return attrs.evolve(metrics, exclusion_reason="reference_headings_too_close")
        detected = detected[:MAX_BEARING_TRIALS]

    if not detected:
        return attrs.evolve(metrics, exclusion_reason="no_reference_bearings")
    trials = tuple(DoorwayBearingTrial(call_id, angular_error_rad(heading, caller_heading), None if opening_heading is None else angular_error_rad(heading, opening_heading)) for call_id, heading in detected)
    return attrs.evolve(metrics, trials=trials)


@attrs.frozen
class RoomLocalizationTrial:
    call_id: str
    stamp_ns: int
    room_id: str
    listener_ids: tuple[str, ...]
    prediction: RoomPrediction | None

    @property
    def true_room_observed(self) -> bool:
        return self.prediction is not None and self.room_id in self.prediction.doorway

    @property
    def scores(self) -> tuple[float, float, float]:
        """Doorway, free-space, and mean individual-listener top-1 score."""
        if not self.true_room_observed or self.prediction is None:
            return 0.0, 0.0, 0.0
        return (
            room_top_score(self.prediction.doorway, self.room_id),
            room_top_score(self.prediction.free_space, self.room_id),
            math.fsum(room_top_score(self.prediction.per_listener[listener], self.room_id) for listener in self.listener_ids) / len(self.listener_ids),
        )


@attrs.frozen
class RoomLocalizationMetrics:
    building_id: str
    place_id: str
    opening_count: int
    trials: tuple[RoomLocalizationTrial, ...]
    exclusion_reason: str | None = None

    @property
    def mean_scores(self) -> tuple[float, float, float] | None:
        if not self.trials:
            return None
        doorway, free_space, individual = zip(*(trial.scores for trial in self.trials), strict=True)
        n = len(self.trials)
        return math.fsum(doorway) / n, math.fsum(free_space) / n, math.fsum(individual) / n

    @property
    def doorway_advantages(self) -> tuple[float, float] | None:
        scores = self.mean_scores
        return None if scores is None else (scores[0] - scores[1], scores[0] - scores[2])


def room_top_score(mass: Mapping[str, float], room_id: str) -> float:
    """Split top-1 credit across rooms tied for highest mass."""
    if room_id not in mass:
        return 0.0
    best = max(mass.values())
    if not math.isclose(mass[room_id], best, rel_tol=1e-9, abs_tol=1e-12):
        return 0.0
    return 1.0 / sum(math.isclose(value, best, rel_tol=1e-9, abs_tol=1e-12) for value in mass.values())


def score_caller_rooms(
    manifest: Manifest,
    place: Place,
    bearings: Iterable[Bearing],
    coverage: Iterable[RecordingCoverage],
    settings: BeliefSettings,
) -> RoomLocalizationMetrics:
    """Evaluate H1b at each eligible playback's last in-window instant."""
    if not place.include_h1b:
        return RoomLocalizationMetrics(place.building_id, place.place_id, place.opening_count, (), "not_selected_for_h1b")
    bearings = tuple(bearings)
    matches = match_playbacks(manifest, place, (bearing for bearing in bearings if math.isfinite(bearing.heading_rad)))
    listeners_by_call = {}
    for match in matches.matched:
        listeners_by_call.setdefault(match.call_id, []).append(match.bearing.listener_id)
    doors = {recording.listener_id: recording.door_id for recording in place.recordings}
    windows = _playback_windows(place.playbacks, manifest.sync_tolerance_ns, manifest.max_propagation_ns)
    selected = []
    for _, end, playback in windows[:MAX_PLAYBACKS]:
        listeners = tuple(sorted(set(listeners_by_call.get(playback.call_id, ()))))
        if len({doors[listener] for listener in listeners if doors[listener] is not None}) >= 2:
            selected.append((end - 1, playback, listeners))
            if len(selected) == MAX_BEARING_TRIALS:
                break
    if not selected:
        return RoomLocalizationMetrics(place.building_id, place.place_id, place.opening_count, (), "no_two_door_playbacks")
    stops = {recording.listener_id: recording.pose[:2] for recording in place.recordings}
    predictions = replay_room_beliefs(
        place.snapshots,
        stops,
        {item.listener_id: item.processed_intervals_ns for item in coverage},
        bearings,
        (stamp for stamp, _, _ in selected),
        settings,
    )
    trials = tuple(RoomLocalizationTrial(playback.call_id, stamp, playback.room_id, listeners, predictions.get(stamp)) for stamp, playback, listeners in selected)
    return RoomLocalizationMetrics(place.building_id, place.place_id, place.opening_count, trials)
