# arena_hearing

Robot hearing for Arena: the `srp`, `seld` and `call` front-ends on any robot audio
source, the directional belief grid, the speed-filter policy and the Nav2
overlay that applies its mask. It is the consumer side of the audio a robot
receives. The audio itself comes from an acoustics simulator, `acoustics:=arena`
(the arena_auditory backend) today. The `bus` front-end, which republishes the
simulator's propagated receptions, lives in arena_auditory.

This repository is the optional hearing feature, a submodule of Arena. Install
it with `arena feature hearing install`, which checks it out, installs its
system dependencies through rosdep, syncs its Python dependencies (torch,
librosa, scipy, huggingface-hub) and rebuilds. `robot.hearing` other than
`none` also needs `acoustics:=arena`, installed by `arena feature auditory install`.

## Layout

```
arena_hearing/                  this repository
`-- arena_hearing/              ament_python package
    |-- arena_hearing/          python package
    |   |-- constants.py        topic names of the hearing stack
    |   |-- params.py           every hearing node parameter and its default
    |   |-- fleet.py            per-robot lifecycle and lockstep channels
    |   |-- belief_grid.py belief_node.py      belief grid and its node
    |   |-- policy.py corners.py policy_node.py speed-filter policy and its node
    |   |-- search/ search_driver_node.py      search driver and its node
    |   |-- corners.py heard.py                blind bends, map corners and doors, heard positions
    |   |-- call.py srp.py whitening.py call_frontend_node.py  call front-end
    |   |-- doa.py onset.py timeline.py srp_frontend_node.py   srp front-end
    |   |-- seld.py dcase.py weights.py seld_frontend_node.py  seld front-end
    |   |-- audio_replay.py     wav replay as AudioFrame
    |   `-- mcp.py              the hearing MCP domain
    |-- config/                 nav2_overlay.yaml, weights.yaml
    |-- launch/                 hearing.launch.py
    `-- tools/                  source-only scripts, not installed: belief replay
```

## Front-ends

Every detection source publishes `arena_robots_msgs/SoundDetection` on
`<r>/hearing/<frontend>/detections`, so the belief node is source-agnostic:

| Frontend | Source |
|---|---|
| `bus` | the arena_auditory bus node, the propagated receptions of the robot, map-frame bearings |
| `srp` | `hearing_srp_frontend`, energy onsets plus GCC-PHAT over `raw_array`, array-frame bearings, kind `onset` |
| `seld` | `hearing_seld_frontend`, the SELDnet model over `raw_array`, array-frame bearings |
| `call` | `hearing_call_frontend`, band-flux call detection over `raw_array` and `stem_motor`, map-frame headings, kind `onset` |

Every hearing node covers every fleet robot of its env: it follows
`state/robots`, keeps its state per robot and, except the search driver,
registers one hard lockstep channel per robot. `hearing_belief` turns each
robot's detections into a decaying pedestrian-likelihood grid
(`hearing/belief_grid`, `hearing/belief_wedges`). `hearing_policy` reads it
and is the single writer of the robot's Nav2 `SpeedFilter` mask
(`hearing/speed_filter_mask`) and its `CostmapFilterInfo`
(`hearing/costmap_filter_info`).

The front-ends read the array geometry off each `AudioFrame`: `srp` fits
GCC-PHAT over every pair of the microphone positions the frame declares, any
array of two or more microphones apart in the plane, and rebuilds when the
layout changes. `seld` reads only the array its weights were trained on
(`array` in `config/weights.yaml`): a stream whose sample rate, channel names
or microphone positions differ is refused with an error. Both convert levels
to dB SPL with the MEMS sensitivity the frame carries.

## Running in an Arena env

`robot.hearing:=bus|srp|seld|call` makes the env launch's hearing axis include
`launch/hearing.launch.py` per env and merge `config/nav2_overlay.yaml` (a
`SpeedFilter` on the local costmap and the controller's `speed_limit_topic`,
both below the robot namespace) into every robot's Nav2 parameters:

```bash
export ARENA_WORLD_PATH=$ARENA_DATA_DIR/assets/arena-public/suites/acoustics/worlds
arena launch sim:=gazebo robot:=jackal world:=acoustics_bend_narrow_O \
    task.robots:=scenario task.obstacles:=scenario \
    task.scenario.file:=hearing__world-acoustics_bend_narrow_O__robot-moving__pedestrians-1__ends-a-to-b \
    acoustics:=arena robot.hearing:=bus
```

`srp`, `seld` and `call` default `auditory.array.spec` to `four_mic`.

## Launch arguments

`hearing.launch.py` declares:

| Argument | Default | Effect |
|---|---|---|
| `env.ns` | `/arena/env_0` | Env namespace, the hearing nodes live in it |
| `tg_node` | `arena_env_node` | Env node, the robot topics live below it |
| `frontend` | `bus` | `bus`, `srp`, `seld` or `call`, all but `bus` also start their front-end node |
| `policy` | `full` | Mask layers: `belief` only, `listen` adds the corner listen cap, `full` adds yield |
| `robot.hearing.seld.device` | empty (`cuda`) | Torch device of the SELDnet front-end |
| `robot.hearing.seld.lookahead_frames` | empty (`5`) | SELDnet label frames of future context, 100 ms each |
| `robot.hearing.seld.bearing_source` | empty (`gcc`) | `gcc` fits GCC-PHAT over the array, `seld` takes the model azimuth |
| `robot.hearing.srp.hop_s` | empty (`0.1`) | srp hop length in seconds |
| `robot.hearing.srp.floor_window_s` | empty (`5.0`) | srp noise-floor median window in seconds |
| `robot.hearing.srp.onset_db` | empty (`6.0`) | srp onset threshold above the floor in dB |
| `robot.hearing.call.calib_file` | empty | call calibration npz, empty keeps the default thresholds and no whitening |
| `robot.hearing.driver.enabled` | empty (`false`) | Start the search driver |
| `robot.hearing.driver.goal_rule` | empty (`nearest`) | `nearest` frontier (no audio) or `belief` |
| `robot.hearing.driver.stop_rule` | empty (`never`) | `never`, `every_goal`, `on_call`, `fixed_bend`, `fixed`, `room_entry` or `three_positions`, see Search driver |
| `robot.hearing.driver.listen_s` | empty (`3.0`) | Seconds halted to listen per stop |
| `robot.hearing.driver.listen_speed.enabled` | empty (`false`) | Listen below `driver.listen_speed.mps` instead of halting for `driver.listen_s` from the stop, see Search driver |
| `robot.hearing.driver.listen_speed.mps` | empty (`0.0`) | Speed cap in m/s while listening, `0` = cancel the goal and halt |
| `robot.hearing.driver.snap` | empty (`false`) | Snap a heard call onto a SLAM-map opening or frontier |
| `robot.hearing.driver.replan_on_call` | empty (`true`) | Ask the goal rule again on every new call while driving |
| `robot.hearing.driver.stuck_s` | empty (`15.0`) | Seconds without progress before a goal counts as failed, `0` = never |
| `robot.hearing.driver.approach_reach` | empty (`2.0`) | Standoffs from a located person within which the belief rule takes a free cell, beyond it the frontier nearest the person |

The `robot.hearing.*` arguments are declared from every parameter in
[`params.py`](arena_hearing/arena_hearing/params.py) except the ones the launch
derives itself (`hearing.frontend`, `hearing.tg_node`, `belief.event_rate_hz`,
`policy.listen.enabled`, `policy.yield.enabled`). Each `Param` carries its
description and its range or choices.
Every `robot.hearing.<param>:=<value>` reaches the hearing nodes as parameter
`<param>`, coerced to the type of its default, for example
`robot.hearing.belief.tau_s:=3.0` or `robot.hearing.belief.emission_db.footstep:=55.0`.
An unknown key or an emission level of a kind that is not detected is an error, an empty value keeps the node default, and a list cannot be empty: `robot.hearing.belief.kinds:=[all]` accepts every kind. These keys
never reach the robot adapters. The launch also derives `hearing.frontend`,
`hearing.tg_node`, `belief.event_rate_hz`, `policy.listen.enabled`,
`policy.yield.enabled` and, for `srp` and `call`, `belief.kinds` and `driver.kinds`.

## Topics

Below the env node `/arena/env_0/arena_env_node`, `<r>` is the
robot namespace:

| Direction | Topic | Note |
|---|---|---|
| in | `<r>/audio/raw_array` | `arena_robots_msgs/AudioFrame` (`ArrayStream.RAW` of `arena_robots.audio`), srp, seld and call |
| in | `<r>/audio/stem_motor` | `arena_robots_msgs/AudioFrame` (`ArrayStream.STEM_MOTOR`), the call front-end's ego gate |
| in | `<r>/hearing/<frontend>/detections` | `arena_robots_msgs/SoundDetection` |
| in | `map`, `state/resetting`, `state/robots` | grid geometry, reset, fleet |
| in | `<r>/plan` | Nav2 global plan, for blind-bend detection |
| in | `<r>/map` | the robot's SLAM map, read by the search driver |
| out | `<r>/hearing/srp/detections`, `<r>/hearing/seld/detections`, `<r>/hearing/call/detections` | the front-ends |
| out | `<r>/lockstep/hearing` | front-end heartbeat per robot |
| out | `<r>/lockstep/policy` | `hearing_policy` heartbeat per robot, every tick |
| out | `<r>/hearing/belief_grid`, `<r>/hearing/belief_wedges` | RViz, the wedges only while subscribed |
| out | `<r>/hearing/speed_filter_mask` | `OccupancyGrid`, latched, read by the robot's SpeedFilter |
| out | `<r>/hearing/costmap_filter_info` | `CostmapFilterInfo`, latched, points the SpeedFilter at the mask |
| out | `<r>/hearing/policy_state` | JSON: state, distances, masses, level slope, limit, binding layer, yield count and time |
| out | `<r>/hearing/policy_markers` | approach lane and hold band, only while subscribed |
| out | `<r>/hearing/search_state` | JSON: phase, goal, stops, listened time, goals sent and failed, calls, Nav2 status, with `driver.listen_speed.enabled` also the listen speed and the time turning while listening |
| out | `<r>/hearing/listen_speed` | `std_msgs/Float32`, latched: the speed cap in m/s the search driver asks for while listening, `0` = none, read by `hearing_policy` |
| out | `<r>/navigate_to_pose` | search driver goals |
| Nav2 | `<r>/hearing/speed_limit` | SpeedFilter to controller, and to the search driver |

## Belief and policy

The belief layer of the mask is the belief max-filtered over a disc of
`policy.reaction_radius_m` (2.0 m) before thresholding. The robot slows from
`policy.speed_free_pct` (100) to `policy.speed_min_pct` (40) as the belief
goes from `policy.belief_threshold` (0.6) to 1. A wedge is never narrower
than `belief.min_half_width_m` (0.3 m). `belief.level_range.enabled` (default
false) keeps the wedge flat out to `belief.max_range_m`, since walls and doors
attenuate an occluded pedestrian and the level would place it too far away.
The emission level per kind is the level of the kind's default asset in the
sound catalog, overridable by `belief.emission_db.<kind>`.

`hearing_policy` composes the mask from four layers by lowest nonzero
percentage: belief, listen (`policy.listen_mps` on the approach to a blind
bend), hold (`policy.hold_mps` before the bend while yielding) and search (the
speed on `<r>/hearing/listen_speed` over the whole grid while the search driver
listens on the move, whatever `robot.hearing.policy` is). The robot's
own drivetrain masks the pedestrian it listens for, and its level grows with
speed.

A plan point is blind when at least 25 % of the free cells within 2 m of the
point `policy.lookahead_m` further along the plan, on its far side, are hidden
from it by occupied cells. The bend is the first point from which that clears,
or the plan end when the plan ends blind. Only blind stretches that start
within `policy.approach_m` plus `policy.lookahead_m` are searched. States: cruise, listen inside `policy.approach_m`,
yield once the belief mass within `policy.corner_radius_m` of the bend exceeds
`policy.yield_fraction`, and pass once the mass moved behind the robot, faded
below `policy.release_fraction`, or the level fell for `policy.recede_s`
(each after `policy.min_yield_s`), or at `policy.yield_timeout_s`. Pass takes
the bend at listen speed. Nav2 reads 0 % as no limit, so the hold is a
0.03 m/s creep. `robot.hearing.policy:=belief|listen|full` picks the active
layers.

## Search driver

`hearing_search_driver` looks for a calling person on a map the robot builds
itself. It runs with `robot.mobile.mapping:=slam`, `task.robots:=search` (a
judge-only goto, so the driver is the only writer of the robot's Nav2 goal) and
the standalone belief grid, which spans the extent of the env map without reading
its cells unless `belief.standalone.size_m` (with `origin_m`) gives a rectangle:

```bash
arena launch sim:=gazebo robot:=jackal world:=hospital_1 \
    task.robots:=search task.obstacles:=scenario task.scenario.file:=search_caller \
    robot.mobile.mapping:=slam acoustics:=arena robot.hearing:=srp \
    robot.hearing.policy:=belief robot.hearing.belief.standalone.enabled:=true \
    robot.hearing.driver.enabled:=true robot.hearing.driver.goal_rule:=belief \
    robot.hearing.driver.stop_rule:=fixed_bend
```

Each tick it finds the frontiers of the map (free cells next to unknown ones,
8-connected, at least `driver.min_frontier_cells`) and its openings (free gaps
of `driver.opening_min_width_m` to `driver.opening_max_width_m` between
occupied cells with wider space within `driver.opening_depth_m` on both sides,
axis-aligned). A frontier drops its cells within `driver.reached_radius_m` of
the robot, and its goal is the remaining cell nearest their centroid. Goals
reached or failed within `driver.reached_radius_m` are not chosen again in the
episode. A reset drops the map and ignores maps until it
ends, so every episode plans on the map slam_toolbox rebuilds from empty. Goal
rules:

- `nearest`: the closest frontier, the baseline without audio.
- `belief`: once the belief peak reaches `driver.locate_threshold`, the free
  cell nearest the robot `driver.standoff_m` short of it and not reached
  before (the person blocks the peak itself; the nearest frontier when no
  such cell lies within `driver.approach_reach` times that), else with `driver.snap` the opening or frontier the
  latest call points at within `driver.snap_max_error_deg`, else the frontier
  with the most belief mass within `driver.belief_radius_m` per
  `1 + distance / driver.distance_scale_m`, else the nearest.

Stop rules decide when the driver cancels its goal and halts for
`driver.listen_s`: `never`, `every_goal` (each new goal), `on_call` (a call
among `driver.kinds` was heard since the last stop) and `fixed_bend` (once,
`driver.bend_stop_before_m` along the plan before each blind bend of
`corners.find_blind_bend`). Between stops, with `driver.replan_on_call`, every
new call asks the goal rule again and a different goal replaces the one
driven to. A goal the robot makes no progress on (it stays within
`driver.reached_radius_m` of one spot for `driver.stuck_s`, a speed limit on
`<r>/hearing/speed_limit` holding the clock) counts as failed.

With `driver.listen_speed.enabled` a stop listens on the move instead: the
listen time counts only while the robot is slower than
`driver.listen_speed.mps` plus `call.moving_mps`, measured from its map pose
between ticks, and the stop ends once that time reaches `driver.listen_s`, or
3 x `driver.listen_s` after the stop if the robot never gets that slow.
`driver.listen_speed.mps` `0` cancels the goal, so the clock starts once the
robot stands. Above `0` the goal stays and the driver publishes the speed on
`<r>/hearing/listen_speed`, which `hearing_policy` turns into the search layer of
the mask, the velocity smoother braking the robot down to it. A goal reached or
failed while listening is not chosen again. `search_state` then adds
`listen_mps` and `listened_turning_s`, the time spent turning at 0.5 rad/s or
more during stops.
The driver reports `done` while no frontier is left and resumes once the map
shows a new one.

Further stop rules, each a `StopRule` in `search/stops.py` and tuned by
`driver.<rule>.<param>`:

| Rule | Behavior |
|---|---|
| `fixed` | once per corner or door of the live `map` within `driver.fixed.lateral_m` (1.5) of the next `driver.fixed.path_horizon_m` (8.0) of the plan, `driver.fixed.trigger_m` (2.0) of path before it, again only after the robot was more than `driver.fixed.rearm_m` (3.0) away from it |
| `room_entry` | once per door of the live map the robot comes within `driver.room_entry.radius_m` (0.6) of, again after it was more than `driver.room_entry.rearm_m` (3.0) away |
| `three_positions` | at each new goal until calls were heard from `driver.three_positions.count` (3) distinct positions, listening points less than `driver.three_positions.separation_m` (1.0) apart being one position |

The map features come from the live `map`, not from a world file: an occluding
corner is a jump of more than 1 m in the visible depth between neighbouring
0.5 degree rays up to the look-ahead range, a door is two corners that flank an
aperture of 0.3 to `driver.fixed.door_max_width_m` (1.5, `driver.room_entry.door_max_width_m`
for `room_entry`) and is reported as their midpoint. Occupied cells block the
rays, unknown cells let them through. Every stop listens for `driver.listen_s`.

Every `robot.hearing.*` key is a benchmark contestant argument, so the sweep
form of a contest tunes the driver, one contestant per combination named after
the varying values (`listen-every_goal-0.5`, ...):

```yaml
name: listen
mobile: {driver: nav2, mapping: slam}
robot.hearing: srp
robot.hearing.belief.standalone.enabled: true
robot.hearing.driver.enabled: true
robot.hearing.driver.goal_rule: belief
robot.hearing.driver.stop_rule: [every_goal, on_call, fixed_bend]
robot.hearing.driver.listen_s: [0.5, 1.0, 1.5, 2.0, 3.0]
```

The SLAM-only baseline is the contestant with `driver.goal_rule: nearest` and
`driver.stop_rule: never`. The goal check (`task.search.radius`,
`line_of_sight`, `dwell_s`) belongs to the suite stage's `config.search`.

### Call front-end

`hearing_call_frontend` detects a call (a victim's shout) on the 16 kHz
`raw_array` of the robot, in blocks of 320 samples of any frame length. The
statistic is the rise of the 300 to 3400 Hz spectral flux over the median of
the previous 100 blocks. The drivetrain stem `stem_motor` gates it: while the
robot moves, a jump of the stem level of more than 10 dB mutes the detector for
1.5 s. A robot counts as moving above `call.moving_mps` (0.02) over
`call.speed_window_s` (0.3 s) of the pose of its base frame, and each state
(`moving`, `stopped`) has its own threshold, a stopped robot also needs 100
blocks of rest. An onset opens 75 blocks of bearing accumulation: every second
block above half the threshold adds the SRP-PHAT map of the last 4096 samples,
whitened by the ego-noise covariance of the state when a calibration is given,
turned into the map frame by the TF yaw of the array frame. The detection is
published when the accumulation ends, stamped with the onset, with
`frontend="call"`, `kind="onset"`, `header.frame_id` the map frame, the
azimuth the peak of the summed maps, `level_db` the loudest block as dB SPL and
`confidence` the margin of the statistic over its threshold squashed like the
srp front-end. A call with no usable window carries no bearing and is not
published. The launch sets `belief.kinds` and `driver.kinds` to `onset` and
`belief.event_rate_hz` to 0.5 for it.

`call.calib_file` points to an npz with `threshold__moving`,
`threshold__stopped` and `cov__moving__4096`, `cov__stopped__4096` (the
ego-noise spatial covariance per rfft bin of a 4096 sample window). Empty keeps
the thresholds 7.5 dB (moving) and 1.0 dB (stopped) without whitening.

## Evaluation

The arms are contestants of `contests/hearing.yaml` in arena_evaluation, run
against the `acoustics` suite:

```bash
arena evaluation benchmark --suite acoustics --contest hearing
```

`yield_count` and `time_yielding_s` on `<r>/hearing/policy_state` are
cumulative per robot. `python3 arena_hearing/tools/replay_belief.py EPISODE_DIR` (from a source checkout) replays an exported episode
through the belief grid offline, from SELDnet detections or the ground-truth
labels.

### Offline doorway recordings

[Manifest schema v1](arena_hearing/tools/examples/doorway_manifest.yaml) describes
four-channel WAV takes recorded while each listener is stationary. The example
contains placeholder WAV and occupancy paths. All file paths are relative to the
manifest. `place_id` is unique within a manifest. Within a place, listener IDs,
snapshot IDs, and call IDs are unique. Coordinates are in metres, yaw is in
radians, and timestamps and durations are integer nanoseconds.

`clock.local_start_ns` identifies WAV sample zero in the recorder clock and
`clock.global_start_ns` identifies that same sample in the shared map clock.
`clock.scale` is the ratio of shared-clock ticks to recorder ticks, normally
close to 1. `channel_order` gives the zero-based WAV column for each row of
`mics_m`. Optional `missing_samples` contains sorted, half-open ranges in the
original WAV's sample numbering. A gap has placeholder samples in the WAV,
preserving sample indices on either side. `provenance` identifies the recording
source and optional `sha256` is checked against the original WAV.

`doorway_evaluation.read_manifest` validates the input contract.
`extract_bearings` runs the call detector at 16 kHz and returns a time-ordered
map-frame bearing stream and per-listener coverage. Coverage includes the
original WAV checksum, recorded intervals, full-block intervals passed to the
detector, and the count of non-finite bearings. Recordings are opened read-only.
Resampling and channel reordering happen in memory. The detector gets a fresh
state after a gap, and an incomplete final block is excluded from processed
coverage. Record a quiet lead-in and enough audio after the final playback for
the detector to finish accumulating the bearing.

Call labels and portal routes are scoring inputs. `match_playbacks` associates
bearings with half-open playback windows using the declared clock tolerance and
propagation allowance. It keeps the earliest detection for each listener and
playback and reports duplicates and detections outside the windows separately.
A non-empty portal route records its final opening's map coordinates for
angular scoring. The bearing stream remains available before playback matching.

`score_doorway_bearings` implements the H1a bearing comparison for the
manifest's reference listener. For takes with one or two openings, it requires
the caller and final opening headings to differ by more than 20 degrees. It
scores the first five valid bearings among the first 60 chronological
playbacks using inclusive 20-degree hit thresholds and a circular angular
distance. The result is one opening-minus-caller hit-rate difference per place
as a fraction. Missing or ineligible places retain a reason and have no delta.
For zero openings, the result provides a detection rate over scheduled
playbacks and a mean direct-bearing error over detected calls in radians.
Coverage counts remain available for all groups. Multiply the fraction by 100
for percentage points and average the scored places with equal weight.

`score_caller_rooms` evaluates H1b on the same offline input. It uses a
doorway graph, a shared free-space model, and one separate doorway belief per
listener. All three receive the same bearings, recorded-audio intervals, and
observed occupancy snapshots. Only the scorer uses playback windows and true
room labels. It scores at most five playbacks per preselected position and
requires a bearing at two distinct listening doors for each playback.

The graph connects observed doorway sides through free room cells. It uses
octile grid distances, a cell-centre anchor for each observed frontier
annotation and a separate unknown state. It carries belief by position when a
snapshot changes. Occupancy must use `-1` for unknown, `0` for free and `100`
for occupied cells. Door annotations use `door_id`, `center_xy_m` and
`observed_room_ids`. Room and frontier annotations use `room_id` and
`cells_rc`. Direct, unobstructed paths use the caller-cell direction. Occluded
paths use the last opening on the route toward the listener. A missing route
adds no silence evidence. The free-space model uses a constant floor for the
unknown state. The doorway model can reach it through an observed frontier.

Fit the hearing curve with `doorway_belief.fit_hearing_model` on calibration
playbacks containing both heard and missed cases. Pass frozen
`BeliefSettings` to all methods after tuning on a separate layout. The scorer
returns room masses, fractional top-1 credit for ties, and per-place
differences. A true room absent from the observed map receives zero credit
in all three methods and is counted separately. The outputs are descriptive
inputs for a later paired hypothesis test.

### Evaluate both doorway hypotheses

From the arena-hearing checkout, in the sourced Arena environment:

```bash
python arena_hearing/tools/evaluate_doorway_hearing.py \
  --manifest "$CORPUS/manifest.yaml" \
  --belief-settings "$FROZEN_SETTINGS" \
  --output "$RESULTS" --recording-kind render --workers 6
```

Use the JSON settings frozen by the separate hearing calibration and tuning
run. The CLI reads each place's original WAVs once, uses the shared bearings
for both hypotheses, and writes the same four comparisons to `summary.md`
and `summary.csv`. `place_metrics.csv`, `bearing_trials.csv`,
`playback_scores.csv` and `layout_effects.csv` trace the unit of analysis and
the within-place pairing. `recording_coverage.csv` and `provenance.json`
carry input WAV, manifest, calibration, occupancy and settings hashes. The
output contains a byte copy of the frozen settings.

The report gives a two-sided 95% t interval on the paired differences by
place. The one-sided tests run in order at alpha 0.025 and stop after the
first step that does not pass. Later rows retain descriptive estimates.
A successful run can report incomplete coverage in `coverage.json`.
Each run uses a new output directory.

Use `--recording-kind real` with an original real WAV array corpus and the
same manifest schema. This flag records the declared provenance, and
the same reader and scoring code handles both inputs.

## Front-end checks

```bash
ros2 run arena_hearing hearing_audio_replay <4ch.wav> <robot> --array four_mic --ros-args -r __ns:=/arena/env_0
```

`hearing_audio_replay` publishes every channel of the wav on
`<tg>/<robot>/audio/raw_array`, `--array` declares the geometry the
front-ends need. A front-end picks the robot up from `state/robots`.

The streaming SELDnet path re-runs the model on a 5 s sliding window once per
100 ms label frame and emits the frame `seld.lookahead_frames` (default 5)
before the window end. The bearing comes from `seld.bearing_source`: `gcc`
(default) fits the array geometry to GCC-PHAT delays over every microphone
pair, `seld` takes the model azimuth, which is front-biased on the shipped
checkpoint.

## Weights

The SELDnet checkpoint and feature scaler are pinned with sha256 in
`config/weights.yaml`, hosted on Hugging Face and stored in
`$ARENA_DATA_DIR/auditory/seld/`:

```bash
ros2 run arena_hearing hearing_setup
```

The front-end fetches them on first use when they are missing. The model,
SALSA-Lite features and multi-ACCDOA decode are in `dcase.py`, adapted from
the DCASE 2023 SELD baseline (MIT).

## MCP domain

`arena_hearing.mcp` contributes the `hearing` domain to the Arena MCP server:
a robot's `SoundDetection`s per front-end over a time window, its belief grid
as a summary and an image, and its policy state, `CostmapFilterInfo` and speed
mask as a summary and an image. `python3 -m arena_mcp ls hearing` lists its
tools. Every tool takes `env_id` and `robot`, either may be omitted while
there is only one. The detections tool subscribes on its first call and waits
up to `window_s` while it collects.

## Tests

```bash
python3 -m pytest arena_hearing/tests/unit -q
python3 -m pytest arena_hearing/tests/ros -q
python3 -m pytest arena_hearing/tests/mcp -q
```

The ROS tests run the belief and policy nodes as subprocesses against a
synthetic fleet, map and TF, and need a sourced ROS 2 environment. The MCP
tests call the hearing tools against the same subprocesses.

## Configuration

| File | Content |
|---|---|
| `config/weights.yaml` | SELDnet weights and pins |
| `config/nav2_overlay.yaml` | Nav2 SpeedFilter overlay |
| `arena_hearing/params.py` | every hearing node parameter and default |
| `arena_runtime/arena_runtime/launch/hearing/` (Arena) | hearing axis dispatch and the include of `launch/hearing.launch.py` |
| `arena_runtime/arena_runtime/arena_runtime/hearing/` (Arena) | node-side hearing axis, the single gateway into this package |

## Team schedule executor

For a USAR team schedule, set these arguments in the Arena launch:

```text
robot.hearing:=call
robot.hearing.team.enabled:=true
robot.hearing.policy:=belief
robot.hearing.belief.standalone.enabled:=true
robot.mobile.mapping:=slam
auditory.usar.fixture:=/absolute/path/to/usar_compared_tune/fixture.yaml
```

Use the `team_search` task mode and the two named Jackals from the tuning fixture.
The team executor owns `NavigateToPose` for `team.robots` (default
`jackal_1,jackal_2`). Launch refuses to enable the local hearing driver and the
team executor together. For an external owner such as explore_lite, leave both
Hearing owners disabled. `team.workers` defaults to `worker`. If the suite uses
a deadline other than 300 simulated seconds, set `team.horizon_s` to match it.

The topics below are relative to the task-generator node, normally
`/arena/env_0/arena_env_node`. The executor starts on a running episode record.

| Topic | Data |
| --- | --- |
| `team_search/action` | Policy commands as reliable JSON in `std_msgs/String`. |
| `team_search/observation` | Latched JSON with episode ID, clock, common frame, remaining time, each robot's pose, velocity, Nav2 state, role, detections and observed map revision, and acknowledged worker state. |
| `team_search/map/<robot>` | The robot's SLAM occupancy grid in the common frame. Unknown cells are preserved. |
| `team_search/trace` | Reliable JSON trace with episode, policy, sequence, action, reason, timestamps, map revision and execution outcome. |

For example, after the episode starts, a policy can request a two-second
listen window using the episode ID and absolute sim nanoseconds:

```json
{"episode_id":1,"policy":"scripted","sequence":1,"action_id":"listen-at-door","kind":"listen","actor":"jackal_1","at_ns":10000000000,"expires_ns":18000000000,"duration_ns":2000000000,"reason":"sample at observed doorway"}
```

Use a unique sequence and action ID per policy and episode. Submit all actions
for a given tick before that tick. The executor orders due actions by time,
actor and action ID. A `goal` takes `target: [x_m, y_m, yaw_rad]` in the
observation frame. Choose targets from observed space. A `role` takes
`role: "listener"` or `"searcher"` and updates the episode judge. `pause` takes
a worker and `duration_ns`. Its trace gives the request ID to use as `pause_id`
for an early `resume`. A `call_out` takes a robot. `noop` takes a robot and
only records the decision. Hearing records a worker action as applied after
Auditory accepts it and the propagated worker transition identifies that
request. For an early resume, the transition carries `resume_request_ids`.
A worker whose pause expires naturally still reports its working state.

Pose entries are `[x_m, y_m, yaw_rad, stamp_ns]`. Velocity entries are
`[stamp_ns, linear_mps, angular_radps]`. Missing or stale pose and velocity samples are null. Detection IDs are scoped
to one robot and episode.
A listen window first waits for the terminal Nav2 result and fresh stationary
odometry. It measures dwell in simulation time and resends the retained goal
when the window ends. The executor clears actions and observations on episode
reset and holds a canceled goal's slot until it receives a terminal result.
Policies and room belief estimators use the observation topics to supply their
own decisions and may replace each other without changing the executor.

### Closed-form reference schedule

The installed `config/usar/closed_form.contest.yaml` runs the reference
policy with the team executor. Register the YAML as a contest and select it
with the Plan 02 `usar_compared_tune` suite. Pass the matching Plan 03 fixture
through `auditory.usar.fixture` and select the simulator, for example
`sim:=flatsim`. For a direct Arena launch, enable
`robot.hearing.team.enabled:=true` and
`robot.hearing.team.policy:=closed_form` with the call frontend and SLAM.

The policy fuses observed occupancy into a shared 0.2 m lattice, using walls
for conflicting observations. It detects door-sized openings in SLAM,
routes acoustic evidence through the openings, and maintains a team
intensity over free cells and an unknown state. It uses the frontend
valid coverage to qualify stationary intervals for negative evidence. The judge's
public found count reduces total intensity. A spatial confirmation mask
would require a public confirmation location from the judge.

Tune the physical priors under `robot.hearing.team.closed_form.*`. The
defaults are integration settings, including 60 dB caller prior, 75 dB worker
reference, 8 dB per doorway, 0.5 m/s cruise speed and a 0.25 s/s paused-work
cost. They should be kept fixed across matched contestants. The fixture
caller emission level is set by Auditory. The worker position comes from
the bound worker's fleet transform and its working state comes from audio ACKs.

The policy scores 2, 4 and 6 second windows on the same six second horizon
and adds stops and then worker pauses by positive marginal gain. It keeps a
searcher available while other robots stage at observed openings. Worker
pauses cover the predicted call or cue answer within the listen window. The
executor rechecks that a supporting listener is still stationary before
sending a pause. An accepted pause can end early if that window is lost.
Candidate
rows, room order, map revisions and dropout flags appear as
`closed_form_decision` events in the normal team trace. At episode end,
`closed_form_budget` reports worker-seconds measured from actual
`worker_applied` transitions, including an interval clipped at termination
when the worker is still paused.
