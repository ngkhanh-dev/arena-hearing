from arena_hearing.constants import SEARCH_STATE, SPEED_LIMIT, detections, recorded_topics


def test_recorded_topics_cover_the_frontend_and_the_decision_record() -> None:
    rows = recorded_topics(("call",))
    topics = {row[0]: row[1] for row in rows}
    assert topics["hearing_call_detections"] == detections("{ns}", "call")
    assert topics["hearing_search_state"] == f"{{ns}}/{SEARCH_STATE}"
    assert topics["hearing_speed_limit"] == f"{{ns}}/{SPEED_LIMIT}"
    assert len(topics) == len(rows)
    assert all(row[3] and row[8] for row in rows if not row[0].startswith("hearing_team_"))


def test_one_detection_row_per_frontend() -> None:
    keys = [row[0] for row in recorded_topics(("srp", "call")) if row[0].endswith("_detections")]
    assert keys == ["hearing_srp_detections", "hearing_call_detections"]


def test_latched_topics_are_recorded_transient_local() -> None:
    latched = {row[0] for row in recorded_topics(("call",)) if row[5]}
    assert latched == {"hearing_search_state", "hearing_slam_map", "hearing_team_observation"}

def test_team_rows_are_recorded_once_per_environment() -> None:
    rows = {row[0]: row for row in recorded_topics(("call",))}
    for key, topic in (("hearing_team_trace", "trace"), ("hearing_team_observation", "observation")):
        row = rows[key]
        assert row[1] == f"{{tg}}/arena_env_node/team_search/{topic}"
        assert not row[3] and row[8]
