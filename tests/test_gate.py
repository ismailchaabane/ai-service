from training.gate import MAX_SANITY_FLAGGED, MIN_TEST_RECALL, check

GOOD = {"test_recall": 0.62, "test_fpr": 0.011, "sanity_flagged": 0, "latency_p99_ms": 3.0, "model_mb": 12.0}
BASELINE = {"test_recall": 0.46}


def test_good_model_passes_without_champion():
    assert check(GOOD, None, BASELINE).passed


def test_each_bar_can_fail():
    cases = {
        "test_recall": MIN_TEST_RECALL - 0.01,
        "test_fpr": 0.05,
        "sanity_flagged": MAX_SANITY_FLAGGED + 1,
        "latency_p99_ms": 50.0,
        "model_mb": 500.0,
    }
    for key, value in cases.items():
        d = check(GOOD | {key: value}, None)
        assert not d.passed, key
        assert len(d.reasons) == 1, (key, d.reasons)


def test_regression_against_champion_fails():
    d = check(GOOD | {"test_recall": 0.60}, {"test_recall": 0.62})
    assert not d.passed and "champion" in d.reasons[0]
    assert check(GOOD | {"test_recall": 0.615}, {"test_recall": 0.62}).passed  # within tolerance


def test_must_beat_rules_baseline():
    d = check(GOOD | {"test_recall": 0.50}, None, {"test_recall": 0.48})
    assert not d.passed and "baseline" in d.reasons[0]
