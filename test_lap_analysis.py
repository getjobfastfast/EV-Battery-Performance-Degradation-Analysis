"""lap_analysis.py 테스트. 실행: python -m pytest -q  (pytest가 없으면 python test_lap_analysis.py)

범위: 분석 함수의 로직과 입력 검증, 실제 데이터에 대한 회귀 값.
범위 밖: 측정값 자체(전압·전류·스피드건)가 맞는지는 이 테스트로 보장되지 않는다.
"""
import numpy as np

import lap_analysis as la


# ---------- find_normal_end ----------

def test_normal_end_detects_jump():
    times = np.array([50.0, 47.0, 47.1, 46.9, 47.0, 47.1, 52.0, 58.0])
    end, detected = la.find_normal_end(times, window=3, std_limit=0.8, start_idx=1)
    assert detected is True
    assert end == 4  # laps 5~7 윈도우에서 처음 기준 초과


def test_normal_end_no_detection_returns_len():
    times = np.full(10, 47.0)
    end, detected = la.find_normal_end(times, window=5, std_limit=0.8, start_idx=1)
    assert detected is False
    assert end == len(times)


# ---------- build_baseline ----------

def test_baseline_too_short_returns_none():
    times = np.array([50.0, 47.0])
    assert la.build_baseline(times, start_idx=1, end_idx=2) is None


def test_baseline_values():
    times = np.array([99.0, 10.0, 12.0, 14.0])
    base = la.build_baseline(times, start_idx=1, end_idx=4)
    assert base["n"] == 3
    assert abs(base["mean"] - 12.0) < 1e-9
    assert abs(base["std"] - 2.0) < 1e-9
    assert abs(base["ucl"] - (12.0 + 3 * 2.0)) < 1e-9


# ---------- find_consecutive_exceed ----------

def test_consecutive_exceed_found():
    times = np.array([1.0, 5.0, 1.0, 5.0, 5.0])
    assert la.find_consecutive_exceed(times, 0, 2.0, 2) == [4, 5]


def test_consecutive_exceed_requires_consecutive():
    times = np.array([1.0, 5.0, 1.0, 5.0, 1.0])
    assert la.find_consecutive_exceed(times, 0, 2.0, 2) is None


def test_consecutive_exceed_respects_from_idx():
    times = np.array([5.0, 5.0, 1.0, 1.0])
    assert la.find_consecutive_exceed(times, 2, 2.0, 2) is None


# ---------- trailing_moving_average ----------

def test_moving_average_length_and_values():
    ma = la.trailing_moving_average(np.array([1.0, 2.0, 3.0, 4.0]), 3)
    assert np.allclose(ma, [2.0, 3.0])


# ---------- voltage_sag ----------

def test_voltage_sag_values():
    sag, rate, r = la.voltage_sag(49.0, 42.0, 210.0)
    assert abs(sag - 7.0) < 1e-9
    assert abs(rate - 14.2857142857) < 1e-6
    assert abs(r - 7.0 / 210.0) < 1e-12


def test_voltage_sag_rejects_bad_input():
    for args in [(49.0, 50.0, 210.0), (0.0, 0.0, 210.0), (49.0, 42.0, 0.0)]:
        try:
            la.voltage_sag(*args)
        except ValueError:
            continue
        raise AssertionError(f"ValueError가 나와야 함: {args}")


# ---------- validate_data ----------

def _valid_args():
    return (la.lap_times.copy(), la.speed_laps.copy(), la.speed.copy(),
            dict(la.MEASURED), dict(la.BATTERY_SPEC))


def test_validate_accepts_current_data():
    la.validate_data(*_valid_args())


def test_validate_rejects_nan_lap():
    times, s_laps, s_speed, measured, spec = _valid_args()
    times[5] = np.nan
    try:
        la.validate_data(times, s_laps, s_speed, measured, spec)
    except ValueError as e:
        assert "NaN" in str(e)
    else:
        raise AssertionError("NaN을 거부해야 함")


def test_validate_rejects_speed_length_mismatch():
    times, s_laps, s_speed, measured, spec = _valid_args()
    try:
        la.validate_data(times, s_laps, s_speed[:-1], measured, spec)
    except ValueError as e:
        assert "다릅니다" in str(e)
    else:
        raise AssertionError("길이 불일치를 거부해야 함")


def test_validate_rejects_speed_lap_out_of_range():
    times, s_laps, s_speed, measured, spec = _valid_args()
    try:
        la.validate_data(times, s_laps + 100, s_speed, measured, spec)
    except ValueError as e:
        assert "범위" in str(e)
    else:
        raise AssertionError("범위 밖 랩 번호를 거부해야 함")


def test_validate_collects_multiple_errors():
    times, s_laps, s_speed, measured, spec = _valid_args()
    times[0] = -1.0
    measured["v_load"] = 60.0
    try:
        la.validate_data(times, s_laps, s_speed, measured, spec)
    except ValueError as e:
        msg = str(e)
        assert "0 이하" in msg and "부하 전압" in msg
    else:
        raise AssertionError("여러 오류를 한 번에 알려야 함")


# ---------- 실제 데이터 회귀 값 (기본 설정: 5랩, 0.8초, 3σ) ----------

def _default_run():
    end, detected = la.find_normal_end(
        la.lap_times, la.WINDOW, la.STD_LIMIT, la.START_IDX)
    base = la.build_baseline(la.lap_times, la.START_IDX, end)
    return end, detected, base


def test_regression_normal_section():
    end, detected, base = _default_run()
    assert detected is True
    assert (la.START_IDX + 1, end) == (2, 15)
    assert base["n"] == 14
    assert abs(base["mean"] - 47.357) < 0.001
    assert abs(base["ucl"] - 49.12) < 0.01


def test_regression_consecutive_exceed():
    end, _, base = _default_run()
    assert la.find_consecutive_exceed(la.lap_times, end, base["ucl"], 2) == [19, 20]


def test_regression_rapid_increase_laps():
    diffs = np.diff(la.lap_times)
    rapid = [i + 2 for i, d in enumerate(diffs) if d >= la.RAPID_INCREASE_LIMIT]
    assert rapid == [37, 38, 40, 41]


def test_regression_first_lap_excluded_from_moving_average_trend():
    # 1랩(출발 랩)이 섞여 3랩에서 경고가 뜨던 문제의 재발 방지
    _, _, base = _default_run()
    ma = la.trailing_moving_average(la.lap_times[la.START_IDX:], la.MOVING_WINDOW)
    laps = np.arange(la.START_IDX + la.MOVING_WINDOW, len(la.lap_times) + 1)
    limit = base["mean"] + la.TREND_SIGMA * base["std"]
    assert int(laps[ma > limit][0]) == 20


def test_regression_battery_current_scenarios():
    spec = la.BATTERY_SPEC
    assert abs(210.0 / spec["cont_discharge"] - 1.346) < 0.001
    assert abs(210.0 / spec["max_discharge"] - 0.538) < 0.001
    assert abs(420.0 / spec["max_discharge"] - 1.077) < 0.001


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
