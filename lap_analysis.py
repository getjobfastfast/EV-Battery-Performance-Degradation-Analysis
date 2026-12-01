"""
Team SCUD 41랩 내구 주행 분석

이 스크립트가 하는 일
  - 랩타임 통계 이상 징후 탐지 (UCL 연속 초과, 급증, 이동평균 추세)
  - 스피드건 데이터 정리
  - 배터리 전압/전류 기록의 "조건부" 해석

이 스크립트가 하지 못하는 일 (맨 아래 LIMITATIONS 참고)
  - 차량의 물리적 안전 한계 판정
  - 랩타임 증가의 원인(배터리/모터/운전자/환경) 구분
  - 대회 규정 위반 여부 확정

[수정 요약]
  1. 모든 가정값을 설정 블록으로 분리하고, 정상 구간 기준에 대한 민감도 표를 추가
  2. '권장 중단 시점' 표현을 '통계적 이상 징후 확인 랩'으로 변경 (UCL은 안전 한계가 아님)
  3. 3랩 이동평균에서 출발 랩(1랩)이 섞여 '3랩부터 경고'로 잘못 나오던 문제 수정
  4. 스피드건 랩 매칭을 하드코딩(21:33) 대신 랩 번호로 계산
  5. 배터리: 설계보고서 표 3 사양(연속 156A / 최대 390A / 하한 42V)과 입력값 150A를
     출처 라벨과 함께 분리하고, 210A의 측정 대상별 시나리오 비교 추가
"""

import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 0. 설정값  (모두 '가정'이며 실제 정상 상태를 보장하지 않음)
# ==================================================

WINDOW = 5                  # 정상 구간 탐색 윈도우(랩 수)
STD_LIMIT = 0.8             # 윈도우 표준편차 상한(초)
START_IDX = 1               # 0-based. 1랩은 출발 영향으로 제외
RAPID_INCREASE_LIMIT = 3.0  # 직전 랩 대비 급증 기준(초)
MOVING_WINDOW = 3           # 이동평균 윈도우(랩 수)
UCL_SIGMA = 3               # UCL 배수
TREND_SIGMA = 2             # 이동평균 경고선 배수
CONSECUTIVE = 2             # UCL 연속 초과 횟수
MIN_BASELINE_N = 5          # 민감도 표에서 기준 구간으로 인정할 최소 랩 수

# 민감도 분석 범위 (기본값이 결과를 얼마나 좌우하는지 확인용)
SENS_WINDOWS = [3, 4, 5, 6]
SENS_STD_LIMITS = [0.5, 0.6, 0.8, 1.0, 1.2]

SHOW_PLOT = True
SAVE_FIG_PATH = None        # 예: "lap_analysis.png"

# ==================================================
# 1. 데이터
# ==================================================

lap_times = np.array([
    51.70, 47.56, 47.65, 48.57, 47.46, 46.78,
    47.41, 46.76, 46.33, 47.29, 46.77, 47.96,
    47.09, 47.43, 47.94, 47.69, 47.64, 48.63,
    49.18, 50.00, 50.66, 51.83, 54.24, 52.12,
    53.43, 55.04, 57.30, 58.86, 60.04, 61.36,
    62.28, 62.88, 65.11, 66.20, 68.88, 70.12,
    73.72, 85.45, 86.41, 91.07, 122.49
])
laps = np.arange(1, len(lap_times) + 1)

# 스피드건 (전체 기준 22~33랩). 측정 지점/방식은 미확인, 분해능 1km/h
speed_laps = np.arange(22, 34)
speed = np.array([72, 72, 75, 74, 74, 76, 75, 74, 74, 74, 74, 74])

# 배터리 사양: 설계보고서 6.1.3 표 3
BATTERY_SPEC = {
    "nominal_voltage": 50.4,    # V
    "capacity_ah": 78.0,        # Ah
    "series": 14,               # 14S30P
    "parallel": 30,
    "v_min": 42.0,              # V (동작전압 하한)
    "v_max": 58.8,              # V
    "cont_discharge": 156.0,    # A (Conti. Discharge Current)
    "max_discharge": 390.0,     # A (Max. Discharge Current, <5C)
    "temp_discharge_max": 55.0  # degC (방전 시 동작 상한)
}

# FarDriver 앱에서 추출한 값 (앱 항목명·측정 시점 미확인).
# 컨트롤러가 읽은 값이라 팩 단자 값과 다를 수 있고, 컨트롤러 2대 중 한쪽 값일 수도 있음
MEASURED = {
    "v_no_load": 49.0,  # V
    "v_load": 42.0,     # V
    "current": 210.0,   # A  (배터리 전류인지 모터 상전류인지 미확인)
}

# FarDriver 앱에서 나온 값으로 추정되나 항목 성격 미확인 (팩 사양인지 컨트롤러 전류 제한 설정인지).
# 보고서 표 3의 팩 연속 방전전류 156A와 값이 다름
UNVERIFIED_CONT_CURRENT = 150.0  # A

# 설계보고서 5.1 모터 데이터시트 (QS165 V2)
MOTOR_PHASE_CURRENT_PEAK = 500.0  # A


# ==================================================
# 2. 분석 함수
# ==================================================

def find_normal_end(times, window, std_limit, start_idx):
    """표준편차가 처음으로 std_limit을 넘는 윈도우의 시작 인덱스를 반환.
    넘는 윈도우가 없으면 (len(times), False)."""
    for i in range(start_idx, len(times) - window + 1):
        if np.std(times[i:i + window], ddof=1) > std_limit:
            return i, True
    return len(times), False


def build_baseline(times, start_idx, end_idx):
    """정상 구간 후보의 통계. 데이터가 2개 미만이면 None."""
    data = times[start_idx:end_idx]
    if len(data) < 2:
        return None
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    robust_sigma = 1.4826 * mad
    return {
        "data": data,
        "n": len(data),
        "mean": mean,
        "std": std,
        "median": median,
        "ucl": mean + UCL_SIGMA * std,
        "robust_ucl": median + UCL_SIGMA * robust_sigma,
    }


def find_consecutive_exceed(times, from_idx, limit, count):
    """from_idx 이후 limit을 count번 연속 초과하는 첫 구간의 랩 번호(1-based) 목록."""
    for i in range(from_idx, len(times) - count + 1):
        if np.all(times[i:i + count] > limit):
            return [i + 1 + k for k in range(count)]
    return None


def trailing_moving_average(values, window):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def voltage_sag(v_no_load, v_load, current):
    """전압 강하(V), 강하율(%), 등가 저항(Ω)을 반환. 잘못된 입력은 ValueError."""
    if v_no_load <= 0 or current <= 0:
        raise ValueError("무부하 전압과 전류는 0보다 커야 합니다.")
    if v_load > v_no_load:
        raise ValueError("부하 전압이 무부하 전압보다 큽니다. 측정값을 확인하세요.")
    sag = v_no_load - v_load
    return sag, sag / v_no_load * 100, sag / current


def validate_data(times, s_laps, s_speed, measured, spec):
    """분석 전 입력 검증. 문제가 있으면 모든 항목을 모아 ValueError로 알린다."""
    errors = []
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        errors.append("랩타임 데이터가 비어 있습니다.")
    else:
        if not np.isfinite(times).all():
            errors.append("랩타임에 NaN 또는 inf가 있습니다.")
        elif (times <= 0).any():
            errors.append("랩타임에 0 이하의 값이 있습니다.")
    if len(s_laps) != len(s_speed):
        errors.append(f"스피드건 랩 수({len(s_laps)})와 속도 개수({len(s_speed)})가 다릅니다.")
    elif len(s_laps) > 0:
        if np.min(s_laps) < 1 or np.max(s_laps) > len(times):
            errors.append("스피드건 랩 번호가 전체 랩 범위를 벗어났습니다.")
        if (np.asarray(s_speed) <= 0).any():
            errors.append("스피드건 속도에 0 이하의 값이 있습니다.")
    if measured["current"] <= 0:
        errors.append("측정 전류는 0보다 커야 합니다.")
    if measured["v_load"] > measured["v_no_load"]:
        errors.append("부하 전압이 무부하 전압보다 큽니다.")
    if spec["v_min"] >= spec["v_max"]:
        errors.append("배터리 동작전압 하한이 상한보다 크거나 같습니다.")
    if spec["cont_discharge"] > spec["max_discharge"]:
        errors.append("연속 방전전류가 최대 방전전류보다 큽니다.")
    if errors:
        raise ValueError("입력 검증 실패:\n- " + "\n- ".join(errors))


def main():
    validate_data(lap_times, speed_laps, speed, MEASURED, BATTERY_SPEC)

    # ==================================================
    # 3. 기본 통계
    # ==================================================

    print("=" * 56)
    print("           전체 주행 데이터 분석")
    print("=" * 56)
    total_time_s = float(np.sum(lap_times))
    print(f"총 랩 수: {len(lap_times)}랩")
    print(f"총 주행 시간: {total_time_s / 60:.2f}분")
    print(f"평균 랩타임: {np.mean(lap_times):.2f}초")
    print(f"중앙값: {np.median(lap_times):.2f}초")
    print(f"표준편차: {np.std(lap_times, ddof=1):.2f}초")
    print(f"최단 랩타임: {np.min(lap_times):.2f}초 ({np.argmin(lap_times) + 1}랩)")
    print(f"최장 랩타임: {np.max(lap_times):.2f}초 ({np.argmax(lap_times) + 1}랩)")

    # ==================================================
    # 4. 정상 주행 구간 후보 + UCL
    # ==================================================

    normal_end_idx, detected = find_normal_end(lap_times, WINDOW, STD_LIMIT, START_IDX)
    baseline = build_baseline(lap_times, START_IDX, normal_end_idx)
    if baseline is None:
        raise ValueError("정상 구간 데이터가 부족합니다. WINDOW/STD_LIMIT 설정을 확인하세요.")

    print("\n===== 정상 주행 구간 후보 (설정값 기반) =====")
    print(f"탐색 기준: {WINDOW}랩 윈도우 표준편차 > {STD_LIMIT}초가 되기 직전까지")
    if not detected:
        print("[주의] 기준을 넘는 윈도우가 없어 전체 구간이 기준선에 포함됐습니다. "
              "이 경우 UCL은 의미가 약합니다.")
    print(f"구간: {START_IDX + 1}~{normal_end_idx}랩 ({baseline['n']}개)")
    print(f"평균: {baseline['mean']:.2f}초 / 중앙값: {baseline['median']:.2f}초 / "
          f"표준편차: {baseline['std']:.3f}초")
    print(f"UCL(평균+{UCL_SIGMA}σ): {baseline['ucl']:.2f}초")
    print(f"참고 강건 UCL(중앙값+{UCL_SIGMA}×1.4826×MAD): {baseline['robust_ucl']:.2f}초")
    print("※ UCL은 통계적 이상 징후 기준이며 차량의 물리적 안전 한계가 아닙니다.")
    print("※ 구간 끝을 '변동이 커지는 지점'으로 잡았기 때문에 기준선이 안정 쪽으로 치우칠 수 있습니다.")

    # ==================================================
    # 5. 이상 징후 탐지
    # ==================================================

    UCL = baseline["ucl"]
    normal_mean = baseline["mean"]
    normal_std = baseline["std"]

    # 5-1. UCL 연속 초과
    exceed_laps = find_consecutive_exceed(lap_times, normal_end_idx, UCL, CONSECUTIVE)
    robust_exceed_laps = find_consecutive_exceed(
        lap_times, normal_end_idx, baseline["robust_ucl"], CONSECUTIVE)

    print("\n===== UCL 연속 초과 (통계적 이상 징후) =====")
    flag_lap = None
    if exceed_laps is not None:
        flag_lap = exceed_laps[-1]
        margin = lap_times[exceed_laps[0] - 1] - UCL
        print(f"{CONSECUTIVE}연속 초과: {exceed_laps[0]}랩, {exceed_laps[1]}랩")
        print(f"첫 초과 랩의 UCL 대비 여유: {margin:+.2f}초")
        print(f"확인 랩: {flag_lap}랩 종료 시점 "
              f"(누적 {np.sum(lap_times[:flag_lap]) / 60:.2f}분)")
        if abs(margin) < 0.2:
            print("[주의] 초과 폭이 0.2초 미만이라 기준선 설정에 따라 확인 랩이 달라질 수 있습니다.")
    else:
        print(f"{CONSECUTIVE}연속 초과가 발견되지 않았습니다.")

    if robust_exceed_laps is not None:
        print(f"참고: 강건 UCL 기준 연속 초과는 {robust_exceed_laps[0]}랩, {robust_exceed_laps[1]}랩")
    else:
        print("참고: 강건 UCL 기준 연속 초과 없음")

    # 5-2. 직전 랩 대비 급증
    lap_differences = np.diff(lap_times)
    rapid_laps = [i + 2 for i, d in enumerate(lap_differences) if d >= RAPID_INCREASE_LIMIT]

    print("\n===== 직전 랩 대비 급격한 증가 =====")
    if rapid_laps:
        print(f"직전 랩보다 {RAPID_INCREASE_LIMIT}초 이상 증가한 랩:")
        for lap in rapid_laps:
            print(f"  {lap}랩: {lap_times[lap - 1]:.2f}초 ({lap_differences[lap - 2]:+.2f}초)")
        print("※ 증가 원인이 배터리, 모터, 운전자, 주행 환경 중 무엇인지는 이 데이터만으로 구분할 수 없습니다.")
    else:
        print("급격한 증가가 발견되지 않았습니다.")

    # 5-3. 이동평균 (출발 랩 제외, 각 값은 해당 랩을 끝으로 하는 직전 N랩 평균)
    moving_average = trailing_moving_average(lap_times[START_IDX:], MOVING_WINDOW)
    moving_laps = np.arange(START_IDX + MOVING_WINDOW, len(lap_times) + 1)
    trend_limit = normal_mean + TREND_SIGMA * normal_std
    above = moving_average > trend_limit

    first_above_lap = int(moving_laps[above][0]) if above.any() else None
    sustained_start_lap = None
    for i in range(len(above)):
        if above[i:].all():
            sustained_start_lap = int(moving_laps[i])
            break

    print("\n===== 지속적인 성능 저하 추세 =====")
    print(f"{MOVING_WINDOW}랩 이동평균 경고선(정상 평균+{TREND_SIGMA}σ): {trend_limit:.2f}초")
    print(f"이동평균이 처음 경고선을 넘은 랩: "
          f"{first_above_lap if first_above_lap else '없음'}")
    print(f"그 이후 계속 경고선 위에 머문 시작 랩: "
          f"{sustained_start_lap if sustained_start_lap else '없음'}")

    # ==================================================
    # 6. 기준 민감도 분석
    # ==================================================

    print("\n===== 정상 구간 기준 민감도 (WINDOW × STD_LIMIT) =====")
    print(f"{'window':>6} {'std상한':>7} {'정상구간':>10} {'n':>3} "
          f"{'평균':>7} {'UCL':>7} {'첫 연속초과':>12}")

    sens_flags = []
    for w in SENS_WINDOWS:
        for s in SENS_STD_LIMITS:
            end, det = find_normal_end(lap_times, w, s, START_IDX)
            base = build_baseline(lap_times, START_IDX, end)
            mark = "" if det else "*"
            if base is None or base["n"] < MIN_BASELINE_N:
                print(f"{w:>6} {s:>7.1f} {f'기준 부족(n<{MIN_BASELINE_N})':>10}")
                continue
            run = find_consecutive_exceed(lap_times, end, base["ucl"], CONSECUTIVE)
            run_txt = f"{run[0]}~{run[1]}랩" if run else "없음"
            if run:
                sens_flags.append(run[1])
            print(f"{w:>6} {s:>7.1f} {f'{START_IDX + 1}~{end}랩{mark}':>10} {base['n']:>3} "
                  f"{base['mean']:>7.2f} {base['ucl']:>7.2f} {run_txt:>12}")

    print("(* = 기준을 넘는 윈도우가 없어 전체 구간이 기준선이 된 경우)")
    if sens_flags:
        print(f"연속 초과 확인 랩 범위: {min(sens_flags)}~{max(sens_flags)}랩 "
              f"({len(sens_flags)}개 조합 중 검출)")
        print("→ 기준 설정에 따라 결과가 달라지므로 '몇 랩에서 멈췄어야 한다'의 근거로 쓰기 전에 "
              "다른 로그와 함께 검증이 필요합니다.")

    # ==================================================
    # 7. 스피드건 분석
    # ==================================================

    matched_times = lap_times[speed_laps - 1]
    if len(matched_times) != len(speed):
        raise ValueError("랩타임과 스피드건 데이터 개수가 다릅니다.")

    correlation = np.corrcoef(matched_times, speed)[0, 1] if np.std(speed) > 0 else float("nan")
    time_slope = np.polyfit(speed_laps, matched_times, 1)[0]
    speed_slope = np.polyfit(speed_laps, speed, 1)[0]

    head = 3
    time_change_pct = (np.mean(matched_times[-head:]) / np.mean(matched_times[:head]) - 1) * 100
    speed_change_pct = (np.mean(speed[-head:]) / np.mean(speed[:head]) - 1) * 100

    print(f"\n===== 스피드건 분석 ({speed_laps[0]}~{speed_laps[-1]}랩) =====")
    print(f"측정 데이터 개수: {len(speed)}개")
    print(f"평균 랩타임: {np.mean(matched_times):.2f}초 / 평균 속도: {np.mean(speed):.2f}km/h")
    print(f"랩타임 추세: {time_slope:+.3f}초/랩 / 속도 추세: {speed_slope:+.3f}km/h/랩")
    print(f"앞 {head}랩 대비 뒤 {head}랩: 랩타임 {time_change_pct:+.1f}%, 속도 {speed_change_pct:+.1f}%")
    print(f"랩타임-속도 상관계수: {correlation:.3f}")
    print("※ 이 구간에서 측정 지점 속도는 랩타임 증가를 따라 내려가지 않았습니다. "
          "측정 지점·방식과 12개 표본, 1km/h 분해능의 한계가 있어 원인 판단에는 쓸 수 없습니다.")

    # ==================================================
    # 8. 배터리 전기적 특성 (조건부 해석)
    # ==================================================

    spec = BATTERY_SPEC
    v0, v1, i_meas = MEASURED["v_no_load"], MEASURED["v_load"], MEASURED["current"]
    sag, sag_rate, resistance_ohm = voltage_sag(v0, v1, i_meas)
    cells = spec["series"]

    print("\n===== 배터리 분석 =====")
    print("[입력값 출처]")
    print(f"  무부하 {v0:.0f}V / 부하 {v1:.0f}V / 전류 {i_meas:.0f}A : FarDriver 앱 추출값 (항목명·측정 시점·위치 미확인)")
    print(f"  팩 사양(설계보고서 표 3): 공칭 {spec['nominal_voltage']}V, {spec['capacity_ah']}Ah, "
          f"{spec['series']}S{spec['parallel']}P")
    print(f"    연속 방전 {spec['cont_discharge']:.0f}A / 최대 방전 {spec['max_discharge']:.0f}A / "
          f"동작전압 {spec['v_min']}~{spec['v_max']}V / 방전 온도 상한 {spec['temp_discharge_max']:.0f}℃")
    print(f"  입력값 연속 방전전류 {UNVERIFIED_CONT_CURRENT:.0f}A : 출처 미확인 "
          f"(표 3 팩 연속 방전 {spec['cont_discharge']:.0f}A와 "
          f"{abs(spec['cont_discharge'] - UNVERIFIED_CONT_CURRENT):.0f}A 차이)")

    print("\n[전압]")
    print(f"전압 강하: {sag:.2f}V ({sag_rate:.2f}%)")
    print(f"셀당 전압: 무부하 {v0 / cells:.2f}V → 부하 {v1 / cells:.2f}V")
    if v1 <= spec["v_min"]:
        print(f"부하 전압 {v1:.0f}V는 팩 동작전압 하한 {spec['v_min']}V 이하입니다. "
              f"실제로 같은 시점의 팩 단자 측정값이었는지, 보호 동작과 겹쳤는지 확인이 필요합니다.")
    print(f"추정 등가 저항: {resistance_ohm * 1000:.1f}mΩ "
          f"(두 측정의 충전 상태·시점이 다르면 의미가 줄어드는 참고값)")

    print("\n[전류: 210A가 무엇이냐에 따라 비교 대상이 달라짐]")
    scenarios = [
        ("A. 210A = 팩(배터리 측) 전류", i_meas, [
            (f"팩 연속 방전 {spec['cont_discharge']:.0f}A (표 3)", spec["cont_discharge"]),
            (f"팩 최대 방전 {spec['max_discharge']:.0f}A (표 3)", spec["max_discharge"]),
            (f"입력값 {UNVERIFIED_CONT_CURRENT:.0f}A (출처 미확인)", UNVERIFIED_CONT_CURRENT),
        ]),
        ("B. 210A = 컨트롤러 1대 값, 2대가 같은 시점에 같은 전류를 쓴 경우 합산", i_meas * 2, [
            (f"팩 연속 방전 {spec['cont_discharge']:.0f}A (표 3)", spec["cont_discharge"]),
            (f"팩 최대 방전 {spec['max_discharge']:.0f}A (표 3)", spec["max_discharge"]),
        ]),
        ("C. 210A = 모터 상전류 (배터리 전류와 직접 비교 불가)", i_meas, [
            (f"모터 상전류 피크 {MOTOR_PHASE_CURRENT_PEAK:.0f}A (보고서 5.1 데이터시트)",
             MOTOR_PHASE_CURRENT_PEAK),
        ]),
    ]
    for title, value, refs in scenarios:
        print(f"  {title}: {value:.0f}A")
        for label, ref in refs:
            print(f"      vs {label}: {value / ref:.2f}배")

    print(f"\n210A의 C-rate(78Ah 기준): {i_meas / spec['capacity_ah']:.2f}C "
          f"(연속 {spec['cont_discharge'] / spec['capacity_ah']:.1f}C, "
          f"최대 {spec['max_discharge'] / spec['capacity_ah']:.1f}C), "
          f"셀당 {i_meas / spec['parallel']:.1f}A")

    print("\n[전력: 시나리오 A이고 42V·210A가 같은 시점의 팩 측정값일 때만 유효]")
    power_kw = v1 * i_meas / 1000
    nominal_energy_kwh = spec["nominal_voltage"] * spec["capacity_ah"] / 1000
    if_constant_kwh = power_kw * total_time_s / 3600
    print(f"조건부 계산 출력: {power_kw:.2f}kW")
    print(f"팩 공칭 에너지: {nominal_energy_kwh:.2f}kWh")
    print(f"이 출력이 {total_time_s / 60:.1f}분 내내 유지됐다면 {if_constant_kwh:.2f}kWh "
          f"(공칭의 {if_constant_kwh / nominal_energy_kwh:.2f}배)")
    print("→ 이 값은 주행 평균이 될 수 없고, 순간·피크 값으로만 해석할 수 있습니다.")
    print("→ 10kW 제한의 측정 방식(순간/평균, 측정 지점)은 규정집 기준으로 따로 확인해야 합니다.")

    print("\n[온도 로그가 있다면]")
    print(f"팩 방전 온도 상한은 {spec['temp_discharge_max']:.0f}℃(표 3)입니다. "
          f"랩별 온도 기록을 BATTERY_TEMP에 넣으면 랩타임과 함께 볼 수 있습니다.")

    # 선택 입력: 랩별 배터리 온도(℃). 길이 41의 배열 또는 None
    BATTERY_TEMP = None
    if BATTERY_TEMP is not None:
        BATTERY_TEMP = np.asarray(BATTERY_TEMP, dtype=float)
        if len(BATTERY_TEMP) != len(lap_times):
            raise ValueError("BATTERY_TEMP 길이가 랩 수와 다릅니다.")
        r = np.corrcoef(lap_times[START_IDX:], BATTERY_TEMP[START_IDX:])[0, 1]
        print(f"랩타임-배터리 온도 상관계수(1랩 제외): {r:.3f} "
              f"(상관은 원인을 의미하지 않음)")

    # ==================================================
    # 9. 그래프
    # ==================================================

    fig, (ax1, ax3) = plt.subplots(
        2, 1, figsize=(15, 11), gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(laps, lap_times, marker="o", label="Lap Time")
    ax1.axvspan(START_IDX + 1, normal_end_idx, alpha=0.15, color="green",
                label="Normal Section Candidate")
    ax1.axhline(normal_mean, linestyle="--", label="Normal Average")
    ax1.axhline(UCL, linestyle=":", label=f"{UCL_SIGMA} Sigma UCL")
    ax1.plot(moving_laps, moving_average, linestyle="-.", marker=".",
             label=f"{MOVING_WINDOW} Lap Moving Average (excl. lap 1)")

    for lap in rapid_laps:
        ax1.scatter(lap, lap_times[lap - 1], color="red", zorder=5)
    if rapid_laps:
        ax1.scatter([], [], color="red", label=f"+{RAPID_INCREASE_LIMIT:.0f}s or more vs previous lap")

    if flag_lap is not None:
        ax1.axvline(flag_lap, color="red", linestyle="--",
                    label=f"UCL exceeded {CONSECUTIVE} laps in a row (Lap {flag_lap})")

    ax1.set_title("Full Lap Time Analysis (statistical flags only, not a safety limit)")
    ax1.set_xlabel("Lap Number")
    ax1.set_ylabel("Lap Time (seconds)")
    ax1.set_xticks(np.arange(1, len(lap_times) + 1, 2))
    ax1.grid(True)
    ax1.legend()

    ax3.plot(speed_laps, speed, marker="s", linestyle="-.", label="Measured Speed")
    ax3.set_title(f"Speed Gun Data (Lap {speed_laps[0]}-{speed_laps[-1]}, 1 km/h resolution)")
    ax3.set_xlabel("Lap Number")
    ax3.set_ylabel("Speed (km/h)")
    ax3.set_xticks(speed_laps)
    ax3.grid(True)
    ax3.legend()

    plt.tight_layout()
    if SAVE_FIG_PATH:
        plt.savefig(SAVE_FIG_PATH, dpi=150)
    if SHOW_PLOT:
        plt.show()

    # ==================================================
    # 10. 최종 요약 및 한계
    # ==================================================

    print("\n" + "=" * 56)
    print("              최종 분석 요약")
    print("=" * 56)
    print(f"총 주행: {len(lap_times)}랩 / {total_time_s / 60:.1f}분")
    print(f"정상 구간 후보: {START_IDX + 1}~{normal_end_idx}랩 (설정값 기반)")
    if exceed_laps is not None:
        print(f"UCL {CONSECUTIVE}연속 초과: {exceed_laps}랩 (통계적 이상 징후)")
    else:
        print("UCL 연속 초과: 없음")
    print(f"급격한 증가 감지 랩: {rapid_laps}")
    print(f"이동평균 지속 초과 시작 랩: {sustained_start_lap if sustained_start_lap else '없음'}")
    print(f"스피드건 측정: {speed_laps[0]}~{speed_laps[-1]}랩")
    print("배터리 측정 조건: 미확인 / 규정 준수 여부: 추가 측정 자료 필요")

    LIMITATIONS = [
        f"정상 구간 탐색 기준({WINDOW}랩, {STD_LIMIT}초)은 설정값이며 실제 정상 상태를 보장하지 않음 "
        "(민감도 표 참고)",
        "UCL은 통계적 이상 징후 기준이며 차량의 물리적 안전 한계가 아님",
        "랩타임 급증의 원인이 배터리, 모터, 운전자, 주행 환경 중 무엇인지 구분할 수 없음",
        f"배터리 {power_kw:.2f}kW 계산은 {v1:.0f}V와 {i_meas:.0f}A가 같은 시점의 배터리 측 측정값일 때만 의미가 있음",
        f"연속 방전전류 {UNVERIFIED_CONT_CURRENT:.0f}A가 배터리 사양인지 컨트롤러 설정값인지 미확인 "
        f"(보고서 표 3의 팩 연속 방전전류는 {spec['cont_discharge']:.0f}A)",
    ]
    print("\n[반드시 알아둘 한계]")
    for n, text in enumerate(LIMITATIONS, 1):
        print(f"{n}. {text}")


if __name__ == "__main__":
    main()
