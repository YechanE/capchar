"""가짜 장치로 16탁셀 측정 전체를 처음부터 끝까지 돌린다.

티칭(3점 자동 프로빙) → 센서 좌표계 → 경로(지그재그) → 탁셀마다 힘 계단 측정 → 기록 → 요약

    python -m tools.run_mock_scenario                  # 빠른 설정, 약 1분 30초
    python -m tools.run_mock_scenario --estop-at 7     # 7번째 탁셀 유지 중 충돌 주입 → 정지 → 복구 → 이어서 측정
    python -m tools.run_mock_scenario --real-timing    # 실제 기본값 (유지 3 s, 램프 1 N/s), 약 5분
    python -m tools.run_mock_scenario --updown --repeats 3 --hyst 0.2 --hold 1.0
        # 가압·제하 계단 0.5→1→2→1→0.5 N × 3회, 가상 히스테리시스 η = 0.2 → P7 분석(analysis.report)용, 약 9분

가상 센서는 일부러 위치·회전(2°)·기울기(0.3°, −0.2°)를 어긋나게 놓았다. 티칭이 이를 찾아내는지,
16개 탁셀의 접촉 높이가 고르게 나오는지, 측정한 감도가 가상 센서에 넣어 둔 값과 맞는지 출력한다.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import threading
import time

import numpy as np
import pandas as pd

from analysis.summarize import summarize
from core import frames
from core.experiment import DONE, ESTOP, MotionConfig, Protocol
from core.path_planner import order_preset, waypoints_from_order
from core.safety import SafetyLimits
from sim.contact import VirtualPad
from sim.rig import MockRig

ROOT = pathlib.Path(__file__).resolve().parents[1]
T0 = time.perf_counter()


def say(msg: str):
    print(f"[{time.perf_counter() - T0:6.1f} s] {msg}", flush=True)


def inject_collision(rig: MockRig, index: int, done: threading.Event):
    """index번째 웨이포인트의 유지 구간에서 압자에 5 N을 더한다 (충돌 흉내)."""
    while not done.is_set():
        cur = rig.exp.current
        if cur and cur[1] == index and rig.logger.state["phase"] == "HOLD":
            time.sleep(0.1)
            rig.rft.set_extra_force([0.0, 0.0, -5.0, 0.0, 0.0, 0.0])
            say(f"충돌 주입: 탁셀 {cur[2].id} 유지 중 +5 N")
            return
        time.sleep(0.005)


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--estop-at", type=int, default=0, help="이 순번(1부터)의 탁셀에서 충돌 주입")
    ap.add_argument("--real-timing", action="store_true", help="유지 3 s, 램프 1 N/s, 접근 1 mm/s")
    ap.add_argument("--order", default="snake", choices=["snake", "raster", "random"])
    ap.add_argument("--updown", action="store_true", help="힘 계단을 올렸다 내림: 0.5→1→2→1→0.5 N")
    ap.add_argument("--repeats", type=int, default=1, help="경로 전체 반복 횟수")
    ap.add_argument("--hyst", type=float, default=0.0, help="가상 Cap 히스테리시스 η (0 = 없음)")
    ap.add_argument("--hold", type=float, default=None, help="유지 시간 [s] (기본: 빠른 설정 0.6, --real-timing 3.0)")
    args = ap.parse_args(argv)

    if args.real_timing:
        motion = MotionConfig(kp=1.5e-3, v_force_max=0.003, v_teach_probe=0.001)
        protocol = Protocol(force_steps=(0.5, 1.0, 2.0), hold_s=3.0, ramp_Nps=1.0)
    else:
        motion = MotionConfig(z_safe=0.003, z_near=0.0006, v_probe=0.002, v_teach_probe=0.002,
                              kp=1.5e-3, v_force_max=0.003, bias_settle_s=0.3)
        protocol = Protocol(force_steps=(0.5, 1.0, 2.0), hold_s=0.6, ramp_Nps=4.0, release_hold_s=0.2)
    if args.updown:
        protocol.force_steps = (0.5, 1.0, 2.0, 1.0, 0.5)
    if args.hold:
        protocol.hold_s = args.hold
    protocol.repeats = args.repeats

    pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2, k_N_per_mm=8.0)
    rig = MockRig(ROOT / "runs", pad=pad, limits=SafetyLimits(f_stop=3.0), motion=motion, run_name="mock16",
                  cap_kwargs={"hysteresis": args.hyst},
                  extra_meta={"protocol": {k: list(v) if isinstance(v, tuple) else v
                                           for k, v in protocol.__dict__.items()}})
    rig.exp.on_progress = lambda k, n, c, wp: say(f"({k + 1:2d}/{n}) 탁셀 {wp.id:>2} 측정")
    result = None
    rig.start()
    say(f"기록 폴더: {rig.logger.dir}")
    try:
        # ── 1. 티칭 ──────────────────────────────────────────
        say("티칭: 탁셀 1·4·13 위 2 mm에서 자동 프로빙")
        approx = rig.approx_teach_poses(xy_err_m=0.0001, height_m=0.002, seed=3)
        teach = rig.exp.submit(lambda e: e.teach(approx, pitch_mm=6.0)).result(timeout=120)
        T, chk = teach.T, teach.check
        yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        normal_err = math.degrees(math.acos(min(1.0, float(T[:3, 2] @ pad.normal))))
        say(f"  기울기 {chk.tilt_deg:.3f}° (실제 {pad.tilt_deg:.3f}°) · 회전 {yaw:.3f}° (실제 {pad.yaw_deg:.3f}°) · "
            f"법선 오차 {normal_err:.3f}°")
        say(f"  피치 {chk.pitch_x_mm:.3f} / {chk.pitch_y_mm:.3f} mm · 축 사이 각 {chk.axis_angle_deg:.2f}° · "
            f"{'통과' if chk.ok else '경고: ' + '; '.join(chk.warnings)}")
        centers = frames.taxel_points(*teach.points)
        xy_err = max(np.linalg.norm((centers[t] - pad.center(t))[:2]) for t in centers) * 1e6
        say(f"  16개 중심 위치 오차 최대 {xy_err:.0f} µm (조그로 맞춘 수평 오차 ±100 µm에서 옴)")

        # ── 2. 측정 ──────────────────────────────────────────
        wps = waypoints_from_order(order_preset(args.order, seed=1), centers)
        say(f"측정 시작: {args.order} 순서 16점 × {protocol.repeats}회, 힘 {list(protocol.force_steps)} N, "
            f"유지 {protocol.hold_s} s")
        done_evt = threading.Event()
        if args.estop_at:
            threading.Thread(target=inject_collision, args=(rig, args.estop_at - 1, done_evt), daemon=True).start()
        result = rig.exp.submit(lambda e: e.run(wps, protocol)).result(timeout=1800)
        if result.status == ESTOP:
            say(f"비상정지: {result.message} · 끝낸 탁셀 {len(result.done)}개")
            time.sleep(0.3)
            rig.rft.set_extra_force([0.0] * 6)              # 원인 제거 (사람이 확인했다고 가정)
            say("복구: 보호정지 해제(정지 후 1 s 대기) → 2 mm 후퇴")
            rig.exp.submit(lambda e: e.recover_and_retract()).result(timeout=30)
            say("이어서 측정 (중단된 탁셀부터)")
            result = rig.exp.submit(lambda e: e.run(wps, protocol, resume=True)).result(timeout=1800)
        done_evt.set()
        say(f"측정 끝: {result.status} · {len(result.done)}/{len(wps) * protocol.repeats} · "
            f"이번 실행 {result.elapsed_s:.1f} s")
        if result.status != DONE:
            say(f"  메시지: {result.message}")
    finally:
        rig.close()

    # ── 3. 기록 확인과 요약 ─────────────────────────────────────
    run_dir = rig.logger.dir
    say("기록: " + ", ".join(f"{k}.csv {n:,}행" for k, n in rig.logger.rows.items()))
    ev = pd.read_csv(run_dir / "events.csv")
    h = [json.loads(n)["h_um"] for n in ev.loc[ev["event"] == "CONTACT", "note"]]
    if h:
        say(f"접촉 높이 (표면 기준, 16점): 평균 {np.mean(h):+.1f} µm · 범위 {min(h):+.1f} … {max(h):+.1f} µm")
    trips = ev[ev["event"] == "TRIP"]
    for _, r in trips.iterrows():
        say(f"정지 기록: {json.loads(r['note'])['reason']}")

    summary, sens = summarize(run_dir)
    if summary.empty:
        say("유지 구간 기록이 없어 요약을 건너뜀")
        return 1
    err = (summary["F_mean"] - summary["target_N"]).abs()
    say(f"유지 구간 힘: 목표 대비 평균 오차 {err.mean() * 1e3:.1f} mN · 최대 {err.max() * 1e3:.1f} mN")
    if len(sens):
        truth = rig.cap.sens
        sens["true_sens"] = [truth[t - 1] for t in sens["taxel"]]
        sens["err_%"] = (sens["sens_per_N"] / sens["true_sens"] - 1) * 100
        piv = summary.pivot_table(index="taxel", columns="target_N", values="dC_rel") * 100
        piv.columns = [f"ΔC/C0 @{c:g}N [%]" for c in piv.columns]
        table = piv.join(sens.set_index("taxel")[["sens_per_N", "true_sens", "err_%", "r2", "crosstalk_max"]])
        print()
        print(table.round(4).to_string())
        print()
        say(f"감도 오차: 평균 {sens['err_%'].abs().mean():.2f}% · 최대 {sens['err_%'].abs().max():.2f}% · "
            f"크로스토크 최대 {sens['crosstalk_max'].max() * 100:.1f}%")
    say(f"요약 파일: {run_dir / 'summary.csv'}, {run_dir / 'sensitivity.csv'}")
    return 0 if result is not None and result.status == DONE else 1


if __name__ == "__main__":
    raise SystemExit(main())
