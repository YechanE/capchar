"""하드웨어 없이 정지 경로 전체를 눈으로 확인하는 데모.

가상 UR5 + 가상 센서 표면(강성 k) + 가상 RFT를 실제 드라이버·SafetyMonitor와 연결하고,
힘 제어 없이 일부러 계속 눌러 로봇이 서는지 본다.

    python -m tools.demo_mock                  # 과하중 → 정지 → 복구 → 후퇴
    python -m tools.demo_mock --fault unplug   # 누르는 중 RFT 케이블 분리 → 끊김 정지
    python -m tools.demo_mock --fault hang     # PC 프로그램 멈춤 → RTDE watchdog 정지
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from core.safety import SafetyLimits, SafetyMonitor
from drivers.rft_sensor import RFTSensor
from drivers.ur_robot import RobotCommandError, URRobot
from sim.contact import VirtualSurface
from sim.mock_rft import MockRFTSerial
from sim.mock_robot import MockURBackend

T0 = time.perf_counter()


def say(msg: str):
    print(f"{(time.perf_counter() - T0) * 1e3:8.1f} ms  {msg}")


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", choices=["none", "unplug", "hang"], default="none")
    ap.add_argument("--v", type=float, default=2.0, help="하강 속도 [mm/s]")
    ap.add_argument("--k", type=float, default=8.0, help="센서 강성 [N/mm]")
    ap.add_argument("--f-stop", type=float, default=3.0, help="정지 임계 [N]")
    args = ap.parse_args(argv)
    v = args.v / 1e3

    z_start = 0.002 if args.fault != "hang" else 0.010
    be = MockURBackend(start_pose=(0.40, 0.0, z_start, math.pi, 0.0, 0.0), unlock_delay_s=1.0)
    surface = VirtualSurface(point=(0.40, 0.0, 0.0), k_N_per_mm=args.k)
    dev = MockRFTSerial(arm=be.arm, surface=surface, noise_N=0.005)
    robot = URRobot("SIM", 500.0, backend=be, log=lambda m: say(f"[로봇] {m}"))
    robot.setup([0, 0, 0.115, 0, 0, 0], 0.35, [0, 0, 0.045])
    safety = SafetyMonitor(SafetyLimits(f_stop=args.f_stop), robot=robot, press_sign=-1.0,
                           log=lambda m: say(f"[안전] {m}"))
    peak = [0.0]

    def on_sample(t, ft, ov):
        safety.check(t, ft, ov)
        peak[0] = max(peak[0], -ft[2])

    sensor = RFTSensor("SIM", press_sign=-1.0, on_sample=on_sample, settle_s=0,
                       serial_factory=dev.factory(), log_callback=lambda m: say(f"[센서] {m}"))
    sensor.connect()
    sensor.start_streaming()
    sensor.wait_for_data()
    sensor.bias(True)
    time.sleep(0.05)
    safety.arm()
    safety.start_watchdog(lambda: sensor.last_rx)
    say(f"준비: 표면 위 {z_start * 1e3:.1f} mm, 하강 {args.v:.1f} mm/s, 강성 {args.k:.0f} N/mm, 정지 임계 {args.f_stop:.1f} N")
    robot.enable_watchdog(20.0)                    # 여기서부터 50 ms 안에 계속 kick해야 함

    contact_said = cut_done = False
    hang_at = None
    t_end = time.perf_counter() + 10.0
    while not safety.estop.is_set() and time.perf_counter() < t_end:
        t = robot.init_period()
        f = sensor.fz_press()
        if not contact_said and f > 0.1:
            say(f"접촉 (Fz {f:.2f} N, z {robot.tcp_pose()[2] * 1e3:+.3f} mm)")
            contact_said = True
        if args.fault == "unplug" and not cut_done and f > 0.5 * args.f_stop:
            dev.unplug(raise_error=False)
            cut_done = True
            say("RFT 케이블 분리 (고장 주입)")
        if args.fault == "hang" and hang_at is None and robot.tcp_pose()[2] < z_start - 0.002:
            hang_at = time.perf_counter()
            z_hang = robot.tcp_pose()[2]
            say("실행 스레드가 멈춤 (고장 주입): kick·명령을 보내지 않음")
            time.sleep(0.4)
            z_after = robot.tcp_pose()[2]
            ev = [e for e in be.arm.events if e[1] == "watchdog"]
            if ev:
                say(f"RTDE watchdog 작동: 멈춘 뒤 {(ev[0][0] - hang_at) * 1e3:.0f} ms에 제어 스크립트 정지")
            say(f"멈춘 400 ms 동안 이동 {abs(z_hang - z_after) * 1e3:.3f} mm "
                f"(watchdog이 없었다면 {v * 0.4 * 1e3:.1f} mm)")
            break
        try:
            robot.kick_watchdog()
            robot.speed_l([0, 0, -v, 0, 0, 0])
        except RobotCommandError:
            break
        robot.wait_period(t)

    if safety.last_trip:
        info = safety.last_trip
        say(f"정지 원인: {info.reason} [{info.source}]")
        t_trip = info.t
        while abs(robot.tcp_speed()[2]) > 1e-9 and time.perf_counter() - t_trip < 1.0:
            time.sleep(0.0005)
        say(f"로봇 속도 0까지 {(time.perf_counter() - t_trip) * 1e3:.1f} ms · 보호정지 {robot.is_protective_stopped()}")
        time.sleep(0.1)
        if args.fault == "none":
            pred = args.k * (args.v * 0.002 + args.v ** 2 / (2e3 * 5.0))
            say(f"센서가 본 정점 {peak[0]:.2f} N (임계 +{peak[0] - args.f_stop:.2f} N, "
                f"지연 2 ms 가정 계산값 +{pred:.2f} N)")
        say(f"실제 표면 힘 {surface.force_N(robot.tcp_pose()):.2f} N")
        say("복구 요청 (보호정지 해제는 정지 후 1 s 뒤에 받아 줌)")
        if args.fault == "unplug":
            say("가짜 센서를 다시 연결해야 하지만 이 데모는 여기서 끝냅니다.")
        else:
            robot.recover(timeout=5.0)
            safety.reset()
            p = robot.tcp_pose()
            p[2] += 0.002
            robot.move_l(p, v=0.005)
            robot.wait_until_reached(p, tick=robot.kick_watchdog, timeout=3.0)
            say(f"후퇴 완료: z {p[2] * 1e3:+.2f} mm, 표면 힘 {sensor.fz_press():.2f} N")

    safety.stop_watchdog()
    sensor.disconnect()
    be.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
