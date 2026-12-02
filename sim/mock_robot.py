"""UR 로봇 · ur_rtde 흉내 (URRobot과 상위 로직을 하드웨어 없이 개발·시험하기 위한 것).

정확한 동역학 모델이 아니다. 다음만 흉내 낸다.
- moveL (비동기 포함): 직선 이동, 가감속, 진행 상태(getAsyncOperationProgress)
- speedL / speedStop / stopL: 속도 명령과 감속 정지 (speedL은 새 명령이나 정지가 올 때까지 유지)
- triggerProtectiveStop, 대시보드 보호정지 해제 (정지 후 unlock_delay_s가 지나야 받아 줌), reuploadScript
- RTDE watchdog: setWatchdog 뒤 kick이 끊기면 제어 스크립트가 멈추고 로봇이 선다
- 안전 평면: TCP z가 safety_plane_z 아래로 내려가면 보호정지 (PolyScope 안전 평면 흉내)
- 하드웨어 비상정지 버튼: press_estop() / release_estop()
자세(rx, ry, rz)는 목표까지 단순 선형 보간한다.

    backend = MockURBackend(start_pose=(0.4, 0, 0.1, math.pi, 0, 0))
    robot = URRobot("SIM", 500, backend=backend)
    backend.arm.events   # 보호정지·watchdog 같은 일이 시각과 함께 기록됨
"""

from __future__ import annotations

import collections
import math
import threading
import time
from typing import List, Optional, Sequence, Tuple


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


class SimArm:
    def __init__(self, freq: float = 500.0,
                 start_pose: Sequence[float] = (0.40, 0.0, 0.20, math.pi, 0.0, 0.0),
                 workspace: Tuple[Tuple[float, float], ...] = ((-0.85, 0.85), (-0.85, 0.85), (-0.10, 0.95)),
                 safety_plane_z: Optional[float] = None,
                 unlock_delay_s: float = 5.0, max_speed: float = 1.0):
        self.dt = 1.0 / freq
        self.pose: List[float] = [float(x) for x in start_pose]
        self.vel: List[float] = [0.0, 0.0, 0.0]     # 직선 속도만 적분
        self.workspace = workspace
        self.safety_plane_z = safety_plane_z
        self.unlock_delay_s = unlock_delay_s
        self.max_speed = max_speed

        self.mode = "idle"                          # idle | move | speed | stopping
        self._target: Optional[List[float]] = None
        self._move_v, self._move_a = 0.0, 1.0
        self._speed_cmd = [0.0, 0.0, 0.0]
        self._speed_a = 0.5
        self._stop_a = 10.0

        self.tcp_offset = [0.0] * 6
        self.payload = (0.0, [0.0, 0.0, 0.0])
        self.script_running = True
        self.remote_control = True
        self.protective_stopped = False
        self._pstop_t = 0.0
        self.emergency_stopped = False
        self.watchdog_hz = 0.0
        self._last_kick = time.perf_counter()

        self.events: List[tuple] = []               # (perf_counter, 이름, 설명)
        self.lock = threading.RLock()
        self.t0 = time.perf_counter()
        self.t_state = 0.0                          # 지금 pose를 계산한 시각 (제어기 시계, t0 기준) — 실제 UR처럼
        self.history = collections.deque(maxlen=4000)   # (PC 시각, x, y, z): 가짜 센서가 "그 순간"의 위치를 쓰게
        self._alive = True
        self._thread = threading.Thread(target=self._run, name="sim-arm", daemon=True)
        self._thread.start()

    # ── 시뮬레이션 루프 ──────────────────────────────────────────
    def _run(self):
        last = time.perf_counter()
        while self._alive:
            time.sleep(self.dt)
            now = time.perf_counter()
            h = min(now - last, 0.02)
            last = now
            with self.lock:
                self._step(now, h)
                self.t_state = now - self.t0
                self.history.append((now, *self.pose[:3]))

    def _step(self, now: float, h: float):
        if self.watchdog_hz > 0 and self.script_running and now - self._last_kick > 1.0 / self.watchdog_hz:
            self.script_running = False
            self._event("watchdog", f"no kick for {(now - self._last_kick) * 1e3:.0f} ms → control script stopped")
            if self.mode in ("move", "speed"):
                self._begin_stop(10.0)
        if self.protective_stopped or self.emergency_stopped:
            self.vel = [0.0, 0.0, 0.0]
            self.mode = "idle"
            self._target = None
            return
        if not self.script_running and self.mode in ("move", "speed"):
            self._begin_stop(10.0)
        if self.mode == "move":
            self._step_move(h)
        elif self.mode == "speed":
            self._approach_vel(self._speed_cmd, self._speed_a, h)
            self._integrate(h)
        elif self.mode == "stopping":
            self._approach_vel([0.0, 0.0, 0.0], self._stop_a, h)
            self._integrate(h)
            if _norm(self.vel) < 1e-9:
                self.mode = "idle"
        if self.safety_plane_z is not None and self.pose[2] < self.safety_plane_z:
            self._protective_stop(f"Safety plane violated (z = {self.pose[2] * 1e3:.2f} mm < {self.safety_plane_z * 1e3:.2f} mm)")

    def _step_move(self, h: float):
        """위치는 가속 제한 직선, 자세는 회전벡터 성분 보간 (각속도 상한 = move 속도 값을 rad/s로).
        둘 중 느린 쪽에 맞춰 같이 끝난다. 실제 UR moveL이 순수 회전에서 속도를 어떻게 쓰는지는 확인 필요."""
        tgt = self._target
        d = [t - p for t, p in zip(tgt[:3], self.pose[:3])]
        dist = _norm(d)
        ang = _norm([t - p for t, p in zip(tgt[3:], self.pose[3:])])
        if dist < 1e-7 and ang < 1e-7:
            self._finish_move()
            return
        frac = 1.0
        if dist >= 1e-7:
            speed = min(self._move_v, _norm(self.vel) + self._move_a * h, math.sqrt(2.0 * self._move_a * dist))
            frac = speed * h / dist
        if ang >= 1e-7:
            frac = min(frac, self._move_v * h / ang)
        if frac >= 1.0:
            self._finish_move()
            return
        for i in range(6):
            self.pose[i] += (tgt[i] - self.pose[i]) * frac
        u = [x / dist for x in d] if dist >= 1e-7 else [0.0, 0.0, 0.0]
        self.vel = [x * frac * dist / h for x in u]

    def _finish_move(self):
        self.pose = list(self._target)
        self.vel = [0.0, 0.0, 0.0]
        self.mode = "idle"
        self._target = None

    def _approach_vel(self, target: Sequence[float], a: float, h: float):
        dv = [t - v for t, v in zip(target, self.vel)]
        n = _norm(dv)
        lim = a * h
        if n > lim:
            dv = [x * lim / n for x in dv]
        self.vel = [v + x for v, x in zip(self.vel, dv)]

    def _integrate(self, h: float):
        for i in range(3):
            self.pose[i] += self.vel[i] * h

    def _begin_stop(self, a: float):
        self._stop_a = a
        self._target = None
        self.mode = "stopping"

    def _event(self, name: str, detail: str = ""):
        self.events.append((time.perf_counter(), name, detail))

    def _protective_stop(self, why: str):
        if self.protective_stopped:
            return
        self.protective_stopped = True
        self._pstop_t = time.perf_counter()
        self.script_running = False
        self.vel = [0.0, 0.0, 0.0]
        self.mode = "idle"
        self._target = None
        self._event("protective_stop", why)

    # ── 컨트롤러 명령 (가짜 ur_rtde 인터페이스가 부름) ───────────────
    def can_move(self) -> bool:
        return self.script_running and not self.protective_stopped and not self.emergency_stopped

    def within_limits(self, pose: Sequence[float]) -> bool:
        for (lo, hi), v in zip(self.workspace, pose[:3]):
            if not lo <= v <= hi:
                return False
        return self.safety_plane_z is None or pose[2] >= self.safety_plane_z

    def cmd_move(self, pose: Sequence[float], v: float, a: float) -> bool:
        with self.lock:
            if not self.can_move() or not self.within_limits(pose):
                return False
            self._target = [float(x) for x in pose]
            # 같은 자세의 두 회전벡터 표현(θ·a, (θ−2π)·a) 중 지금 자세에 가까운 쪽으로: 성분 보간이 먼 길로 돌지 않게
            from core.frames import closest_rotvec
            self._target[3:] = [float(x) for x in closest_rotvec(self._target[3:], self.pose[3:])]
            self._move_v, self._move_a = min(v, self.max_speed), a
            self.mode = "move"
            return True

    def cmd_speed(self, xd: Sequence[float], a: float) -> bool:
        with self.lock:
            if not self.can_move():
                return False
            self._speed_cmd = [float(x) for x in xd[:3]]
            self._speed_a = a
            self.mode = "speed"
            return True

    def cmd_stop(self, a: float):
        with self.lock:
            if self.mode in ("move", "speed"):
                self._begin_stop(a)

    def protective_stop(self, why: str):
        with self.lock:
            self._protective_stop(why)

    def unlock_protective_stop(self):
        with self.lock:
            if not self.protective_stopped:
                return
            if self.emergency_stopped:
                raise RuntimeError("Emergency stop is pressed")
            wait = self.unlock_delay_s - (time.perf_counter() - self._pstop_t)
            if wait > 0:
                raise RuntimeError(f"Protective stop can be released {self.unlock_delay_s:.1f} s after stopping ({wait:.1f} s left)")
            self.protective_stopped = False
            self._event("unlock")

    def reupload(self) -> bool:
        with self.lock:
            if self.protective_stopped or self.emergency_stopped:
                return False
            self.script_running = True
            self._last_kick = time.perf_counter()
            self._event("reupload")
            return True

    def set_watchdog(self, hz: float) -> bool:
        with self.lock:
            self.watchdog_hz = hz
            self._last_kick = time.perf_counter()
            return self.script_running

    def kick(self) -> bool:
        with self.lock:
            if not self.script_running:
                return False
            self._last_kick = time.perf_counter()
            return True

    def stop_script(self):
        with self.lock:
            self.script_running = False
            self._event("stop_script")

    def press_estop(self):
        """하드웨어 비상정지 버튼."""
        with self.lock:
            self.emergency_stopped = True
            self.script_running = False
            self.vel = [0.0, 0.0, 0.0]
            self.mode = "idle"
            self._target = None
            self._event("emergency_stop", "button")

    def release_estop(self):
        with self.lock:
            self.emergency_stopped = False
            self._event("estop_release")

    def progress(self) -> int:
        return 0 if self.mode == "move" else -1

    def pose_at(self, t: float) -> List[float]:
        """PC 시각 t의 TCP 위치 [x, y, z]: 기록 사이는 선형 보간, 마지막 기록 뒤는 지금 속도로 연장.
        가짜 RFT·Cap이 샘플 시각의 실제 위치로 힘을 계산하는 데 쓴다 (실제 센서가 자기 시계로 재는 것처럼)."""
        with self.lock:
            h = self.history
            if not h:
                return list(self.pose[:3])
            if t >= h[-1][0]:
                dt = min(t - h[-1][0], 0.01)
                return [h[-1][1 + i] + self.vel[i] * dt for i in range(3)]
            if t <= h[0][0]:
                return list(h[0][1:])
            lo, hi = 0, len(h) - 1                  # 뒤쪽에서 이분 탐색 (보통 마지막 몇 개 안)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if h[mid][0] <= t:
                    lo = mid
                else:
                    hi = mid
            a, b = h[lo], h[hi]
            w = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
            return [a[1 + i] + w * (b[1 + i] - a[1 + i]) for i in range(3)]

    def snapshot(self):
        with self.lock:
            return list(self.pose), list(self.vel)

    def close(self):
        self._alive = False
        self._thread.join(timeout=1.0)


class MockRTDEControl:
    def __init__(self, arm: SimArm, hostname: str, frequency: float = -1.0):
        self.arm = arm
        self._connected = True
        self.dt = 1.0 / frequency if frequency and frequency > 0 else arm.dt

    def setTcp(self, tcp):
        if not self.arm.can_move():
            return False
        self.arm.tcp_offset = list(tcp)
        return True

    def setPayload(self, mass, cog):
        if not self.arm.can_move():
            return False
        self.arm.payload = (mass, list(cog))
        return True

    def setWatchdog(self, min_frequency=10.0):
        return self.arm.set_watchdog(min_frequency)

    def kickWatchdog(self):
        return self.arm.kick()

    def isPoseWithinSafetyLimits(self, pose):
        return self.arm.within_limits(pose)

    def moveL(self, pose, speed=0.25, acceleration=1.2, asynchronous=False):
        ok = self.arm.cmd_move(pose, speed, acceleration)
        if ok and not asynchronous:
            while self.arm.mode == "move":
                time.sleep(0.001)
        return ok

    def getAsyncOperationProgress(self):
        return self.arm.progress()

    def speedL(self, xd, acceleration=0.25, time=0.0):
        return self.arm.cmd_speed(xd, acceleration)

    def speedStop(self, a=10.0):
        self.arm.cmd_stop(a)
        return True

    def stopL(self, a=10.0, asynchronous=False):
        self.arm.cmd_stop(a)
        if not asynchronous:
            t_end = time.perf_counter() + 2.0
            while self.arm.mode == "stopping" and time.perf_counter() < t_end:
                time.sleep(0.001)

    def triggerProtectiveStop(self):
        self.arm.protective_stop("triggerProtectiveStop")
        return True

    def reuploadScript(self):
        return self.arm.reupload()

    def initPeriod(self):
        return time.perf_counter()

    def waitPeriod(self, t_start):
        target = t_start + self.dt
        while True:
            remaining = target - time.perf_counter()
            if remaining <= 0:
                return
            if remaining > 0.0015:
                time.sleep(remaining - 0.001)

    def isProgramRunning(self):
        return self._connected and self.arm.script_running

    def isConnected(self):
        return self._connected

    def reconnect(self):
        if not self.arm.remote_control:
            return False
        self._connected = True
        return True

    def stopScript(self):
        self.arm.stop_script()

    def disconnect(self):
        self._connected = False
        self.arm.stop_script()


class MockRTDEReceive:
    def __init__(self, arm: SimArm, hostname: str, frequency: float = -1.0):
        self.arm = arm
        self._connected = True

    def isConnected(self):
        return self._connected

    def reconnect(self):
        self._connected = True
        return True

    def getActualTCPPose(self):
        return self.arm.snapshot()[0]

    def getActualTCPSpeed(self):
        return self.arm.snapshot()[1] + [0.0, 0.0, 0.0]

    def getActualTCPForce(self):
        return [0.0] * 6

    def getTimestamp(self):
        return self.arm.t_state                     # 실제 ur_rtde처럼 "그 상태를 잰 시각" (읽은 시각이 아님)

    def isProtectiveStopped(self):
        return self.arm.protective_stopped

    def isEmergencyStopped(self):
        return self.arm.emergency_stopped

    def disconnect(self):
        self._connected = False


class MockDashboard:
    def __init__(self, arm: SimArm, hostname: str):
        self.arm = arm
        self._connected = False

    def connect(self, timeout_ms=2000):
        self._connected = True

    def isConnected(self):
        return self._connected

    def isInRemoteControl(self):
        return self.arm.remote_control

    def closeSafetyPopup(self):
        pass

    def unlockProtectiveStop(self):
        self.arm.unlock_protective_stop()

    def disconnect(self):
        self._connected = False


class MockURBackend:
    """URRobot(backend=...)에 넣는 가짜 ur_rtde. 세 인터페이스가 같은 SimArm을 공유한다."""

    def __init__(self, arm: Optional[SimArm] = None, **arm_kwargs):
        self.arm = arm or SimArm(**arm_kwargs)

    def RTDEControlInterface(self, hostname, frequency=-1.0):
        return MockRTDEControl(self.arm, hostname, frequency)

    def RTDEReceiveInterface(self, hostname, frequency=-1.0):
        return MockRTDEReceive(self.arm, hostname, frequency)

    def DashboardClient(self, hostname):
        return MockDashboard(self.arm, hostname)

    def close(self):
        self.arm.close()
