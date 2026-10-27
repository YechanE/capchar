"""측정 실행 (계획서 §6, §7).

실행 스레드(②) 하나가 작업 큐에서 일을 받아 처리한다. 로봇에 명령을 보내는 곳은 여기뿐이다.
작업이 없을 때도 RTDE watchdog을 kick하므로 watchdog을 켜 둔 채로 대기할 수 있다.

    exp = Experiment(robot, sensor, safety, logger, MotionConfig())
    exp.start_worker()
    teach = exp.submit(lambda e: e.teach([pose1, pose4, pose13], pitch_mm=6.0)).result()
    result = exp.submit(lambda e: e.run(waypoints, Protocol())).result()

탁셀 하나: 이동 → 바이어스 → 하강·접촉 → (가압 → 유지) × 힘 단계 → 제하 → 복귀
접촉 탐색을 끄면 (Protocol.contact_search=False): 이동 → 바이어스 → 하강 → 정해진 깊이까지 → 유지 → 올라옴 → 복귀
매 제어 주기 _tick()에서 E-STOP을 확인하고 watchdog을 kick한다.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Sequence, Set, Tuple

import numpy as np

from core import frames
from core.path_planner import Waypoint
from drivers.ur_robot import RobotStoppedError, rot_angle

IDLE, TEACHING, RUNNING, PAUSED, ESTOP, DONE, ABORTED, ERROR = (
    "IDLE", "TEACHING", "RUNNING", "PAUSED", "ESTOP", "DONE", "ABORTED", "ERROR")


class EStop(Exception):
    """E-STOP 이벤트가 켜짐. 로봇은 이미 안전 스레드가 세웠다."""


class Aborted(Exception):
    pass


class ContactNotFound(RuntimeError):
    pass


@dataclass
class MotionConfig:
    z_safe: float = 0.005          # 탁셀 위 대기 높이 [m]
    z_near: float = 0.001          # 빠른 하강이 끝나는 높이 [m]
    v_travel: float = 0.05         # 공중 이동 [m/s]
    v_near: float = 0.01           # 빠른 하강·복귀 [m/s]
    v_probe: float = 0.001         # 접촉 탐색 [m/s]
    v_teach_probe: float = 0.0005  # 티칭 프로빙 [m/s]
    f_contact: float = 0.3         # 접촉 판정 [N]. 실제 RFT 잡음 σ 0.15 N, 최대 0.4 N (2026-10-26 실측)
    contact_hold_s: float = 0.03   # f_contact를 이 시간 동안 계속 넘어야 접촉 (잡음은 0.3 N 위에 최대 15 ms)
    max_probe_travel: Optional[float] = None   # 접촉을 찾으며 내려갈 최대 거리 [m]. None = 제한 없음 (닿을 때까지)
    max_teach_travel: Optional[float] = None   # 티칭 프로빙도 같음. 닿으면 접촉 판정 · 힘 한계가 멈춘다
    kp: float = 4e-4               # 힘 제어 비례 이득 [m/s per N]
    v_force_max: float = 0.002     # 힘 제어 중 속도 상한 [m/s]
    bias_settle_s: float = 0.3


@dataclass
class Protocol:
    force_steps: Sequence[float] = (0.5, 1.0, 2.0, 3.0)
    hold_s: float = 3.0
    ramp_Nps: float = 1.0
    release_hold_s: float = 0.3
    repeats: int = 1
    contact_search: bool = True    # False: 접촉을 찾지 않고 티칭한 표면에서 press_depth 아래까지 곧장 눌러 hold_s 동안 머문다
    press_depth: float = 0.0003    # [m]. contact_search=False일 때만. 힘 단계 · 램프는 쓰지 않는다


@dataclass
class TeachResult:
    T: np.ndarray
    points: List[np.ndarray]
    check: frames.TeachCheck


@dataclass
class RunResult:
    status: str
    done: List[Tuple[int, int]] = field(default_factory=list)   # (회차, 경로 순번)
    message: str = ""
    elapsed_s: float = 0.0


class Experiment:
    def __init__(self, robot, sensor, safety, log, motion: Optional[MotionConfig] = None):
        self.robot, self.sensor, self.safety, self.log = robot, sensor, safety, log
        self.motion = motion or MotionConfig()
        self.T: Optional[np.ndarray] = None
        self.rotvec: Optional[np.ndarray] = None
        self.n_press = np.array([0.0, 0.0, -1.0])     # 좌표계를 만들기 전에는 베이스 −Z
        self.p_contact: Optional[np.ndarray] = None
        self.state = IDLE
        self.current: Optional[Tuple[int, int, Waypoint]] = None
        self.done: Set[Tuple[int, int]] = set()
        self.on_state: Optional[Callable[[str], None]] = None
        self.on_progress: Optional[Callable[[int, int, int, Waypoint], None]] = None
        self._pause = threading.Event()
        self._abort = threading.Event()
        self._jobs: "queue.Queue" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._alive = False
        self.busy = False                             # 실행 스레드가 작업을 하는 중

    # ── 실행 스레드 ──────────────────────────────────────────────
    def start_worker(self):
        self._alive = True
        self._worker = threading.Thread(target=self._work, name="experiment", daemon=True)
        self._worker.start()

    def stop_worker(self, timeout: float = 5.0):
        """실행 스레드를 끝낸다. 프로그램을 닫을 때 RFT를 끊기 전에 부른다: 끊긴 뒤에는 힘 제어가 멈춘 값으로
        계속 누르므로 작업 중이면 로봇부터 세운다. 일시정지(z_safe 공중)면 측정만 중단하고, 아니면 E-STOP."""
        self._alive = False
        if self.busy:
            if self.state == PAUSED:
                self.request_abort()
            else:
                self.safety.trip("Program closed during a job", "user")
        if self._worker:
            self._worker.join(timeout)
            if self._worker.is_alive():               # 제때 안 끝나면 (일시정지가 막 풀린 경우 등) 세운다
                self.safety.trip("Program closed during a job", "user")
                self._worker.join(2.0)

    def submit(self, fn: Callable[["Experiment"], object]) -> Future:
        """실행 스레드에 작업을 넘긴다. GUI는 로봇 메서드를 직접 부르지 말고 이걸 쓴다."""
        fut: Future = Future()
        self._jobs.put((fn, fut))
        return fut

    def _work(self):
        while self._alive:
            try:
                fn, fut = self._jobs.get(timeout=0.01)
            except queue.Empty:
                try:
                    self.robot.kick_watchdog()      # 대기 중에도 "PC 살아 있음"을 알린다
                except Exception:
                    pass
                continue
            if not fut.set_running_or_notify_cancel():
                continue
            self.busy = True
            try:
                if not self.safety.estop.is_set():    # 멈춘 제어 스크립트는 다시 올린다 (E-STOP 뒤는 Recover가 함)
                    if self.robot.ensure_running():
                        self.log.event("SCRIPT_REUPLOADED")
                fut.set_result(fn(self))
            except BaseException as e:
                self.log.event("ERROR", note=repr(e))
                fut.set_exception(e)
            finally:
                self.busy = False

    def _set_state(self, s: str):
        self.state = s
        if self.on_state:
            try:
                self.on_state(s)
            except Exception:
                pass

    # ── GUI에서 부르는 제어 (어느 스레드에서든) ─────────────────────
    def request_pause(self):
        """현재 탁셀을 끝내고 z_safe에서 멈춘다."""
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def request_abort(self):
        """현재 탁셀을 끝내고 측정을 끝낸다 (비상정지가 아님)."""
        self._abort.set()
        self._pause.clear()

    # ── 공통 동작 ─────────────────────────────────────────────────
    def _tick(self):
        if self.safety.estop.is_set():
            raise EStop(self.safety.last_reason)
        if not self.robot.kick_watchdog():
            raise RobotStoppedError("Robot control script is not running (watchdog kick refused)")

    def _wait(self, s: float):
        t_end = time.perf_counter() + s
        while time.perf_counter() < t_end:
            self._tick()
            time.sleep(0.005)

    def _rezero(self):
        """끔 → 켬 바이어스. 기다리는 동안에도 _tick(). 로봇이 서 있을 때만 부른다.
        끈 동안은 원래 값(툴 무게 · 장착 예압)이 나오므로 안전 감시의 힘 판단을 쉰다 (safety.zeroing).
        도중에 E-STOP이 나도 바이어스는 다시 켠다 (꺼진 채 두면 복구 뒤 원래 값으로 또 정지)."""
        with self.safety.zeroing():
            self.sensor.bias(False)
            try:
                self._wait(0.05)
            finally:
                self.sensor.bias(True)
            self._wait(0.1)

    def _move(self, pose, v: float):
        start = self.robot.tcp_pose()
        dist = math.dist(start[:3], pose[:3])
        ang = rot_angle(start, pose)                 # 자세만 바뀌는 이동도 기다릴 시간을 준다
        self.robot.move_l(pose, v)
        self.robot.wait_until_reached(pose, tick=self._tick, timeout=2.0 + 2.0 * (dist + ang) / v)

    def _safe_speed_stop(self):
        if not self.safety.estop.is_set():
            try:
                self.robot.speed_stop(2.0)
            except Exception:
                pass

    def _pose_at(self, p, h: float):
        return frames.tool_pose(self.T, p, h, self.rotvec)

    def _descend_until_contact(self, v: float, f_contact: float, max_travel: Optional[float]) -> List[float]:
        start = np.array(self.robot.tcp_pose()[:3])
        hold = self.motion.contact_hold_s
        since, first = None, None                    # 힘이 f_contact를 넘기 시작한 시각 · 그때 자세
        try:
            while True:
                t0 = self.robot.init_period()
                self._tick()
                if self.sensor.fz_press() > f_contact:
                    if since is None:
                        since, first = time.perf_counter(), self.robot.tcp_pose()
                    if time.perf_counter() - since >= hold:
                        break                        # 잡음 한 번이 아니라 계속 눌림 → 접촉
                else:
                    since = None
                travelled = np.linalg.norm(np.array(self.robot.tcp_pose()[:3]) - start)
                if max_travel is not None and travelled > max_travel:
                    raise ContactNotFound(f"No contact after {max_travel * 1e3:.1f} mm of travel: check the sensor frame and sensor position")
                self.robot.speed_l([*(v * self.n_press), 0.0, 0.0, 0.0])
                self.robot.wait_period(t0)
        finally:
            self._safe_speed_stop()
        self._wait(0.02)                             # 감속이 끝날 때까지
        return first                                 # 계속 눌리기 시작한 자세

    def _force_track(self, f_target: float, ramp: float, hold_s: float):
        """RFT의 누르는 힘을 피드백으로 법선 방향 속도를 조절한다 (P 제어).
        기준값을 ramp [N/s]로 목표까지 옮긴 뒤 hold_s 동안 유지한다."""
        m = self.motion
        f_ref = self.sensor.fz_press()
        t_prev = time.perf_counter()
        t_end = None
        while t_end is None or time.perf_counter() < t_end:
            t0 = self.robot.init_period()
            self._tick()
            now = time.perf_counter()
            step = ramp * min(now - t_prev, 5 * self.robot.dt)
            t_prev = now
            d = f_target - f_ref
            f_ref = f_target if abs(d) <= step else f_ref + math.copysign(step, d)
            if t_end is None and f_ref == f_target:
                t_end = now + hold_s
            vz = float(np.clip(m.kp * (f_ref - self.sensor.fz_press()), -m.v_force_max, m.v_force_max))
            self.robot.speed_l([*(vz * self.n_press), 0.0, 0.0, 0.0])
            if self.p_contact is not None:           # 힘 값과 별개로 깊이도 제한
                depth = float((np.array(self.robot.tcp_pose()[:3]) - self.p_contact) @ self.n_press)
                self.safety.check_depth(depth)
            self.robot.wait_period(t0)

    # ── 좌표계 ───────────────────────────────────────────────────
    def set_frame(self, T: np.ndarray):
        self.T = np.asarray(T, float)
        self.n_press = -self.T[:3, 2]                # 누르는 방향 = −법선
        self.rotvec = frames.tool_rotvec(self.T, ref=self.robot.tcp_pose()[3:])
        if hasattr(self.log, "set_frame"):
            self.log.set_frame(self.T)               # robot.csv에 센서 좌표(su, sv, sh)와 기울기도 남긴다

    def probe_point(self, approx_pose: Sequence[float]) -> np.ndarray:
        """대략 맞춘 위치에서 베이스 −Z로 천천히 내려가 접촉한 TCP 위치를 잰다."""
        m = self.motion
        saved = self.n_press
        self.n_press = np.array([0.0, 0.0, -1.0])
        try:
            self._move(list(approx_pose), v=m.v_near)
            self._wait(m.bias_settle_s)
            self._rezero()
            pose = self._descend_until_contact(m.v_teach_probe, m.f_contact, m.max_teach_travel)
            self._move(list(approx_pose), v=m.v_near)
            return np.array(pose[:3])
        finally:
            self.n_press = saved

    def teach(self, approx_poses: Sequence[Sequence[float]], pitch_mm: float, n: int = 4) -> TeachResult:
        """탁셀 1, n, n(n−1)+1 위에 대략 맞춘 세 자세를 받아 자동 프로빙 → 좌표계."""
        def probe():
            return [self._probe_taxel(k, pose) for k, pose in zip((1, n, n * (n - 1) + 1), approx_poses)]
        return self._teach(probe, pitch_mm, n, mode="three_point")

    def teach_one(self, approx_pose: Sequence[float], pitch_mm: float, n: int = 4, row_dir: str = "+X",
                  flip_cols: bool = False) -> TeachResult:
        """탁셀 1 위 한 점만 프로빙하고 나머지 탁셀은 피치와 방향으로 놓는다.
        센서가 로봇 바닥(베이스 XY 평면)과 평행하다고 본다. 기울어져 있어도 탁셀마다 접촉을 찾아 내려가므로
        높이는 맞지만, 표면에 수직인 자세는 베이스 연직이 된다. 행 방향은 frames.level_grid_axes."""
        ex, ey = frames.level_grid_axes(row_dir, flip_cols, approx_pose[3:6])
        span = (n - 1) * pitch_mm * 1e-3

        def probe():
            p1 = self._probe_taxel(1, approx_pose)
            return [p1, p1 + span * ex, p1 + span * ey]
        return self._teach(probe, pitch_mm, n, mode=f"one_point row {row_dir}{' flipped' if flip_cols else ''}")

    def _probe_taxel(self, k: int, pose) -> np.ndarray:
        self.log.phase("TEACH_PROBE", k)
        p = self.probe_point(pose)
        self.log.event("TEACH_POINT", k, x=p[0], y=p[1], z=p[2])
        return p

    def _teach(self, probe: Callable[[], List[np.ndarray]], pitch_mm: float, n: int, mode: str) -> TeachResult:
        self._set_state(TEACHING)
        self.safety.arm()
        try:
            pts = probe()
            T = frames.sensor_frame(*pts)
            chk = frames.check_teach(*pts, pitch_mm=pitch_mm, n=n)
            self.set_frame(T)
            self.log.update_meta(frame_T=T.tolist(), teach_points=[p.tolist() for p in pts],
                                 teach_check=asdict(chk), teach_mode=mode)
            self.log.event("TEACH_DONE", note=f"tilt {chk.tilt_deg:.3f}°, pitch {chk.pitch_x_mm:.3f}/{chk.pitch_y_mm:.3f} mm")
            self._set_state(IDLE)
            return TeachResult(T, pts, chk)
        except EStop:
            self._set_state(ESTOP)
            raise
        except Exception:
            self._safe_speed_stop()
            self._set_state(ERROR)
            raise
        finally:
            self.log.phase("IDLE")
            self.safety.disarm()

    # ── 측정 ─────────────────────────────────────────────────────
    def check_reachable(self, waypoints: Sequence[Waypoint], pr: Optional[Protocol] = None) -> List[Waypoint]:
        """z_safe와 z_near 자세(접촉 탐색을 끈 측정이면 누르는 깊이도)가 안전 한계 안인지 미리 본다.
        안 되는 점 목록을 돌려준다."""
        m = self.motion
        heights = [m.z_safe, m.z_near]
        if pr is not None and not pr.contact_search:
            heights.append(-pr.press_depth)
        bad = []
        for wp in waypoints:
            self.robot.kick_watchdog()               # 검사 한 번이 통신 왕복이라 사이사이 kick
            if not all(self.robot.check_pose(self._pose_at(wp.p, h)) for h in heights):
                bad.append(wp)
        return bad

    def check_protocol(self, pr: Protocol):
        """접촉 탐색을 끈 측정은 힘 제어가 없으므로 깊이를 압입 깊이 한계(d_max) 안으로만 받는다."""
        if pr.contact_search:
            return
        if pr.press_depth < 0:
            raise ValueError("Press depth must be 0 mm or more")
        d_max = self.safety.lim.d_max
        if pr.press_depth > d_max + 1e-9:
            raise ValueError(f"Press depth {pr.press_depth * 1e3:.2f} mm is deeper than the indentation depth limit "
                             f"{d_max * 1e3:.2f} mm: raise the limit on the Safety tab first")

    def scan_boundary(self, step: float = 0.06, reach: float = 0.95, z_range=(-0.6, 1.1)) -> dict:
        """로봇 자체 안전 설정(안전 평면 · 툴 위치 제한)과 도달 범위가 허용하는 TCP 위치를 격자로 물어본다.
        로봇은 움직이지 않는다. 지금 툴 자세 그대로, 위에서 본 평면(z = 지금 높이)과 옆에서 본 평면(y = 지금 y).
        베이스(위)나 어깨(옆)에서 reach보다 먼 점은 묻지 않고 '안 됨'으로 둔다. 1 = 허용, 0 = 안 됨."""
        pose = self.robot.tcp_pose()
        x0, y0, z0 = pose[:3]
        xs = np.arange(-reach, reach + 1e-9, step)
        zs = np.arange(z_range[0], z_range[1] + 1e-9, step)
        shoulder = 0.16

        def ask(x, y, z):
            self.robot.kick_watchdog()              # 한 번이 통신 왕복이라 사이사이 kick
            return int(self.robot.check_pose([float(x), float(y), float(z), *pose[3:]]))

        top = [[ask(x, y, z0) if math.hypot(x, y) <= reach else 0 for y in xs] for x in xs]
        side = [[ask(x, y0, z) if math.hypot(x, z - shoulder) <= reach else 0 for z in zs] for x in xs]
        n = sum(math.hypot(x, y) <= reach for x in xs for y in xs) + sum(math.hypot(x, z - shoulder) <= reach for x in xs for z in zs)
        self.log.event("BOUNDARY_SCAN", note=f"{n} poses, step {step * 1e3:.0f} mm, z {z0 * 1e3:.0f} mm, y {y0 * 1e3:.0f} mm")
        return {"xs": xs.tolist(), "zs": zs.tolist(), "step": step, "z0": z0, "y0": y0, "top": top, "side": side,
                "reach": reach, "shoulder": shoulder}

    def measure(self, wp: Waypoint, pr: Protocol, cycle: int):
        m, log = self.motion, self.log
        log.phase("MOVE", wp.id, cycle)
        self._move(self._pose_at(wp.p, m.z_safe), v=m.v_travel)
        log.phase("BIAS", wp.id, cycle)
        self._wait(m.bias_settle_s)
        self._rezero()
        log.phase("DESCEND", wp.id, cycle)
        self._move(self._pose_at(wp.p, m.z_near), v=m.v_near)
        if pr.contact_search:
            self._press_force_steps(wp, pr, cycle)
        else:
            self._press_to_depth(wp, pr, cycle)
        log.phase("RETRACT", wp.id, cycle)
        self._move(self._pose_at(wp.p, m.z_safe), v=m.v_near)

    def _press_force_steps(self, wp: Waypoint, pr: Protocol, cycle: int):
        """접촉을 찾아 내려간 뒤 힘 단계마다 가압 → 유지, 끝나면 제하."""
        m, log = self.motion, self.log
        pose = self._descend_until_contact(m.v_probe, m.f_contact, m.max_probe_travel)
        self.p_contact = np.array(pose[:3])
        h = float((self.p_contact - wp.p) @ self.T[:3, 2])
        log.event("CONTACT", wp.id, cycle, h_um=round(h * 1e6, 1))
        try:
            for f in pr.force_steps:
                log.phase("PRESS", wp.id, cycle, f)
                self._force_track(f, pr.ramp_Nps, 0.0)
                log.phase("HOLD", wp.id, cycle, f)
                self._force_track(f, pr.ramp_Nps, pr.hold_s)
            log.phase("RELEASE", wp.id, cycle)
            self._force_track(0.0, pr.ramp_Nps, pr.release_hold_s)
        finally:
            self.p_contact = None
            self._safe_speed_stop()

    def _press_to_depth(self, wp: Waypoint, pr: Protocol, cycle: int):
        """접촉 탐색 없이 티칭한 표면에서 press_depth 아래까지 v_probe로 곧장 내려가 hold_s 동안 머문 뒤
        z_near로 올라와 release_hold_s 동안 기다린다. 위치 제어라 힘은 표면 높이와 강성에 따라 정해지고,
        힘 한계(안전 감시)는 그대로 켜져 있다."""
        m, log = self.motion, self.log
        log.phase("PRESS", wp.id, cycle)
        self._move(self._pose_at(wp.p, -pr.press_depth), v=m.v_probe)
        log.phase("HOLD", wp.id, cycle)
        self._wait(pr.hold_s)
        log.phase("RELEASE", wp.id, cycle)
        self._move(self._pose_at(wp.p, m.z_near), v=m.v_probe)
        self._wait(pr.release_hold_s)

    def _maybe_pause(self):
        if not self._pause.is_set():
            return
        self._set_state(PAUSED)
        self.log.phase("PAUSED")
        while self._pause.is_set() and not self._abort.is_set():
            self._wait(0.05)
        self.log.event("RESUME")
        self._set_state(RUNNING)

    def run(self, waypoints: Sequence[Waypoint], pr: Protocol, resume: bool = False) -> RunResult:
        """경로 전체를 pr.repeats회 측정한다. resume=True면 이미 끝낸 (회차, 순번)은 건너뛴다.
        비상정지로 멈추면 status=ESTOP으로 돌아오고, 복구 후 resume=True로 다시 부르면 이어서 잰다.
        중단된 탁셀은 처음부터 다시 잰다."""
        if self.T is None:
            raise RuntimeError("No sensor frame: run teach() or set_frame() first")
        self.check_protocol(pr)
        bad = self.check_reachable(waypoints, pr)
        if bad:
            raise ValueError(f"Waypoints outside the safety limits: {[wp.id for wp in bad]}")
        if not resume:
            self.done = set()
        self._abort.clear()
        plan = [(c, i, wp) for c in range(pr.repeats) for i, wp in enumerate(waypoints)]
        t_start = time.perf_counter()
        self._set_state(RUNNING)
        how = "contact search, force steps" if pr.contact_search else f"no contact search, depth {pr.press_depth * 1e3:.2f} mm"
        self.log.event("RUN_START", note=f"{len(waypoints)} points × {pr.repeats} cycles, "
                                         f"{len(plan) - len(self.done)} remaining, {how}")
        self.safety.arm()
        status, msg = DONE, ""
        try:
            for k, (c, i, wp) in enumerate(plan):
                if (c, i) in self.done:
                    continue
                self._maybe_pause()
                if self._abort.is_set():
                    raise Aborted()
                self.current = (c, i, wp)
                if self.on_progress:
                    self.on_progress(k, len(plan), c, wp)
                self.measure(wp, pr, c)
                self.done.add((c, i))
                self.log.event("TAXEL_DONE", wp.id, c)
            self.log.event("RUN_DONE")
        except EStop as e:
            status, msg = ESTOP, str(e)
            taxel, cyc = (self.current[2].id, self.current[0]) if self.current else ("", "")
            self.log.event("ESTOP", taxel, cyc, note=msg)
        except Aborted:
            status, msg = ABORTED, "Aborted by user"
            self.log.event("ABORTED")
        except Exception as e:
            self._safe_speed_stop()
            status, msg = ERROR, repr(e)
            self.log.event("ERROR", note=msg)
        finally:
            self.safety.disarm()
            self.log.phase("IDLE")
        self._set_state(status)
        return RunResult(status, sorted(self.done), msg, time.perf_counter() - t_start)

    def dry_run(self, waypoints: Sequence[Waypoint], offset: float = 0.005, dwell_s: float = 0.2) -> RunResult:
        """접촉 없이 z_safe + offset 높이로 경로 전체를 한 번 돌아 본다 (계획서 §10 드라이런)."""
        if self.T is None:
            raise RuntimeError("No sensor frame: run teach() or set_frame() first")
        h = self.motion.z_safe + offset
        bad = [wp for wp in waypoints if not self.robot.check_pose(self._pose_at(wp.p, h))]
        if bad:
            raise ValueError(f"Waypoints outside the safety limits: {[wp.id for wp in bad]}")
        self._abort.clear()
        t_start = time.perf_counter()
        self._set_state(RUNNING)
        self.log.event("DRY_RUN_START", note=f"{len(waypoints)} points at +{h * 1e3:.1f} mm")
        self.safety.arm()
        status, msg, done = DONE, "", []
        try:
            for i, wp in enumerate(waypoints):
                self._maybe_pause()
                if self._abort.is_set():
                    raise Aborted()
                self.current = (0, i, wp)
                if self.on_progress:
                    self.on_progress(i, len(waypoints), 0, wp)
                self.log.phase("DRY", wp.id)
                self._move(self._pose_at(wp.p, h), v=self.motion.v_travel)
                self._wait(dwell_s)
                done.append((0, i))
            self.log.event("DRY_RUN_DONE")
        except EStop as e:
            status, msg = ESTOP, str(e)
            self.log.event("ESTOP", note=msg)
        except Aborted:
            status, msg = ABORTED, "Aborted by user"
            self.log.event("ABORTED")
        except Exception as e:
            self._safe_speed_stop()
            status, msg = ERROR, repr(e)
            self.log.event("ERROR", note=msg)
        finally:
            self.safety.disarm()
            self.log.phase("IDLE")
            self.current = None
        self._set_state(status)
        return RunResult(status, done, msg, time.perf_counter() - t_start)

    def _guarded_move(self, pose, v: float):
        """안전 감시를 켠 채로 한 번 이동 (조그 · 정렬 · 저장 위치로 이동)."""
        if self.safety.estop.is_set():
            raise EStop(self.safety.last_reason)
        self.safety.arm()
        try:
            self._move(list(pose), v=v)
        finally:
            self.safety.disarm()
        return list(pose)

    def jog(self, delta_xyz: Sequence[float], v: float = 0.005, frame: str = "base"):
        """TCP를 delta_xyz [m]만큼 옮긴다 (GUI 조그 버튼). 자세는 그대로.

        frame="base":   베이스 X·Y·Z 방향
        frame="sensor": 센서 좌표 x̂ · ŷ (표면과 평행 = 높이 그대로 수평 이동) · ẑ (법선, +가 표면에서 멀어짐)
        """
        d = np.asarray(delta_xyz, float)
        if frame == "sensor":
            if self.T is None:
                raise RuntimeError("No sensor frame: teach first")
            d = self.T[:3, :3] @ d
        elif frame != "base":
            raise ValueError(f"Unknown jog frame: {frame}")
        pose = self.robot.tcp_pose()
        pose[:3] = list(np.array(pose[:3]) + d)
        return self._guarded_move(pose, v)

    def align(self, mode: str = "surface", v: float = 0.02, max_deg: Optional[float] = None) -> dict:
        """TCP 위치는 그대로 두고 압자 자세만 바로 세운다.

        mode="surface": 툴 Z = 센서 표면 법선 반대 (표면에 수직), 툴 X = 센서 x̂ (탁셀 1 → 4 방향과 평행).
                        측정 때 쓰는 자세와 같다. 티칭이 끝나야 쓸 수 있다.
        mode="base":    툴 Z = 베이스 −Z (연직 아래), 툴 X는 지금 방향을 수평면에 투영. 티칭 전 첫 설치용.
        접촉 중이면 거부한다 (끝을 중심으로 돌면 압자가 표면을 긁는다). 회전 각 제한은 없다 (max_deg를 주면 그보다 많이 돌려야 할 때 거부).
        """
        if self.sensor.fz_press() > self.motion.f_contact:
            raise RuntimeError("Will not align while in contact: move up first")
        pose = self.robot.tcp_pose()
        if mode == "surface":
            if self.T is None:
                raise RuntimeError("No sensor frame: teach first (use 'Base vertical' before teaching)")
            rv = frames.tool_rotvec(self.T, ref=pose[3:])
        elif mode == "base":
            rv = frames.vertical_rotvec(pose[3:])
        else:
            raise ValueError(f"Unknown alignment mode: {mode}")
        target = [*pose[:3], *map(float, rv)]
        deg = math.degrees(rot_angle(pose, target))
        if max_deg is not None and deg > max_deg:
            raise ValueError(f"Needs a {deg:.1f}° rotation (limit {max_deg:.0f}°): rough-align with jog or the teach pendant first")
        self.log.event("ALIGN", note=f"{mode} {deg:.3f}°")
        self._guarded_move(target, v)
        if mode == "surface":
            self.rotvec = np.asarray(rv, float)
        return {"mode": mode, "rotated_deg": deg, "pose": target}

    def move_to(self, pose: Sequence[float], v: float = 0.01, lift: float = 0.003):
        """저장해 둔 위치로 간다: 지금 위치에서 법선(티칭 전에는 베이스 +Z)으로 lift만큼 올라가 →
        목표 위 lift 높이로 이동 → 목표까지 내려간다."""
        up = self.T[:3, 2] if self.T is not None else np.array([0.0, 0.0, 1.0])
        cur = self.robot.tcp_pose()
        pose = [float(x) for x in pose]
        if lift > 0:
            self._guarded_move([*(np.array(cur[:3]) + lift * up), *cur[3:]], v)
            self._guarded_move([*(np.array(pose[:3]) + lift * up), *pose[3:]], v)
        return self._guarded_move(pose, v)

    # ── 비상정지 뒤 ───────────────────────────────────────────────
    def recover_and_retract(self, dist: float = 0.002, v: float = 0.002):
        """사람이 상황을 확인한 뒤에만 부른다: 보호정지 해제 → E-STOP 해제 → 법선 반대로 후퇴.
        눌린 채 정지해 힘이 아직 한계를 넘어 있어도 빠져나오도록, 후퇴하는 동안은 지금 힘 + 여유까지 허용한다."""
        self.robot.recover()
        with self.safety.backing_off(self.sensor.latest):
            self.safety.reset()
            pose = self.robot.tcp_pose()
            pose[:3] = list(np.array(pose[:3]) - dist * self.n_press)
            self.safety.arm()
            try:
                self._move(pose, v=v)
            finally:
                self.safety.disarm()
        self.log.event("RECOVERED")
        self._set_state(IDLE)
