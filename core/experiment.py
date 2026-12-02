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
from scipy.spatial.transform import Rotation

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
    release_height: float = 0.001 # [m]. contact_search=False일 때 제하 후 기다릴 높이 (티칭한 표면 기준)
    press_speed: Optional[float] = None   # [m/s] 탁셀을 누르는 속도. 접촉 탐색 중 하강, 끈 때는 누름 · 제하 이동.
                                          # None이면 MotionConfig.v_probe. 힘 단계의 빠르기는 ramp_Nps


@dataclass
class TeachResult:
    T: np.ndarray
    points: List[np.ndarray]
    check: frames.TeachCheck
    G: Optional[np.ndarray] = None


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
        self.G: Optional[np.ndarray] = None                # 세 점을 꼭 지나는 센서 좌표 (frames.grid_map)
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

    def submit(self, fn: Callable[["Experiment"], object], *, prepare_robot: bool = True) -> Future:
        """실행 스레드에 작업을 넘긴다. GUI는 로봇 메서드를 직접 부르지 말고 이걸 쓴다."""
        fut: Future = Future()
        self._jobs.put((fn, fut, prepare_robot))
        return fut

    def _work(self):
        while self._alive:
            try:
                fn, fut, prepare_robot = self._jobs.get(timeout=0.01)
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
                if prepare_robot and not self.safety.estop.is_set():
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
        self._tick()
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

    def _pose_at(self, p, h: float, rv=None):
        """표면 위 점 p에서 법선으로 h. 툴 자세는 rv(웨이포인트에 기록한 자세)가 있으면 그것, 없으면 센서 법선 자세."""
        return frames.tool_pose(self.T, p, h, self.rotvec if rv is None else rv)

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

    def _force_track(self, f_target: float, ramp: float, hold_s: float) -> List[float]:
        """RFT의 누르는 힘을 피드백으로 법선 방향 속도를 조절한다 (P 제어).
        기준값을 ramp [N/s]로 목표까지 옮긴 뒤 hold_s 동안 유지한다. 유지하는 동안 읽은 힘 [N]을 돌려준다."""
        m = self.motion
        f_ref = self.sensor.fz_press()
        t_prev = time.perf_counter()
        t_end = None
        held = []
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
            f = self.sensor.fz_press()
            if t_end is not None:
                held.append(f)
            vz = float(np.clip(m.kp * (f_ref - f), -m.v_force_max, m.v_force_max))
            self.robot.speed_l([*(vz * self.n_press), 0.0, 0.0, 0.0])
            if self.p_contact is not None:           # 힘 값과 별개로 깊이도 제한
                depth = float((np.array(self.robot.tcp_pose()[:3]) - self.p_contact) @ self.n_press)
                self.safety.check_depth(depth)
            self.robot.wait_period(t0)
        return held

    def _hold_still(self, s: float) -> List[float]:
        """움직이지 않고 s 동안 기다리며 읽은 누르는 힘 [N]."""
        held = []
        t_end = time.perf_counter() + s
        while time.perf_counter() < t_end:
            self._tick()
            held.append(self.sensor.fz_press())
            time.sleep(0.005)
        return held

    def _height(self, pose) -> float:
        """TCP가 티칭한 표면(P1 · P4 · P13을 지나는 평면)에서 법선 방향으로 떨어진 높이 [m]. + = 위."""
        return float((np.asarray(pose[:3], float) - self.T[:3, 3]) @ self.T[:3, 2])

    # ── 좌표계 ───────────────────────────────────────────────────
    def set_frame(self, T: np.ndarray, G: Optional[np.ndarray] = None):
        """T: 직교 센서 좌표계 (압자 자세 · 누르는 방향). G: 기록한 세 점을 꼭 지나는 좌표 (frames.grid_map, 위치 표시 · 센서 조그)."""
        self.T = np.asarray(T, float)
        self.G = None if G is None else np.asarray(G, float)
        self.n_press = -self.T[:3, 2]                # 누르는 방향 = −법선
        self.rotvec = frames.normal_rotvec(self.robot.tcp_pose()[3:], self.T)   # 웨이포인트에 자세가 없을 때: 지금 요, 면 ∥ 센서
        if hasattr(self.log, "set_frame"):
            self.log.set_frame(self.T, self.G)       # robot.csv에 센서 좌표(su, sv, sh)와 기울기도 남긴다

    def probe_point(self, approx_pose: Sequence[float]) -> np.ndarray:
        """대략 맞춘 위치에서 베이스 −Z로 천천히 내려가 접촉한 TCP 위치를 잰다.
        툴을 기울여 두었어도 바로 아래로 내려가므로 x · y는 기록한 그대로다 (툴 자세와 상관없음)."""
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

    def teach(self, approx_poses: Sequence[Sequence[float]], pitch_mm: float, n: int = 4, probe: bool = True,
              gap_m: float = 0.0) -> TeachResult:
        """탁셀 1, n, n(n−1)+1 위에 대략 맞춘 세 자세를 받아 자동 프로빙 → 좌표계.
        probe=False면 움직이지 않고 기록한 TCP 위치에서 베이스 −Z로 gap_m 아래를 표면으로 쓴다 (센서에 닿지 않음).
        법선은 세 표면 점이 이루는 평면에 수직: 점들 사이 높이 차이가 그대로 센서 기울기가 된다."""
        def find():
            return [self._taxel_point(k, pose, probe, gap_m) for k, pose in zip((1, n, n * (n - 1) + 1), approx_poses)]
        return self._teach(find, pitch_mm, n, mode="three_point" + ("" if probe else " no contact"))

    def teach_one(self, approx_pose: Sequence[float], pitch_mm: float, n: int = 4, row_dir: str = "+X",
                  flip_cols: bool = False, probe: bool = True, gap_m: float = 0.0) -> TeachResult:
        """탁셀 1 위 한 점만 프로빙하고 나머지 탁셀은 피치와 방향으로 놓는다.
        센서가 로봇 바닥(베이스 XY 평면)과 평행하다고 본다. 기울어져 있어도 탁셀마다 접촉을 찾아 내려가므로
        높이는 맞지만, 표면에 수직인 자세는 베이스 연직이 된다. 행 방향은 frames.level_grid_axes."""
        ex, ey = frames.level_grid_axes(row_dir, flip_cols, approx_pose[3:6])
        span = (n - 1) * pitch_mm * 1e-3

        def find():
            p1 = self._taxel_point(1, approx_pose, probe, gap_m)
            return [p1, p1 + span * ex, p1 + span * ey]
        return self._teach(find, pitch_mm, n, mode=f"one_point row {row_dir}{' flipped' if flip_cols else ''}"
                                                   f"{'' if probe else ' no contact'}")

    def _taxel_point(self, k: int, pose, probe: bool, gap_m: float) -> np.ndarray:
        if probe:
            return self._probe_taxel(k, pose)
        p = np.array(pose[:3], float) - np.array([0.0, 0.0, float(gap_m)])   # 기록한 끝 아래 gap_m = 표면
        self.log.event("TEACH_POINT", k, x=p[0], y=p[1], z=p[2], note=f"recorded, no contact, {gap_m * 1e3:.2f} mm gap")
        return p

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
            G = frames.grid_map(*pts, pitch_mm=pitch_mm, n=n)  # 기록한 P1 · P4 · P13을 그대로 지나는 보간
            chk = frames.check_teach(*pts, pitch_mm=pitch_mm, n=n)
            self.set_frame(T, G)
            self.log.update_meta(frame_T=T.tolist(), grid_map=G.tolist(), teach_points=[p.tolist() for p in pts],
                                 teach_check=asdict(chk), teach_mode=mode)
            self.log.event("TEACH_DONE", note=f"tilt {chk.tilt_deg:.3f}°, pitch {chk.pitch_x_mm:.3f}/{chk.pitch_y_mm:.3f} mm")
            self._set_state(IDLE)
            return TeachResult(T, pts, chk, G)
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
    def _travel_height(self, pr: Optional[Protocol] = None) -> float:
        """지점 사이에서는 제하 높이와 z_safe 중 더 높은 쪽으로 이동한다."""
        return self.motion.z_safe if pr is None or pr.contact_search else max(self.motion.z_safe, pr.release_height)

    def check_reachable(self, waypoints: Sequence[Waypoint], pr: Optional[Protocol] = None) -> List[Waypoint]:
        """z_safe와 z_near 자세(접촉 탐색을 끈 측정이면 누르는 깊이·제하 높이도)가 안전 한계 안인지 미리 본다.
        안 되는 점 목록을 돌려준다."""
        m = self.motion
        heights = [m.z_safe, m.z_near]
        if pr is not None and not pr.contact_search:
            heights.extend([-pr.press_depth, pr.release_height])
        bad = []
        for wp in waypoints:
            self.robot.kick_watchdog()               # 검사 한 번이 통신 왕복이라 사이사이 kick
            if not all(self.robot.check_pose(self._pose_at(wp.p, h, wp.rv)) for h in heights):
                bad.append(wp)
        return bad

    MAX_PRESS_SPEED = 0.005            # [m/s] 누르는 속도 상한. 접촉 판정 30 ms · 데이터 끊김 100 ms 동안 더 들어가는 거리를 작게

    def check_protocol(self, pr: Protocol):
        """누르는 속도는 0보다 크고 MAX_PRESS_SPEED 이하. 접촉 탐색을 끈 측정은 힘 제어가 없으므로
        깊이를 압입 깊이 한계(d_max) 안으로만 받는다."""
        v = self._press_v(pr)
        if not (math.isfinite(v) and 0 < v <= self.MAX_PRESS_SPEED + 1e-12):
            raise ValueError(f"Press speed {v * 1e3:.2f} mm/s must be above 0 and at most "
                             f"{self.MAX_PRESS_SPEED * 1e3:.1f} mm/s")
        if pr.contact_search:
            return
        if not math.isfinite(pr.release_height) or pr.release_height < 0:
            raise ValueError("Release height must be finite and 0 mm or more")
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
        self._move(self._pose_at(wp.p, self._travel_height(pr), wp.rv), v=m.v_travel)
        log.phase("BIAS", wp.id, cycle)
        self._wait(m.bias_settle_s)
        self._rezero()
        log.phase("DESCEND", wp.id, cycle)
        self._move(self._pose_at(wp.p, m.z_near, wp.rv), v=m.v_near)
        if pr.contact_search:
            self._press_force_steps(wp, pr, cycle)
        else:
            self._press_to_depth(wp, pr, cycle)
        log.phase("RETRACT", wp.id, cycle)
        self._move(self._pose_at(wp.p, self._travel_height(pr), wp.rv), v=m.v_near)

    def _press_v(self, pr: Protocol) -> float:
        """탁셀을 누르는 속도 [m/s]: 프로토콜에 정했으면 그것, 아니면 MotionConfig.v_probe."""
        return self.motion.v_probe if pr.press_speed is None else float(pr.press_speed)

    def _press_force_steps(self, wp: Waypoint, pr: Protocol, cycle: int):
        """접촉을 찾아 내려간 뒤 힘 단계마다 가압 → 유지, 끝나면 제하."""
        m, log = self.motion, self.log
        pose = self._descend_until_contact(self._press_v(pr), m.f_contact, m.max_probe_travel)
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
        """접촉 탐색 없이 티칭한 표면에서 press_depth 아래까지 누르는 속도로 곧장 내려가 hold_s 동안 머문 뒤
        release_height로 올라와 release_hold_s 동안 기다린다. 높이는 티칭한 표면 기준이다.
        위치 제어라 힘은 표면 높이와 강성에 따라 정해지고,
        힘 한계(안전 감시)는 그대로 켜져 있다."""
        m, log = self.motion, self.log
        log.phase("PRESS", wp.id, cycle)
        self._move(self._pose_at(wp.p, -pr.press_depth, wp.rv), v=self._press_v(pr))
        log.phase("HOLD", wp.id, cycle)
        self._wait(pr.hold_s)
        log.phase("RELEASE", wp.id, cycle)
        self._move(self._pose_at(wp.p, pr.release_height, wp.rv), v=self._press_v(pr))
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
        self._pause.clear()
        plan = [(c, i, wp) for c in range(pr.repeats) for i, wp in enumerate(waypoints)]
        t_start = time.perf_counter()
        self._set_state(RUNNING)
        how = ("contact search, force steps" if pr.contact_search else
               f"no contact search, depth {pr.press_depth * 1e3:.2f} mm, release height {pr.release_height * 1e3:.2f} mm")
        how += f", press speed {self._press_v(pr) * 1e3:.2f} mm/s"
        self.log.event("RUN_START", note=f"{len(waypoints)} points × {pr.repeats} cycles, "
                                         f"{len(plan) - len(self.done)} remaining, {how}")
        self.safety.arm()
        status, msg = DONE, ""
        try:
            if resume and any((c, i) not in self.done for c, i, _ in plan):
                self._lift_before_resume(pr)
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

    def _lift_before_resume(self, pr: Optional[Protocol] = None):
        """로컬 조작 후 현재 위치에서 먼저 센서 법선 방향으로 안전 높이까지 올린다."""
        pose = self.robot.tcp_pose()
        lift = self._travel_height(pr) - self._height(pose)
        if lift > 1e-6:
            pose[:3] = list(np.asarray(pose[:3]) + lift * self.T[:3, 2])
            self.log.phase("RESUME_LIFT")
            self._move(pose, v=self.motion.v_near)

    def reconnect_robot(self):
        """통신만 재연결하고 완료 지점·티칭·안전 정지 상태는 유지한다."""
        pose = self.robot.reconnect()
        self.log.event("ROBOT_RECONNECTED", note="No motion; waiting for operator to press Resume run")
        if not self.safety.estop.is_set():
            self._set_state(IDLE)
        return {"pose": pose, "estop": self.safety.estop.is_set()}

    def dry_run(self, waypoints: Sequence[Waypoint], offset: float = 0.005, dwell_s: float = 0.2) -> RunResult:
        """접촉 없이 z_safe + offset 높이로 경로 전체를 한 번 돌아 본다 (계획서 §10 드라이런)."""
        if self.T is None:
            raise RuntimeError("No sensor frame: run teach() or set_frame() first")
        h = self.motion.z_safe + offset
        bad = [wp for wp in waypoints if not self.robot.check_pose(self._pose_at(wp.p, h, wp.rv))]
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
                self._move(self._pose_at(wp.p, h, wp.rv), v=self.motion.v_travel)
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
        frame="sensor": 센서 좌표 u (P1 → P4) · v (P1 → P13) · 법선 (+가 표면에서 멀어짐). 셋 다 표면과 나란하거나
                        수직이라 u · v는 높이 그대로 수평 이동. 두 축이 직각이 아니어도 기록한 점 방향을 그대로 따른다.
        """
        d = np.asarray(delta_xyz, float)
        if frame == "sensor":
            if self.T is None:
                raise RuntimeError("No sensor frame: teach first")
            if getattr(self, "G", None) is not None:
                A = self.G[:3, :3] / np.linalg.norm(self.G[:3, :3], axis=0)   # 각 축 단위벡터
                d = A @ d
            else:
                d = self.T[:3, :3] @ d
        elif frame != "base":
            raise ValueError(f"Unknown jog frame: {frame}")
        pose = self.robot.tcp_pose()
        pose[:3] = list(np.array(pose[:3]) + d)
        return self._guarded_move(pose, v)

    def jog_rotate(self, axis: int, deg: float, v: float = 0.02, frame: str = "base"):
        """압자 끝(TCP)을 중심으로 axis(0 · 1 · 2)축 둘레로 deg만큼 돌린다 (GUI 회전 조그). 위치는 그대로.

        frame="base":   베이스 X · Y · Z축
        frame="sensor": 센서 x̂ · ŷ · ẑ(법선)축
        접촉 중이면 거부한다 (끝을 중심으로 돌면 압자가 표면을 긁는다). 속도 v는 align과 같은 값을 쓴다.
        """
        if self.sensor.fz_press() > self.motion.f_contact:
            raise RuntimeError("Will not rotate while in contact: move up first")
        if frame == "sensor":
            if self.T is None:
                raise RuntimeError("No sensor frame: teach first")
            k = self.T[:3, axis]
        elif frame == "base":
            k = np.eye(3)[axis]
        else:
            raise ValueError(f"Unknown jog frame: {frame}")
        pose = self.robot.tcp_pose()
        R = Rotation.from_rotvec(math.radians(deg) * k) * Rotation.from_rotvec(pose[3:])
        target = [*pose[:3], *map(float, frames.closest_rotvec(R.as_rotvec(), pose[3:]))]
        return self._guarded_move(target, v)

    def jog_wrist(self, deg: float, v: float = 0.1):
        """마지막 관절(J6, 플랜지 Z축)만 deg만큼 돌린다 (GUI RZ 조그, v [rad/s]). 다른 관절은 그대로.
        압자 끝이 플랜지 축에서 떨어져 있으면(TCP X −50 mm) 끝은 그 축 둘레로 원을 그리며 옮겨 간다.
        가짜 로봇처럼 관절 값이 없으면 같은 끝 자세로 직선 이동한다. 접촉 중이면 거부한다."""
        if self.sensor.fz_press() > self.motion.f_contact:
            raise RuntimeError("Will not rotate while in contact: move up first")
        if self.safety.estop.is_set():
            raise EStop(self.safety.last_reason)
        pose = self.robot.tcp_pose()
        target = [float(x) for x in frames.rotate_about_flange(pose, self.robot.tcp_offset or [0.0] * 6, deg)]
        q = self.robot.joint_q()
        if q is None:
            return self._guarded_move(target, 0.02)
        q = list(q)
        q[5] += math.radians(deg)
        self.safety.arm()
        try:
            self.robot.move_j(q, v)
            self.robot.wait_until_reached(target, tick=self._tick, timeout=2.0 + 2.0 * abs(math.radians(deg)) / v)
        finally:
            self.safety.disarm()
        return target

    def align(self, mode: str = "normal", v: float = 0.02, max_deg: Optional[float] = None) -> dict:
        """TCP 위치는 그대로 두고 압자 기울기만 바로 세운다. 요(툴 X 방향)는 둘 다 그대로 (요는 J6 조그로).

        mode="normal": 툴 Z = 센서 표면 법선 반대 (압자 면이 P1 · P4 · P13 평면과 평행). 측정 · Go와 같은 기울기.
                       티칭이 끝나야 쓸 수 있다.
        mode="base":   툴 Z = 베이스 −Z (연직 아래). 티칭 전 첫 설치용.
        접촉 중이면 거부한다 (끝을 중심으로 돌면 압자가 표면을 긁는다). 회전 각 제한은 없다 (max_deg를 주면 그보다 많이 돌려야 할 때 거부).
        """
        if self.sensor.fz_press() > self.motion.f_contact:
            raise RuntimeError("Will not align while in contact: move up first")
        pose = self.robot.tcp_pose()
        if mode == "normal":
            if self.T is None:
                raise RuntimeError("No sensor frame: teach first (use 'Base vertical' before teaching)")
            rv = frames.normal_rotvec(pose[3:], self.T)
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
        return {"mode": mode, "rotated_deg": deg, "pose": target}

    MAX_PRESS_START = 0.02             # [m] 수동 누르기는 표면에서 이 높이 안에서만 시작한다 (먼 곳에서 빠르게 내려오지 않게)

    def _check_press(self, depth: Optional[float], force: Optional[float], v: float, hold_s: float):
        """수동 누르기 값 검사: 깊이와 힘 중 하나, 속도 · 유지 시간 · 깊이 한계 · 힘 한계."""
        m, lim = self.motion, self.safety.lim
        if (depth is None) == (force is None):
            raise ValueError("Give either a press depth or a target force")
        v, hold_s = float(v), float(hold_s)
        if not (math.isfinite(v) and 0 < v <= self.MAX_PRESS_SPEED + 1e-12):
            raise ValueError(f"Press speed {v * 1e3:.2f} mm/s must be above 0 and at most "
                             f"{self.MAX_PRESS_SPEED * 1e3:.1f} mm/s")
        if not (math.isfinite(hold_s) and hold_s >= 0):
            raise ValueError("Hold time must be 0 s or more")
        if depth is not None and not (0 <= depth <= lim.d_max + 1e-9):
            raise ValueError(f"Press depth {depth * 1e3:.2f} mm must be between 0 and the indentation depth limit "
                             f"{lim.d_max * 1e3:.2f} mm (Safety tab)")
        if force is not None and not (m.f_contact < force < lim.f_stop):
            raise ValueError(f"Target force {force:.2f} N must be above the contact threshold {m.f_contact:.2f} N "
                             f"and below the stop limit {lim.f_stop:.2f} N")
        if self.safety.estop.is_set():
            raise EStop(self.safety.last_reason)

    def press_down(self, depth: Optional[float] = None, force: Optional[float] = None, v: float = 0.00025,
                   hold_s: float = 2.0, ramp_Nps: float = 1.0, search: float = 0.005) -> dict:
        """좌표계가 없어도 누른다: 지금 자리에서 베이스 −Z(바로 아래)로 내려가 접촉을 찾고,
        depth면 접촉점에서 그만큼 더 (위치 제어), force면 그 힘까지 (힘 제어) 누른 뒤 hold_s 동안 머물고
        바로 위로 출발 자리까지 돌아온다. 툴 자세는 바꾸지 않는다: 압자를 기울여 두어도 누르는 자리(x · y)는
        TCP 위치 그대로라, 기울기만 바꿔 가며 같은 곳을 눌러 볼 수 있다 (P1 · P4 · P13을 정하기 전).

        search: 접촉을 찾으며 내려갈 최대 거리 [m] (출발점부터, MAX_PRESS_START 이하). 이동은 모두 누르는 속도 v.
        결과의 contact_pose = 접촉한 순간의 TCP 위치 + 지금 툴 자세 (Record P1 · P2 · P3에 그대로 쓸 수 있다).
        """
        self._check_press(depth, force, v, hold_s)
        search = float(search)
        if not (math.isfinite(search) and 0 < search <= self.MAX_PRESS_START + 1e-9):
            raise ValueError(f"Search distance {search * 1e3:.1f} mm must be above 0 and at most "
                             f"{self.MAX_PRESS_START * 1e3:.0f} mm")
        m, log = self.motion, self.log
        v, hold_s = float(v), float(hold_s)
        start = self.robot.tcp_pose()
        d = np.array([0.0, 0.0, -1.0])                   # 베이스 −Z: 툴 자세와 상관없이 바로 아래
        p_start = np.asarray(start[:3], float)
        rv = [float(x) for x in start[3:]]
        at = lambda s: [*map(float, p_start + s * d), *rv]   # 출발점에서 s [m] 아래
        tilt = frames.tool_angles(start).tilt_vertical_deg
        how = f"depth {depth * 1e3:.3f} mm past contact" if depth is not None else f"force {force:.2f} N"
        res = {"mode": "depth" if depth is not None else "force", "axis": "base", "tilt_vertical_deg": tilt}
        log.event("MANUAL_PRESS_START", "manual", note=f"straight down (base -Z), tool {tilt:.3f}° from vertical, "
                                                       f"{how}, speed {v * 1e3:.2f} mm/s, hold {hold_s:.1f} s")
        saved = self.n_press
        self.n_press = d
        held: List[float] = []
        self.safety.arm()
        try:
            log.phase("MANUAL_SEARCH", "manual")
            c = np.asarray(self._descend_until_contact(v, m.f_contact, search)[:3], float)
            s_c = float((c - p_start) @ d)
            res["contact_pose"] = [*map(float, c), *rv]
            res["contact_travel_mm"] = s_c * 1e3
            if self.T is not None:
                res["contact_h_mm"] = self._height(c) * 1e3
            log.event("CONTACT", "manual", travel_um=round(s_c * 1e6, 1))
            if depth is not None:
                log.phase("MANUAL_PRESS", "manual")
                self._move(at(s_c + depth), v=v)
                log.phase("MANUAL_HOLD", "manual")
                held = self._hold_still(hold_s)
                res["past_contact_mm"] = float((np.asarray(self.robot.tcp_pose()[:3]) - c) @ d) * 1e3
                log.phase("MANUAL_RELEASE", "manual")
                self._move(at(s_c), v=v)
            else:
                self.p_contact = c
                try:
                    log.phase("MANUAL_PRESS", "manual", "", force)
                    self._force_track(force, ramp_Nps, 0.0)
                    log.phase("MANUAL_HOLD", "manual", "", force)
                    held = self._force_track(force, ramp_Nps, hold_s)
                    res["past_contact_mm"] = float((np.asarray(self.robot.tcp_pose()[:3]) - c) @ d) * 1e3
                    log.phase("MANUAL_RELEASE", "manual")
                    self._force_track(0.0, ramp_Nps, 0.3)
                finally:
                    self.p_contact = None
                    self._safe_speed_stop()
            log.phase("MANUAL_RETRACT", "manual")
            self._move(at(0.0), v=m.v_near)
        except EStop:
            raise
        except Exception:
            self._safe_speed_stop()
            raise
        finally:
            self.n_press = saved
            self.safety.disarm()
            log.phase("IDLE")
        if held:
            res["f_mean"], res["f_max"] = float(np.mean(held)), float(np.max(held))
        log.event("MANUAL_PRESS_DONE", "manual", note=", ".join(
            f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}" for k, x in res.items() if k != "contact_pose"))
        return res

    def press_normal(self, depth: Optional[float] = None, force: Optional[float] = None, v: float = 0.00025,
                     hold_s: float = 2.0, ramp_Nps: float = 1.0) -> dict:
        """측정이 아니어도 지금 자리(센서 좌표 u · v 그대로)에서 센서 법선을 따라 누른다 (Move 탭 Press).
        누른 뒤 hold_s 동안 머물고, 출발한 높이로 법선을 따라 돌아온다. 끝 자세는 출발 자리 (level이면 평행 자세).

        depth: 티칭한 표면(세 점 평면) 아래 이 깊이 [m]까지 위치 제어로 누른다. 측정의 접촉 탐색 끔과 같고 d_max 이하.
        force: 접촉을 찾아 내려간 뒤 이 힘 [N]까지 ramp_Nps로 올려 유지한다 (힘 제어). 측정의 접촉 탐색 켬과 같다.
        둘 중 하나만 준다. 표면 위 z_near까지는 v_near로, 그 아래는 누르는 속도 v로 움직인다.
        누르기 전에 압자 면을 센서 면과 평행하게 세운다 (툴 Z = −법선, 요는 그대로, align("normal")과 같음).
        표면에서 z_safe보다 가까우면 z_safe까지 올라가서 돌린다 (끝을 중심으로 돌 때 압자 모서리가 표면에 닿지 않게).
        """
        if self.T is None:
            raise RuntimeError("No sensor frame: teach first, or press straight down (base -Z)")
        self._check_press(depth, force, v, hold_s)
        m, lim, log = self.motion, self.safety.lim, self.log
        v, hold_s = float(v), float(hold_s)
        n = self.T[:3, 2]
        start = self.robot.tcp_pose()
        h0 = self._height(start)
        if h0 > self.MAX_PRESS_START:
            raise ValueError(f"The tip is {h0 * 1e3:.1f} mm above the sensor surface: move within "
                             f"{self.MAX_PRESS_START * 1e3:.0f} mm first (for example Teach → Go to P1)")
        if depth is not None and h0 <= -depth + 1e-6:
            raise ValueError(f"The tip is already {-h0 * 1e3:.2f} mm below the taught surface, at or below the "
                             f"target depth {depth * 1e3:.2f} mm")
        if force is not None and h0 + lim.d_max <= 0:
            raise ValueError(f"The tip is already {-h0 * 1e3:.2f} mm below the taught surface (limit "
                             f"{lim.d_max * 1e3:.2f} mm)")
        p0 = np.asarray(start[:3], float) - h0 * n   # 지금 자리 바로 아래 표면 점: 여기서 법선을 따라 오르내린다
        rv = [float(x) for x in start[3:]]
        at = lambda h: [*map(float, p0 + h * n), *rv]
        how = f"depth {depth * 1e3:.3f} mm" if depth is not None else f"force {force:.2f} N"
        res = {"mode": "depth" if depth is not None else "force", "h_start_mm": h0 * 1e3, "rotated_deg": 0.0}
        log.event("MANUAL_PRESS_START", "manual", note=f"{how}, speed {v * 1e3:.2f} mm/s, hold {hold_s:.1f} s, "
                                                       f"from h {h0 * 1e3:.3f} mm")
        self.safety.arm()
        try:
            rv_n = [float(x) for x in frames.normal_rotvec(start[3:], self.T)]
            res["rotated_deg"] = math.degrees(rot_angle(start, [*start[:3], *rv_n]))
            if res["rotated_deg"] > 0.01:
                if self.sensor.fz_press() > m.f_contact:
                    raise RuntimeError("Will not tilt the indenter while in contact: move up first")
                log.phase("MANUAL_LEVEL", "manual")
                h_turn = max(h0, m.z_safe)
                if h_turn > h0 + 1e-6:
                    self._move(at(h_turn), v=m.v_near)
                rv = rv_n
                self._move(at(h_turn), v=0.02)            # 끝(TCP)을 중심으로 기울기만 돌린다 (align과 같은 속도)
            if self._height(self.robot.tcp_pose()) > m.z_near + 1e-6:
                log.phase("MANUAL_DESCEND", "manual")
                self._move(at(m.z_near), v=m.v_near)
            h_slow = min(h0, m.z_near)                    # 누르는 속도로 움직이는 구간의 위 끝
            if depth is not None:
                log.phase("MANUAL_PRESS", "manual")
                self._move(at(-depth), v=v)
                log.phase("MANUAL_HOLD", "manual")
                held = self._hold_still(hold_s)
                res["h_hold_mm"] = self._height(self.robot.tcp_pose()) * 1e3
                log.phase("MANUAL_RELEASE", "manual")
                self._move(at(h_slow), v=v)
            else:
                log.phase("MANUAL_SEARCH", "manual")
                h_s = self._height(self.robot.tcp_pose())
                travel = h_s + lim.d_max                  # 찾는 동안에도 표면 아래 d_max보다 깊이 가지 않는다
                if m.max_probe_travel is not None:
                    travel = min(travel, m.max_probe_travel)
                pose = self._descend_until_contact(v, m.f_contact, travel)
                self.p_contact = np.array(pose[:3])
                res["contact_h_mm"] = self._height(pose) * 1e3
                log.event("CONTACT", "manual", h_um=round(res["contact_h_mm"] * 1e3, 1))
                try:
                    log.phase("MANUAL_PRESS", "manual", "", force)
                    self._force_track(force, ramp_Nps, 0.0)
                    log.phase("MANUAL_HOLD", "manual", "", force)
                    held = self._force_track(force, ramp_Nps, hold_s)
                    res["h_hold_mm"] = self._height(self.robot.tcp_pose()) * 1e3
                    log.phase("MANUAL_RELEASE", "manual")
                    self._force_track(0.0, ramp_Nps, 0.3)
                finally:
                    self.p_contact = None
                    self._safe_speed_stop()
                self._move(at(max(h_slow, self._height(self.robot.tcp_pose()))), v=v)   # 같은 법선 위로 돌아온다
            log.phase("MANUAL_RETRACT", "manual")
            self._move(at(h0), v=m.v_near)
        except EStop:
            raise
        except Exception:
            self._safe_speed_stop()
            raise
        finally:
            self.safety.disarm()
            self.log.phase("IDLE")
        if held:
            res["f_mean"], res["f_max"] = float(np.mean(held)), float(np.max(held))
        log.event("MANUAL_PRESS_DONE", "manual", note=", ".join(f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}"
                                                                for k, x in res.items()))
        return res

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
