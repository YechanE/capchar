"""UR5 / UR5e 제어 래퍼 (ur_rtde 1.6).

규칙
- 로봇 명령은 실행 스레드 하나만 보낸다. 예외는 emergency_stop()이며 lock으로 순서를 맞춘다.
- 이동은 모두 비동기로 보내고(move_l) 기다리는 쪽이 짧게 끊어 상태를 확인한다
  (wait_until_reached). 블로킹 moveL은 그동안 lock을 잡고 있어 비상정지를 늦춘다.
- speed_l은 접촉 근처에서만 쓰므로 속도 상한을 낮게 둔다 (기본 10 mm/s).
- 하드웨어 없이 개발할 때는 backend=sim.mock_robot.MockURBackend()를 넘긴다.
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import Callable, Optional, Sequence


class RobotError(RuntimeError):
    pass


class RobotCommandError(RobotError):
    """명령이 거부됨 (제어 스크립트가 멈췄거나 보호정지 상태)."""


class RobotStoppedError(RobotError):
    """이동을 기다리는 중 로봇이 보호정지·비상정지로 멈춤."""


def load_ur_rtde():
    import dashboard_client
    import rtde_control
    import rtde_receive
    return SimpleNamespace(RTDEControlInterface=rtde_control.RTDEControlInterface,
                           RTDEReceiveInterface=rtde_receive.RTDEReceiveInterface,
                           DashboardClient=dashboard_client.DashboardClient)


def rot_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """두 자세 a, b의 회전 차이 [rad] (회전벡터 표현이 θ와 θ−2π로 달라도 같은 값)."""
    from scipy.spatial.transform import Rotation
    ra, rb = Rotation.from_rotvec(list(a[3:6])), Rotation.from_rotvec(list(b[3:6]))
    return float((ra.inv() * rb).magnitude())


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3])))


class URRobot:
    def __init__(self, ip: str, freq: float = 500.0, backend=None,
                 max_move_speed: float = 0.25, max_speed_l: float = 0.01,
                 estop_lock_timeout: float = 0.02, max_joint_speed: float = 0.5,
                 log: Optional[Callable[[str], None]] = None):
        """
        Args:
            freq: RTDE 주기 [Hz]. UR5e 500, CB3 125.
            backend: RTDEControlInterface / RTDEReceiveInterface / DashboardClient를 가진 객체.
                None이면 실제 ur_rtde를 쓴다.
            max_move_speed: move_l 속도 상한 [m/s].
            max_joint_speed: move_j 관절 속도 상한 [rad/s].
            max_speed_l: speed_l 직선 속도 상한 [m/s]. 넘으면 보내지 않고 ValueError.
            estop_lock_timeout: 비상정지 때 lock을 이 시간까지만 기다리고, 못 얻으면 그대로 보낸다.
        """
        be = backend or load_ur_rtde()
        self.ip = ip
        self.freq = float(freq)
        self.dt = 1.0 / self.freq
        self.max_move_speed = max_move_speed
        self.max_joint_speed = max_joint_speed
        self.max_speed_l = max_speed_l
        self.estop_lock_timeout = estop_lock_timeout
        self._log_cb = log
        self.lock = threading.RLock()
        self.rc = be.RTDEControlInterface(ip, self.freq)
        self.rr = be.RTDEReceiveInterface(ip, self.freq)
        self.dash = be.DashboardClient(ip)
        self.dash.connect()
        self._setup_args: Optional[dict] = None
        self._watchdog_hz = 0.0
        self._reconnecting = False

    def _log(self, msg: str):
        if self._log_cb:
            self._log_cb(msg)

    @staticmethod
    def _ok(result, what: str):
        if result is False:
            raise RobotCommandError(f"{what} refused (control script stopped or robot in protective stop)")
        return result

    # ── 설정 ────────────────────────────────────────────────────
    def setup(self, tcp: Sequence[float], mass: float, cog: Sequence[float], watchdog_hz: float = 0.0):
        """TCP(플랜지 → 압자 끝), 툴 질량·무게중심을 설정한다. watchdog_hz > 0이면 watchdog도 켠다."""
        tcp, cog = [float(x) for x in tcp], [float(x) for x in cog]
        with self.lock:
            self._ok(self.rc.setTcp(tcp), "setTcp")
            self._ok(self.rc.setPayload(float(mass), cog), "setPayload")
        self._setup_args = dict(tcp=tcp, mass=float(mass), cog=cog)
        if watchdog_hz:
            self.enable_watchdog(watchdog_hz)

    def enable_watchdog(self, hz: float = 20.0):
        """RTDE watchdog을 켠다. 이후 1/hz 초 안에 kick_watchdog()이 계속 와야 하며, 끊기면
        로봇 쪽 제어 스크립트가 스스로 멈춘다 (PC 프로그램이 멈춰도 로봇이 계속 움직이지 않게).

        켜는 순간부터 감시가 시작되므로 실행 스레드가 바로 kick을 시작할 수 있을 때 켠다.
        실행 스레드는 작업이 없을 때도 주기적으로 kick해야 한다.
        """
        with self.lock:
            self._ok(self.rc.setWatchdog(float(hz)), "setWatchdog")
        self._watchdog_hz = float(hz)

    # ── 상태 읽기 (수신 인터페이스는 자체 스레드가 갱신하므로 lock 불필요) ──
    @staticmethod
    def _interface_connected(interface) -> bool:
        check = getattr(interface, "isConnected", None)
        try:
            return bool(check()) if check else True
        except Exception:
            return False

    def is_connected(self) -> bool:
        return (not self._reconnecting and self._interface_connected(self.rc)
                and self._interface_connected(self.rr))

    def _require_receive(self):
        if self._reconnecting or not self._interface_connected(self.rr):
            raise RobotError("Robot receive connection is unavailable; switch to Remote and reconnect")

    def tcp_pose(self) -> list:
        self._require_receive()
        return list(self.rr.getActualTCPPose())

    def tcp_speed(self) -> list:
        self._require_receive()
        return list(self.rr.getActualTCPSpeed())

    def tcp_force(self) -> list:
        """UR 자체 힘 추정값 (CB3는 관절 전류 기반). 비교 기록용."""
        return list(self.rr.getActualTCPForce())

    def timestamp(self) -> float:
        self._require_receive()
        return float(self.rr.getTimestamp())

    def is_protective_stopped(self) -> bool:
        return bool(self.rr.isProtectiveStopped())

    def is_emergency_stopped(self) -> bool:
        return bool(self.rr.isEmergencyStopped())

    def is_program_running(self) -> bool:
        return bool(self.rc.isProgramRunning())

    @property
    def tcp_offset(self) -> Optional[list]:
        """setup()으로 넣은 TCP (플랜지 → 압자 끝)."""
        return list(self._setup_args["tcp"]) if self._setup_args else None

    def status(self) -> dict:
        """제어기 상태 (화면 표시용). 제공하지 않는 값은 None."""
        def get(obj, name):
            f = getattr(obj, name, None)
            try:
                return f() if f else None
            except Exception:
                return None
        if self._reconnecting:
            return {"connected": False, "reconnecting": True, "program": None}
        return {"connected": self.is_connected(), "reconnecting": False,
                "robot_mode": get(self.rr, "getRobotMode"), "safety_mode": get(self.rr, "getSafetyMode"),
                "speed_scaling": get(self.rr, "getSpeedScaling"), "protective": get(self.rr, "isProtectiveStopped"),
                "estop": get(self.rr, "isEmergencyStopped"), "program": get(self.rc, "isProgramRunning")}

    # ── 이동 ────────────────────────────────────────────────────
    def ensure_running(self) -> bool:
        """제어 스크립트가 멈춰 있으면(watchdog 끊김 등, 보호정지는 아님) 다시 올리고 설정을 다시 넣는다.
        멈춘 스크립트는 자세 확인에도 False를 돌려줘 '안전 한계 밖'으로 잘못 보이므로 작업 전에 부른다. 다시 올렸으면 True."""
        if not self.is_connected():
            self.reconnect()
            return True
        if self.rc.isProgramRunning():
            return False
        if self.is_protective_stopped() or self.is_emergency_stopped():
            raise RobotStoppedError("The robot is stopped: release it (Recover or teach pendant) first")
        self.reconnect()
        self._log("Robot control script was not running: re-uploaded it")
        return True

    def _restore_dashboard_and_receive(self):
        # Local → Remote 후 기존 Dashboard 소켓은 재사용하지 않는다.
        try:
            self.dash.disconnect()
        except Exception:
            pass
        self._ok(self.dash.connect(), "Dashboard reconnect")
        remote = getattr(self.dash, "isInRemoteControl", None)
        if remote is not None and not remote():
            raise RobotError("Robot is in Local mode. Finish pendant operation, switch to Remote, then reconnect")
        self.rr.disconnect()
        self._ok(self.rr.reconnect(), "RTDE receive reconnect")
        self._wait_fresh_state()

    def _wait_fresh_state(self):
        # 캐시된 옛 좌표 대신 새 제어기 샘플이 들어오는지 확인한다.
        previous = float(self.rr.getTimestamp())
        until = time.perf_counter() + 2.0
        while float(self.rr.getTimestamp()) == previous:
            if time.perf_counter() >= until:
                raise RobotError("No fresh robot state after reconnect; check the robot and retry")
            time.sleep(0.01)

    def _restore_control(self):
        reconnect = getattr(self.rc, "reconnect", None)
        if reconnect is not None:
            self.rc.disconnect()
            self._ok(reconnect(), "RTDE control reconnect")
        self._reupload()
        self._wait_fresh_state()  # TCP 설정을 다시 적용한 뒤의 좌표를 사용한다.

    def reconnect(self) -> list:
        """Remote에서 통신과 TCP 설정만 복원. 이동·정지 해제·측정 재개는 하지 않는다."""
        with self.lock:
            self._reconnecting = True
            try:
                self._restore_dashboard_and_receive()
                if self.is_protective_stopped() or self.is_emergency_stopped():
                    raise RobotStoppedError("Robot safety stop is active. Check the cause and use Recover first")
                self._restore_control()
                pose = list(self.rr.getActualTCPPose())
                if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
                    raise RobotError("Robot returned an invalid pose after reconnect")
            finally:
                self._reconnecting = False
        self._log("Robot reconnected; no motion commanded. Press Resume run when ready")
        return pose

    def _reupload(self, timeout: float = 5.0):
        """제어 스크립트를 다시 올리고, 실제로 돌기 시작한 뒤에 설정(TCP · 페이로드 · watchdog)을 다시 넣는다.
        올리자마자 setTcp를 보내면 아직 안 돌아 거부되는 경우가 있다 (실제 UR5e, PolyScope 5.24)."""
        with self.lock:
            if not self.rc.isProgramRunning():
                self._ok(self.rc.reuploadScript(), "reuploadScript")
        t_end = time.perf_counter() + timeout
        while not self.rc.isProgramRunning():
            if time.perf_counter() > t_end:
                raise RobotCommandError("Control script did not start after re-upload (check Remote mode and the pendant)")
            time.sleep(0.05)
        for k in range(3):
            try:
                if self._setup_args:
                    self.setup(**self._setup_args)
                break
            except RobotCommandError:
                if k == 2:
                    raise
                time.sleep(0.3)
        if self._watchdog_hz:
            self.enable_watchdog(self._watchdog_hz)   # 호출한 쪽(실행 스레드)이 곧바로 kick을 이어 감

    def _require_script(self):
        if not self.rc.isProgramRunning():
            raise RobotCommandError("Robot control script is not running (not a pose problem): retry, or press Recover")

    def check_pose(self, pose: Sequence[float]) -> bool:
        with self.lock:
            ok = bool(self.rc.isPoseWithinSafetyLimits([float(x) for x in pose]))
        if not ok:
            self._require_script()
        return ok

    def move_l(self, pose: Sequence[float], v: float = 0.05, a: float = 0.3):
        """직선 이동을 비동기로 보낸다. 바로 반환하므로 wait_until_reached()로 기다릴 것."""
        pose = [float(x) for x in pose]
        if len(pose) != 6:
            raise ValueError("pose must be 6 values [x, y, z, rx, ry, rz]")
        if not 0 < v <= self.max_move_speed:
            raise ValueError(f"move_l speed {v} m/s is outside (0, {self.max_move_speed}]")
        with self.lock:
            if not self.rc.isPoseWithinSafetyLimits(pose):
                self._require_script()
                raise ValueError(f"Pose outside the safety limits: {pose}")
            self._ok(self.rc.moveL(pose, v, a, True), "moveL")

    def move_j(self, q: Sequence[float], v: float = 0.1, a: float = 0.5):
        """관절 이동을 비동기로 보낸다 (v [rad/s], a [rad/s²]). 바로 반환하므로 wait_until_reached()로 기다릴 것."""
        q = [float(x) for x in q]
        if len(q) != 6:
            raise ValueError("q must be 6 joint angles [rad]")
        if not 0 < v <= self.max_joint_speed:
            raise ValueError(f"move_j speed {v} rad/s is outside (0, {self.max_joint_speed}]")
        with self.lock:
            if not self.rc.isJointsWithinSafetyLimits(q):
                self._require_script()
                raise ValueError(f"Joints outside the safety limits: {q}")
            self._ok(self.rc.moveJ(q, v, a, True), "moveJ")

    def is_moving(self) -> bool:
        return self.rc.getAsyncOperationProgress() >= 0

    def state(self, retries: int = 3):
        """(제어기 시각, TCP 자세, TCP 속도, 관절 각)을 같은 제어기 샘플에서 읽는다.
        값마다 따로 읽는 사이에 새 샘플이 들어오면 짝이 어긋나므로, 시각을 앞뒤로 읽어 같을 때만 쓴다."""
        for _ in range(retries):
            ts = self.timestamp()
            p, v, q = self.tcp_pose(), self.tcp_speed(), self.joint_q()
            if self.timestamp() == ts:
                return ts, p, v, q
        return ts, p, v, q

    def joint_q(self) -> Optional[list]:
        """관절 각 [rad]. 가짜 로봇처럼 제공하지 않으면 None."""
        try:
            return list(self.rr.getActualQ())
        except AttributeError:
            return None

    def wait_until_reached(self, target: Sequence[float], tick: Optional[Callable[[], None]] = None,
                           pos_tol: float = 2e-4, timeout: float = 30.0, poll: float = 0.002,
                           rot_tol: float = 2e-3) -> list:
        """목표에 도달할 때까지 기다린다. tick()은 매 반복 호출된다
        (실행 스레드는 여기서 E-STOP 확인과 watchdog kick을 한다).

        진행 상태 값만 믿지 않고 실제 TCP 위치도 같이 본다. 비동기 명령 직후에는 진행 상태가
        잠깐 '실행 중 아님'으로 읽힐 수 있기 때문이다.
        """
        t_end = time.perf_counter() + timeout
        while True:
            if tick:
                tick()
            p = self.tcp_pose()
            if not self.is_moving() and _dist3(p, target) <= pos_tol and rot_angle(p, target) <= rot_tol:
                return p
            if self.is_protective_stopped() or self.is_emergency_stopped():
                raise RobotStoppedError("The robot stopped while moving")
            if time.perf_counter() > t_end:
                raise TimeoutError(f"Target not reached within {timeout:.1f} s ({_dist3(p, target) * 1e3:.2f} mm left)")
            time.sleep(poll)

    def speed_l(self, xd: Sequence[float], a: float = 0.5):
        """직선 속도 명령 [vx, vy, vz, wx, wy, wz]. 주기마다 다시 보내야 한다 (init_period / wait_period)."""
        xd = [float(x) for x in xd]
        if len(xd) != 6:
            raise ValueError("xd must be 6 values")
        v = math.sqrt(xd[0] ** 2 + xd[1] ** 2 + xd[2] ** 2)
        if v > self.max_speed_l + 1e-12:
            raise ValueError(f"speed_l {v * 1e3:.1f} mm/s exceeds the {self.max_speed_l * 1e3:.1f} mm/s limit")
        with self.lock:
            self._ok(self.rc.speedL(xd, a, self.dt), "speedL")

    def speed_stop(self, a: float = 2.0):
        with self.lock:
            self.rc.speedStop(a)

    def init_period(self):
        return self.rc.initPeriod()

    def wait_period(self, t_start):
        self.rc.waitPeriod(t_start)

    def kick_watchdog(self) -> bool:
        if not self.is_connected():
            return False
        with self.lock:
            return bool(self.rc.kickWatchdog())

    # ── 정지와 복구 ──────────────────────────────────────────────
    def emergency_stop(self, decel: float = 5.0, protective: bool = True):
        """안전 스레드에서 호출. 감속 정지 후 보호정지로 잠근다 (사람이 확인해야 다시 움직임).

        실행 스레드가 lock을 잡고 있어도 estop_lock_timeout 이상 기다리지 않는다.
        정지가 늦어지는 것보다 명령이 겹치는 쪽이 덜 위험하다고 본다.
        """
        got = self.lock.acquire(timeout=self.estop_lock_timeout)
        if not got:
            self._log("Warning: lock busy, sending the stop command without waiting")
        try:
            try:
                self.rc.stopL(decel, True)         # 비동기: 호출한 안전(수신) 스레드를 막지 않음
            finally:
                if protective:
                    self.rc.triggerProtectiveStop()
        finally:
            if got:
                self.lock.release()

    def recover(self, timeout: float = 15.0):
        """GUI '복구' 버튼에서만 호출: 보호정지 해제 → 제어 스크립트 재업로드 → 설정 재적용.

        UR은 보호정지 후 일정 시간(보통 5초)이 지나야 해제를 받아 주므로 그때까지 재시도한다.
        """
        self._restore_dashboard_and_receive()
        if self.is_emergency_stopped():
            raise RobotError("Emergency stop is pressed: release it, clear it on the teach pendant, then retry")
        t_end = time.perf_counter() + timeout
        while self.is_protective_stopped():
            try:
                self.dash.closeSafetyPopup()
                self.dash.unlockProtectiveStop()
            except Exception as e:
                self._log(f"Waiting to release protective stop: {e}")
            if not self.is_protective_stopped():
                break
            if time.perf_counter() > t_end:
                raise RobotError("Could not release the protective stop (check the teach pendant)")
            time.sleep(0.5)
        self._restore_control()
        self._log("Robot recovered")

    def disconnect(self):
        with self.lock:
            for f in (self.rc.stopScript, self.rc.disconnect, self.rr.disconnect, self.dash.disconnect):
                try:
                    f()
                except Exception:
                    pass
