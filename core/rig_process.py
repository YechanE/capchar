"""장치 프로세스: RFT 수신 · 안전 감시 · 실행 스레드 · 로거를 GUI와 다른 프로세스에서 돌린다.

왜 나누는가
    GUI와 같은 프로세스에 두면 Qt가 GIL을 잡은 채 오래 걸리는 일(창을 처음 그리기, 글꼴 준비, 파일 대화상자)을
    하는 동안 RFT 수신·끊김 감시·watchdog kick이 모두 멈춘다. Windows에서 실측 300–500 ms였고, 그 사이
    끊김 정지(20 ms)나 RTDE watchdog 정지(50 ms)가 났다. 계획서 §3의 "GUI가 멈춰도 정지는 작동한다"를
    지키려고 장치 쪽을 별도 프로세스로 뺀다. GUI가 멈추거나 죽어도 이 프로세스의 안전 감시는 계속 돈다.

통신
    cmd 파이프 (양방향)  GUI → 장치: ("cmd", 번호, 이름, kwargs)
                         장치 → GUI: ("reply", 번호, ok, 값) · ("state", s) · ("progress", …) · ("trip", 이유)
                                     · ("event", 행) · ("log", 글) · ("hello", 정보)
                                     · ("log_synced", 통계): 기록을 끈 뒤 sync.csv가 다 만들어졌을 때
    tel 큐 (장치 → GUI) 30 Hz 묶음: 누르는 힘 (200 Hz로 줄임), Cap 프레임, TCP 자세, 기록 상태. GUI가 못 따라오면 버린다.

    장치 쪽에서 파이프에 쓰는 스레드는 outbox 하나뿐이다. RFT 수신 스레드 같은 장치 스레드는 SimpleQueue에
    넣기만 하므로 GUI가 멈춰 파이프가 꽉 차도 막히지 않는다.

GUI 프로세스가 죽으면 (파이프 EOF) 로봇을 세우고 장치를 닫는다.
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import pathlib
import queue
import threading
import time
import traceback
from dataclasses import asdict
from typing import Callable, Dict, Optional

QUICK = {"stop", "pause", "resume", "abort", "set_f_stop", "set_limits", "set_watch_idle", "set_search_depth", "save_point",
         "log_start", "log_stop", "log_status", "set_log_rate",
         "trace_start", "trace_stop", "update_meta", "approx_poses", "cap_status", "cap_set", "cap_connect",
         "mock_collision", "mock_press", "mock_clear_force", "mock_wall", "ping", "close"}
QUIET_LOG = ("명령 전송", "바이어스")          # 원본 FT_sensor_controller.py의 반복 로그 (탁셀마다 나옴)
BASE_LOG_EN = {                                  # 원본 FT_sensor_controller.py는 고치지 않으므로 여기서 영어로
    "FT 센서 연결 해제": "RFT disconnected",
    "FT 센서 스트리밍 중지 중...": "RFT streaming stopping…",
    "FT 센서 스트리밍 중지 완료": "RFT streaming stopped",
    "FT 센서 스트리밍 시작": "RFT streaming started",
    "데이터 전송률 설정: ": "RFT output rate set: ",
    "로그 파일 생성: ": "Log file created: ",
    "센서가 연결되지 않았습니다.": "Sensor is not connected.",
    "이미 스트리밍 중입니다.": "Already streaming.",
    "체크섬 오류": "Checksum error",
    "종료 바이트 오류": "End-byte error",
    "응답 수신 오류: ": "Response error: ",
    "잘못된 응답 수신": "Unexpected response",
    "스트리밍 오류: ": "Streaming error: ",
    "데이터 읽기 실패": "Read failed",
    "데이터 읽기 오류: ": "Read error: ",
    "FT 센서 연결 성공: ": "RFT connected: ",
    "FT 센서 연결 실패: ": "RFT connection failed: ",
}


# ── 장치 쪽 ───────────────────────────────────────────────────────
def build_rig(cfg: dict, hardware: bool, run_root, log: Optional[Callable[[str], None]] = None):
    from core.experiment import MotionConfig
    from core.safety import SafetyLimits
    limits = SafetyLimits(**cfg.get("safety", {}))
    lg = cfg.get("logging", {}) or {}
    auto, name = bool(lg.get("autostart", True)), lg.get("name") or None
    if hardware:
        from core.hw_rig import HardwareRig
        return HardwareRig(run_root, cfg, limits=limits, motion=MotionConfig(**cfg.get("motion", {})),
                           run_name=name or "run", log=log, log_autostart=auto)
    from sim.contact import VirtualPad
    from sim.rig import MockRig
    # 가짜 장치는 강성 8 N/mm라 힘 제어 이득을 높이고 이동을 빠르게 한다 (tools/run_mock_scenario와 같은 값)
    motion = MotionConfig(z_safe=0.003, z_near=0.0006, v_probe=0.002, v_teach_probe=0.002,
                          kp=1.5e-3, v_force_max=0.003, bias_settle_s=0.3)
    pad = VirtualPad(origin=(0.391, -0.009, 0.0012), yaw_deg=2.0, tilt_x_deg=0.3, tilt_y_deg=-0.2,
                     pitch_m=cfg["sensor"]["pitch_mm"] * 1e-3, k_N_per_mm=8.0)
    limits.f_stop = min(limits.f_stop, 3.0)
    mock = cfg.get("mock", {})
    return MockRig(run_root, pad=pad, limits=limits, motion=motion, run_name=name or "sim",
                   unlock_delay_s=float(mock.get("unlock_delay_s", 1.0)), log=log, log_autostart=auto,
                   log_rate_hz=float(lg.get("rate_hz", 0.0)), cap_source=str(mock.get("cap", "mock")),
                   cap_mount_rot=int(mock.get("cap_mount_rot", 0)))


def cap_status(rig) -> dict:
    """촉각 센서 상태 (GUI Taxels 창 · 머리 막대 칩). 센서가 없으면 source none."""
    c = getattr(rig, "cap", None)
    if c is None:
        return {"source": "none", "connected": False, "error": "Tactile sensor disabled (config.yaml cap.enabled)"}
    try:
        return c.status()
    except Exception as e:
        return {"source": "unknown", "connected": False, "error": repr(e)}


def _bad_indices(wps, bad) -> list:
    """check_reachable()이 돌려준 웨이포인트의 경로 순번 (Waypoint는 numpy 배열을 담아 == 비교가 안 됨)."""
    ids = {id(wp) for wp in bad}
    return [i for i, wp in enumerate(wps) if id(wp) in ids]


def _job_run(e, wps, protocol, resume=False):
    e.check_protocol(protocol)
    bad = e.check_reachable(wps, protocol)
    if bad:
        return ("bad", _bad_indices(wps, bad))
    return ("run", e.run(wps, protocol, resume=resume))


def _job_dry(e, wps, offset):
    h = e.motion.z_safe + offset
    bad = [i for i, wp in enumerate(wps) if not e.robot.check_pose(e._pose_at(wp.p, h, wp.rv))]
    if bad:
        return ("bad", bad)
    return ("dry", e.dry_run(wps, offset=offset))


JOBS: Dict[str, Callable] = {
    "teach": lambda e, approx, pitch_mm, n, probe=True, gap_m=0.0:
        e.teach(approx, pitch_mm=pitch_mm, n=n, probe=probe, gap_m=gap_m),
    "teach_one": lambda e, approx, pitch_mm, n, row_dir="+X", flip_cols=False, probe=True, gap_m=0.0:
        e.teach_one(approx, pitch_mm=pitch_mm, n=n, row_dir=row_dir, flip_cols=flip_cols, probe=probe, gap_m=gap_m),
    "jog": lambda e, delta, v, frame="base": e.jog(delta, v=v, frame=frame),
    "jog_rotate": lambda e, axis, deg, v=0.02, frame="base": e.jog_rotate(axis, deg, v=v, frame=frame),
    "jog_wrist": lambda e, deg, v=0.1: e.jog_wrist(deg, v=v),
    "align": lambda e, mode, v=0.02: e.align(mode, v=v),
    "move_to": lambda e, pose, v=0.01, lift=0.003: e.move_to(pose, v=v, lift=lift),
    "press": lambda e, axis="normal", **kw: (e.press_down if axis == "base" else e.press_normal)(**kw),
    "check": lambda e, wps, protocol=None: _bad_indices(wps, e.check_reachable(wps, protocol)),
    "run": _job_run,
    "dry": _job_dry,
    "recover": lambda e, dist=0.002: e.recover_and_retract(dist=dist),
    "reconnect": lambda e: e.reconnect_robot(),
    "scan_boundary": lambda e, step=0.06: e.scan_boundary(step=step),
}


class _Server:
    def __init__(self, conn, telq, cfg, hardware, run_root):
        self.conn, self.telq = conn, telq
        self.out: "queue.SimpleQueue" = queue.SimpleQueue()
        self.ft = collections.deque(maxlen=4000)
        self.cap = collections.deque(maxlen=100)
        self._n = 0
        self._press_lock = threading.Lock()
        self.alive = True
        threading.Thread(target=self._outbox, name="rig-outbox", daemon=True).start()
        self.rig = build_rig(cfg, hardware, run_root, log=self._log)
        r = self.rig
        press = r.sensor.press_sign
        self.mock = getattr(r, "pad", None) is not None

        self.ft6 = [0.0] * 6               # GUI에 보이는 마지막 F/T (바이어스 전환 중 원래 값은 빼고)

        def on_ft(t, ft, ov):              # RFT 수신 스레드: deque에 넣기만
            if r.safety.is_zeroing:        # 바이어스 전환 중: 원래 값(툴 무게 · 예압, 수십 N)이 그래프에 튀지 않게
                return
            self.ft6 = list(ft)
            self._n += 1
            if self._n % 5 == 0:
                self.ft.append((t, press * ft[2]))

        r.ft_listeners.append(on_ft)
        r.cap_listeners.append(lambda t, fid, vals: self.cap.append((t, list(vals))))
        r.safety.add_listener(lambda info: self.out.put(("trip", info.reason, time.perf_counter())))
        r.safety.add_warn_listener(lambda f, lim: self.out.put(("warn", f, lim)))
        r.safety.add_listener(lambda info: setattr(r.safety, "warned", False))
        r.safety.always_on = bool(cfg.get("watch_idle", True))
        r.logger.event_listeners.append(lambda row: self.out.put(("event", list(row))))
        r.exp.on_state = lambda s: self.out.put(("state", s, time.perf_counter()))
        r.exp.on_progress = lambda k, n, c, wp: self.out.put(
            ("progress", k, n, c, wp.id, sorted(r.exp.done)))
        r.start()
        self.out.put(("hello", {
            "mock": self.mock, "hardware": hardware, "run_dir": str(r.logger.dir),
            "press_sign": press, "f_stop": r.safety.lim.f_stop, "z_safe": r.exp.motion.z_safe,
            "f_contact": r.exp.motion.f_contact, "state": r.exp.state,
            "search_depth": r.exp.motion.max_probe_travel,
            "motion": asdict(r.exp.motion), "tcp": r.robot.tcp_offset,
            "ur_model": (cfg.get("ur") or {}).get("model", "UR5e"),
            "limits": asdict(r.safety.lim), "watch_idle": r.safety.always_on, "log": r.logger.status(),
            "cap": cap_status(r),
        }))
        threading.Thread(target=self._telemetry, name="rig-telemetry", daemon=True).start()

    def _log(self, msg: str):
        msg = str(msg)
        if msg.startswith(QUIET_LOG):            # 탁셀마다 나오는 바이어스 명령은 events.csv에 이미 남는다
            return
        for ko, en in BASE_LOG_EN.items():
            if msg.startswith(ko):
                msg = en + msg[len(ko):]
                break
        print(msg, flush=True)
        self.out.put(("log", msg))

    def _outbox(self):
        while True:
            msg = self.out.get()
            if msg is None:
                return
            try:
                self.conn.send(msg)
            except (OSError, EOFError, BrokenPipeError):
                return

    def _telemetry(self, hz: float = 30.0):
        k = 0
        robot_st = {}
        while self.alive:
            time.sleep(1.0 / hz)
            ft = [self.ft.popleft() for _ in range(len(self.ft))]
            cap = [self.cap.popleft() for _ in range(len(self.cap))]
            r = self.rig
            try:
                pose = r.robot.tcp_pose()
            except Exception:
                pose = None
            try:
                q = r.robot.joint_q()
            except Exception:
                q = None
            if k % 6 == 0:                       # 제어기 상태는 5 Hz면 충분
                try:
                    robot_st = r.robot.status()
                except Exception:
                    robot_st = {}
            k += 1
            extra = {"q": q, "ft6": list(self.ft6),"rx_age": r.sensor.latest_age(), "robot": robot_st,
                     "overload": r.sensor.last_overload, "cap": cap_status(r)}
            msg = ("tel", time.perf_counter(), ft, cap, pose, r.exp.state, r.safety.estop.is_set(),
                   r.logger.status(), extra)
            try:
                self.telq.put_nowait(msg)
            except queue.Full:                   # GUI가 못 따라오면 그래프 데이터는 버린다 (기록은 로거가 따로)
                pass

    def quick(self, name: str, kw: dict):
        r = self.rig
        if name == "stop":
            return r.safety.trip(kw.get("reason", "STOP pressed"), "user")
        if name == "pause":
            return r.exp.request_pause()
        if name == "resume":
            return r.exp.resume()
        if name == "abort":
            return r.exp.request_abort()
        if name == "set_f_stop":
            r.safety.lim.f_stop = float(kw["value"])
            r.logger.event("SET_F_STOP", note=f"{kw['value']:.2f} N")
            return r.safety.lim.f_stop
        if name == "set_limits":
            lim = r.safety.set_limits(**kw)
            r.logger.event("SET_LIMITS", **kw)
            r.logger.update_meta(safety=lim)
            return lim
        if name == "set_search_depth":           # 접촉을 찾으며 내려갈 최대 거리 (티칭 · 측정 공통). None = 제한 없음
            d = kw.get("depth_m")
            d = None if d is None or float(d) <= 0 else float(d)
            m = r.exp.motion
            m.max_probe_travel = m.max_teach_travel = d
            r.logger.event("SET_SEARCH_DEPTH", note="no limit" if d is None else f"{d * 1e3:.2f} mm")
            r.logger.update_meta(motion=asdict(m))
            return d
        if name == "set_watch_idle":
            r.safety.always_on = bool(kw["on"])
            r.logger.event("WATCH_IDLE", note="on" if kw["on"] else "off")
            return r.safety.always_on
        if name == "save_point":
            return r.logger.save_point(kw.get("label", ""), r.robot.tcp_pose(), r.robot.joint_q())
        if name == "log_start":
            if r.logger.recording:
                return r.logger.status()
            root = kw.get("root") or None
            if root:
                pathlib.Path(root).mkdir(parents=True, exist_ok=True)   # 못 만들면 오류로 GUI에 알린다
            r.logger.start_recording(root=root, name=kw.get("name"), rate_hz=kw.get("rate_hz"))
            return r.logger.status()
        if name == "log_stop":
            d = r.logger.stop_recording(on_synced=lambda st: self.out.put(("log_synced", st)))
            return {"dir": str(d) if d else "", **r.logger.status()}
        if name == "log_status":
            return r.logger.status()
        if name == "set_log_rate":
            r.logger.set_rate_hz(kw["rate_hz"])
            return r.logger.status()
        if name == "trace_start":
            return r.logger.start_trace()
        if name == "trace_stop":
            return r.logger.stop_trace()
        if name == "update_meta":
            return r.logger.update_meta(**kw)
        if name == "ping":
            return time.perf_counter()
        if name == "cap_status":
            return cap_status(r)
        if name == "cap_set":                    # 보드(bus) · 탁셀 방향. 기록 중에는 cap.csv 열의 뜻이 바뀌므로 막는다
            if r.cap is None or not hasattr(r.cap, "set_options"):
                raise RuntimeError("The simulated sensor has a fixed taxel layout")
            if r.logger.recording:
                raise RuntimeError("Stop CSV logging first: the taxel order in cap.csv would change in the middle of the file")
            st = r.cap.set_options(**kw)
            r.logger.event("CAP_SET", **{k: v for k, v in kw.items() if v is not None})
            return st
        if name == "cap_connect":                # 수 초 걸리므로 따로 (이 스레드는 STOP도 받는다)
            if not hasattr(r.cap, "connect"):
                raise RuntimeError("The simulated sensor is always connected")
            if getattr(self, "_cap_connecting", False):
                return "busy"
            self._cap_connecting = True

            def work():
                try:
                    r.connect_cap()
                finally:
                    self._cap_connecting = False
            threading.Thread(target=work, name="cap-connect", daemon=True).start()
            return "started"
        if not self.mock:
            raise RuntimeError(f"'{name}' is only available with simulated devices")
        if name == "approx_poses":
            return r.approx_teach_poses(**kw)
        if name == "mock_collision":
            r.rft.set_extra_force([0.0, 0.0, -float(kw.get("force", 5.0)), 0.0, 0.0, 0.0])
            r.logger.event("MOCK_COLLISION", note=f"+{kw.get('force', 5.0)} N")
            return True
        if name == "mock_press":                 # 천천히 누르는 힘 (상승률 한계에 안 걸리게 ramp_s 동안 선형으로)
            f, ramp = float(kw.get("force", 1.0)), float(kw.get("ramp_s", 2.0))
            self._press_gen = gen = getattr(self, "_press_gen", 0) + 1   # 새 누름·힘 없애기가 오면 이 램프는 멈춘다

            def ramp_up():
                t0 = time.perf_counter()
                while True:
                    k = min(1.0, (time.perf_counter() - t0) / ramp)
                    with self._press_lock:
                        if gen != self._press_gen or r.safety.estop.is_set():
                            return
                        r.rft.set_extra_force([0.0, 0.0, -f * k, 0.0, 0.0, 0.0])
                    if k >= 1.0:
                        return
                    time.sleep(0.01)
            threading.Thread(target=ramp_up, name="mock-press", daemon=True).start()
            r.logger.event("MOCK_PRESS", note=f"0 → {f:.2f} N, {ramp:.1f} s")
            return True
        if name == "mock_clear_force":
            with self._press_lock:
                self._press_gen = getattr(self, "_press_gen", 0) + 1
                return r.rft.set_extra_force([0.0] * 6)
        if name == "mock_wall":                  # 4열 앞에 가상 경계: 그 열은 isPoseWithinSafetyLimits = False
            arm = r.arm
            if not hasattr(self, "_ws"):
                self._ws = arm.workspace
            if kw["on"]:
                c3, c4 = r.pad.center(3), r.pad.center(4)
                arm.workspace = ((self._ws[0][0], float(c3[0] + c4[0]) / 2), self._ws[1], self._ws[2])
            else:
                arm.workspace = self._ws
            return kw["on"]
        raise KeyError(name)

    def serve(self):
        try:
            while True:
                try:
                    msg = self.conn.recv()
                except (EOFError, OSError):
                    self._log("GUI connection lost: stopping the robot and shutting down")
                    self.rig.safety.trip("GUI process connection lost", "user")
                    return
                _, rid, name, kw = msg
                if name == "close":
                    self.out.put(("reply", rid, True, None))
                    return
                if name in QUICK:
                    try:
                        self.out.put(("reply", rid, True, self.quick(name, kw)))
                    except Exception as e:
                        self.out.put(("reply", rid, False, f"{type(e).__name__}: {e}"))
                    continue
                job = JOBS.get(name)
                if job is None:
                    self.out.put(("reply", rid, False, f"Unknown command: {name}"))
                    continue
                fut = self.rig.exp.submit(lambda e, job=job, kw=kw: job(e, **kw),
                                          prepare_robot=name not in ("reconnect", "recover"))
                fut.add_done_callback(lambda f, rid=rid: self.out.put(
                    ("reply", rid, False, f"{type(f.exception()).__name__}: {f.exception()}") if f.exception()
                    else ("reply", rid, True, f.result())))
        finally:
            self.alive = False
            try:
                self.rig.close()
            finally:
                self.out.put(None)


def _raise_priority() -> str:
    """장치 프로세스 우선순위를 올린다. 다른 프로그램이 CPU를 쓰는 순간에도 RFT 수신·끊김 감시가
    밀리지 않게 한다 (가짜 장치 시험에서 PC가 바쁠 때 한 번 43 ms 끊김 정지가 났음). 대부분 잠들어 있는 스레드라
    다른 프로그램을 굶기지 않는다. Windows: '높음' 우선순위 클래스. Linux: nice -10 (보통 사용자는
    /etc/security/limits.d에서 허락해야 함, README의 Ubuntu 절). 실패하면 그대로 둔다."""
    import os
    import sys
    try:
        if sys.platform == "win32":
            import ctypes
            HIGH_PRIORITY_CLASS = 0x00000080
            k32 = ctypes.windll.kernel32
            ok = k32.SetPriorityClass(k32.GetCurrentProcess(), HIGH_PRIORITY_CLASS)
            return "high" if ok else "unchanged"
        # Linux의 nice는 스레드마다 있고 새 스레드가 물려받는다. 그래서 장치 스레드를 만들기 전에 부른다 (child_main 첫 줄).
        os.setpriority(os.PRIO_PROCESS, 0, -10)
        return "nice -10"
    except PermissionError:
        return "unchanged (nice -10 not permitted)"
    except Exception:
        return "unchanged"


def child_main(conn, telq, cfg, hardware, run_root):
    priority = _raise_priority() if cfg.get("device_priority", "high") == "high" else "unchanged"
    try:
        srv = _Server(conn, telq, cfg, hardware, run_root)
        srv.rig.logger.base_meta["device_process_priority"] = priority
    except Exception as e:
        traceback.print_exc()
        try:
            conn.send(("hello_error", f"{type(e).__name__}: {e}"))
        except Exception:
            pass
        return
    srv.serve()
    time.sleep(0.2)                              # outbox가 마지막 응답을 보낼 시간


# ── GUI 쪽 ────────────────────────────────────────────────────────
class RigProxy:
    """GUI 프로세스에서 장치 프로세스를 다루는 객체. Qt를 쓰지 않으므로 시험에서도 그대로 쓴다.

    poll()을 주기적으로(30 Hz) 부르면 받은 알림을 on_message(msg)로 넘기고, 응답이 오면 call()에 준
    콜백을 부른다. 모든 콜백은 poll()을 부른 스레드에서 실행된다.
    """

    def __init__(self, cfg: dict, hardware: bool = False, run_root="runs"):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe(duplex=True)
        self.telq = ctx.Queue(maxsize=60)
        self.proc = ctx.Process(target=child_main, name="capchar-rig",
                                args=(child, self.telq, cfg, hardware, str(pathlib.Path(run_root))))
        self._rid = 0
        self._cb: Dict[int, Callable] = {}
        self._replies: Dict[int, tuple] = {}
        self.on_message: Optional[Callable[[tuple], None]] = None
        self.info: dict = {}
        self.state = "IDLE"
        self.estop = False
        self.done: list = []
        self.ft = collections.deque(maxlen=4000)     # (t, 누르는 힘) 200 Hz
        self.cap = collections.deque(maxlen=2400)    # (t, 16채널). 실제 센서 약 120 fps × 10 s 그래프 + 여유
        self.pose = None
        self.extra: dict = {}                        # 관절 값, 마지막 F/T 6축, 제어기 상태 (telemetry)
        self.t_now = 0.0
        self.t_rx = 0.0                              # 마지막 telemetry를 받은 GUI 시각
        self.log: dict = {}                          # 기록 상태 (RunLogger.status)
        self._pending = []                           # hello 전에 받은 알림
        self._ev_t = 0.0                             # 마지막 state/trip 알림의 장치 시각: 그보다 오래된 telemetry는 상태를 덮지 않는다

    def start(self, timeout: float = 60.0) -> "RigProxy":
        self.proc.start()
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if self.conn.poll(0.05):
                msg = self.conn.recv()
                if msg[0] == "hello":
                    self.info = msg[1]
                    self.state = self.info["state"]
                    self.log = self.info.get("log", {})
                    return self
                if msg[0] == "hello_error":
                    self.proc.join(5)
                    raise RuntimeError(msg[1])
                self._pending.append(msg)
            elif not self.proc.is_alive():
                raise RuntimeError("The device process exited right after starting (see the console output)")
        self.proc.kill()
        raise TimeoutError("The device process is not responding")

    @property
    def alive(self) -> bool:
        return self.proc.is_alive()

    def call(self, cmd: str, /, cb: Optional[Callable[[bool, object], None]] = None, **kw) -> int:
        """명령 cmd를 보낸다. cmd는 위치 인자만 받으므로 kw에 name= 같은 이름도 그대로 넘길 수 있다."""
        self._rid += 1
        if cb:
            self._cb[self._rid] = cb
        self.conn.send(("cmd", self._rid, cmd, kw))
        return self._rid

    def call_sync(self, cmd: str, /, timeout: float = 5.0, **kw):
        rid = self.call(cmd, **kw)
        t_end = time.perf_counter() + timeout
        while rid not in self._replies:
            if time.perf_counter() > t_end:
                raise TimeoutError(f"No reply to '{cmd}'")
            self.poll(0.01)
        ok, val = self._replies.pop(rid)
        if not ok:
            raise RuntimeError(val)
        return val

    def stop(self, reason: str = "STOP pressed"):
        """STOP: 장치 프로세스의 명령 스레드가 바로 safety.trip()을 부른다 (실행 스레드를 거치지 않음)."""
        self.call("stop", reason=reason)

    def poll(self, wait: float = 0.0):
        msgs, self._pending = self._pending, []
        try:
            if self.conn.poll(wait):
                while self.conn.poll():
                    msgs.append(self.conn.recv())
        except (EOFError, OSError):
            msgs.append(("dead",))
        for m in msgs:
            self._handle(m)
        while True:
            try:
                tel = self.telq.get_nowait()
            except (queue.Empty, OSError, ValueError):
                break
            _, self.t_now, ft, cap, self.pose, state, estop, self.log, *more = tel
            if more:
                self.extra = more[0]
            if self.t_now >= self._ev_t:             # 알림보다 먼저 만들어진 묶음이 늦게 읽혀도 상태를 되돌리지 않게
                self.state, self.estop = state, estop
            self.ft.extend(ft)
            self.cap.extend(cap)
            self.t_rx = time.perf_counter()

    def _handle(self, m):
        kind = m[0]
        if kind == "reply":
            _, rid, ok, val = m
            cb = self._cb.pop(rid, None)
            if cb:
                cb(ok, val)
            else:
                self._replies[rid] = (ok, val)
            return
        if kind == "state":
            self.state = m[1]
            self._ev_t = max(self._ev_t, m[2] if len(m) > 2 else 0.0)
        elif kind == "trip":
            self.estop = True
            self._ev_t = max(self._ev_t, m[2] if len(m) > 2 else 0.0)
        elif kind == "progress":
            self.done = m[5]
        if self.on_message:
            self.on_message(m)

    def close(self, timeout: float = 15.0):
        if self.proc.is_alive():
            try:
                self.call("close")
            except (OSError, EOFError):
                pass
            self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(2)
        try:
            self.telq.cancel_join_thread()
            self.telq.close()
        except Exception:
            pass
