"""측정 기록 (계획서 §8).

모든 스레드는 put()만 하고 디스크에는 이 스레드 하나가 100 ms마다 모아서 쓴다.
그래서 디스크가 잠깐 느려져도 RFT 수신·안전 검사가 막히지 않는다.

기록은 켜고 끌 수 있다 (GUI 'Start / Stop logging'). 켤 때마다 저장 폴더 아래에 새 폴더를 만든다:

<저장 폴더>/<날짜_시각>_<이름>/
  meta.json    설정, 센서 좌표계, 티칭 점 등
  ft.csv       t, fx … tz, overload, zeroing, taxel, phase   (저장 Rate 이하. zeroing 1 = 바이어스 전환 중, 원래 값)
  robot.csv    t, t_ctrl, t_sync, x … rz, vx, vy, vz, q0 … q5,   (저장 Rate 이하, Full rate: UR5e 최대 500 Hz)
               t = PC가 읽은 시각, t_ctrl = 제어기 시각, t_sync = 그 자세였던 PC 시각 (core/sync.py ClockMap)
               su, sv, sh [mm], tilt_v, tilt_s, yaw [°]    (센서 좌표 · 기울기: 티칭 뒤부터, 앞은 빈칸)
               indent_depth_mm = max(0, -sh)             (티칭한 표면 아래로 누른 깊이 [mm])
  points.csv   n, t, name, x … rz, q0 … q5, su, sv, sh, tilt_s   (GUI 'Save current')
  trace_NN.csv robot.csv와 같은 열, 'GUI 궤적 기록' 시작 ~ 중지 사이만
  sync.csv     ft.csv의 RFT 샘플마다 그 순간의 로봇 자세 (t_sync로 보간, 기록을 끌 때 만듦: core/sync.make_synced)
  cap.csv      t, frame, c00 … c15 [, scan_us, t_rx]     (Cap 프레임마다. c = 탁셀 1 … 16. 실제 센서는 칩 raw 정수,
                                                          scan_us = 그 프레임의 I2C 통신 시간, t_rx = PC가 받은 시각)
  events.csv   t, event, taxel, cycle, target_N, note     (단계가 바뀔 때)
모든 t는 같은 PC 시계 time.perf_counter()다.
rate_hz는 스트림별 저장 최대 Hz다. 0이면 모든 샘플. trace는 저장된 robot 행을 따르고 이벤트는 전부 남긴다.

기록이 꺼져 있는 동안의 행은 버린다. 이벤트 알림(event_listeners)과 안전 감시는 기록과 상관없이 계속된다.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import queue
import threading
import time
from typing import Callable, Optional

KEEP_META = ("frame_T", "grid_map", "teach_points", "teach_check", "teach_mode",   # 다음 기록 폴더에도 이어 적는 값 (센서 좌표계,
             "tactile_models")                                                    # Taxels 창에 불러온 모델)


class RunLogger(threading.Thread):
    STREAMS = {
        "ft":     ["t", "fx", "fy", "fz", "tx", "ty", "tz", "overload", "zeroing", "taxel", "phase"],
        "robot":  ["t", "t_ctrl", "t_sync", "x", "y", "z", "rx", "ry", "rz", "vx", "vy", "vz",
                   *[f"q{i}" for i in range(6)], "su", "sv", "sh", "tilt_v", "tilt_s", "yaw", "indent_depth_mm"],
        "cap":    ["t", "frame", *[f"c{i:02d}" for i in range(16)]],
        "events": ["t", "event", "taxel", "cycle", "target_N", "note"],
    }

    def __init__(self, root, meta: Optional[dict] = None, name: Optional[str] = None,
                 flush_period: float = 0.1, sync_on_close: bool = True, robot_latency_s: float = 0.0,
                 autostart: bool = True, rate_hz: float = 0.0, cap_extra=()):
        """autostart=True면 만들자마자 root 아래에 기록 폴더를 연다 (예전 동작). False면 start_recording()까지 안 씀.
        cap_extra: cap.csv의 c15 뒤에 붙일 열 이름 (실제 센서: scan_us, t_rx). cap(…, extra)로 같은 순서의 값을 준다."""
        super().__init__(name="run-logger", daemon=True)
        self.STREAMS = {k: list(v) for k, v in self.STREAMS.items()}
        self.STREAMS["cap"] += list(cap_extra)
        self.root = pathlib.Path(root)
        self.name_ = name
        self.base_meta = dict(meta or {})
        self.rate_hz = self._validate_rate(rate_hz)
        self._sample_slots = {}
        self.base_meta["logging"] = {"rate_hz": self.rate_hz,
                                     "sampling": "first sample per time bin, per stream; 0 = full input rate",
                                     "streams": ["ft", "robot", "cap", "trace"], "events": "all"}
        self.base_meta["depth_columns"] = {
            "unit": "mm", "height_axis": "taught sensor surface normal; sh is positive above the surface",
            "indent_depth_mm": "max(0, -sh): depth below the taught sensor plane",
            "contact_height_mm": "sensor height at the latest detected CONTACT for this measurement",
            "contact_depth_mm": "max(0, contact_height_mm - sh): extra depth since detected contact",
            "missing_reference": "blank; contact depth is blank when contact search is disabled",
        }
        self.meta = dict(self.base_meta)
        self.flush_period = flush_period
        self.q: "queue.SimpleQueue" = queue.SimpleQueue()
        self.files = {}                                # 로거 스레드만 만진다
        self.out = {}
        self.rows = {k: 0 for k in self.STREAMS}
        self.dir: Optional[pathlib.Path] = None        # 지금(또는 마지막) 기록 폴더
        self.recording = False
        self.t_started: Optional[float] = None
        self.state = {"taxel": "", "phase": "IDLE"}    # 실행 스레드가 통째로 바꾼다
        self.event_listeners = []
        self.T = None                                  # 센서 좌표계 (티칭 뒤 set_frame)
        self.G = None                                  # 세 점을 꼭 지나는 센서 좌표 (frames.grid_map)
        self.sync_on_close = sync_on_close
        self.robot_latency_s = robot_latency_s
        self.clock = None                              # ClockMap (attach_robot)
        self._sync_info = {}
        self.sync_stats = None                         # 마지막으로 닫은 기록의 sync.csv 통계
        self.points = []                               # 저장한 위치 (dict)
        self._trace = None                             # (파일, writer) — 로거 스레드만 만진다
        self.trace_n = 0
        self.tracing = False
        self._sync_threads = []
        self._lock = threading.Lock()                  # start/stop_recording이 겹치지 않게
        self._halt = threading.Event()                 # _stop은 Thread 내부 이름이라 피함
        self._rec_stop = threading.Event()
        self._recorders = []
        if autostart:
            self.start_recording()

    # ── 기록 켜고 끄기 (어느 스레드에서든) ──────────────────────────
    @staticmethod
    def _new_dir(root: pathlib.Path, name: Optional[str]) -> pathlib.Path:
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in (name or "")).strip("_")
        base = f"{stamp}_{safe}" if safe else stamp
        d, k = root / base, 1
        while True:                                    # 같은 초에 두 번 시작해도 덮어쓰지 않게
            try:
                d.mkdir(parents=True, exist_ok=False)
                return d
            except FileExistsError:
                k += 1
                d = root / f"{base}_{k}"

    def start_recording(self, root=None, name: Optional[str] = None, rate_hz: Optional[float] = None) -> pathlib.Path:
        """새 기록 폴더를 열고 기록을 켠다. 이미 켜져 있으면 지금 폴더를 그대로 돌려준다."""
        with self._lock:
            if self.recording:
                return self.dir
            if rate_hz is not None:
                self.set_rate_hz(rate_hz)
            if root is not None:
                self.root = pathlib.Path(root)
            if name is not None:
                self.name_ = name
            d = self._new_dir(self.root, self.name_)
            kept = {k: self.meta[k] for k in KEEP_META if k in self.meta}
            self.meta = {**self.base_meta, **kept, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "clock": "time.perf_counter()"}
            if self.clock is not None:
                self.meta["sync"] = {**self.base_meta.get("sync", {}), **self._sync_info}
            self.dir = d
            self._write_meta()
            self.rows = {k: 0 for k in self.STREAMS}
            self._sample_slots = {}
            self.trace_n = 0
            self.sync_stats = None
            if self.ident is None:                     # 로거 스레드 시작 전: 여기서 바로 연다
                self._open_files(d)
            else:
                self.q.put(("_open", d))
            self.t_started = time.perf_counter()
            self.recording = True                      # 여기부터 들어오는 행은 _open 뒤에 쌓인다
        self.event("LOG_START", note=str(d))
        return d

    def stop_recording(self, on_synced: Optional[Callable[[dict], None]] = None, wait_sync: bool = False):
        """기록을 끄고 파일을 닫는다. sync.csv는 별도 스레드에서 만들고 끝나면 on_synced(통계)를 부른다
        (큰 기록은 몇 초 걸리므로 부른 스레드 — 장치 프로세스의 명령 스레드 — 를 막지 않는다).
        돌려주는 값: 닫은 폴더 (기록 중이 아니었으면 None)."""
        with self._lock:
            if not self.recording:
                return None
            if self.tracing:
                self.stop_trace()
            self.event("LOG_STOP", note=str(self.dir))
            self.recording = False                     # 이 뒤의 행은 버린다
            d = self.dir
            if self.ident is None or not self.is_alive():
                self._drain()                          # 로거 스레드가 없으면 여기서 남은 행을 쓰고 닫는다
                self._close_files()
            else:
                done = threading.Event()
                self.q.put(("_close", done))
                done.wait(10.0)
            self.update_meta_file(d)

        def sync():
            stats = None
            if self.sync_on_close and self.clock is not None:
                from core.sync import make_synced
                try:
                    stats = {**self.clock.stats(), **make_synced(d)}
                except Exception as e:                 # 합치기가 실패해도 원래 기록은 그대로 남는다
                    stats = {"error": repr(e)}
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                meta["sync"] = {**meta.get("sync", {}), **stats}
                (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                             encoding="utf-8")
            if d == self.dir:
                self.sync_stats = stats
            if on_synced:
                try:
                    on_synced({"dir": str(d), **(stats or {})})
                except Exception:
                    pass

        if wait_sync:
            sync()
        else:
            th = threading.Thread(target=sync, name="log-sync", daemon=True)
            th.start()
            self._sync_threads.append(th)
        return d

    def status(self) -> dict:
        return {"recording": self.recording, "dir": str(self.dir) if self.dir else "", "root": str(self.root),
                "name": self.name_ or "", "rows": dict(self.rows), "rate_hz": self.rate_hz,
                "elapsed_s": time.perf_counter() - self.t_started if self.recording and self.t_started else 0.0,
                "tracing": self.tracing}

    @staticmethod
    def _validate_rate(hz: float) -> float:
        hz = float(hz)
        if not math.isfinite(hz) or hz < 0:
            raise ValueError("Logging rate must be finite and 0 Hz or more (0 = full rate)")
        return hz

    def set_rate_hz(self, hz: float) -> float:
        """CSV에 저장할 스트림별 최대 Hz. 장치 수신·안전 검사·ClockMap은 원래 속도를 유지한다."""
        hz = self._validate_rate(hz)
        if hz != self.rate_hz:
            self.rate_hz = hz
            self._sample_slots = {}
            info = {**self.base_meta["logging"], "rate_hz": hz}
            self.base_meta["logging"] = info
            self.update_meta(logging=info)
            self.event("LOG_RATE", rate_hz=hz)
        return hz

    # ── 쓰기 요청 (어느 스레드에서든, 바로 반환) ────────────────────
    def put(self, stream: str, row):
        if self.recording and not self._halt.is_set():
            hz = self.rate_hz
            if hz > 0 and stream in ("ft", "robot", "cap"):
                # 시각 구간마다 첫 샘플: 수신 지연이 조금 흔들려도 주기가 누적해서 느려지지 않는다.
                slot = math.floor(float(row[0]) * hz + 1e-6)
                slots = self._sample_slots
                if slots.get(stream) == slot:
                    return False
                slots[stream] = slot
            self.q.put((stream, row))
            return True
        return False

    def ft(self, t, ft, overload=0, zeroing=False):
        """zeroing: 바이어스 전환 중 샘플 (1). 원래 값(툴 무게 · 장착 예압)이 섞이므로 분석에서는 뺀다."""
        if not self.recording:
            return
        st = self.state
        self.put("ft", [f"{t:.6f}", *(f"{v:.4f}" for v in ft), overload, int(zeroing), st["taxel"], st["phase"]])

    def cap(self, t, frame_id, values, extra=()):
        """values: 탁셀 1 … 16. NaN(그 칩 없음)은 빈칸. 실제 센서의 raw 정수는 정수로, 가짜 Cap의 pF는 그대로 적힌다."""
        if self.recording:
            self.put("cap", [f"{t:.6f}", frame_id, *("" if v != v else f"{v:.10g}" for v in values),
                             *(f"{x:.6f}" if isinstance(x, float) else x for x in extra)])

    def event(self, name: str, taxel="", cycle="", target="", **note):
        row = [f"{time.perf_counter():.6f}", name, taxel, cycle, target,
               json.dumps(note, ensure_ascii=False) if note else ""]
        self.put("events", row)
        for fn in self.event_listeners:                # GUI 이벤트 창 (시그널로 넘기고 바로 반환할 것)
            try:
                fn(row)
            except Exception:
                pass

    def phase(self, name: str, taxel="", cycle="", target=""):
        self.state = {"taxel": taxel, "phase": name}  # 통째로 바꿔서 읽는 쪽이 반쯤 바뀐 값을 안 보게
        self.event(name, taxel, cycle, target)

    def set_frame(self, T, G=None):
        self.T = None if T is None else [list(map(float, r)) for r in T]
        self.G = None if G is None else [list(map(float, r)) for r in G]
        self.update_meta(frame_T=self.T, grid_map=self.G)   # sync.csv의 센서 좌표 계산에 쓴다

    def _sensor_cols(self, pose):
        from core.frames import tool_angles
        import numpy as np
        a = tool_angles(pose, None if self.T is None else np.asarray(self.T), None if self.G is None else np.asarray(self.G))
        f = lambda v: "" if v != v else f"{v:.4f}"   # NaN → 빈칸
        depth = max(0.0, -a.sh_mm) if np.isfinite(a.sh_mm) else float("nan")
        return a, [f(a.su_mm), f(a.sv_mm), f(a.sh_mm), f(a.tilt_vertical_deg), f(a.tilt_surface_deg),
                   f(a.yaw_deg), f(depth)]

    def save_point(self, name: str, pose, q=None) -> dict:
        """지금 위치를 기억하고, 기록 중이면 points.csv에도 한 줄 추가한다. pt["logged"]로 알려 준다."""
        a, _ = self._sensor_cols(pose)
        pt = {"n": len(self.points) + 1, "t": time.perf_counter(), "name": name or f"P{len(self.points) + 1}",
              "pose": [float(x) for x in pose], "q": None if q is None else [float(x) for x in q],
              "su": a.su_mm, "sv": a.sv_mm, "sh": a.sh_mm, "tilt_s": a.tilt_surface_deg,
              "tilt_v": a.tilt_vertical_deg, "logged": False}
        self.points.append(pt)
        d = self.dir if self.recording else None
        if d is not None:
            path = d / "points.csv"
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8") as f:   # 드물게 쓰므로 바로 기록
                w = csv.writer(f)
                if new:
                    w.writerow(["n", "t", "name", "x", "y", "z", "rx", "ry", "rz", *[f"q{i}" for i in range(6)],
                                "su", "sv", "sh", "tilt_s"])
                g = lambda v: "" if v is None or v != v else f"{v:.4f}"
                w.writerow([pt["n"], f"{pt['t']:.6f}", pt["name"], *(f"{x:.7f}" for x in pt["pose"]),
                            *([f"{x:.6f}" for x in pt["q"]] if pt["q"] else [""] * 6),
                            g(pt["su"]), g(pt["sv"]), g(pt["sh"]), g(pt["tilt_s"])])
            pt["logged"] = True
        self.event("POINT_SAVED", note=f"{pt['n']} {pt['name']}")
        return pt

    def start_trace(self) -> str:
        """지금부터 robot 행을 trace_NN.csv에도 쓴다 (기록 중일 때만)."""
        if not self.recording:
            raise RuntimeError("CSV logging is off: start logging first")
        if self.tracing:
            return f"trace_{self.trace_n:02d}.csv"
        self.trace_n += 1
        name = f"trace_{self.trace_n:02d}.csv"
        self.q.put(("_trace_open", self.dir / name))
        self.tracing = True
        self.event("TRACE_START", note=name)
        return name

    def stop_trace(self) -> str:
        if not self.tracing:
            return ""
        self.tracing = False
        self.q.put(("_trace_close", None))
        name = f"trace_{self.trace_n:02d}.csv"
        self.event("TRACE_STOP", note=name)
        return name

    def update_meta(self, **kv):
        """티칭 결과처럼 나중에 정해지는 값을 meta.json에 추가한다 (기록이 꺼져 있으면 다음 기록 폴더에)."""
        self.meta.update(kv)
        if self.recording:
            self._write_meta()

    def update_meta_file(self, d):
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False, default=str),
                                     encoding="utf-8")

    def _write_meta(self):
        if self.dir is not None:
            self.update_meta_file(self.dir)

    # ── 로봇 상태 기록 (③ RTDE 수신) ────────────────────────────────
    def attach_robot(self, robot, hz: float = 125.0, poll_hz: float = 2000.0):
        """로봇 상태를 robot.csv에 남기는 스레드를 띄운다.

        robot.state()가 있으면 (URRobot) poll_hz로 확인해 새 제어기 샘플을 받는다 (UR5e 500 Hz).
        CSV 저장은 rate_hz로 제한한다. 각 줄의 t_sync는 그 자세였던 PC 시각이라 ft.csv의 t와 바로 맞춰 볼 수 있다.
        state()가 없으면 예전처럼 hz로 읽고 t_sync = 읽은 시각.
        시계 맞추기(ClockMap)는 기록이 꺼져 있어도 계속 돈다 (다시 켰을 때 바로 맞는 값이 나오게)."""
        from core.sync import ClockMap
        self.clock = clock = ClockMap(robot_latency_s=self.robot_latency_s)
        has_state = hasattr(robot, "state")
        period = 1.0 / (poll_hz if has_state else hz)
        self._sync_info = {"robot": "controller timestamp → PC clock (2 s sliding minimum)" if has_state
                           else f"read time at {hz:g} Hz", "robot_latency_s": self.robot_latency_s,
                           "rft_latency_s": self.base_meta.get("sync", {}).get("rft_latency_s", 0.0)}
        self.update_meta(sync={**self.meta.get("sync", {}), **self._sync_info})

        def loop():
            last_ts = None
            while not self._rec_stop.is_set():
                t = time.perf_counter()
                try:
                    if has_state:
                        ts, p, v, q = robot.state()
                        t = time.perf_counter()
                        if ts == last_ts:                  # 아직 새 제어기 샘플이 아님
                            time.sleep(period)
                            continue
                        last_ts = ts
                        t_sync = clock.update(t, ts)
                    else:
                        ts, p, v = robot.timestamp(), robot.tcp_pose(), robot.tcp_speed()
                        q = robot.joint_q() if hasattr(robot, "joint_q") else None
                        t_sync = t
                    if self.recording:
                        _, sc = self._sensor_cols(p)
                        row = [f"{t:.6f}", f"{ts:.6f}", f"{t_sync:.6f}", *(f"{x:.7f}" for x in p),
                               *(f"{x:.6f}" for x in v[:3]), *([f"{x:.6f}" for x in q] if q else [""] * 6), *sc]
                        saved = self.put("robot", row)
                        if saved and self.tracing:
                            self.put("_trace", row)
                except Exception:
                    pass
                time.sleep(max(0.0, period - (time.perf_counter() - t)))

        th = threading.Thread(target=loop, name="robot-recorder", daemon=True)
        th.start()
        self._recorders.append(th)

    # ── 로거 스레드 ──────────────────────────────────────────────
    def _open_files(self, d: pathlib.Path):
        self._close_files()
        self.files = {k: open(d / f"{k}.csv", "w", newline="", encoding="utf-8") for k in self.STREAMS}
        self.out = {k: csv.writer(f) for k, f in self.files.items()}
        for k, cols in self.STREAMS.items():
            self.out[k].writerow(cols)

    def _close_files(self):
        if self._trace:
            self._trace[0].close()
            self._trace = None
        for f in self.files.values():
            f.close()
        self.files, self.out = {}, {}

    def _drain(self):
        while True:
            try:
                stream, row = self.q.get_nowait()
            except queue.Empty:
                return
            if stream == "_open":
                self._open_files(row)
            elif stream == "_close":
                self._close_files()
                row.set()
            elif stream == "_trace_open":
                f = open(row, "w", newline="", encoding="utf-8")
                w = csv.writer(f)
                w.writerow(self.STREAMS["robot"])
                self._trace = (f, w)
            elif stream == "_trace_close":
                if self._trace:
                    self._trace[0].close()
                    self._trace = None
            elif stream == "_trace":
                if self._trace:
                    self._trace[1].writerow(row)
            elif stream in self.out:
                self.out[stream].writerow(row)
                self.rows[stream] += 1

    def run(self):
        while True:
            halted = self._halt.is_set()
            time.sleep(0 if halted else self.flush_period)
            self._drain()
            for f in self.files.values():
                f.flush()
            if self._trace:
                self._trace[0].flush()
            if halted:
                break
        self._close_files()

    def close(self):
        """프로그램을 끝낼 때: 기록 중이면 닫고 sync.csv까지 만든 뒤 로거 스레드를 멈춘다."""
        self._rec_stop.set()
        for th in self._recorders:
            th.join(timeout=1.0)
        if self.recording:
            self.stop_recording(wait_sync=True)
        for th in self._sync_threads:
            th.join(timeout=30.0)
        self._halt.set()
        if self.ident is None:                         # start()하지 않았으면 여기서 비우고 닫는다
            self.run()
        elif self.is_alive():
            self.join(timeout=5.0)
