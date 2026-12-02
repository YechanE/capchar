"""안전 감시 (계획서 §9의 L3).

RFT 수신 스레드에서 샘플마다 check()를 부른다. GUI를 거치지 않으므로 화면이 멈춰도 동작한다.
한계를 넘으면 trip()이 E-STOP 이벤트를 켜고 로봇을 바로 세운다. 실행 스레드는 다음 주기에
estop 이벤트를 보고 루프를 빠져나온다.

정지 조건
- 누르는 힘 > f_stop
- 횡방향 힘 √(Fx²+Fy²) > f_lat (미끄러짐·편심)
- |Tx| 또는 |Ty| > t_max
- 힘 상승률 > dfdt_max (충돌 징후, 약 5 ms 창으로 계산)
- 과부하 바이트 & overload_mask ≠ 0
- 데이터 끊김 > stale_s (start_watchdog의 별도 스레드가 감시)
- 압입 깊이 > d_max (실행 스레드가 check_depth로 알려 줌)
- 사용자 STOP (trip을 직접 호출)

감시 시간
- armed: 이 프로그램이 로봇을 움직이는 동안 (티칭 · 조그 · 정렬 · 측정 · 복구). 위 조건 전부.
- always_on: 대기 중에도 (손으로 끄는 프리드라이브, 티치펜던트 조그 중 충돌 대비). 힘 · 횡력 · 토크 ·
  상승률 · 과부하만 본다. 끊김은 보지 않는다 (대기 중 USB 지연 한 번에 보호정지가 걸리지 않게).
- zeroing: 바이어스를 껐다 켜는 동안 (로봇이 서 있을 때만). 센서가 원래 값(툴 무게 · 장착 예압 · 영점 드리프트)을
  내므로 힘 · 횡력 · 토크 · 상승률은 쉬고 과부하 · 끊김만 본다. 이게 없으면 원래 값이 1 N만 넘어도 바이어스
  계단이 힘 급상승으로 잡혀, 시작할 때와 탁셀마다 정지한다.
- backing_off: 복구 후퇴 동안. 눌린 채 정지해 힘이 이미 한계를 넘어 있으면 그 값 + 여유까지만 허용한다
  (없으면 감시를 다시 켜자마자 또 정지해 빠져나올 수 없다). 그보다 커지면 정지.
경고: 누르는 힘이 warn_frac × f_stop을 넘으면 정지하지 않고 on_warn 알림만 한 번 (다시 내려가면 재무장).
"""

from __future__ import annotations

import collections
import contextlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence


@dataclass
class SafetyLimits:
    f_stop: float = 6.0          # 누르는 힘 한계 [N]
    f_lat: float = 2.0           # 횡방향 힘 한계 [N]
    t_max: float = 0.15          # |Tx|, |Ty| 한계 [N·m]
    dfdt_max: float = 200.0      # 힘 상승률 한계 [N/s]
    stale_s: float = 0.1         # 데이터 끊김 허용 시간 [s]. 20 ms는 PC가 잠깐 밀릴 때(20–54 ms 실측) 헛정지가 났다
    overload_mask: int = 0xFF    # 과부하 바이트에서 정지로 볼 비트 (매뉴얼 확인 후 조정)
    d_max: float = 0.0015        # 압입 깊이 한계 [m]
    warn_frac: float = 0.8       # 경고: f_stop의 이 비율 [0–1]


@dataclass
class TripInfo:
    reason: str
    source: str                  # force | lateral | torque | rate | overload | stale | depth | user
    t: float                     # time.perf_counter()
    ft: Optional[List[float]] = None


TripListener = Callable[[TripInfo], None]


class SafetyMonitor:
    def __init__(self, limits: Optional[SafetyLimits] = None, robot=None, press_sign: float = -1.0,
                 log: Optional[Callable[[str], None]] = None):
        """
        Args:
            robot: emergency_stop()을 가진 객체 (URRobot). None이면 이벤트만 켠다.
            press_sign: 누를 때 Fz의 부호. RFTSensor와 같은 값을 넣는다.
        """
        self.lim = limits or SafetyLimits()
        self.robot = robot
        self.sign = float(press_sign)
        self._log_cb = log
        self.estop = threading.Event()
        self.armed = False
        self.always_on = False
        self.warned = False
        self._zeroing = False
        self._allow: Optional[tuple] = None          # backing_off: (누르는 힘, 횡력, 토크) 허용값
        self._warn_listeners: List[Callable[[float, float], None]] = []
        self.last_trip: Optional[TripInfo] = None
        self._listeners: List[TripListener] = []
        self._hist = collections.deque(maxlen=6)
        self._lock = threading.Lock()
        self._wd_thread: Optional[threading.Thread] = None
        self._wd_stop = threading.Event()

    def _log(self, msg: str):
        if self._log_cb:
            self._log_cb(msg)

    @property
    def last_reason(self) -> str:
        return self.last_trip.reason if self.last_trip else ""

    def add_listener(self, fn: TripListener):
        """정지 시 호출될 함수 (로그 기록, GUI 알림). 안전 스레드에서 호출되므로 빨리 끝낼 것."""
        self._listeners.append(fn)

    def add_warn_listener(self, fn: Callable[[float, float], None]):
        """경고 (힘 N, 한계 N). RFT 수신 스레드에서 호출되므로 빨리 끝낼 것."""
        self._warn_listeners.append(fn)

    def set_limits(self, **kw) -> dict:
        """한계값을 바꾼다 (GUI '안전 한계'). 모르는 이름이면 KeyError. 바꾼 뒤의 전체 값을 돌려준다."""
        from dataclasses import asdict
        for k, v in kw.items():
            if not hasattr(self.lim, k):
                raise KeyError(k)
            v = type(getattr(self.lim, k))(v)
            if k != "overload_mask" and v <= 0:
                raise ValueError(f"{k} must be greater than 0")
            setattr(self.lim, k, v)
        return asdict(self.lim)

    def arm(self):
        self.reset_history()
        self.armed = True

    def disarm(self):
        self.armed = False

    def reset_history(self):
        """바이어스 직후의 계단 변화를 힘 급상승으로 오인하지 않게 기울기 창을 비운다."""
        self._hist.clear()

    def reset(self):
        """복구가 끝난 뒤 사람이 확인하고 부른다. 자동으로 부르지 않는다."""
        self.reset_history()
        self.estop.clear()

    @property
    def is_zeroing(self) -> bool:
        """바이어스 전환 중 (센서가 원래 값을 낼 수 있음). 그래프 · 기록에서 이 구간을 구분하는 데 쓴다."""
        return self._zeroing

    @contextlib.contextmanager
    def zeroing(self):
        """바이어스를 껐다 켜는 동안 힘 · 횡력 · 토크 · 상승률 판단을 쉰다 (과부하 · 끊김 · STOP은 그대로).
        로봇이 서 있을 때만 쓴다. 끝나면 기울기 창을 비워 바이어스 계단을 급상승으로 보지 않게 한다."""
        self._zeroing = True
        try:
            yield
        finally:
            self.reset_history()
            self._zeroing = False

    @contextlib.contextmanager
    def backing_off(self, ft: Sequence[float], margin_N: float = 0.3, margin_Nm: float = 0.02):
        """복구 후퇴 동안 한계를 지금 값(ft) + 여유까지 올린다 (낮추지는 않음). 후퇴하면 힘이 줄어야 하므로
        그보다 커지면(후퇴 방향이 틀렸거나 걸림) 그대로 정지한다."""
        fx, fy, fz, tx, ty, _ = ft
        self._allow = (self.sign * fz + margin_N, math.hypot(fx, fy) + margin_N, max(abs(tx), abs(ty)) + margin_Nm)
        try:
            yield
        finally:
            self._allow = None

    # ── 샘플마다 ────────────────────────────────────────────────
    def check(self, t: float, ft: Sequence[float], overload: int = 0):
        if not (self.armed or self.always_on) or self.estop.is_set():
            return
        lim = self.lim
        if overload & lim.overload_mask:
            self.trip(f"RFT overload flag 0x{overload:02X}", "overload", t, ft)
            return
        if self._zeroing:                          # 바이어스 전환 중: 원래 값이라 힘 판단은 쉰다
            return
        fx, fy, fz, tx, ty, _ = ft
        f = self.sign * fz
        self._hist.append((t, f))
        f_stop, f_lat, t_max = lim.f_stop, lim.f_lat, lim.t_max
        allow = self._allow
        if allow:                                  # 복구 후퇴: 정지할 때 남은 힘까지는 허용
            f_stop, f_lat, t_max = max(f_stop, allow[0]), max(f_lat, allow[1]), max(t_max, allow[2])
        if f > lim.warn_frac * lim.f_stop:
            if not self.warned:
                self.warned = True
                for fn in list(self._warn_listeners):
                    try:
                        fn(f, lim.f_stop)
                    except Exception:
                        pass
        elif f < 0.9 * lim.warn_frac * lim.f_stop:
            self.warned = False
        if f > f_stop:
            self.trip(f"Press force {f:.2f} N > {f_stop:.2f} N", "force", t, ft)
        elif math.hypot(fx, fy) > f_lat:
            self.trip(f"Lateral force {math.hypot(fx, fy):.2f} N > {f_lat:.2f} N (slip or off-center)", "lateral", t, ft)
        elif max(abs(tx), abs(ty)) > t_max:
            self.trip(f"Torque {max(abs(tx), abs(ty)):.3f} N·m > {t_max:.3f} N·m", "torque", t, ft)
        else:
            t0, f0 = self._hist[0]
            if t - t0 > 0.003:
                rate = (f - f0) / (t - t0)
                if rate > lim.dfdt_max:
                    self.trip(f"Force rising {rate:.0f} N/s > {lim.dfdt_max:.0f} N/s", "rate", t, ft)

    def check_stale(self, last_rx: float, now: Optional[float] = None):
        if not self.armed or self.estop.is_set():
            return
        now = time.perf_counter() if now is None else now
        age = now - last_rx
        if age > self.lim.stale_s:
            self.trip(f"Load-cell data gap {age * 1e3:.0f} ms > {self.lim.stale_s * 1e3:.0f} ms", "stale", now)

    def check_depth(self, depth_m: float):
        if self.armed and not self.estop.is_set() and depth_m > self.lim.d_max:
            self.trip(f"Indentation depth {depth_m * 1e3:.2f} mm > {self.lim.d_max * 1e3:.2f} mm", "depth")

    # ── 끊김 감시 스레드 ─────────────────────────────────────────
    def start_watchdog(self, get_last_rx: Callable[[], float], period: float = 0.005):
        """수신 스레드가 멈추거나 죽어도 끊김을 잡도록 별도 스레드에서 last_rx를 본다."""
        self.stop_watchdog()
        self._wd_stop.clear()

        def loop():
            # Event.wait(timeout)은 Windows에서 약 15 ms 단위로 깨어나므로 고해상도 time.sleep을 쓴다
            while not self._wd_stop.is_set():
                time.sleep(period)
                try:
                    self.check_stale(get_last_rx())
                except Exception as e:
                    self._log(f"Data-gap watchdog error: {e!r}")

        self._wd_thread = threading.Thread(target=loop, name="safety-watchdog", daemon=True)
        self._wd_thread.start()

    def stop_watchdog(self):
        if self._wd_thread:
            self._wd_stop.set()
            self._wd_thread.join(timeout=1.0)
            self._wd_thread = None

    # ── 정지 ────────────────────────────────────────────────────
    def trip(self, reason: str, source: str = "user", t: Optional[float] = None,
             ft: Optional[Sequence[float]] = None) -> bool:
        """E-STOP을 켜고 로봇을 세운다. STOP 버튼도 이 함수를 부른다 (armed와 무관).
        이미 정지 상태면 아무것도 하지 않고 False."""
        with self._lock:
            if self.estop.is_set():
                return False
            info = TripInfo(reason, source, time.perf_counter() if t is None else t,
                            list(ft) if ft is not None else None)
            self.last_trip = info
            self.estop.set()                       # ① 실행 스레드: 다음 주기에 루프 탈출
        self._log(f"E-STOP: {reason}")
        if self.robot is not None:
            try:
                self.robot.emergency_stop()        # ② 로봇: 감속 정지 + 보호정지
            except Exception as e:
                self._log(f"Robot stop command failed: {e!r} — press the hardware emergency stop")
        for fn in list(self._listeners):           # ③ 기록 · 화면 알림
            try:
                fn(info)
            except Exception as e:
                self._log(f"Error in a stop listener: {e!r}")
        return True
