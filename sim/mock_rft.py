"""가상 Robotous RFT (pyserial Serial 흉내).

RFTSensor(serial_factory=dev.factory())로 넣으면 실제 센서 대신 이 객체와 통신한다.
FT_sensor_controller.py에서 읽어낸 프로토콜을 그대로 따른다.

  명령 11 B : 0x55, CMD, P1 … P7, CHK = sum(1..8) & 0xFF, 0xAA
  응답 19 B : 0x55, ID, Fx Fy Fz Tx Ty Tz (int16 big-endian, ÷50 → N, ÷2000 → N·m),
              과부하, 예약 2 B, CHK = sum(1..16) & 0xFF, 0xAA

실제 센서와 다를 수 있는 부분 (매뉴얼로 확인할 것)
- 명령 15(출력 주기)의 코드값 의미: 여기서는 기록만 하고 rate_hz를 그대로 쓴다.
- 명령 15에 응답을 보내는지: respond_to_rate=True면 ID 15 응답을 하나 보낸다.
  RFTSensor가 스트리밍 중 섞여 들어온 다른 응답을 걸러내는지 시험하려는 것이다.
- 과부하 바이트의 비트 정의: set_overload()로 원하는 값을 넣는다.

고장 주입: freeze() 센서 멈춤 · unplug() 케이블 분리 · inject_bytes() 잡음 바이트 ·
corrupt_next() 체크섬 깨짐 · set_overload() · set_extra_force() 충돌 같은 외부 힘
"""

from __future__ import annotations

import random
import threading
import time
from typing import Callable, List, Optional, Sequence

FORCE_DIV, TORQUE_DIV = 50.0, 2000.0


def encode_ft(ft: Sequence[float]) -> bytes:
    out = bytearray()
    for i, v in enumerate(ft):
        raw = int(round(v * (FORCE_DIV if i < 3 else TORQUE_DIV)))
        raw = max(-32768, min(32767, raw))
        out += (raw & 0xFFFF).to_bytes(2, "big")
    return bytes(out)


def build_response(resp_id: int, ft: Sequence[float], overload: int = 0) -> bytes:
    data = bytes([resp_id]) + encode_ft(ft) + bytes([overload & 0xFF, 0, 0])
    return bytes([0x55]) + data + bytes([sum(data) & 0xFF, 0xAA])


def build_command(cmd: int, p1: int = 0) -> bytes:
    msg = bytearray(11)
    msg[0], msg[1], msg[2] = 0x55, cmd, p1
    msg[9] = sum(msg[1:9]) & 0xFF
    msg[10] = 0xAA
    return bytes(msg)


class MockRFTSerial:
    def __init__(self, rate_hz: float = 1000.0, usb_latency_s: float = 0.0,
                 force_fn: Optional[Callable[[float], Sequence[float]]] = None,
                 arm=None, surface=None, press_sign: float = -1.0,
                 noise_N: float = 0.01,
                 offset: Sequence[float] = (0.25, -0.15, 0.6, 0.002, -0.001, 0.0005),
                 respond_to_rate: bool = True, seed: int = 1):
        """
        Args:
            rate_hz: 스트리밍 출력 주기.
            usb_latency_s: 0보다 크면 이 주기마다 묶어서 내보낸다 (FTDI latency timer 흉내, 기본 16 ms).
            force_fn: t → [Fx, Fy, Fz, Tx, Ty, Tz]. 센서가 실제로 받는 힘.
            arm, surface: sim.mock_robot.SimArm과 sim.contact.VirtualSurface를 주면
                로봇 TCP가 표면 아래로 들어간 만큼 Fz가 생긴다 (press_sign 방향).
            offset: 바이어스 전 센서 영점 오프셋.
        """
        self.rate_hz = rate_hz
        self.usb_latency_s = usb_latency_s
        self.force_fn = force_fn
        self.arm = arm
        self.surface = surface
        self.press_sign = press_sign
        self.noise_N = noise_N
        self.offset = list(offset)
        self.respond_to_rate = respond_to_rate

        self.port = None
        self.baudrate = None
        self.timeout: Optional[float] = None
        self.is_open = False

        self.commands: List[tuple] = []        # (perf_counter, cmd, p1) 받은 명령 기록
        self.bad_commands = 0
        self.rate_code: Optional[int] = None
        self.streaming = False
        self.biased = False
        self.overload = 0
        self.extra = [0.0] * 6

        self._bias_ref = [0.0] * 6
        self._rng = random.Random(seed)
        self._rx = bytearray()                 # PC가 읽을 바이트
        self._stage = bytearray()              # USB 묶음 지연용 대기 바이트
        self._tx = bytearray()
        self._cv = threading.Condition()
        self._frozen = False
        self._unplugged = False
        self._unplug_error = False
        self._corrupt = 0
        self._next_t = 0.0
        self._last_flush = 0.0
        self._thread: Optional[threading.Thread] = None

    # ── pyserial 흉내 ────────────────────────────────────────────
    def factory(self):
        """RFTSensor(serial_factory=...)에 넘길 생성자."""
        def make(port, baudrate=921600, timeout=None, **_):
            self.port, self.baudrate, self.timeout = port, baudrate, timeout
            self.is_open = True
            self._thread = threading.Thread(target=self._run, name="mock-rft", daemon=True)
            self._thread.start()
            return self
        return make

    @property
    def in_waiting(self) -> int:
        with self._cv:
            return len(self._rx)

    def read(self, size: int = 1) -> bytes:
        self._raise_if_unplugged()
        with self._cv:
            if not self._rx and self.timeout != 0:
                end = None if self.timeout is None else time.perf_counter() + self.timeout
                while not self._rx:
                    remaining = None if end is None else end - time.perf_counter()
                    if remaining is not None and remaining <= 0:
                        break
                    self._cv.wait(remaining)
                    self._raise_if_unplugged()
            out = bytes(self._rx[:size])
            del self._rx[:size]
            return out

    def write(self, data) -> int:
        self._raise_if_unplugged()
        with self._cv:
            self._tx += bytes(data)
            self._parse_commands()
        return len(data)

    def reset_input_buffer(self):
        with self._cv:
            self._rx.clear()
            self._stage.clear()

    def reset_output_buffer(self):
        pass

    def flush(self):
        pass

    def close(self):
        with self._cv:
            self.is_open = False
            self._cv.notify_all()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)

    def _raise_if_unplugged(self):
        if self._unplug_error:
            raise OSError("mock RFT: device unplugged")
        if not self.is_open:
            raise OSError("mock RFT: port is closed")

    # ── 고장 주입 ────────────────────────────────────────────────
    def freeze(self):
        """센서가 응답을 멈춤 (연결은 유지)."""
        with self._cv:
            self._frozen = True

    def unfreeze(self):
        with self._cv:
            self._frozen = False
            self._next_t = time.perf_counter()

    def unplug(self, raise_error: bool = True):
        """케이블 분리. raise_error=True면 읽기·쓰기에서 OSError (Windows에서 흔한 형태)."""
        with self._cv:
            self._unplugged = True
            self._unplug_error = raise_error
            self._cv.notify_all()

    def inject_bytes(self, data: bytes):
        with self._cv:
            self._stage += data

    def corrupt_next(self, n: int = 1):
        with self._cv:
            self._corrupt += n

    def set_overload(self, value: int):
        self.overload = value & 0xFF

    def set_extra_force(self, ft: Sequence[float]):
        self.extra = [float(x) for x in ft]

    # ── 센서 내부 ────────────────────────────────────────────────
    def true_ft(self, t: Optional[float] = None) -> List[float]:
        """센서가 시각 t(기본: 지금)에 실제로 받는 힘 (오프셋·잡음·바이어스 전)."""
        t = time.perf_counter() if t is None else t
        ft = list(self.force_fn(t)) if self.force_fn else [0.0] * 6
        if self.arm is not None and self.surface is not None:
            xyz = self.arm.pose_at(t) if hasattr(self.arm, "pose_at") else list(self.arm.pose[:3])
            ft[2] += self.press_sign * self.surface.force_N(xyz)
        return [a + b for a, b in zip(ft, self.extra)]

    def _raw(self, noise: bool = True, t: Optional[float] = None) -> List[float]:
        ft = [a + b for a, b in zip(self.true_ft(t), self.offset)]
        if noise and self.noise_N:
            ft = [v + self._rng.gauss(0.0, self.noise_N if i < 3 else self.noise_N / 50.0)
                  for i, v in enumerate(ft)]
        return ft

    def _packet(self, resp_id: int, t: Optional[float] = None) -> bytes:
        ft = [a - b for a, b in zip(self._raw(t=t), self._bias_ref)]
        pkt = bytearray(build_response(resp_id, ft, self.overload))
        if self._corrupt:
            pkt[17] ^= 0x5A
            self._corrupt -= 1
        return bytes(pkt)

    def _parse_commands(self):
        tx = self._tx
        while len(tx) >= 11:
            i = tx.find(0x55)
            if i < 0:
                tx.clear()
                return
            del tx[:i]
            if len(tx) < 11:
                return
            if tx[10] == 0xAA and tx[9] == sum(tx[1:9]) & 0xFF:
                self._handle(tx[1], tx[2])
                del tx[:11]
            else:
                self.bad_commands += 1
                del tx[:1]

    def _handle(self, cmd: int, p1: int):
        now = time.perf_counter()
        self.commands.append((now, cmd, p1))
        if cmd == 10:
            self._stage += self._packet(10)
        elif cmd == 11:
            self.streaming = True
            self._next_t = now
        elif cmd == 12:
            self.streaming = False
        elif cmd == 15:
            self.rate_code = p1
            if self.respond_to_rate:
                self._stage += build_response(15, [0.0] * 6)
        elif cmd == 17:
            self.biased = bool(p1)
            self._bias_ref = self._raw(noise=False) if self.biased else [0.0] * 6

    def _run(self):
        period = 1.0 / self.rate_hz
        while self.is_open:
            now = time.perf_counter()
            with self._cv:
                if self.streaming and not self._frozen:
                    while self._next_t <= now:      # 센서 자기 시계: 각 샘플은 예정 시각의 위치로 잰다
                        self._stage += self._packet(11, self._next_t)
                        self._next_t += period
                if self._stage and (self.usb_latency_s <= 0 or now - self._last_flush >= self.usb_latency_s):
                    if not self._unplugged:
                        self._rx += self._stage
                        self._cv.notify_all()
                    self._stage.clear()
                    self._last_flush = now
            time.sleep(0.0005)
