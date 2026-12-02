"""Robotous RFT 6축 F/T 센서 드라이버.

기존 FT_sensor_controller.FTSensorController(패킷 형식, 명령 10/11/12/15/17,
Force ÷50 · Torque ÷2000 환산)를 그대로 상속하고, 안전 감시와 로깅에 필요한
부분만 바꾼다. 원본 파일은 수정하지 않는다.

바뀐 점
- 수신: 쌓인 바이트를 한 번에 읽고 버퍼에서 19 B 패킷을 잘라낸다 (read(1) × 19 대신).
- 타임아웃 1 s → 5 ms. 마지막 수신 시각 last_rx로 끊김을 감시할 수 있다.
- 응답 ID 11(스트리밍)인 패킷만 F/T로 해석하고, 과부하 바이트(data[13])를 콜백에 넘긴다.
- 타임스탬프는 time.perf_counter() (로봇·Cap 데이터와 같은 시계).
- 수신 스레드에서 파일을 쓰지 않는다. on_sample 콜백에서 로거 큐로 넘길 것.
- bias(True/False)를 명시적으로 보낸다 (토글 상태가 어긋나는 문제 방지). 쓰기는 lock으로 보호.
- serial_factory로 가짜 시리얼(sim.mock_rft.MockRFTSerial)을 넣어 하드웨어 없이 시험한다.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import serial

from .FT_sensor_controller import FTSensorController

PACKET_LEN = 19          # 0x55 + data 16 B + checksum + 0xAA
SOP, EOP = 0x55, 0xAA

CMD_READ_ONCE = 10
CMD_STREAM_START = 11
CMD_STREAM_STOP = 12
CMD_SET_RATE = 15
CMD_BIAS = 17

SampleCallback = Callable[[float, List[float], int], None]


def _open_serial(port: str, baud: int, timeout: float):
    """실제 포트. Linux에서는 같은 포트를 두 번 열지 못하게 잠근다 (Windows는 원래 그렇다).
    그래야 앞서 켠 장치 프로세스가 남아 있을 때 두 프로그램이 바이트를 나눠 읽지 않는다."""
    return serial.Serial(port, baud, timeout=timeout, exclusive=True if os.name == "posix" else None)


@dataclass
class RFTStats:
    packets: int = 0              # F/T로 해석한 패킷 수
    other_responses: int = 0      # 스트리밍 응답이 아닌 패킷 (ID ≠ 11) — F/T로 쓰지 않음
    bad_frames: int = 0           # 0x55로 시작했지만 종료 바이트나 체크섬이 틀린 경우
    dropped_bytes: int = 0        # 동기화를 맞추느라 버린 바이트
    chunks: int = 0               # 데이터가 들어온 read() 횟수
    max_chunk_gap_s: float = 0.0  # 데이터 묶음 사이 최대 간격 (USB 묶음 지연 진단용)
    callback_errors: int = 0


class RFTSensor(FTSensorController):
    """기존 FTSensorController에 안전·로깅용 수신 루프를 얹은 버전."""

    def __init__(self, port: str = "COM5", baud: int = 921600, press_sign: float = -1.0,
                 on_sample: Optional[SampleCallback] = None,
                 log_callback: Optional[Callable[[str], None]] = None,
                 read_timeout: float = 0.005, settle_s: float = 1.0,
                 nominal_rate_hz: Optional[float] = None,
                 serial_factory: Optional[Callable] = None):
        """
        Args:
            press_sign: 압자로 누를 때 Fz의 부호(±1). 누르는 힘을 양수로 바꾸는 데 쓴다.
            on_sample: (t, [Fx, Fy, Fz, Tx, Ty, Tz], overload). 수신 스레드에서 샘플마다 호출된다.
                오래 걸리는 일은 하지 말고 큐에 넣을 것.
            read_timeout: 시리얼 읽기 타임아웃 [s]. 짧을수록 끊김을 빨리 알 수 있다.
            settle_s: 포트를 연 뒤 기다리는 시간 (기존 코드의 1 s 대기).
            nominal_rate_hz: 센서 출력 주기를 알면 넣는다. USB가 여러 패킷을 한꺼번에 넘겨줄 때
                앞쪽 패킷의 시각을 이 주기만큼 앞당겨 추정한다. None이면 도착 시각을 그대로 쓴다.
            serial_factory: serial.Serial 대신 쓸 생성자 (테스트용).
        """
        super().__init__(port, baud, data_callback=None, log_callback=log_callback)
        self.press_sign = float(press_sign)
        self.on_sample = on_sample
        self.read_timeout = read_timeout
        self.settle_s = settle_s
        self.nominal_rate_hz = nominal_rate_hz
        self._serial_factory = serial_factory or _open_serial

        self.latest: List[float] = [0.0] * 6
        self.latest_t = 0.0
        self.last_rx = time.perf_counter()     # 마지막 F/T 패킷 도착 시각
        self.last_overload = 0
        self.stats = RFTStats()

        self._buf = bytearray()
        self._tx = threading.RLock()
        self._last_chunk_t: Optional[float] = None
        self._last_t = 0.0

    # ── 연결 ────────────────────────────────────────────────────
    def connect(self) -> bool:
        """기존 connect()와 같지만 타임아웃을 짧게 하고 시리얼 객체를 주입할 수 있게 했다."""
        try:
            self.ser = self._serial_factory(self.port, self.baud, timeout=self.read_timeout)
            if self.settle_s:
                time.sleep(self.settle_s)
            self.ser.reset_input_buffer()          # 연결 전에 쌓인 바이트 버림
            self.is_connected = True
            self.last_rx = time.perf_counter()
            self._log(f"RFT connected: {self.port} @ {self.baud} baud")
            return True
        except Exception as e:
            self._log(f"RFT connection failed: {e}")
            self.is_connected = False
            return False

    # ── 명령 ────────────────────────────────────────────────────
    def send_command(self, command: int, rate: int = 0):
        with self._tx:                             # 여러 스레드가 동시에 보내도 바이트가 섞이지 않게
            super().send_command(command, rate)

    def bias(self, on: bool):
        """바이어스(영점)를 명시적으로 켜거나 끈다. 접촉이 없는 상태에서 켤 것."""
        with self._tx:
            self.flag_bias = 0 if on else 1        # 기존 send_command(17)이 값을 뒤집어 보내므로 반대로 둔다
            self.send_command(CMD_BIAS)

    def set_bias(self, enable: bool = True):
        """기존 API 호환. 토글 상태와 상관없이 항상 보낸다."""
        self.bias(enable)

    def rezero(self, wait_s: float = 0.1):
        """끔 → 켬으로 현재 값을 새 영점으로 잡는다. 실행 스레드에서는 기다리는 동안
        watchdog을 kick해야 하므로 bias()를 직접 쓰는 편이 낫다."""
        self.bias(False)
        time.sleep(0.05)
        self.bias(True)
        time.sleep(wait_s)

    def read_single_data(self) -> Optional[List[float]]:
        """스트리밍 중에는 응답이 섞이므로 최신값을 돌려준다."""
        if self.is_streaming:
            return list(self.latest)
        return super().read_single_data()

    # ── 값 읽기 ─────────────────────────────────────────────────
    def fz_press(self) -> float:
        """누르는 힘 [N], 압축 = 양수."""
        return self.press_sign * self.latest[2]

    def latest_age(self) -> float:
        """마지막 F/T 패킷 이후 지난 시간 [s]."""
        return time.perf_counter() - self.last_rx

    def wait_for_data(self, timeout: float = 1.0) -> bool:
        """스트리밍 시작 후 첫 샘플(또는 새 샘플)이 올 때까지 기다린다."""
        n0 = self.stats.packets
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if self.stats.packets > n0:
                return True
            time.sleep(0.001)
        return False

    # ── 스트리밍 ────────────────────────────────────────────────
    def start_streaming(self) -> bool:
        if not self.is_connected:
            self._log("Sensor is not connected.")
            return False
        if self.is_streaming:
            self._log("Already streaming.")
            return False
        self.stop_event.clear()
        self.is_streaming = True                   # 스레드 시작 전에 올려 둔다 (바로 stop해도 멈추도록)
        self.stream_thread = threading.Thread(target=self._stream_loop, name="rft-rx", daemon=True)
        self.stream_thread.start()
        self._log("RFT streaming started")
        return True

    def _stream_loop(self):
        try:
            self._buf.clear()
            self.send_command(CMD_STREAM_START)
            self.last_rx = time.perf_counter()
            while not self.stop_event.is_set():
                try:
                    n = self.ser.in_waiting
                    chunk = self.ser.read(n if n else PACKET_LEN)
                    if chunk:                      # 기다리다 깨어난 경우 같은 묶음의 나머지도 마저 읽는다
                        more = self.ser.in_waiting
                        if more:
                            chunk += self.ser.read(more)
                except (serial.SerialException, OSError) as e:   # 케이블 분리 등
                    self._log(f"Receive stopped by a serial error: {e}")
                    break
                if not chunk:
                    continue                       # 끊김 판단은 last_rx를 보는 쪽(SafetyMonitor)이 한다
                t_rx = time.perf_counter()
                self._note_chunk(t_rx)
                self._buf += chunk
                ft_pkts = []
                for pkt in self._packets():
                    if pkt[0] == CMD_STREAM_START:
                        ft_pkts.append(pkt)
                    else:
                        self.stats.other_responses += 1
                if ft_pkts:
                    self._dispatch(ft_pkts, t_rx)
        except Exception as e:
            self._log(f"Streaming error: {e!r}")
        finally:
            try:
                self.send_command(CMD_STREAM_STOP)
            except Exception:
                pass
            self.is_streaming = False

    def _note_chunk(self, t_rx: float):
        self.stats.chunks += 1
        if self._last_chunk_t is not None:
            gap = t_rx - self._last_chunk_t
            if gap > self.stats.max_chunk_gap_s:
                self.stats.max_chunk_gap_s = gap
        self._last_chunk_t = t_rx

    def _packets(self):
        """버퍼에서 0x55 … 체크섬 … 0xAA 19 B 패킷을 잘라 data 16 B를 하나씩 내준다."""
        b = self._buf
        while len(b) >= PACKET_LEN:
            i = b.find(SOP)
            if i < 0:
                self.stats.dropped_bytes += len(b)
                b.clear()
                return
            if i:
                self.stats.dropped_bytes += i
                del b[:i]
                if len(b) < PACKET_LEN:
                    return
            if b[18] == EOP and b[17] == sum(b[1:17]) & 0xFF:
                pkt = bytes(b[1:17])
                del b[:PACKET_LEN]
                yield pkt
            else:
                self.stats.bad_frames += 1         # 데이터 중간의 0x55였거나 깨진 패킷 → 한 칸 밀고 다시 찾기
                self.stats.dropped_bytes += 1
                del b[:1]

    def _dispatch(self, ft_pkts, t_rx: float):
        n = len(ft_pkts)
        period = 1.0 / self.nominal_rate_hz if self.nominal_rate_hz else 0.0
        cb = self.on_sample
        for k, pkt in enumerate(ft_pkts):
            t = t_rx - (n - 1 - k) * period
            if t <= self._last_t:                  # 시각이 거꾸로 가지 않게
                t = self._last_t + 1e-6
            self._last_t = t
            ft = self.get_ft_data(pkt[1:13])
            overload = pkt[13]
            self.latest, self.latest_t, self.last_overload = ft, t, overload
            self.stats.packets += 1
            if cb is not None:
                try:
                    cb(t, ft, overload)
                except Exception as e:             # 콜백 오류로 수신 루프가 죽지 않게
                    self.stats.callback_errors += 1
                    if self.stats.callback_errors <= 5:
                        self._log(f"on_sample error: {e!r}")
        self.last_rx = t_rx
