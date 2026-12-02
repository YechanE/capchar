"""GW_Tactile 촉각 센서 수신 (XIAO ESP32-C3 호스트, USB CDC 콘솔).

GW_Tactile_Monitor v1.2.1 (cli/tactile_gui.py의 Link, cli/gw_tactile_i2c_host.py의 console_line)과
호스트 펌웨어 GW_Tactile_Host.ino v0.4의 콘솔 프로토콜을 그대로 따른다. 모니터 프로그램은 고치지 않는다.

경로: PC --USB CDC--> 호스트 콘솔 --I2C bus1/bus2--> 칩 4개(0x34..0x37) × 채널 4개(1, 2, 4, 5) = 탁셀 16개.
    bus1 = Tactile 1, bus2 = Tactile 2. 측정에는 한 보드(bus)를 쓴다 (config cap.bus, 기본 auto = 칩이 많은 쪽).
수신: `grid s` 스트리밍. 프레임 = A5 5A | n | us(u32 LE) | n × [bus addr raw24]. raw24 = 6채널 × int32 BE.
    us는 시각이 아니라 그 프레임의 I2C 통신 시간(약 8 ms)이다. 호스트 시계가 없으므로 프레임 시각은 PC가 받은 시각이고,
    한 번에 여러 프레임이 오면 앞 프레임을 주기만큼 앞당긴다. 값은 칩이 낸 raw(정수)를 그대로 넘긴다
    (칩 FW 1.5는 raw만 낸다. diff · ΔC/C₀는 화면과 분석이 계산).
    ESP32-C3가 아닌 호스트(STM 콘솔)는 모니터처럼 `grid r` 한 줄 명령으로 폴백한다.
탁셀 번호: 모니터 히트맵의 r·c (CHIP_BLOCK · CH_POS, 09-28 TYPE-H SENSOR R1.0 보드 실측)를 회전 rot(시계 방향 90° 단위)과
    좌우 뒤집기 mirror로 CapChar 탁셀 격자(탁셀 1 = 왼쪽 위, 1 → 4 = u, 1 → 13 = v)에 놓는다. 기본은 모니터와 같음.
칩 설정(gain, FS Search, Cal, Flash Save)은 GW_Tactile Monitor에서 미리 하고 닫은 뒤 이 프로그램을 켠다
    (같은 포트를 두 프로그램이 동시에 쓸 수 없다). 여기서는 설정 명령을 보내지 않는다.

on_frame(t, frame_id, values[16], extra) — values는 탁셀 1 … 16 순서, 없는 칩의 칸은 NaN.
    extra = (scan_us, t_rx): 그 프레임의 I2C 통신 시간 [µs], PC가 받은 시각.
"""

from __future__ import annotations

import math
import re
import struct
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

CHIP_BLOCK = {0x34: (1, 1), 0x35: (1, 0), 0x36: (0, 1), 0x37: (0, 0)}   # 칩 → 2×2 블록 (row, col)
CH_POS = {1: (0, 0), 2: (1, 0), 4: (0, 1), 5: (1, 1)}                 # 칩 안 채널 → 2×2
CHS = (1, 2, 4, 5)
ADDRS = (0x34, 0x35, 0x36, 0x37)
BUSES = (1, 2)
BAUDS = (115200, 230400, 460800, 921600)    # 호스트 부팅 기본 115200
ESPRESSIF_VID = 0x303A                      # XIAO ESP32-C3 USB Serial/JTAG
PROMPT = b"\r\n> "
ORIENTATIONS = [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)]


def crc16_xmodem(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def grid_pos(addr: int, ch: int) -> Tuple[int, int]:
    """모니터 히트맵의 (row, col). r0c0 = 왼쪽 위."""
    br, bc = CHIP_BLOCK[addr]
    r, c = CH_POS[ch]
    return br * 2 + r, bc * 2 + c


def orient(r: int, c: int, rot: int = 0, mirror: bool = False, n: int = 4) -> Tuple[int, int]:
    """모니터 칸 (r, c) → CapChar 탁셀 격자 칸. 먼저 좌우 뒤집고, 시계 방향으로 rot × 90° 돌린다."""
    if mirror:
        c = n - 1 - c
    for _ in range(rot % 4):
        r, c = c, n - 1 - r
    return r, c


def taxel_cells(rot: int = 0, mirror: bool = False) -> List[Tuple[int, int, int, int]]:
    """탁셀 1 … 16마다 (모니터 r, 모니터 c, 칩 주소, 채널)."""
    out: List[Optional[Tuple[int, int, int, int]]] = [None] * 16
    for addr in ADDRS:
        for ch in CHS:
            r, c = grid_pos(addr, ch)
            tr, tc = orient(r, c, rot, mirror)
            out[tr * 4 + tc] = (r, c, addr, ch)
    return out                                       # type: ignore[return-value]


def orientation_name(rot: int, mirror: bool) -> str:
    base = ["same as monitor", "rotated 90° clockwise", "rotated 180°", "rotated 90° counter-clockwise"][rot % 4]
    return ("mirrored left–right, then " + base) if mirror and rot % 4 else ("mirrored left–right" if mirror else base)


def parse_stream(buf: bytes) -> Tuple[List[Tuple[Dict[Tuple[int, int], bytes], int]], bytes]:
    """`grid s` 수신 바이트 → ([({(bus, addr): raw24}, scan_us), …], 남은 바이트). 모니터 Link._read_frame과 같은 재동기."""
    frames = []
    rx = buf
    while True:
        i = rx.find(b"\xa5\x5a")
        if i < 0:
            return frames, rx[-1:]                   # 매직 첫 바이트가 끝에 걸려 있을 수 있음
        if len(rx) < i + 7:
            return frames, rx[i:]
        n = rx[i + 2]
        if n > 8:                                    # 데이터 속 우연한 매직 → 다음 위치에서 다시 찾기
            rx = rx[i + 2:]
            continue
        size = 7 + n * 26
        if len(rx) < i + size:
            return frames, rx[i:]
        f = rx[i:i + size]
        rx = rx[i + size:]
        res = {(f[7 + k * 26], f[8 + k * 26]): bytes(f[9 + k * 26:33 + k * 26]) for k in range(n)}
        frames.append((res, struct.unpack_from("<I", f, 3)[0]))


def parse_grid_r(text: str) -> Tuple[Dict[Tuple[int, int], bytes], Optional[int]]:
    """`grid r` 응답 → ({(bus, addr): raw24}, scan_us). CRC가 맞는 칩만."""
    res: Dict[Tuple[int, int], bytes] = {}
    us = None
    for line in text.splitlines():
        m = re.match(r"G(\d) ([0-9A-F]{2}) ([0-9a-f]+)$", line.strip())
        if m:
            d = bytes.fromhex(m.group(3))
            n = d[1] if len(d) > 1 else 0
            if len(d) >= 4 + n and crc16_xmodem(d[:2 + n]) == ((d[2 + n] << 8) | d[3 + n]):
                res[(int(m.group(1)), int(m.group(2), 16))] = d[2:2 + n]
        m = re.search(r"grid: \d+ chip\(s\), \d+ ms \((\d+) us\)", line)
        if m:
            us = int(m.group(1))
    return res, us


def frame_values(res: Dict[Tuple[int, int], bytes], bus: int, cells) -> List[float]:
    """한 프레임 → 탁셀 1 … 16의 raw. 그 칩이 없으면 NaN."""
    vals = []
    for (_, _, addr, ch) in cells:
        p = res.get((bus, addr))
        vals.append(float(struct.unpack_from(">i", p, ch * 4)[0]) if p is not None and len(p) >= 24 else math.nan)
    return vals


def find_port(preferred: str = "") -> str:
    """설정한 포트가 있으면 그것, 없으면 Espressif USB 장치(VID 0x303A)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if preferred and preferred != "auto" and any(p.device == preferred for p in ports):
        return preferred
    esp = [p.device for p in ports if p.vid == ESPRESSIF_VID]
    if esp:
        return sorted(esp)[0]
    return preferred if preferred and preferred != "auto" else ""


class GWTactile:
    """연결 · 스트리밍 스레드. connect()는 막힌다(수 초). start()로 수신 스레드를 돌린다."""

    def __init__(self, port: str, baud: int = 115200, bus="auto", on_frame: Optional[Callable] = None,
                 log: Optional[Callable[[str], None]] = None, rot: int = 0, mirror: bool = False,
                 serial_factory: Optional[Callable] = None, latency_s: float = 0.0):
        self.port_cfg = port
        self.port = port
        self.want_baud = int(baud)
        self.bus_cfg = bus
        self.on_frame = on_frame
        self._log = log or (lambda s: None)
        self._serial_factory = serial_factory
        self.latency_s = float(latency_s)
        self.ser = None
        self.baud = 0
        self.host = ""
        self.chips: Dict[int, List[int]] = {}
        self.bus = 1
        self.rot, self.mirror = int(rot) % 4, bool(mirror)
        self._cells = taxel_cells(self.rot, self.mirror)
        self.lock = threading.Lock()                 # 콘솔은 한 번에 한 명령
        self.streaming = False
        self.rx = b""
        self.connected = False
        self.error: Optional[str] = None
        self.frames = 0
        self.fps = 0.0
        self.period = 0.0
        self.scan_us = 0
        self.last_t = 0.0
        self._thread: Optional[threading.Thread] = None
        self._alive = False
        self.on_info: Optional[Callable[[dict], None]] = None   # 연결 · 설정 · 프레임 속도가 바뀌면 (meta.json)

    # ── 콘솔 ─────────────────────────────────────────────────────
    def _pace(self) -> float:
        return 0.0 if self.host == "ESP32-C3" else 0.003

    def console_line(self, line: str, timeout: float = 2.0) -> str:
        """한 줄 보내고 프롬프트("\\r\\n> ")가 올 때까지 모은다 (gw_tactile_i2c_host.console_line)."""
        ser = self.ser
        ser.reset_input_buffer()
        pace = self._pace()
        if pace:                                     # STM 콘솔: 1바이트 폴링 + 블로킹 에코 → 문자당 페이싱
            for ch in (line + "\r").encode():
                ser.write(bytes([ch]))
                time.sleep(pace)
        else:
            ser.write((line + "\r").encode())
        end = time.time() + timeout
        buf = b""
        while time.time() < end:
            buf += ser.read(ser.in_waiting or 1)
            if buf.endswith(PROMPT):
                break
        return buf.decode(errors="replace")

    def _open_at(self, baud: int):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        if self._serial_factory:
            ser = self._serial_factory()
        else:
            import serial
            ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = baud
        ser.timeout = 0.05
        ser.rts = False                              # ESP32-C3 USB CDC: RTS가 켜진 채 DTR이 떨어지면 리셋 → 보드 전원 재투입
        ser.open()
        self.ser = ser
        ser.write(b"\r")                             # 이전 세션의 스트리밍이 남아 있으면 멈춘다
        time.sleep(0.2)
        ser.reset_input_buffer()

    def _answers(self, baud: int) -> bool:
        m = re.search(r"baud (\d+)\r", self.console_line("baud", timeout=0.6))
        return bool(m) and int(m.group(1)) == baud

    def _detect_host(self):
        self.host = ""
        esp = "GW_Tactile host" in self.console_line("ver", timeout=0.6)
        self.host = "ESP32-C3" if esp else "generic"

    def _scan(self) -> Dict[int, List[int]]:
        found = {}
        for b in BUSES:
            self.console_line(f"bus {b}")
            out = self.console_line("scan", timeout=15.0)
            found[b] = sorted(a for a in (int(x, 16) for x in re.findall(r"ACK 0x([0-9A-F]{2})", out)) if a in ADDRS)
        return found

    def _pick_bus(self) -> int:
        if str(self.bus_cfg) in ("1", "2"):
            return int(self.bus_cfg)
        return max(BUSES, key=lambda b: (len(self.chips.get(b, [])), -b))

    # ── 연결 ─────────────────────────────────────────────────────
    def connect(self) -> dict:
        """호스트가 지금 쓰는 속도를 찾아 열고, 버스마다 칩을 찾는다. 실패하면 예외 (status()의 error에도 남음)."""
        self.stop()
        self.error = None
        try:
            self.port = find_port(self.port_cfg) if not self._serial_factory else self.port_cfg
            if not self.port:
                raise RuntimeError("No sensor host found (no Espressif USB device; set cap.port_linux / cap.port)")
            with self.lock:
                self.host = "generic"
                for b in BAUDS:
                    self._open_at(b)
                    self.console_line("", timeout=0.3)
                    if self._answers(b):
                        self.baud = b
                        break
                else:
                    self._open_at(115200)
                    self.baud = 115200
                    if "kHz" not in self.console_line("clk", timeout=0.6):
                        raise RuntimeError(f"No reply from the sensor host console on {self.port}")
                self._detect_host()
                self.chips = self._scan()
            self.bus = self._pick_bus()
            if not self.chips.get(self.bus):
                raise RuntimeError(f"No sensor chips found on bus {self.bus} "
                                   f"(bus 1: {len(self.chips.get(1, []))}, bus 2: {len(self.chips.get(2, []))})")
            self.connected = True
            self._log(f"Tactile sensor connected: {self.port} @ {self.baud} · host {self.host} · bus {self.bus} · "
                      f"chips {' '.join(f'0x{a:02X}' for a in self.chips[self.bus])}")
            self._info()
            return self.status()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
            self._close_port()
            raise

    def _close_port(self):
        ser, self.ser = self.ser, None
        self.connected = False
        self.streaming = False
        if ser is None:
            return
        try:
            if self.baud not in (0, 115200):         # 다른 도구(모니터 CLI)가 115200을 가정한다
                ser.write(b"\r")
                time.sleep(0.05)
                ser.write(b"baud 115200\r")
                time.sleep(0.05)
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass

    # ── 스트리밍 ─────────────────────────────────────────────────
    def _stream_start(self) -> bool:
        ser = self.ser
        ser.reset_input_buffer()
        ser.write(b"grid s\r")
        buf, end = b"", time.time() + 2.0
        while time.time() < end and b"stream: start\r\n" not in buf:
            buf += ser.read(ser.in_waiting or 1)
        self.streaming = b"stream: start\r\n" in buf
        self.rx = buf.split(b"stream: start\r\n", 1)[1] if self.streaming else b""
        return self.streaming

    def _stream_stop(self):
        ser = self.ser
        ser.write(b"\r")                              # 호스트는 어떤 바이트든 받으면 멈춘다
        buf, end = b"", time.time() + 2.0
        while time.time() < end and not (b"stream: stopped" in buf and buf.endswith(PROMPT)):
            buf += ser.read(ser.in_waiting or 1)
        self.streaming = False
        self.rx = b""

    def start(self):
        if not self.connected or (self._thread and self._thread.is_alive()):
            return
        self._alive = True
        self._thread = threading.Thread(target=self._run, name="gw-tactile", daemon=True)
        self._thread.start()

    def stop(self):
        self._alive = False
        th = self._thread
        if th and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        self._thread = None
        if self.ser is not None:
            try:
                with self.lock:
                    if self.streaming:
                        self._stream_stop()
            except Exception:
                pass
            self._close_port()

    def _emit(self, t: float, res, scan_us: int, t_rx: float):
        vals = frame_values(res, self.bus, self._cells)
        fid = self.frames
        self.frames += 1
        self.scan_us = int(scan_us or 0)
        if self.on_frame:
            try:
                self.on_frame(t, fid, vals, (self.scan_us, t_rx))
            except Exception:
                pass

    def _rate(self, t_rx: float, n: int):
        if self.last_t and n:
            dt = (t_rx - self.last_t) / n
            self.period = dt if not self.period else 0.9 * self.period + 0.1 * dt
            self.fps = 1.0 / self.period if self.period > 0 else 0.0
        if n:
            self.last_t = t_rx

    def _run(self):
        idle_since = time.perf_counter()
        last_info = 0.0
        restarts = 0
        while self._alive:
            try:
                with self.lock:
                    if self.host != "ESP32-C3":     # 폴백: 한 줄 명령으로 한 프레임
                        res, us = parse_grid_r(self.console_line("grid r", timeout=5.0))
                        t_rx = time.perf_counter()
                        got = [(res, us or 0)] if res else []
                    else:
                        if not self.streaming and not self._stream_start():
                            raise TimeoutError("Sensor host did not start streaming")
                        data = self.ser.read(self.ser.in_waiting or 1)
                        t_rx = time.perf_counter()
                        got, self.rx = parse_stream(self.rx + data) if data else ([], self.rx)
            except Exception as e:                   # 케이블이 빠짐 등: 알리고 멈춘다 (Reconnect로 다시)
                if not self._alive:
                    break
                self.error = f"Sensor link lost: {type(e).__name__}: {e}"
                self._log(self.error)
                self._close_port()
                self._alive = False
                break
            if got:
                restarts = 0
                idle_since = t_rx
                self._rate(t_rx, len(got))
                period = self.period or 0.0
                for k, (res, us) in enumerate(got):
                    t = t_rx - (len(got) - 1 - k) * period - self.latency_s   # 한 번에 온 앞 프레임은 주기만큼 앞으로
                    self._emit(t, res, us, t_rx)
                if self.error and self.error.startswith("No frames"):
                    self.error = None
                if t_rx - last_info > 5.0:           # 프레임 속도를 meta.json에 (처음과 5 s마다)
                    last_info = t_rx
                    self._info()
            elif time.perf_counter() - idle_since > 1.0:   # 1 s 동안 프레임 없음 → 스트리밍을 다시 시작
                restarts += 1
                idle_since = time.perf_counter()
                self.error = f"No frames from the sensor host for {restarts} s"
                try:
                    with self.lock:
                        self._stream_stop()
                except Exception:
                    pass

    # ── 설정 · 상태 ──────────────────────────────────────────────
    def set_options(self, bus=None, rot=None, mirror=None) -> dict:
        if bus is not None:
            bus = int(bus)
            if bus not in BUSES:
                raise ValueError("bus must be 1 or 2")
            if self.connected and not self.chips.get(bus):
                raise ValueError(f"No sensor chips on bus {bus}")
            self.bus = self.bus_cfg = bus                # 다시 연결해도 고른 보드를 쓴다
        if rot is not None:
            self.rot = int(rot) % 4
        if mirror is not None:
            self.mirror = bool(mirror)
        self._cells = taxel_cells(self.rot, self.mirror)   # 한 번에 바꿔 수신 스레드가 반쯤 바뀐 표를 안 보게
        self._info()
        return self.status()

    def meta(self) -> dict:
        return {"source": "GW_Tactile", "port": self.port, "host": self.host, "baud": self.baud,
                "bus": self.bus, "chips": {str(b): [f"0x{a:02X}" for a in v] for b, v in self.chips.items()},
                "frame_hz": round(self.fps, 1) if self.fps else None,
                "orientation": {"rot_cw_90": self.rot, "mirror": self.mirror,
                                "text": orientation_name(self.rot, self.mirror)},
                "taxel_cells": [{"taxel": i + 1, "monitor": f"T{self.bus}_r{r}c{c}", "addr": f"0x{a:02X}", "ch": ch}
                                for i, (r, c, a, ch) in enumerate(self._cells)],
                "values": "raw counts from the chip (FW 1.5 raw only); missing chip = blank",
                "time": "t = PC time the frame arrived (earlier frames of one USB read moved back by the frame period)"
                        f" minus latency_s {self.latency_s:g}; scan_us = that frame's I2C read time"}

    def _info(self):
        if self.on_info:
            try:
                self.on_info(self.meta())
            except Exception:
                pass

    def status(self) -> dict:
        return {"source": "GW_Tactile", "connected": self.connected, "streaming": self.streaming,
                "port": self.port or self.port_cfg, "host": self.host, "baud": self.baud,
                "chips": {b: list(v) for b, v in self.chips.items()}, "bus": self.bus,
                "rot": self.rot, "mirror": self.mirror, "fps": round(self.fps, 1), "frames": self.frames,
                "scan_us": self.scan_us, "error": self.error,
                "cells": [list(x) for x in self._cells]}
