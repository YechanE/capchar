"""가짜 GW_Tactile 호스트 (XIAO ESP32-C3 펌웨어 v0.4의 콘솔을 흉내 내는 직렬 포트).

drivers/gw_tactile.GWTactile의 serial_factory로 넘겨 실제 센서 없이 연결 · 스트리밍을 시험한다.
GW_Tactile_Host.ino와 같은 글자를 낸다: 에코, 줄 끝 "\\r\\n> ", ver · baud · bus · scan · clk · grid r · grid s.
grid s 중에는 아무 바이트나 받으면 멈추고 "\\r\\nstream: stopped\\r\\n" 뒤 프롬프트를 낸다 (받은 바이트는 버림).

값: raw(bus, addr, ch, t) 함수 (기본: 400000 + 작은 잡음). press(bus, r, c) 로 모니터 칸 하나를 눌러 볼 수 있다.
"""

from __future__ import annotations

import random
import struct
import threading
import time
from typing import Callable, Dict, List, Optional

from drivers.gw_tactile import ADDRS, CHS, crc16_xmodem, grid_pos


class FakeGWHost:
    def __init__(self, chips: Optional[Dict[int, List[int]]] = None, fps: float = 120.0, scan_us: int = 8100,
                 raw: Optional[Callable[[int, int, int, float], int]] = None, version: str = "0.4", seed: int = 1):
        self.chips = chips if chips is not None else {1: list(ADDRS), 2: []}
        self.fps = fps
        self.scan_us = scan_us
        self.version = version
        self._rng = random.Random(seed)
        self.raw = raw or self._default_raw
        self.pressed: Dict[tuple, int] = {}          # (bus, r, c) → 더할 값
        self.opened = 0                              # 몇 번 열었나 (시험)
        self.lines: List[str] = []                   # 받은 명령 줄 (시험: 설정 명령을 보내지 않았는지)
        self.dead = False                            # True면 아무것도 보내지 않는다 (링크가 죽은 경우)
        self.unplug = False                          # True면 read가 OSError (케이블 빠짐)

    def _default_raw(self, bus, addr, ch, t):
        r, c = grid_pos(addr, ch)
        return 400000 + 1000 * (r * 4 + c) + self._rng.randint(-1500, 1500) + self.pressed.get((bus, r, c), 0)

    def press(self, bus: int, r: int, c: int, amount: int = 300000):
        self.pressed[(bus, r, c)] = amount

    def release(self):
        self.pressed.clear()

    def serial(self):
        """GWTactile(serial_factory=host.serial)."""
        return _FakeSerial(self)


class _FakeSerial:
    def __init__(self, host: FakeGWHost):
        self.h = host
        self.port = None
        self.baudrate = 115200
        self.timeout = 0.05
        self.rts = True
        self.is_open = False
        self._out = bytearray()
        self._line = ""
        self._lock = threading.Lock()
        self._streaming = False
        self._t_next = 0.0

    # ── pyserial 흉내 ─────────────────────────────────────────────
    def open(self):
        self.is_open = True
        self.h.opened += 1

    def close(self):
        self.is_open = False

    def reset_input_buffer(self):
        with self._lock:
            self._out.clear()

    @property
    def in_waiting(self) -> int:
        self._produce()
        with self._lock:
            return len(self._out)

    def read(self, n: int = 1) -> bytes:
        if self.h.unplug:
            raise OSError("device disconnected")
        end = time.perf_counter() + (self.timeout or 0)
        while True:
            self._produce()
            with self._lock:
                if self._out:
                    d = bytes(self._out[:n])
                    del self._out[:n]
                    return d
            if time.perf_counter() >= end:
                return b""
            time.sleep(0.001)

    def write(self, data: bytes) -> int:
        if self.h.unplug:
            raise OSError("device disconnected")
        for b in data:
            self._byte(b)
        return len(data)

    # ── 펌웨어 흉내 ───────────────────────────────────────────────
    def _say(self, s):
        if self.h.dead:
            return
        with self._lock:
            self._out += s.encode() if isinstance(s, str) else s

    def _byte(self, b: int):
        if self._streaming:                          # 스트리밍 중: 아무 바이트나 받으면 멈춤 (받은 바이트는 버림)
            self._streaming = False
            self._say("\r\nstream: stopped\r\n\r\n> ")
            return
        ch = chr(b)
        if ch in "\r\n":
            if self._line:
                self._say("\r\n")
                line, self._line = self._line, ""
                self.h.lines.append(line)
                self._run(line)
                if self._streaming:                  # grid s: 프롬프트는 멈춘 뒤에
                    return
            self._say("\r\n> ")
        else:
            self._line += ch
            self._say(ch)                            # 에코

    def _run(self, line: str):
        h = self.h
        p = line.split()
        cmd, args = p[0], p[1:]
        if cmd == "ver":
            self._say(f"GW_Tactile host v{h.version}\r\n")
        elif cmd == "baud":
            self._say(f"baud {args[0]} : switching\r\n" if args else f"baud {self.baudrate}\r\n")
        elif cmd == "bus":
            if args:
                self.bus = int(args[0])
            self._say(f"bus {getattr(self, 'bus', 1)}\r\n")
        elif cmd == "scan":
            bus = getattr(self, "bus", 1)
            for a in h.chips.get(bus, []):
                self._say(f"  ACK 0x{a:02X}\r\n")
            self._say(f"scan bus{bus}: {len(h.chips.get(bus, []))} device(s)\r\n")
        elif cmd == "clk":
            self._say(f"clk bus{getattr(self, 'bus', 1)} 400 kHz\r\n")
        elif cmd == "grid" and args[:1] == ["s"]:
            self._say("stream: start\r\n")
            self._streaming = True
            self._t_next = time.perf_counter()
        elif cmd == "grid":
            n, out = 0, ""
            for a in ADDRS:
                for b in (1, 2):
                    out += f"G{b} {a:02X} "
                    if a in h.chips.get(b, []):
                        body = bytes([0x21, 24]) + self._payload(b, a)
                        c = crc16_xmodem(body)
                        out += (body + bytes([c >> 8, c & 0xFF])).hex()
                        n += 1
                    else:
                        out += "-"
                    out += "\r\n"
            out += f"grid: {n} chip(s), {(h.scan_us + 500) // 1000} ms ({h.scan_us} us)\r\n"
            self._say(out)
        else:
            self._say(f"? unknown '{cmd}' (type 'help')\r\n")

    def _payload(self, bus: int, addr: int) -> bytes:
        t = time.perf_counter()
        vals = [0] * 6
        for ch in CHS:
            vals[ch] = int(self.h.raw(bus, addr, ch, t))
        return struct.pack(">6i", *vals)

    def _frame(self) -> bytes:
        h = self.h
        parts = [bytes([b, a]) + self._payload(b, a) for a in ADDRS for b in (1, 2) if a in h.chips.get(b, [])]
        return b"\xa5\x5a" + bytes([len(parts)]) + struct.pack("<I", h.scan_us) + b"".join(parts)

    def _produce(self):
        if not self._streaming or self.h.dead:
            return
        now = time.perf_counter()
        k = 0
        while self._t_next <= now and k < 50:
            self._say(self._frame())
            self._t_next += 1.0 / self.h.fps
            k += 1
