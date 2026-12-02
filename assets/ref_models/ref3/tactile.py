# -*- coding: utf-8 -*-
"""GW_Tactile 스트리밍 리더 — 연결/스캔은 ref 패키지의 Link 를 그대로 쓰고, 프레임 파싱만 여기서.

ESP32-C3 호스트 `grid s` 프레임 : A5 5A | n | us(u32 LE, 이 프레임 통신에 걸린 시간 — 타임스탬프 아님) | n x [bus, addr, raw 24B = 6ch x int32 BE]
"""
import os, re, sys, struct

_CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "ref_Tactilesensorcode", "GW_Tactile_Monitor_v1.2.1", "cli")
sys.path.insert(0, _CLI)
from tactile_gui import Link, ADDRS, CHS  # noqa: E402

CELLS_PER_BOARD = len(ADDRS) * len(CHS)    # 4 chips x 4 ch = 16


def cell_names(bus):
    return ["b%d_%02X_ch%d" % (bus, a, c) for a in ADDRS for c in CHS]


class Tactile:
    def __init__(self, port, bus=None):
        """bus=None 이면 bus1, bus2 를 스캔해서 칩 4개가 다 있는 쪽을 쓴다."""
        self.link = Link()
        if not self.link.open(port):
            raise IOError("no tactile host console on %s" % port)
        if self.link.host != "ESP32-C3":
            raise IOError("host is '%s' — 스트리밍(grid s)은 ESP32-C3 호스트만 지원" % self.link.host)
        found = {}
        for b in ([bus] if bus else (1, 2)):
            out = self.link.bus_cmd(b, "scan", timeout=15.0)
            found[b] = sorted(int(x, 16) for x in re.findall(r"ACK 0x([0-9A-F]{2})", out))
            if all(a in found[b] for a in ADDRS):
                self.bus, self.chips = b, found[b]
                break
        else:
            raise IOError("칩 4개(34~37)가 다 있는 bus 없음: " +
                          ", ".join("bus%d=%s" % (b, " ".join("%02X" % a for a in c) or "none") for b, c in found.items()))
        self.ser = self.link.ser
        self.buf = b""

    def start(self):
        self.link._stream_start()
        if not self.link.streaming:
            raise IOError("grid s stream did not start")
        self.buf = self.link.rx

    def read(self):
        """도착한 프레임들 -> [(comm_us, [16 raw]), ...]. 이 보드 칩이 하나라도 빠진 프레임은 버림."""
        self.buf += self.ser.read(self.ser.in_waiting or 1)
        return parse(self)

    def close(self):
        try:
            self.link._stream_stop()
        except Exception:
            pass
        self.link.close()


def parse(obj):
    out, b = [], obj.buf
    while True:
        i = b.find(b"\xa5\x5a")
        if i < 0:
            b = b[-1:]
            break
        if len(b) < i + 7:
            b = b[i:]
            break
        n = b[i + 2]
        if n > 8:                                   # 데이터 속 우연한 매직 -> 재동기
            b = b[i + 2:]
            continue
        L = 7 + n * 26
        if len(b) < i + L:
            b = b[i:]
            break
        f = b[i:i + L]
        b = b[i + L:]
        us = struct.unpack_from("<I", f, 3)[0]
        chips = {(f[7 + k * 26], f[8 + k * 26]): f[9 + k * 26:33 + k * 26] for k in range(n)}
        try:
            vals = [struct.unpack_from(">i", chips[(obj.bus, a)], c * 4)[0] for a in ADDRS for c in CHS]
        except KeyError:
            obj.bad = getattr(obj, "bad", 0) + 1
            continue
        out.append((us, vals))
    obj.buf = b
    return out
