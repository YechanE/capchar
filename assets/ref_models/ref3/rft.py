# -*- coding: utf-8 -*-
"""RFT (Robotous) F/T 센서 최소 드라이버 — ref_RFTsensorcode/FT_sensor_controller.py 의 프로토콜을 그대로 따름.

명령 패킷 11B : 55 | cmd | p1..p7 | checksum(1..8 합 %256) | AA
응답 패킷 19B : 55 | id  | data 15B             | checksum(1..16 합 %256) | AA
  스트리밍 응답 id = 11, data[0:6] = Fx Fy Fz (int16 BE /50 N), data[6:12] = Tx Ty Tz (int16 BE /2000 Nm)
"""
import struct
import time
import serial

CMD_START, CMD_STOP, CMD_RATE, CMD_BIAS = 11, 12, 15, 17

# 출력 속도 코드 (cmd 15 의 p1). RFT 매뉴얼 표 기준 — 실제 속도는 collect.py 상태줄의 Hz 로 확인할 것.
RATE_CODES = {1: 10, 2: 20, 3: 50, 4: 100, 5: 200, 6: 333, 7: 500, 8: 1000}


class RFT:
    def __init__(self, port, baud=921600):
        self.ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(1.0)                     # 열자마자 보낸 명령은 무시됨 (실측) — ref 코드와 같은 대기
        self.buf = b""

    def cmd(self, c, p1=0):
        msg = bytearray(11)
        msg[0], msg[1], msg[2] = 0x55, c, p1
        msg[9] = sum(msg[1:9]) % 256
        msg[10] = 0xAA
        self.ser.write(msg)

    def start(self):            self.cmd(CMD_START)
    def stop(self):             self.cmd(CMD_STOP)
    def set_rate(self, code):   self.cmd(CMD_RATE, code)

    def bias(self):
        """현재 값을 0 으로 (해제 후 다시 설정 -> 매번 현재 값 기준으로 새로 잡힘)."""
        self.cmd(CMD_BIAS, 0)
        self.cmd(CMD_BIAS, 1)

    def read(self):
        """버퍼에 도착한 스트리밍 패킷들을 파싱 -> [[Fx,Fy,Fz,Tx,Ty,Tz], ...] (도착 순서)."""
        self.buf += self.ser.read(self.ser.in_waiting or 1)
        return parse(self)

    def close(self):
        try:
            self.stop()
        finally:
            self.ser.close()


def parse(obj):
    """obj.buf 에서 완결된 패킷을 모두 꺼냄. 남은 조각은 obj.buf 에 유지. obj.bad 에 오류 수 누적."""
    out, b = [], obj.buf
    while True:
        i = b.find(b"\x55")
        if i < 0:
            b = b""
            break
        if len(b) < i + 19:
            b = b[i:]
            break
        p = b[i:i + 19]
        if p[18] != 0xAA or p[17] != sum(p[1:17]) % 256:
            obj.bad = getattr(obj, "bad", 0) + 1
            b = b[i + 1:]                   # 데이터 속 우연한 0x55 -> 한 바이트 밀고 재동기
            continue
        if p[1] == CMD_START:
            v = struct.unpack(">6h", p[2:14])
            out.append([v[0] / 50.0, v[1] / 50.0, v[2] / 50.0, v[3] / 2000.0, v[4] / 2000.0, v[5] / 2000.0])
        b = b[i + 19:]                      # 다른 id(설정 응답 등)는 버림
    obj.buf = b
    return out
