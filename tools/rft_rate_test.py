"""RFT 수신률·지연 측정 (계획서 §12 P1 완료 기준).

실제 센서:  python -m tools.rft_rate_test --port COM5 --seconds 600
Ubuntu:     python -m tools.rft_rate_test --port /dev/ttyUSB0 --seconds 600
가짜 센서:  python -m tools.rft_rate_test --mock --seconds 5
USB 묶음 지연 흉내:  python -m tools.rft_rate_test --mock --usb-latency-ms 16

결과에서 볼 것
- 수신률: 센서 출력 주기와 맞는지
- 묶음 간격: 데이터가 몇 ms마다 한꺼번에 들어오는지. 8 ms를 넘으면 USB latency timer를 의심
- 깨진 패킷·버린 바이트: 0이 정상. 계속 늘면 케이블·접지·baud 설정 확인
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from drivers.rft_sensor import RFTSensor


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="RFT 수신률·지연 측정")
    ap.add_argument("--port", default="COM5" if sys.platform == "win32" else "/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--rate-code", type=int, default=None, help="명령 15로 보낼 출력 주기 코드 (매뉴얼 표)")
    ap.add_argument("--mock", action="store_true", help="가짜 센서로 실행")
    ap.add_argument("--mock-rate", type=float, default=1000.0)
    ap.add_argument("--usb-latency-ms", type=float, default=0.0, help="가짜 센서의 USB 묶음 간격")
    args = ap.parse_args(argv)

    arrivals = []
    factory = None
    if args.mock:
        from sim.mock_rft import MockRFTSerial
        factory = MockRFTSerial(rate_hz=args.mock_rate, usb_latency_s=args.usb_latency_ms / 1e3).factory()

    s = RFTSensor(args.port, args.baud, on_sample=lambda t, ft, ov: arrivals.append(t),
                  log_callback=lambda m: print(f"  [센서] {m}"),
                  settle_s=0 if args.mock else 1.0, serial_factory=factory)
    if not s.connect():
        return 2
    if args.rate_code is not None:
        s.set_data_rate(args.rate_code)
        time.sleep(0.1)
    s.start_streaming()
    if not s.wait_for_data(2.0):
        print("2 s 동안 데이터가 오지 않음: 포트, baud, 전원, 명령 11 응답을 확인하세요.")
        s.disconnect()
        return 3

    t0 = time.perf_counter()
    try:
        while (el := time.perf_counter() - t0) < args.seconds:
            time.sleep(min(1.0, args.seconds - el))
            print(f"  {time.perf_counter() - t0:6.1f} s  패킷 {s.stats.packets:>8,}  깨진 패킷 {s.stats.bad_frames}")
    except KeyboardInterrupt:
        print("  중단됨")
    s.stop_streaming()
    s.disconnect()

    st = s.stats
    if len(arrivals) < 2:
        print("샘플이 너무 적습니다.")
        return 3
    span = arrivals[-1] - arrivals[0]
    rate = (len(arrivals) - 1) / span
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    chunk_gaps = [g for g in gaps if g > 1e-4]          # 같은 묶음 안의 패킷은 도착 시각이 같다
    print()
    print(f"측정 시간        {span:8.2f} s")
    print(f"패킷             {len(arrivals):8,}")
    print(f"평균 수신률      {rate:8.1f} Hz")
    if chunk_gaps:
        print(f"묶음 간격        중앙값 {statistics.median(chunk_gaps) * 1e3:.2f} ms · "
              f"99% {pct(chunk_gaps, 0.99) * 1e3:.2f} ms · 최대 {max(chunk_gaps) * 1e3:.2f} ms")
        print(f"묶음당 패킷      평균 {len(arrivals) / (len(chunk_gaps) + 1):.1f}개")
    print(f"깨진 패킷        {st.bad_frames}")
    print(f"버린 바이트      {st.dropped_bytes}")
    print(f"다른 응답        {st.other_responses}")
    print()
    if st.max_chunk_gap_s > 0.008:
        print(f"[주의] 데이터가 최대 {st.max_chunk_gap_s * 1e3:.1f} ms 간격으로 묶여 들어옵니다. 그만큼 비상정지 판단이 늦어집니다.")
        print("       FTDI 변환기라면 장치 관리자 → 포트 → 포트 설정 → 고급 → Latency Timer를 1 ms로 바꾸세요.")
    if st.bad_frames:
        print("[주의] 깨진 패킷이 있습니다. 케이블, 접지, baud 설정을 확인하세요.")
    if st.max_chunk_gap_s <= 0.008 and not st.bad_frames:
        print("문제 없음.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
