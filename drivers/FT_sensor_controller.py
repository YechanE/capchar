import serial
import time
import threading
from typing import Callable, Optional, List


class FTSensorController:
    """FT 센서 제어 클래스 - GUI 통합을 위해 리팩토링된 버전"""
    
    def __init__(self, port: str = 'COM5', baud: int = 921600, 
                 data_callback: Optional[Callable] = None,
                 log_callback: Optional[Callable] = None):
        """
        FT 센서 컨트롤러 초기화
        
        Args:
            port: 시리얼 포트 (예: 'COM5')
            baud: 통신 속도 (기본값: 921600)
            data_callback: FT 데이터 수신 시 호출될 콜백 함수 (timestamp, FT_data)
            log_callback: 로그 메시지 출력 시 호출될 콜백 함수 (message)
        """
        self.port = port
        self.baud = baud
        self.data_callback = data_callback
        self.log_callback = log_callback
        
        # 센서 연결
        self.ser: Optional[serial.Serial] = None
        self.is_connected = False
        self.is_streaming = False
        
        # 스레드 관련
        self.stream_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        
        # 바이어스 플래그
        self.flag_bias = 0
        
        # 로깅 파일
        self.rawlog_file = None
        self.data_file = None
        self.enable_file_logging = False
        
    def _log(self, message: str):
        """로그 메시지 출력"""
        if self.log_callback:
            self.log_callback(message)
        
        if self.enable_file_logging and self.rawlog_file:
            self.rawlog_file.write(message + '\n')
            self.rawlog_file.flush()
    
    def connect(self) -> bool:
        """센서 연결"""
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(1)
            # self.ser.set_buffer_size(rx_size=256000, tx_size=256000)
            #time.sleep(1)
            self.is_connected = True
            self._log(f"FT 센서 연결 성공: {self.port} @ {self.baud} baud")
            return True
        except Exception as e:
            self._log(f"FT 센서 연결 실패: {str(e)}")
            self.is_connected = False
            return False
    
    def disconnect(self):
        """센서 연결 해제"""
        if self.is_streaming:
            self.stop_streaming()
        
        if self.ser and self.ser.is_open:
            try:
                self.send_command(12)  # Stop command
                time.sleep(0.1)
            except:
                pass
            self.ser.close()
            self._log("FT 센서 연결 해제")
        
        self.is_connected = False
        
        # 로그 파일 닫기
        if self.rawlog_file:
            self.rawlog_file.close()
            self.rawlog_file = None
        if self.data_file:
            self.data_file.close()
            self.data_file = None
    
    def enable_logging(self, enable: bool = True, log_dir: str = "."):
        """파일 로깅 활성화/비활성화"""
        self.enable_file_logging = enable
        
        if enable and not self.rawlog_file:
            rawtime = time.time()
            timestamp = f"{time.localtime(rawtime).tm_year:02}{time.localtime(rawtime).tm_mon:02}" \
                       f"{time.localtime(rawtime).tm_mday:02}_{time.localtime(rawtime).tm_hour:02}" \
                       f"{time.localtime(rawtime).tm_min:02}{time.localtime(rawtime).tm_sec:02}"
            
            self.rawlog_file = open(f"{log_dir}/log_{timestamp}.txt", "w")
            self.data_file = open(f"{log_dir}/FTdata_{timestamp}.txt", "w")
            self.data_file.write("Time Fx Fy Fz Tx Ty Tz\n")
            self._log(f"로그 파일 생성: log_{timestamp}.txt, FTdata_{timestamp}.txt")
    
    @staticmethod
    def unsign2sign(num: int) -> int:
        """2바이트 unsigned를 signed로 변환"""
        return (num & 0x7fff) - (num & 0x8000)
    
    def send_command(self, command: int, rate: int = 0):
        """
        센서에 명령어 전송
        
        Args:
            command: 명령어 코드
                11: 스트리밍 시작
                12: 스트리밍 정지
                15: 데이터 전송률 설정
                17: 바이어스 설정/해제
            rate: 명령어 15에서 사용할 전송률
        """
        if not self.is_connected or not self.ser:
            self._log("센서가 연결되지 않았습니다.")
            return
        
        msg = bytearray(11)
        msg[0] = 0x55  # 시작 바이트
        msg[1] = command
        
        if command == 17:
            self.flag_bias = 1 - self.flag_bias
            msg[2] = self.flag_bias
            self._log(f"바이어스 {'설정' if self.flag_bias else '해제'}")
        
        if command == 15 and rate != 0:
            msg[2] = rate
            self._log(f"데이터 전송률 설정: {rate}")
        
        msg[9] = sum(msg[i] for i in range(1, 9)) % 256
        msg[10] = 0xAA  # 종료 바이트
        
        self._log(f"명령 전송: {command}")
        self.ser.write(msg)
    
    def get_response(self) -> Optional[bytearray]:
        """
        센서로부터 응답 패킷 수신
        
        Returns:
            성공 시 16바이트 데이터, 실패 시 None
        """
        if not self.is_connected or not self.ser:
            return None
        
        resp = bytearray(19)
        resp[0] = 0x00
        
        # 시작 바이트 찾기
        try:
            while resp[0] != 0x55:
                byte_read = self.ser.read(1)
                if not byte_read:
                    return None
                resp[0] = int.from_bytes(byte_read, byteorder='big', signed=False)
            
            # 나머지 바이트 읽기
            for i in range(18):
                byte_read = self.ser.read(1)
                if not byte_read:
                    return None
                resp[i + 1] = int.from_bytes(byte_read, byteorder='big', signed=False)
            
            # 종료 바이트 확인
            if resp[18] != 0xaa:
                self._log("종료 바이트 오류")
                return None
            
            # 체크섬 확인
            if resp[17] != sum(resp[i] for i in range(1, 17)) % 256:
                self._log("체크섬 오류")
                return None
            
            # 데이터 바이트 반환 (1~16번 인덱스)
            return resp[1:17]
        
        except Exception as e:
            self._log(f"응답 수신 오류: {str(e)}")
            return None
    
    def get_ft_data(self, raw: bytearray) -> List[float]:
        """
        원시 데이터를 FT 데이터로 변환
        
        Args:
            raw: 16바이트 원시 데이터
        
        Returns:
            [Fx, Fy, Fz, Tx, Ty, Tz] 리스트
        """
        ft_list = []
        
        # Force (Fx, Fy, Fz) - 앞 6바이트
        for i in range(3):
            tmp = float(self.unsign2sign(raw[2*i] * 256 + raw[2*i+1]))
            ft_list.append(tmp / 50.0)
        
        # Torque (Tx, Ty, Tz) - 6~11번 바이트
        for i in range(3):
            tmp = float(self.unsign2sign(raw[2*i+6] * 256 + raw[2*i+7]))
            ft_list.append(tmp / 2000.0)
        
        return ft_list
    
    def start_streaming(self):
        """데이터 스트리밍 시작 (별도 스레드에서 실행)"""
        if not self.is_connected:
            self._log("센서가 연결되지 않았습니다.")
            return False
        
        if self.is_streaming:
            self._log("이미 스트리밍 중입니다.")
            return False
        
        self.stop_event.clear()
        self.stream_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.stream_thread.start()
        self._log("FT 센서 스트리밍 시작")
        return True
    
    def stop_streaming(self):
        """데이터 스트리밍 중지"""
        if not self.is_streaming:
            return
        
        self._log("FT 센서 스트리밍 중지 중...")
        self.stop_event.set()
        
        if self.stream_thread:
            self.stream_thread.join(timeout=2.0)
        
        self.is_streaming = False
        self._log("FT 센서 스트리밍 중지 완료")
    
    def _stream_loop(self):
        """스트리밍 루프 (스레드에서 실행)"""
        try:
            # 스트리밍 시작 명령 전송
            self.send_command(11)
            time.sleep(0.1)
            
            self.is_streaming = True
            start_time = time.time()
            
            while not self.stop_event.is_set():
                response = self.get_response()
                
                if response and len(response) == 16:
                    ft_data = self.get_ft_data(response[1:13])
                    current_time = time.time()
                    elapsed = current_time - start_time
                    
                    # 콜백 호출
                    if self.data_callback:
                        self.data_callback(elapsed, ft_data)
                    
                    # 파일에 기록
                    if self.enable_file_logging and self.data_file:
                        self.data_file.write(f"\n{elapsed:.5f}")
                        for data in ft_data:
                            self.data_file.write(f" {data:.5f}")
                        self.data_file.flush()
                else:
                    if response is None:
                        # 타임아웃 또는 오류
                        if self.stop_event.is_set():
                            break
                    else:
                        self._log("잘못된 응답 수신")
            
            # 스트리밍 정지 명령 전송
            self.send_command(12)
            
        except Exception as e:
            self._log(f"스트리밍 오류: {str(e)}")
        finally:
            self.is_streaming = False
    
    def read_single_data(self) -> Optional[List[float]]:
        """
        단일 FT 데이터 읽기 (스트리밍 없이)
        
        Returns:
            [Fx, Fy, Fz, Tx, Ty, Tz] 또는 None
        """
        if not self.is_connected:
            self._log("센서가 연결되지 않았습니다.")
            return None
        
        try:
            self.send_command(10)  # 단일 데이터 요청
            time.sleep(0.05)
            
            response = self.get_response()
            if response and len(response) == 16 and response[0] == 10:
                ft_data = self.get_ft_data(response[1:13])
                return ft_data
            else:
                self._log("데이터 읽기 실패")
                return None
        except Exception as e:
            self._log(f"데이터 읽기 오류: {str(e)}")
            return None
    
    def set_bias(self, enable: bool = True):
        """바이어스 설정/해제"""
        if not self.is_connected:
            self._log("센서가 연결되지 않았습니다.")
            return
        
        if enable != bool(self.flag_bias):
            self.send_command(17)
    
    def set_data_rate(self, rate: int):
        """
        데이터 전송률 설정
        
        Args:
            rate: 전송률 값
        """
        if not self.is_connected:
            self._log("센서가 연결되지 않았습니다.")
            return
        
        self.send_command(15, rate)
    
    def __enter__(self):
        """Context manager 진입"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager 종료"""
        self.disconnect()
