# capchar — Cap 센서 특성평가 제어 코드 (개발 참고)

프로그램 쓰는 법은 [README.md](README.md)(사용 설명서)에 있습니다. 이 문서는 코드 구조, 설계 이유, 시험, 설치 세부 사항입니다.

계획서: `02_완성보고서/11_UR5_로드셀_Cap_특성평가_제어계획.html`
현재 단계: **P1 드라이버 + P3 좌표계 + P4 GUI·경로 + P5 실험 엔진·로깅 + P7 분석** (계획서 §12). 가짜 장치로 GUI에서 티칭 → 측정 → STOP → 복구 → 이어하기까지 확인.
설정 값은 2026-10-26 실제 장비(UR5e, RFT on COM3)에 연결해 확인한 값입니다. URSim과 Ubuntu 실제 장비에서는 아직 돌려 보지 않았습니다.

## 들어 있는 것

| 파일 | 내용 |
|---|---|
| `drivers/FT_sensor_controller.py` | Drive에서 받은 기존 RFT 코드 (수정하지 않음) |
| `drivers/rft_sensor.py` | 기존 클래스를 상속한 수신 개선판: 묶음 읽기, 5 ms 타임아웃, 응답 ID 필터, 과부하 바이트, perf_counter, 명시적 bias |
| `drivers/ur_robot.py` | ur_rtde 래퍼: 비동기 이동, 속도 상한, lock, 비상정지, 보호정지 복구, RTDE watchdog |
| `core/safety.py` | SafetyMonitor: 힘·횡력·토크·상승률·과부하·끊김·깊이 감시 → 로봇 정지 |
| `core/frames.py` | 3점 → 센서 좌표계, 16개 탁셀 위치(보간), 표면에 수직인 툴 자세, 티칭 검증 |
| `core/path_planner.py` | 순서 프리셋(래스터·지그재그·랜덤), 번호 입력(`1-4, 8-5`), 드로잉 리샘플, 경로 CSV, `PathSpec`(미리보기 점과 웨이포인트를 같은 곳에서 만듦) |
| `core/logger.py` | RunLogger: 큐 → CSV 일괄 기록 (ft · robot · cap · events · meta.json) |
| `core/experiment.py` | 실행 스레드: 3점 자동 프로빙 티칭, 탁셀 측정 시퀀스, 힘 제어, 일시정지, 비상정지 후 복구·이어하기, 드라이런, 조그 |
| `core/sync.py` | 로봇 좌표 ↔ 로드셀 샘플 시각 맞추기: ClockMap(제어기 시각 → PC 시각), make_synced → `sync.csv` |
| `core/rig_process.py` | 장치 프로세스(RFT 수신·안전·실행 스레드·로거)와 GUI 쪽 `RigProxy`. GUI가 멈추거나 죽어도 안전 감시는 계속 돔 |
| `core/hw_rig.py` | 실제 UR·RFT 배선 (MockRig와 같은 모양, 미시험) |
| `gui/theme.py` | 디자인 토큰(색·글꼴)과 Qt 스타일시트, 카드·칩·구분 버튼 도우미 |
| `gui/main_window.py` | 메인 창: 장치 상태·조그·티칭 / 경로·프로토콜 / 실시간 그래프·이벤트·실행·STOP |
| `gui/robot3d.py` | 패널의 3D 로봇: UR5e 메시를 관절 값으로 움직이고 압자 · 센서 · 경계 스캔을 같이 그림 (pyqtgraph.opengl, PyOpenGL 필요. 없으면 2D) |
| `core/ur_mjcf.py` | `assets/ur5e/ur5e.xml`(MuJoCo Menagerie, BSD-3) 몸체 나무 · 메시를 읽어 링크 자세 계산. 메시는 1.5 mm로 합쳐 `cache.npz`에 저장 |
| `assets/ur5e/` | UR5e 모델 원본 (ur5e.xml, OBJ 20개, LICENSE). 2026-10-26 github.com/google-deepmind/mujoco_menagerie에서 받음 |
| `gui/robot_panel.py` | 오른쪽 'Robot & limits' 패널: 관절 값으로 그린 로봇(위 · 옆), 지금 걸린 안전 한계와 현재 값, 제어기 상태, 로봇 자체 안전 경계 스캔 |
| `core/ur_kin.py` | UR5e/UR5 순기구학(그림용)과 가짜 로봇 그림용 역기구학. 실제 UR5e 관절 값으로 0.6 mm 안에서 맞춰 봄 |
| `gui/path_editor.py` | 4×4 그리드: 클릭 순서, 드로잉, 순서 번호, 도달 불가 빨간 표시, 미리보기 재생, 실시간 압자 위치 |
| `main.py` · `config.yaml` | 앱 시작점과 설정 (IP·포트·피치·안전 한계·이동·프로토콜) |
| `analysis/summarize.py` | 유지 구간 평균(가압/제하 구분, 16채널 전부) → summary.csv, 탁셀별 감도(가압만) → sensitivity.csv |
| `analysis/report.py` | P7: 탁셀별 F–ΔC/C₀ 곡선, 감도·직선성·히스테리시스·반복성 표, 16×16·4×4 크로스토크 → `report/` (HTML 한 파일 포함) |
| `sim/mock_rft.py` | 가짜 RFT (pyserial 흉내, 같은 프로토콜, 고장 주입) |
| `sim/mock_robot.py` | 가짜 UR + ur_rtde 인터페이스 (보호정지, watchdog, 안전 평면, 비상정지 버튼) |
| `sim/contact.py` | 가상 센서 표면과 4×4 패드 (위치·회전·기울기를 일부러 어긋나게 놓을 수 있음) |
| `sim/mock_cap.py` | 가상 16채널 Cap (채널 순차 스캔 10 Hz, 탁셀별 감도, 이웃 크로스토크, 선택: 히스테리시스 η) |
| `sim/rig.py` | 가짜 장치 + 실제 코드 배선 (시험·시나리오·GUI 가짜 모드용) |
| `tools/rft_rate_test.py` | 실제 센서 수신률·USB 묶음 지연 측정 |
| `tools/demo_mock.py` | 가짜 장치로 정지 경로를 보여 주는 데모 |
| `tools/run_mock_scenario.py` | 가짜 장치로 티칭 → 16탁셀 측정 → 기록 → 요약 전체 |
| `tests/` | 단위·통합·GUI·분석 시험 126개 (가짜 장치만 사용, 약 3–4분) |

## 준비

`.venv`는 Anaconda Python 3.12에서 `--system-site-packages`로 만들었고 pyserial, ur_rtde, PySide6 6.7.3, pyqtgraph가 설치되어 있습니다.
PySide6 최신판(6.12)은 이 환경에서 `QtCore` DLL 로드에 실패하므로 6.7.3으로 고정했습니다.
`.venv`는 다른 PC로 복사하면 동작하지 않습니다 (만든 PC의 Python 경로를 가리킴). 실험 PC(Anaconda 3.11, numpy 1.24)에서는 새로 만들었고,
pyqtgraph 0.14는 numpy 2를 끌어와 Anaconda의 scipy·pandas를 깨뜨리므로 0.13으로 묶었습니다.
다른 PC에서는:

```bash
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Ubuntu 22.04에서

같은 코드와 같은 `config.yaml`이 Windows와 Ubuntu 22.04.5 LTS(기본 Python 3.10) 양쪽에서 돕니다. 운영체제에 따라 달라지는 곳은 이것뿐입니다.

| | Windows | Ubuntu |
|---|---|---|
| GUI 실행 | `run_gui.bat` | `./run_gui.sh` |
| Python | `.venv\Scripts\python` | `.venv/bin/python` |
| 로드셀 포트 | `rft.port` (COM3) | `rft.port_linux` (/dev/ttyUSB0) |
| 장치 프로세스 우선순위 | '높음' 클래스 | nice −10 (아래 4에서 허락해야 함) |
| GUI 글꼴 | Segoe UI · Cascadia Mono | Ubuntu · DejaVu Sans Mono (한글은 Noto Sans CJK) |
| 저장 폴더·이름 기억 (QSettings) | 레지스트리 | `~/.config/CapChar/CapChar.conf` |
| **Open folder** | 탐색기 | 파일 (기본 파일 관리자) |

1. **복사**: `.venv`와 `.venv_from_other_pc`는 Windows용이라 쓸 수 없습니다. 빼고 복사하거나, 복사했으면 Ubuntu에서 지웁니다 (`rm -rf .venv .venv_from_other_pc`).
2. **시스템 패키지** (한 번). `libxcb-cursor0`가 없으면 Qt 6.7이 X11 세션에서 `Could not load the Qt platform plugin "xcb"`를 내고 켜지지 않습니다. 글꼴은 GUI 이벤트 창과 `analysis.report` 그림의 한글용입니다.

   ```bash
   sudo apt update
   sudo apt install -y python3-venv python3-pip libxcb-cursor0 fonts-noto-cjk fonts-nanum
   ```
3. **venv** (이 폴더에서). Anaconda 없이 시스템 Python 3.10으로 새로 만들므로 `--system-site-packages`는 쓰지 않습니다. ur_rtde 1.6은 Python 3.10용 Linux wheel이 있어 컴파일 없이 설치됩니다.

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements.txt
   ```
4. **직렬 포트 권한과 우선순위** (한 번, 로그아웃 후 다시 로그인해야 적용):

   ```bash
   sudo usermod -aG dialout $USER
   echo "$USER - nice -10" | sudo tee /etc/security/limits.d/capchar.conf
   ```
   nice 권한이 없어도 프로그램은 돌지만 장치 프로세스가 보통 우선순위로 돌고, `meta.json`의 `device_process_priority`가 `unchanged (nice -10 not permitted)`로 남습니다 (Windows와 달리 PC가 바쁠 때 끊김 정지가 날 수 있음). 적용되면 `nice -10`입니다. 다시 로그인한 뒤 새 터미널에서 `groups`에 `dialout`이 있고 `ulimit -e`가 30이면 둘 다 적용된 것입니다 (아니면 재부팅).
   ur_rtde가 시작할 때 실시간 우선순위를 얻지 못했다는 경고를 내면 같은 파일에 `$USER - rtprio 99` 줄도 넣습니다.
5. **로드셀 포트 확인**: USB를 꽂고 `ls -l /dev/serial/by-id/`로 이름을 보고 `config.yaml`의 `rft.port_linux`에 넣습니다 (`/dev/ttyUSB0` 또는 `/dev/serial/by-id/usb-FTDI_…`; 뒤엣것은 꽂는 순서가 바뀌어도 그대로). 꽂자마자 `/dev/ttyUSB0`가 사라지면 Ubuntu 22.04의 점자 단말 서비스(brltty)가 FTDI 장치를 가져간 것이므로 `sudo apt remove brltty` 후 다시 꽂습니다.
6. **USB latency timer** (`tools.rft_rate_test`에서 묶음 간격이 8 ms를 넘을 때): Linux FTDI 드라이버 기본값은 16 ms입니다. 1 ms로 고정하려면 아래 규칙을 넣고 USB를 다시 꽂습니다. `cat /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`가 1이면 적용된 것입니다.

   ```bash
   echo 'ACTION=="add", SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"' | sudo tee /etc/udev/rules.d/99-ftdi-latency.rules
   sudo udevadm control --reload-rules
   ```
7. **UR 네트워크**: 로봇과 연결한 유선 랜에 같은 대역의 고정 IP를 줍니다 (설정 → 네트워크 → 유선 → IPv4 → 수동, 예: `192.168.10.100` / `255.255.255.0`). `ping 192.168.10.2`로 확인합니다.
8. **실행**: `run_gui.sh`에 실행 권한이 없으면 `chmod +x run_gui.sh` (또는 `bash run_gui.sh`).

   ```bash
   ./run_gui.sh
   ./run_gui.sh --hardware
   ```

아래 명령들은 Windows 기준입니다. Ubuntu에서는 `.venv\Scripts\python`을 `.venv/bin/python`으로, `runs\폴더`를 `runs/폴더`로, `--port COM5`를 `--port /dev/ttyUSB0`으로 바꿉니다.
matplotlib은 글꼴 목록을 처음 실행할 때 저장해 두므로, 한글 글꼴을 나중에 설치했다면 `rm -rf ~/.cache/matplotlib` 후 다시 실행합니다.

## GUI (이 폴더에서)

가짜 장치로 GUI 실행 (하드웨어 없이 전체 흐름):

```bash
.venv\Scripts\python main.py
```

실제 장비 (`config.yaml`의 IP·포트 확인 후, 아직 미시험):

```bash
.venv\Scripts\python main.py --hardware
```

화면 글은 영어입니다. 머리 막대에 모드(SIMULATION / HARDWARE), 장치 상태(Robot · Load cell · Cap · Frame), 실행 상태, **STOP**(Space)이 늘 보입니다.

가짜 장치에서 한 번 돌려 보는 순서:
1. 왼쪽 **Teach** 탭: **Fill with simulated rough positions** → **Auto-probe and build frame**. 실제 장비에서는 조그나 티치펜던트로 탁셀 1·4·13 위 2–3 mm에 맞추고 **Record P1–P3**를 누릅니다.
2. 가운데 **Path**: 프리셋(**Raster · Serpentine · Random**), **Click**(탁셀을 누른 순서), 순서 입력(`1-4, 8-5`) + **Apply**, **Draw**(끌어서 그리면 *Draw spacing* 간격으로 점을 찍음), **Import CSV**(`taxel` 또는 `u_mm,v_mm` 열).
3. **▶ Preview**로 순서를 확인하고, **Check reachability** 또는 **Dry run +5 mm**로 공중에서 한 번 돌려 봅니다.
4. 오른쪽 **Run**: **▶ Start**. 도달할 수 없는 점이 있으면 움직이기 전에 거부하고 그리드에 빨간색으로 표시합니다.
5. **STOP**(또는 Space) → 원인 확인 → **Recover** → **Resume run**. **Safety** 탭의 *Simulation tests*로 충돌(+5 N), 경고만 나는 천천히 누르기, 4열 도달 불가를 시험할 수 있습니다.

### CSV 기록 시작 · 정지와 저장 경로 (위쪽 CSV LOGGING 막대)

- **Save to**: 저장 폴더. **Browse…**로 고르거나 직접 입력합니다. 없는 폴더면 만듭니다.
- **Name**: 세션 이름. **Start logging**을 누를 때마다 `<저장 폴더>/<날짜_시각>_<이름>/`에 새 폴더를 만들고 `ft.csv`, `robot.csv`, `cap.csv`, `events.csv`, `meta.json`(+ `points.csv`, `trace_NN.csv`)을 씁니다.
- **Stop logging**: 파일을 닫고, 이어서 `sync.csv`(로드셀 샘플마다 로봇 자세)를 만듭니다. 막대에 "Saved · sync.csv N rows"가 뜨면 끝난 것입니다. 큰 기록은 몇 초 걸리지만 그동안에도 STOP과 안전 감시는 그대로 동작합니다(별도 스레드).
- 기록 중에는 경과 시간과 행 수가 보이고, 머리 막대에 *Logging · on*, 아래 상태줄에 지금 폴더가 나옵니다. **Open folder**는 탐색기(Ubuntu: 파일)로 엽니다.
- 저장 폴더와 이름은 기억했다가 다음에 켤 때 다시 채웁니다 (사용자 설정, QSettings "CapChar". Ubuntu는 `~/.config/CapChar/CapChar.conf`).
- 기록이 꺼진 상태에서 **Start**나 **Dry run**을 누르면 먼저 묻습니다: *Yes* = 기록을 켜고 실행, *No* = 기록 없이 실행, *Cancel* = 취소. 경로·프로토콜·센서 좌표계는 새 폴더의 `meta.json`에 들어갑니다.
- 꺼져 있는 동안의 데이터는 저장하지 않습니다. 이벤트 창, 그래프, 안전 감시는 기록과 상관없이 늘 동작합니다. 궤적 기록(trace)은 기록 중에만 쓸 수 있고, 위치 저장은 꺼져 있으면 표에만 남습니다.
- `config.yaml`의 `logging:` — `root`(기본 저장 폴더, 기본 `runs`), `name`(기본 이름), `autostart`(true면 켜자마자 기록 시작, 기본 false).
- 장치 프로세스는 Windows '높음' 우선순위(Ubuntu: nice −10, 허락 필요)로 돕니다 (`device_priority: high`가 기본). PC가 바쁠 때 RFT 수신이 밀려 끊김 정지가 나는 것을 막으려는 것입니다. 끊김 정지 기준은 100 ms입니다 (`safety.stale_s`; 20 ms에서는 PC가 잠깐 밀릴 때 20–54 ms 헛정지가 났음).

### 왼쪽 탭: Move · Teach · Points · Safety

**로드셀 한계 정지 (Safety 탭)**
- *Load-cell limits*에서 누르는 힘, 횡방향 힘, 토크, 힘 상승률, 압입 깊이를 바꾸고 **Apply limits** (움직이는 중에는 막힘). 바꾼 값은 `events.csv`와 `meta.json`에 남습니다.
- **경고** (*Warn at*, 기본 80 %): 넘으면 멈추지 않고 상태줄·이벤트 창에 알립니다. *Live* 카드의 막대가 파랑 → 주황 → 빨강으로 바뀌고 그래프에 stop · warn 선이 있습니다.
- **Also watch while idle** (기본 켬, `config.yaml`의 `watch_idle`): 이 프로그램이 로봇을 움직이지 않을 때도(프리드라이브, 티치펜던트 조그) 힘 · 횡력 · 토크 · 상승률 · 과부하를 넘으면 로봇을 보호정지시킵니다. 데이터 끊김과 압입 깊이는 이 프로그램이 움직일 때만 봅니다.
- 판단은 장치 프로세스의 RFT 수신 스레드가 1 kHz 샘플마다 합니다. GUI가 멈춰도 동작합니다.
- **바이어스를 껐다 켜는 동안** (시작할 때, 티칭 프로빙과 탁셀마다 약 0.15 s, 로봇이 서 있을 때만): 센서가 툴 무게 · 장착 예압이 든 원래 값을 내므로 힘 · 횡력 · 토크 · 상승률은 보지 않고 과부하 · 끊김 · STOP만 봅니다. 그렇지 않으면 원래 값이 1 N만 넘어도 바이어스 계단이 힘 급상승으로 잡혀 정지합니다.
- **Recover**: 눌린 채 정지해 힘이 아직 한계를 넘어 있으면, 후퇴하는 동안만 그 값 + 0.3 N(토크 + 0.02 N·m)까지 허용합니다. 후퇴하면서 힘이 오히려 커지면 정지합니다.

**좌표 기록과 로드셀 동기화 (Points 탭)**
- `robot.csv`: 프로그램이 켜져 있는 동안 늘, **로봇 제어기 샘플마다 한 줄** (UR5e 500 Hz, CB3 125 Hz). 베이스 `x … rz`, 속도, 관절 `q0 … q5`(실제 UR만; 가짜 로봇은 빈칸), 티칭 뒤에는 센서 좌표 `su, sv, sh` [mm]와 기울기 `tilt_v`, `tilt_s`, `yaw` [°].
  - 시각 열 세 개: `t` = PC가 읽은 때, `t_ctrl` = 로봇 제어기 시각, `t_sync` = **그 자세였던 PC 시각**. `ft.csv`의 `t`와 같은 시계라 바로 비교할 수 있습니다.
- `sync.csv` (Stop logging을 누르거나 프로그램을 닫을 때 자동): **로드셀 샘플(1 kHz)마다 한 줄**, 그 순간의 로봇 자세(위치는 선형, 회전은 Slerp 보간), 센서 좌표, 가장 가까운 로봇 샘플과의 간격 `robot_gap_ms`. 힘과 위치를 같은 행에서 바로 쓰려면 이 파일을 씁니다. 지난 기록도 다시 만들 수 있습니다:

  ```bash
  .venv\Scripts\python -c "from core.sync import make_synced; print(make_synced(r'runs\<폴더>'))"
  ```
- 맞추는 방법 (`core/sync.py`): 제어기 시각과 PC가 읽은 시각의 차이에서 최근 2 s 동안의 최솟값을 시계 차이로 씁니다(읽기 지연이 가장 작았던 샘플 기준). 가짜 장치에서 2 mm/s로 패드를 누르며 힘이 말하는 깊이와 `sync.csv`의 높이를 비교했을 때 시각 오차 중앙값은 약 +0.4–0.5 ms였습니다.
- 실제 장비에서는 RFT USB 지연과 RTDE 지연을 한 번 재서 `config.yaml`의 `sync.rft_latency_s`, `sync.robot_latency_s`에 넣으면 그만큼 보정합니다 (기본 0).
- **Save current** → `points.csv` (이름, 자세, 관절, 센서 좌표). 표에서 고르고 **Move to selected**를 누르면 3 mm 올라갔다가 그 위로 옮긴 뒤 내려갑니다. **Use as path**는 저장한 점들을 그 순서대로 측정 경로로 씁니다.
- **Start / Stop recording** → `trace_01.csv`, `trace_02.csv` … (`robot.csv`와 같은 열, 그 구간만). 기록 중에는 머리 막대에 ● REC가 보입니다.

**수직 · 수평 맞추기 (Move 탭)**
- **Normal to sensor surface**: TCP 위치는 그대로 두고 압자만 돌려 툴 Z = 표면 법선 반대, 툴 X = 탁셀 1 → 4 방향으로 맞춥니다. 측정 때 쓰는 자세와 같습니다 (티칭 뒤).
- **Vertical to robot base**: 툴 Z = 베이스 −Z, 요 각은 그대로. 티칭 전 첫 설치용입니다.
- 접촉 중이면 거부합니다. 회전 각 제한은 없습니다 (크게 돌 때 케이블 주의).
- 실시간 표시: *Tilt from vertical*, *Tilt from surface normal*, *Yaw to taxel row*, 센서 좌표. 0.05° 안이면 ✓.
- *Jog*를 **Sensor frame**으로 바꾸면 ±u · ±v는 표면과 평행하게(높이 그대로), ±n은 법선 방향으로 움직입니다.
- 실제 UR의 순수 회전 `moveL` 속도는 아직 확인하지 않았습니다. 정렬은 속도 값 0.02를 씁니다(가짜 로봇에서는 0.02 rad/s). 첫 실제 시험에서 회전 속도를 보고 조정합니다.

**접촉 탐색 켬 · 끔 (Teach 탭 *Contact search*의 On)**
- **On** (기본): 탁셀마다 표면 1 mm 위에서 천천히 내려가 접촉(0.3 N, 30 ms)을 찾고, *Protocol*의 힘 단계대로 누릅니다. *Max descent*가 그 탐색 거리를 제한합니다 (0 = 제한 없음).
- **Off**: 접촉을 찾지 않고 탁셀마다 티칭한 표면에서 *Press depth*만큼 아래까지 곧장(1 mm/s) 내려가 *Hold per step* 동안 머문 뒤 1 mm 위로 올라와 *Hold after release*만큼 기다리고, 다음 점으로 갑니다. 힘 제어가 없어 힘은 표면 높이와 센서 강성으로 정해집니다. 힘 단계 · 램프는 쓰지 않고 *Protocol* 카드에서 회색이 됩니다.
  - *Press depth*가 압입 깊이 한계(Safety 탭, 기본 1.5 mm)보다 깊으면 시작하지 않습니다. 힘 · 횡력 · 상승률 한계는 그대로 로봇을 세웁니다.
  - 깊이는 티칭한 표면 기준입니다. 한 점 티칭은 센서가 바닥과 평행하다고 보므로, 센서가 기울어 있으면 높은 쪽 탁셀이 더 깊이 눌립니다. 이 모드에서는 세 점 티칭을 권합니다.
  - 티칭 자동 프로빙은 켬 · 끔과 상관없이 늘 접촉을 찾습니다 (표면 높이를 재는 방법이라).
  - `events.csv`에는 CONTACT 없이 PRESS → HOLD → RELEASE가 남고, `RUN_START` 메모와 `meta.json`의 `protocol`(`contact_search`, `press_depth` [m])에 모드가 남습니다. `analysis.summarize`는 HOLD 구간을 그대로 요약하며 `target_N`은 빈칸입니다.
  - 켬 · 끔과 깊이는 기억했다가 다음에 켤 때 다시 채웁니다. `config.yaml`의 `protocol.contact_search`, `protocol.press_depth`는 처음 값입니다.

### 왜 장치를 별도 프로세스로 뺐나

처음에는 GUI와 장치 스레드를 한 프로세스에 두었습니다. 그런데 Qt가 창을 처음 그리거나 글꼴을 준비하는 동안 다른 Python 스레드가 300–500 ms씩 멈췄습니다(Windows에서 실측). 그 사이 RFT 수신, 끊김 감시, watchdog kick이 모두 멈추면서 티칭 중에 "데이터 끊김 412 ms" 정지와 RTDE watchdog 정지가 실제로 났습니다.
그래서 RFT 수신·SafetyMonitor·실행 스레드·로거를 `core/rig_process.py`의 별도 프로세스로 옮겼습니다. GUI는 파이프로 명령을 보내고 30 Hz로 그래프 데이터를 받습니다.
- GUI가 3초 동안 멈춰도 측정이 끝까지 정상으로 끝나는 것을 시험했습니다.
- STOP 버튼은 장치 프로세스의 명령 스레드가 바로 `safety.trip()`을 부릅니다 (실행 스레드를 거치지 않음).
- GUI 프로세스가 죽으면 장치 프로세스가 로봇을 세우고(`TRIP: GUI 프로세스 연결 끊김`) 장치를 닫은 뒤 종료합니다.
- 작업 중(측정 · 티칭 · 이동)에 창을 닫으면 RFT를 끊기 전에 E-STOP으로 로봇부터 세웁니다 (`Program closed during a job`, 다음에 켜기 전에 티치펜던트에서 보호정지를 풀어야 함). 일시정지 중이면 측정만 중단하고 E-STOP은 걸지 않습니다.
- GUI가 멈춘 동안에는 화면의 STOP 버튼도 눌리지 않습니다. 하드웨어 비상정지 버튼은 늘 손 닿는 곳에 둡니다.

## 실행 (이 폴더에서)

```bash
.venv\Scripts\python -m unittest discover -s tests -t . -v
```

```bash
.venv\Scripts\python -m tools.demo_mock
```

```bash
.venv\Scripts\python -m tools.demo_mock --fault unplug
```

```bash
.venv\Scripts\python -m tools.demo_mock --fault hang
```

16탁셀 전체 측정 (약 1분 30초, 결과는 `runs/<날짜_시각>_mock16/`):

```bash
.venv\Scripts\python -m tools.run_mock_scenario
```

7번째 탁셀에서 충돌 → 비상정지 → 복구 → 이어서 측정:

```bash
.venv\Scripts\python -m tools.run_mock_scenario --estop-at 7
```

측정 폴더 요약만 다시 만들기:

```bash
.venv\Scripts\python -m analysis.summarize runs\2026-10-23_092534_mock16
```

P7 분석: 가압·제하 계단 0.5→1→2→1→0.5 N × 3회, 가상 히스테리시스 η = 0.2로 측정 (약 7분):

```bash
.venv\Scripts\python -m tools.run_mock_scenario --updown --repeats 3 --hyst 0.2 --hold 1.0
```

측정 폴더에서 보고서 만들기 (`report/report.html`, `characterization.csv`, `crosstalk_matrix.csv`, 그림 2장):

```bash
.venv\Scripts\python -m analysis.report runs6-10-23_104959_mock16
```

히스테리시스는 제하 단계가 있는 프로토콜(GUI 프로토콜 표에 0.5, 1, 2, 1, 0.5처럼 입력)에서만, 반복성은 반복 2회 이상에서만 나옵니다.

실제 RFT를 COM5에 연결했을 때 (P1 완료 기준: 10분 동안 깨진 패킷·묶음 간격 기록):

```bash
.venv\Scripts\python -m tools.rft_rate_test --port COM5 --seconds 600
```

## 실제 장비에 쓰기 전에 확인할 것

- **press_sign**: 압자를 손으로 눌렀을 때 Fz가 음수면 -1, 양수면 +1.
- **출력 주기 코드** (명령 15): 매뉴얼 표에서 1 kHz에 해당하는 값. 모르면 보내지 않습니다.
- **과부하 바이트**(data[13]) 비트 정의 → `SafetyLimits.overload_mask`. 평소에도 켜져 있는 비트가 있으면 마스크에서 빼야 합니다.
- **USB latency timer**: `rft_rate_test`에서 묶음 간격이 8 ms를 넘으면 FTDI 설정을 1 ms로.
- **UR**: e-Series는 원격 제어 모드. `URRobot(ip, 125)` (CB3) 또는 `URRobot(ip, 500)` (UR5e).
- 가짜 장치의 동작(명령 15 응답 여부, 보호정지 해제 대기 5 s 등)은 실제와 다를 수 있습니다. 실제 장비 첫 시험은 계획서 §9의 시험 순서대로 낮은 속도에서.
- **힘 제어 이득 `MotionConfig.kp`**: 기본 0.4 mm/s per N. 가짜 장치 시나리오는 강성 8 N/mm에 맞춰 1.5 mm/s per N을 썼습니다. 실제 센서에서는 기본값에서 시작해 진동이 없는 범위에서 올립니다.
- **티칭 정확도**: 세 점을 조그로 맞출 때의 수평 오차가 그대로 16개 위치 오차가 됩니다 (±0.1 mm면 끝 탁셀 약 0.1–0.2 mm). 프로빙 속도가 빠를수록 높이 오차가 커지므로 실제로는 기본 0.5 mm/s를 씁니다.
- 실행 스레드는 작업이 없을 때도 watchdog을 kick합니다. GUI는 로봇 메서드를 직접 부르지 않고 `RigProxy.call(...)`로 장치 프로세스에 넘깁니다 (장치 프로세스 안에서는 `exp.submit(...)`).
- **프리드라이브**: 가짜 로봇에 없어서 GUI 버튼을 만들지 않았습니다. 티칭 위치는 티치펜던트 프리드라이브나 GUI 조그로 맞춥니다.
- **Cap 수신**: MCU 출력 형식을 몰라 실제 수신 클래스가 아직 없습니다. 실제 장비 모드에서는 Cap 그래프가 비어 있습니다.
- **프로토콜 표**: `Protocol`이 유지·램프를 모든 단계에 같은 값으로 쓰므로 표에는 목표 힘만 있고, 유지·램프는 아래 칸 하나씩입니다.
