# CapChar 사용 설명서

**UR5e · Robotous RFT · 4×4 정전용량 촉각 센서**

로봇 압자로 촉각 센서의 탁셀 16개를 차례로 누르면서 로드셀 힘, 로봇 위치, 정전용량을 같이 기록하는 프로그램입니다. 처음 쓰는 사람이 위에서부터 순서대로 따라 하면 되도록 썼습니다.

- 화면의 버튼 이름은 프로그램에 표시되는 영어 그대로 적었습니다.
- 코드 구조, 설계 이유, 시험은 [DEVELOPMENT.md](DEVELOPMENT.md)에 있습니다.
- 같은 내용을 [사용설명서.html](사용설명서.html)로도 둡니다. 내려받아 브라우저로 열면 왼쪽 목차가 붙은 판으로 볼 수 있습니다.

## 목차

0. [한눈에 보기](#overview)
1. [시작 전 준비](#prep)
2. [프로그램 켜기](#launch)
3. [화면 구성](#screen)
4. [첫 동작 확인](#first)
5. [CSV 기록 켜기](#logging)
6. [센서 위치 알려 주기](#teach)
7. [측정 순서 정하기](#path)
8. [누르는 힘 정하기](#protocol)
9. [공중에서 미리 확인](#check)
10. [측정 실행](#run)
11. [정지 · 복구 · 이어하기](#stop)
12. [결과 파일과 분석](#results)
13. [안전 한계](#safety)
14. [오류가 날 때](#trouble)
15. [설정 파일](#config)
16. [Ubuntu에서 쓰기](#ubuntu)

<a id="overview"></a>
## 00 한눈에 보기

한 번 측정하는 흐름은 다음과 같습니다.

> 준비 → 프로그램 켜기 → 조그로 동작 확인 → 기록 켜기 → 센서 위치 알려 주기 → 순서·힘 정하기 → 공중에서 미리 돌기 → 측정 → 기록 끄기·분석

탁셀 하나를 잴 때 로봇은 이렇게 움직입니다.

1. 탁셀 위 **5 mm**로 이동합니다.
2. 잠깐 멈춰 로드셀 영점(바이어스)을 다시 잡습니다.
3. 위 **1 mm**까지 빠르게, 그다음 **1 mm/s**로 천천히 내려가며 접촉을 찾습니다. 얼마나 내려갈지는 Teach 탭 <kbd>Max descent</kbd>로 정합니다. 기본은 제한 없음(닿을 때까지)입니다. 힘이 **0.3 N을 30 ms 동안 계속** 넘으면 접촉으로 봅니다.
4. 정한 힘 단계(예: 0.5 → 1 → 2 → 3 N)마다 **1 N/s**로 힘을 올리고 **3초** 유지합니다.
5. 힘을 0으로 풀고 0.3초 기다린 뒤 다시 5 mm 위로 올라갑니다.

Teach 탭 <kbd>Contact search</kbd>의 <kbd>On</kbd>을 끄면 3–5 대신 이렇게 움직입니다: 티칭한 표면에서 **정한 깊이**(Press depth)만큼 아래까지 1 mm/s로 곧장 내려가 **Hold per step** 동안 머문 뒤, 1 mm 위로 올라와 0.3초 기다리고 5 mm 위로 올라갑니다. 접촉을 찾지도, 힘을 맞추지도 않고 경로 순서대로 같은 깊이만 누릅니다. [자세히](#search-off)

<a id="prep"></a>
## 01 시작 전 준비

### 연결

| 장치 | 연결 | 이 PC에서 확인한 값 |
|---|---|---|
| 로봇 (UR5e) | 이더넷 케이블로 PC와 직접 연결 | 로봇 `192.168.10.2`<br>PC `192.168.10.100` |
| 로드셀 (RFT) | USB 직렬 변환기 (FTDI) | `COM3`, 921600 baud, 200 Hz |
| Cap 측정 보드 | 아직 실제 수신 기능 없음 | 실제 장비 모드에서는 Cap 그래프가 비어 있습니다 |

Ubuntu PC라면 로드셀 포트가 `COM3` 대신 `/dev/ttyUSB0` 같은 이름이고, 처음 한 번 [Ubuntu에서 쓰기](#ubuntu)의 준비가 필요합니다.

### 처음 받았을 때 (설치, Windows)

GitHub에서 받은 폴더에는 Python 환경(`.venv`)이 들어 있지 않습니다. 처음 한 번 명령 창에서 만듭니다. 인터넷이 필요하고 몇 분 걸립니다.

```bat
git clone https://github.com/YechanE/capchar.git
cd capchar
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`.venv`는 다른 PC로 복사하면 동작하지 않으므로(만든 PC의 Python 경로를 가리킴) PC마다 새로 만듭니다. Anaconda Python에서 만든 경우의 버전 고정 이유는 [DEVELOPMENT.md](DEVELOPMENT.md)의 *준비*를 보세요.

### 티치펜던트에서

- [ ] 로봇이 켜져 있고 브레이크가 풀린 **Normal** 상태인지 확인합니다.
- [ ] 오른쪽 위 모드를 **Remote**로 바꿉니다. **Local**이면 PC가 로봇을 움직일 수 없습니다.
- [ ] Installation → TCP가 **hexsenbig**(X −50 mm, Y 0, Z 60 mm, 회전 0)인지 봅니다. 프로그램도 같은 값을 씁니다.
- [ ] Move 화면의 Feature를 **Base**로 둡니다. 이 로봇은 **View**에서 X·Y는 프로그램과 같고 **Z만 약 400 mm 낮게** 보였습니다(관절 값으로 계산해 비교).

### 작업 공간에서

- [ ] 센서가 로봇 바닥면 위에 단단히 고정돼 있는지 확인합니다.
- [ ] 압자 끝이 센서에서 충분히 떨어져(수 cm) 있게 둡니다.
- [ ] **하드웨어 비상정지 버튼**을 손에 들고 시작합니다. 화면의 STOP은 PC가 멈추면 눌리지 않습니다.

<a id="launch"></a>
## 02 프로그램 켜기

탐색기에서 프로그램 폴더(`04_capchar`, GitHub에서 받았으면 `capchar`)를 열고, 주소창에 `cmd`를 입력해 명령 창을 띄웁니다. 그 창에서 아래 중 하나를 실행합니다.

**실제 장비**로 켜기:

```bat
run_gui.bat --hardware
```

**가짜 장치**(시뮬레이션)로 연습하기. 로봇과 로드셀 없이 전체 흐름을 해 볼 수 있습니다:

```bat
run_gui.bat
```

> [!NOTE]
> **Ubuntu에서는** 파일에서 프로그램 폴더를 열고, 빈 곳을 오른쪽 클릭해 **터미널에서 열기**를 누른 뒤 실행합니다. 처음이면 [Ubuntu에서 쓰기](#ubuntu)의 준비부터 합니다.
>
> 실제 장비:
> ```bash
> ./run_gui.sh --hardware
> ```
> 가짜 장치(시뮬레이션):
> ```bash
> ./run_gui.sh
> ```

> [!NOTE]
> **모드 확인**: 화면 맨 위 노란 칩이 `SIMULATION`이면 가짜 장치, `HARDWARE`면 실제 장비입니다. 아무 옵션 없이 켜면 항상 시뮬레이션입니다.

화면이 작으면(예: 1920×1080 모니터를 125 %로 쓰는 이 PC, 실제 1536×816) 창이 화면 가득 열리고, 각 칸의 폭이 화면에 맞게 정해집니다. 창을 더 작게 줄이면 잘리지 않고 그 칸에 스크롤 막대가 생깁니다.

켜는 데 몇 초 걸립니다. 로봇에 닿지 않으면 약 20초 뒤 `Could not start devices` 창이 뜹니다. [오류가 날 때](#trouble)를 보세요.

설정 파일(`config.yaml`)을 고쳤으면 프로그램을 **닫았다가 다시 켜야** 적용됩니다.

<a id="screen"></a>
## 03 화면 구성

| 위치 | 내용 |
|---|---|
| **맨 위 막대** | 모드 · `Logging` 기록 상태 · `Robot` · `Load cell` · `Cap` · `Frame`(센서 좌표계) · 실행 상태 · 빨간 **STOP** (키보드 Space) |
| **왼쪽** | Live: 지금 누르는 힘, 로봇 좌표<br>탭: `Move` 조그·자세 맞추기 · `Teach` 센서 위치 · `Points` 위치 저장 · `Safety` 안전 한계 |
| **가운데** | Path: 4×4 탁셀 그림과 측정 순서<br>Protocol: 힘 단계, 유지 시간, 반복 횟수 |
| **오른쪽** | Signals: 최근 10초 힘·Cap 그래프<br>Run: Start · Dry run · Pause · Abort · Recover · Resume<br>Event log: 일어난 일 기록 |
| **맨 오른쪽 패널** | Robot: 움직이는 로봇 3D (또는 위 · 옆 2D)<br>Safety limits: 지금 걸린 한계와 현재 값, 로봇 제어기 상태 |

![켜자마자 보이는 전체 화면](guide_img/12_robot3d_full.png)

_켜자마자 보이는 전체 화면. 맨 오른쪽이 Robot & limits 패널입니다. 이 캡처는 시뮬레이션 모드라 맨 위 칩이 SIMULATION입니다. 실제 장비 모드는 HARDWARE로 보이고, 가짜 장치 전용 버튼(Fill with simulated rough positions, Safety 탭의 Simulation tests)은 없습니다._

칩 색은 초록이 정상, 주황이 아직 준비 안 됨, 빨강이 문제입니다. `Frame · not taught`는 아직 센서 위치를 알려 주지 않았다는 뜻입니다.

### 맨 오른쪽 Robot & limits 패널

로봇이 지금 어떤 자세인지와, 어떤 안전 한계가 걸려 있는지를 늘 보여 줍니다. 패널 제목 막대를 끌어 창의 왼쪽이나 오른쪽에 붙일 수 있습니다. 따로 떼어 낸 창으로는 만들 수 없습니다 (3D 그림이 깨지기 때문). 로봇 그림과 아래 한계 표 사이의 가로 막대를 끌면 둘의 높이를 바꿀 수 있고, 한계 표는 그 안에서 스크롤됩니다.

- **3D 로봇**: Universal Robots의 UR5e 모델(MuJoCo Menagerie, BSD-3)을 로봇이 보내는 관절 값으로 실시간으로 움직입니다. 주황 막대가 압자, 빨간 점이 압자 끝(TCP), 초록 사각형과 점이 티칭한 센서와 탁셀 16개, 바닥 회색 격자가 베이스 높이(z = 0, 10 cm 칸), 빨강·초록·파랑 선이 베이스 X·Y·Z 축입니다.
- **마우스**: 왼쪽 버튼으로 끌면 돌리기, 휠로 확대·축소, 가운데 버튼으로 끌면 옮기기.
- <kbd>Whole</kbd> / <kbd>Close-up</kbd>: 로봇 전체를 보거나, 압자 끝을 따라가며 가까이에서 봅니다. 확대하면 압자가 어느 탁셀 위에 있는지 보입니다.
- <kbd>3D</kbd> / <kbd>2D</kbd>: 2D는 위(x–y)와 옆(x–z)에서 본 선 그림입니다. 3D가 느리거나 보이지 않는 PC에서는 2D를 쓰세요(그래픽 드라이버 문제면 3D 버튼이 꺼져 있습니다).
- <kbd>Scan robot boundary</kbd>: 로봇 자체 안전 설정(펜던트 Installation → Safety의 안전 평면, 툴 위치 제한)은 PC에서 직접 읽을 수 없어서, 60 mm 격자 위치마다 로봇에게 "여기 가도 돼?"를 물어봅니다. 로봇은 움직이지 않으며 몇 초에서 십여 초 걸립니다. 지금 압자 높이의 수평면과 지금 y 위치의 수직면을 지금 압자 각도로 묻습니다.
  - 3D: **빨간 점 = 허용 영역의 가장자리** (그 바깥은 막혔거나 팔이 닿지 않음)
  - 2D: 칸마다 **초록 = 허용, 빨강 = 막힘 또는 팔이 닿지 않음**

  펜던트 안전 설정이나 압자 각도를 바꾼 뒤에는 다시 누르세요.
- **Safety limits**: 왼쪽 열이 지금 값, 오른쪽 열이 한계입니다. 한계의 80 %를 넘으면 주황, 넘으면 빨강으로 바뀝니다. Safety 탭이나 Max descent를 바꾸면 바로 반영됩니다. Motion의 <kbd>Run press</kbd> 줄은 측정 방식입니다: `contact search → force steps`(기본) 또는 접촉 탐색을 끈 때 주황 `to 0.30 mm depth, no search`.
- **Robot controller**: 로봇 모드(Running이면 정상), 안전 모드(Normal / Reduced / Protective stop …), 펜던트 속도 슬라이더, PC 제어 스크립트가 돌고 있는지(running / stopped)를 보여 줍니다. 속도 슬라이더가 100 %가 아니면 주황으로 표시되고 그만큼 느리게 움직입니다.

<table>
<tr>
<td width="33%" valign="top"><img src="guide_img/13_robot3d.png" alt="3D 로봇 (Whole)과 경계 스캔"></td>
<td width="33%" valign="top"><img src="guide_img/14_robot3d_close.png" alt="Close-up"></td>
<td width="33%" valign="top"><img src="guide_img/11_limits.png" alt="2D 보기"></td>
</tr>
<tr>
<td valign="top"><sub>3D 로봇 (Whole). 시뮬레이션에서 3열과 4열 사이에 가상 경계를 두고 Scan robot boundary를 누른 모습입니다. 빨간 점이 허용 영역의 가장자리이고, x 약 0.4 m에서 세로로 늘어선 점이 그 경계입니다. 아래가 Safety limits 표입니다.</sub></td>
<td valign="top"><sub>Close-up. 플랜지, 압자(주황), 압자 끝(빨강), 센서와 탁셀(초록)이 같이 보입니다.</sub></td>
<td valign="top"><sub>2D로 바꾼 모습 (Close-up). 위에서 본 탁셀 16개와 경계 스캔 칸이 mm 단위로 보입니다.</sub></td>
</tr>
</table>

<a id="first"></a>
## 04 첫 동작 확인 (매번 켤 때)

측정 전에 공중에서 로봇이 명령대로 움직이고, 정지와 복구가 되는지 봅니다.

1. 왼쪽 <kbd>Live</kbd>의 *press force*가 0 근처(±0.2 N)에서 흔들리는지 봅니다. 이 정도 흔들림은 로드셀 잡음입니다.
2. <kbd>Move</kbd> 탭 → <kbd>Base frame</kbd> → 가운데 칸에 `1 mm` → <kbd>+Z</kbd>를 한 번 누릅니다. 로봇이 위로 1 mm 올라가야 합니다.
3. 키보드 **Space**(또는 <kbd>STOP</kbd>)를 누릅니다. 상태가 `E-STOP`으로 바뀌고 로봇이 보호정지됩니다.
4. 오른쪽 <kbd>Recover</kbd>를 누르고 확인합니다. 보호정지를 풀고 표면 반대쪽으로 2 mm 물러납니다.

> [!WARNING]
> **조그 방향**: <kbd>Base frame</kbd>의 ±X, ±Y, ±Z는 로봇 **Base** 좌표 방향입니다. 펜던트와 비교할 때는 Feature를 Base로 두세요. View로 두면 이 로봇에서는 Z가 약 400 mm 다르게 보입니다.

<img src="guide_img/02_move.png" alt="Move 탭" width="426">

_Move 탭. 위 JOG에서 Base frame / Sensor frame과 이동 거리(1 mm)를 고르고 ±X ±Y ±Z를 누릅니다. 아래 ALIGN TOOL이 자세 맞추기와 지금 기울기 표시입니다._

### 압자 자세 맞추기 (Move 탭 아래 Align tool)

- <kbd>Vertical to robot base</kbd>: 압자를 바닥에 수직(베이스 −Z)으로 세웁니다. 처음 설치할 때 씁니다.
- <kbd>Normal to sensor surface</kbd>: 센서 표면에 수직으로, 압자 X를 탁셀 1→4 방향으로 맞춥니다. 센서 위치를 알려 준 뒤에만 됩니다.
- 둘 다 압자 끝 위치는 그대로 두고 자세만 돌립니다. 접촉 중이면 거부합니다. 회전 각 제한은 없으니 크게 돌 때는 케이블을 보세요.
- 압자가 플랜지 축에서 50 mm 옆에 있어서, 돌릴 때 손목과 플랜지가 크게 움직입니다.

<a id="logging"></a>
## 05 CSV 기록 켜기

1. 맨 위 <kbd>CSV LOGGING</kbd> 막대의 <kbd>Save to</kbd>에 저장 폴더를 넣거나 <kbd>Browse…</kbd>로 고릅니다. 기본은 프로그램 폴더 안의 `runs`입니다.
2. <kbd>Name</kbd>에 오늘 실험 이름을 적습니다. 예: `sensorA_trial1`
3. <kbd>Start logging</kbd>을 누릅니다. `날짜_시각_이름` 폴더가 새로 생기고, 머리 막대에 `Logging · on`이 뜹니다.
4. 측정이 끝나면 <kbd>Stop logging</kbd>을 누릅니다. 로드셀 샘플마다 로봇 자세를 붙인 `sync.csv`를 만드는 데 몇 초 걸립니다. "Saved · sync.csv N rows"가 뜨면 끝입니다.

기록이 꺼진 상태에서 <kbd>Start</kbd>나 <kbd>Dry run</kbd>을 누르면 먼저 묻습니다. **Yes**는 기록을 켜고 실행, **No**는 기록 없이 실행, **Cancel**은 취소입니다.

<a id="teach"></a>
## 06 센서 위치 알려 주기 (티칭)

프로그램이 탁셀 16개가 로봇 좌표로 어디 있는지 알아야 측정할 수 있습니다. 방법은 두 가지입니다. 센서가 로봇 바닥면과 평행하게 놓여 있으면 **방법 A**가 간단합니다.

### 방법 A. 탁셀 1만 알려 주기 (권장)

1. 펜던트 프리드라이브나 <kbd>Move</kbd> 탭 조그로 압자 끝을 **탁셀 1 중심 위 2–3 mm**에 맞춥니다.
2. <kbd>Teach</kbd> 탭 → 맨 위 카드의 <kbd>Record P1</kbd>을 누릅니다. 옆에 좌표가 표시됩니다.
3. 아래 <kbd>Teach from taxel 1 only</kbd> 카드의 <kbd>Row 1 → 4 along</kbd>에서 탁셀 1→4가 놓인 방향을 고릅니다.
   - `+X` `−X` `+Y` `−Y`: 로봇 Base 좌표 축 방향 (펜던트 Feature = Base 기준)
   - `Tool X`: 압자의 지금 X축 방향. 툴을 탁셀 줄 방향으로 돌려 놓았을 때 씁니다.
4. 탁셀 13의 위치를 확인합니다. 위에서 볼 때 행 방향을 **반시계로 90°** 돌린 쪽(+X를 고르면 +Y 쪽)이 기본입니다. 반대쪽이면 <kbd>Flip column direction (1 → 13)</kbd>을 켭니다.
5. <kbd>Probe P1 and build frame</kbd>을 누릅니다. 로봇이 탁셀 1을 천천히(0.5 mm/s) 눌러 높이를 재고, 나머지 탁셀을 설계 피치 **6 mm** 간격으로 놓습니다.

<img src="guide_img/03_teach.png" alt="Teach 탭" width="426">

_Teach 탭. 위 TEACH POINTS 카드가 세 점 방법(방법 B), 아래 TEACH FROM TAXEL 1 ONLY 카드가 한 점 방법(방법 A)입니다. Record P1을 누르면 옆에 좌표(mm)가 표시됩니다._

### 내려가는 깊이 정하기 (Contact search)

티칭 프로빙과 측정 때 접촉을 찾으며 **최대 몇 mm까지 내려갈지** 정합니다. Teach 탭에서 아래로 스크롤하면 <kbd>Contact search</kbd> 카드가 있습니다. 카드 오른쪽 위 <kbd>On</kbd>이 켜져 있을 때(기본)의 이야기입니다. 끄는 방법은 [아래](#search-off)에 있습니다.

1. <kbd>Max descent</kbd> 칸에 mm 값을 넣고 Enter를 누르거나 다른 칸을 누릅니다. 아래 상태줄에 `Contact search: 5.0 mm`처럼 뜨면 적용된 것입니다.
2. `0`을 넣으면 `No limit`으로 표시되고, 닿을 때까지 내려갑니다.
3. 넣은 값은 기억했다가 다음에 켤 때 다시 씁니다.

- **티칭**: Record P1–P3로 기록한 높이에서부터 잰 거리입니다. 탁셀 위 3 mm에서 시작한다면 4–5 mm면 충분합니다.
- **측정**: 티칭한 표면 위 1 mm에서부터 잰 거리입니다. 2–3 mm면 충분합니다.
- 그 안에 닿지 않으면 그 작업을 멈추고 `No contact after … mm`를 띄웁니다. 좌표계가 틀렸을 때 엉뚱한 곳을 계속 내려가지 않게 하려면 값을 넣어 두는 편이 안전합니다.

<img src="guide_img/03b_search.png" alt="Contact search 카드 (켬)" width="409">

_Teach 탭 아래쪽 CONTACT SEARCH 카드. On이 켜져 있고 Max descent에 5.0 mm를 넣은 모습입니다. 켜져 있을 때 Press depth는 회색(쓰지 않음)입니다._

<a id="search-off"></a>
### 접촉 탐색 끄기: 정해진 깊이만 누르기

접촉을 찾지 않고 **탁셀마다 같은 깊이만큼만** 눌러 경로 순서대로 돌고 싶을 때 씁니다. 힘 제어가 없으므로 누르는 힘은 그 자리의 표면 높이와 센서 강성으로 정해집니다.

1. 먼저 평소처럼 티칭합니다. 티칭 자동 프로빙은 켬 · 끔과 상관없이 **늘 접촉을 찾습니다**(표면 높이를 재는 방법이라). 이렇게 잰 표면이 깊이의 기준(0 mm)이 됩니다.
2. <kbd>Contact search</kbd> 카드 오른쪽 위 <kbd>On</kbd>의 체크를 풉니다.
3. <kbd>Press depth</kbd>에 **표면에서 몇 mm 아래까지 누를지** 넣습니다(예: `0.30`). 0이면 티칭한 표면에 딱 닿는 높이입니다.
4. 가운데 <kbd>Protocol</kbd> 카드 머리에 `no contact search · 0.30 mm deep`이 뜨고, Force steps와 Ramp는 쓰지 않으므로 회색이 됩니다. <kbd>Hold per step</kbd>이 그 깊이에서 머무는 시간, <kbd>Hold after release</kbd>가 올라온 뒤 기다리는 시간, <kbd>Repeats</kbd>가 반복 횟수입니다.
5. <kbd>Check reachability</kbd> → <kbd>Dry run +5 mm</kbd> → <kbd>▶ Start</kbd>. 탁셀마다: 5 mm 위 → 영점 → 1 mm 위 → **1 mm/s로 Press depth까지** → 유지 → 1 mm 위 → 5 mm 위 → 다음 점.

<table>
<tr>
<td width="50%" valign="top"><img src="guide_img/03c_search_off.png" alt="Contact search 카드 (끔)"></td>
<td width="50%" valign="top"><img src="guide_img/08b_protocol_off.png" alt="접촉 탐색을 끈 때의 Protocol 카드"></td>
</tr>
<tr>
<td valign="top"><sub>On을 끄고 Press depth에 0.30 mm를 넣은 모습. 아래 설명이 끈 때의 동작으로 바뀝니다.</sub></td>
<td valign="top"><sub>끈 때의 Protocol 카드. 머리에 <code>no contact search · 0.30 mm deep</code>, Force steps는 not used, Ramp는 회색입니다.</sub></td>
</tr>
</table>

> [!WARNING]
> **끈 상태에서 알아 둘 것**
> - Press depth가 Safety 탭의 **압입 깊이 한계**(기본 1.5 mm)보다 깊으면 시작하지 않습니다. 더 깊이 누르려면 한계부터 올리세요.
> - 힘 · 횡력 · 힘 상승률 한계는 그대로 켜져 있어, 생각보다 세게 눌리면 로봇이 멈춥니다. 처음에는 얕게(0.1–0.2 mm) 시작해 그래프의 힘을 보고 늘리세요.
> - 깊이는 **티칭한 표면 기준**입니다. **한 점 티칭**은 센서가 바닥과 평행하다고 보므로, 센서가 기울어 있으면 높은 쪽 탁셀이 더 깊이 눌립니다. 이 모드에서는 **세 점 티칭**을 권합니다.
> - 켬 · 끔과 Press depth는 기억했다가 다음에 켤 때 그대로 씁니다. 오른쪽 패널 Safety limits의 <kbd>Run press</kbd> 줄에도 지금 방식이 보입니다.

### 방법 B. 탁셀 1 · 4 · 13 세 점 알려 주기

센서가 기울어져 있거나 회전 방향을 정확히 모를 때 씁니다.

1. 압자를 탁셀 1 위 2–3 mm에 맞추고 <kbd>Record P1</kbd>을 누릅니다.
2. 탁셀 4 위에서 <kbd>Record P2</kbd>, 탁셀 13 위에서 <kbd>Record P3</kbd>을 누릅니다.
3. <kbd>Auto-probe and build frame</kbd>을 누르면 세 점을 차례로 눌러 좌표계를 만듭니다.

세 점을 맞출 때의 수평 오차가 그대로 탁셀 위치 오차가 됩니다. ±0.1 mm로 맞추면 끝 탁셀 오차가 약 0.1–0.2 mm입니다.

### 결과 확인

<kbd>Sensor frame</kbd> 카드에 기울기, 피치, 두 축 사이 각이 나옵니다. 경고가 있으면 빨간 글로 표시됩니다. 머리 막대가 `Frame · taught`로 바뀝니다.

![티칭이 끝난 화면](guide_img/04_taught.png)

_티칭이 끝난 화면. 머리 막대가 Frame · taught로 바뀌고, 왼쪽 Live에 센서 좌표(Sensor mm)와 ALIGN TOOL의 기울기·요 각이 표시됩니다. 가운데 그림의 번호가 측정 순서입니다._

> [!CAUTION]
> **티칭이 이상하면 측정하지 마세요.** 측정 중 `Indentation depth`나 `No contact` 정지가 나면 대부분 좌표계가 틀린 것입니다. 다시 티칭한 뒤 반드시 [공중에서 미리 확인](#check)부터 하세요.

<a id="path"></a>
## 07 측정 순서 정하기 (Path)

가운데 4×4 그림에 측정 순서가 번호로 표시됩니다. 원하는 방법 하나를 쓰면 됩니다.

| 방법 | 쓰는 법 |
|---|---|
| <kbd>Raster</kbd> · <kbd>Serpentine</kbd> · <kbd>Random</kbd> | 정해진 순서. Raster는 줄마다 왼쪽부터, Serpentine은 지그재그, Random은 무작위 |
| <kbd>Click</kbd> | 그림에서 탁셀을 누르는 순서대로 |
| 순서 입력 + <kbd>Apply</kbd> | `1-4, 8-5, 9-12, 16-13`처럼 번호와 범위를 적음 |
| <kbd>Draw</kbd> | 그림 위에 끌어서 그리면 *Draw spacing*(기본 1 mm) 간격으로 점을 찍음. 탁셀 사이도 잴 수 있음 |
| <kbd>Import…</kbd> | `taxel` 열, 또는 `u_mm,v_mm` 열(탁셀 1 중심 기준 mm)이 있는 파일 |
| Points 탭 <kbd>Use as path</kbd> | 저장해 둔 위치들을 그 순서대로 경로로 씀 |

<img src="guide_img/05_points.png" alt="Points 탭" width="426">

_Points 탭. Save current로 지금 위치를 저장하고, 표에서 고른 뒤 Move to selected로 그 위치로 가거나 Use as path로 측정 경로로 씁니다. Start recording은 이동 궤적을 trace_NN.csv로 남깁니다._

<kbd>▶ Preview</kbd>를 누르면 그림에서 순서대로 재생해 보여 줍니다. <kbd>Export…</kbd>로 경로를 CSV로 저장해 두면 다음에 <kbd>Import…</kbd>로 다시 쓸 수 있습니다.

<a id="protocol"></a>
## 08 누르는 힘 정하기 (Protocol)

| 칸 | 뜻 | 기본값 |
|---|---|---|
| Force steps N | 차례로 누를 목표 힘. <kbd>+ Step</kbd>으로 추가, <kbd>− Remove</kbd>로 삭제 | 0.5, 1, 2, 3 |
| Hold per step | 각 힘에서 유지하는 시간 | 3.00 s |
| Ramp | 힘을 올리고 내리는 빠르기 | 1.00 N/s |
| Hold after release | 힘을 0으로 푼 뒤 기다리는 시간 | 0.30 s |
| Repeats | 경로 전체를 반복하는 횟수 | 1 × |

- **히스테리시스**를 보려면 내려가는 단계도 넣습니다. 예: `0.5, 1, 2, 1, 0.5`
- **반복성**은 Repeats가 2 이상이어야 계산됩니다.
- 목표 힘은 정지 한계([안전 한계](#safety)의 누르는 힘 6 N)보다 충분히 낮게 둡니다.
- Teach 탭에서 접촉 탐색을 끄면 힘 단계 대신 **정한 깊이**로 누릅니다. 이때 Force steps · Ramp는 쓰지 않고 카드 머리에 `no contact search`가 뜹니다([접촉 탐색 끄기](#search-off)).

<a id="check"></a>
## 09 공중에서 미리 확인

1. <kbd>▶ Preview</kbd>: 그림에서 순서가 맞는지 봅니다.
2. <kbd>Check reachability</kbd>: 모든 점이 로봇 안전 설정 안인지 로봇에게 물어봅니다. 안 되는 점은 그림에 **빨간색**으로 표시됩니다.
3. <kbd>Dry run +5 mm</kbd>: 센서를 누르지 않고, 탁셀 위 **10 mm** 높이로 경로 전체를 한 번 돕니다. 압자가 실제 탁셀 위를 지나는지 눈으로 확인합니다.

> [!WARNING]
> **첫 이동에서 손목이 돌 수 있습니다.** 측정 자세는 압자 X를 탁셀 1→4 방향으로 맞춥니다. 티칭할 때의 압자 방향과 많이 다르면 첫 이동에서 손목이 크게 돕니다. Dry run에서 먼저 보이니 케이블 걸림을 확인하세요.

<a id="run"></a>
## 10 측정 실행

1. 오른쪽 <kbd>▶ Start</kbd>를 누릅니다. 도달할 수 없는 점이 있으면 움직이기 전에 거부하고 빨간색으로 표시합니다.
2. 진행 중에는 그림에 지금 탁셀(주황)과 끝난 탁셀(초록), 압자 위치가 표시됩니다. 그래프에서 힘이 계단 모양으로 올라가는지 봅니다.
3. <kbd>Pause</kbd>: 지금 탁셀을 끝내고 5 mm 위에서 멈춥니다. 다시 누르면 이어서 잽니다.
4. <kbd>Abort</kbd>: 지금 탁셀을 끝내고 측정을 끝냅니다. 비상정지가 아닙니다.

![측정 중 화면](guide_img/07_running.png)

_측정 중. 맨 위 CSV LOGGING 막대에 기록 시간과 행 수, 가운데 그림에 끝난 탁셀(초록)·지금 탁셀(주황)과 압자 위치(빨간 십자), 오른쪽 그래프에 계단 모양 힘(0.5 → 1 → 2 N)과 Cap 변화, 아래 EVENT LOG에 접촉 높이(h_um)와 단계가 나옵니다. 캡처용으로 유지 시간을 짧게 했습니다._

> [!CAUTION]
> **측정 중에 창을 닫지 마세요.** 작업 중에 창을 닫으면 로드셀을 끊기 전에 로봇을 E-STOP으로 세웁니다(`Program closed during a job`). 다음에 켜기 전에 펜던트에서 보호정지를 풀어야 합니다. 일시정지 중에 닫으면 측정만 중단합니다.

<a id="stop"></a>
## 11 정지 · 복구 · 이어하기

정지는 세 가지 경로로 일어납니다.

- **STOP 버튼 또는 Space**: 사용자가 직접
- **안전 한계 초과**: 로드셀 값이 한계를 넘으면 자동 (아래 [안전 한계](#safety))
- **하드웨어 비상정지 버튼**: 이때는 버튼을 풀고 펜던트에서 해제한 뒤 Recover

정지 뒤 순서:

1. 상태줄과 Event log에서 **정지 이유**를 읽습니다.
2. 원인을 없앱니다. 예: 압자가 미끄러졌으면 위치를 확인합니다.
3. <kbd>Recover</kbd>: 보호정지를 풀고, 로봇 제어 스크립트를 다시 올리고, 표면 반대쪽으로 **2 mm** 물러납니다. 눌린 채 멈췄어도 물러나는 동안은 지금 힘 + 0.3 N까지 허용합니다. 물러나는데 힘이 오히려 커지면 다시 정지합니다.
4. <kbd>Resume run</kbd>: 끝낸 탁셀은 건너뛰고 중단된 탁셀부터 다시 잽니다.

![E-STOP 직후 화면](guide_img/08_estop.png)

_STOP(Space)을 누른 직후. 상태가 E-STOP으로 바뀌고 Recover 버튼이 켜집니다. 아래 상태줄과 EVENT LOG에 정지 이유가 나옵니다._

로봇 보호정지는 멈춘 뒤 몇 초가 지나야 풀 수 있어서 Recover가 몇 초 걸릴 수 있습니다.

<a id="results"></a>
## 12 결과 파일과 분석

기록 폴더(`runs\날짜_시각_이름`)에 생기는 파일:

| 파일 | 내용 |
|---|---|
| `ft.csv` | 로드셀 샘플마다(200 Hz) Fx Fy Fz Tx Ty Tz, 과부하, 탁셀, 단계 |
| `robot.csv` | 로봇 제어기 샘플마다(500 Hz) TCP 위치·자세, 속도, 관절, 센서 좌표(su, sv, sh) |
| `sync.csv` | 로드셀 샘플마다 그 순간의 로봇 자세. 힘과 위치를 한 줄에서 쓰려면 이 파일 |
| `cap.csv` | Cap 16채널 (실제 장비 모드에서는 아직 비어 있음) |
| `events.csv` | 이동·접촉·단계·정지 같은 일과 시각 |
| `meta.json` | 설정, 안전 한계, 센서 좌표계, 티칭 방법 |
| `points.csv`, `trace_NN.csv` | Points 탭에서 저장한 위치와 궤적 기록 |

`runs` 폴더는 GitHub에 올리지 않습니다(`.gitignore`). 실험 데이터는 따로 보관하세요.

탁셀별 힘–정전용량 곡선, 감도, 직선성, 히스테리시스, 반복성, 크로스토크 보고서 만들기. 명령 창에서 폴더 이름을 바꿔 실행합니다:

```bat
.venv\Scripts\python -m analysis.report runs\폴더이름
```

`runs\폴더이름\report\report.html`을 브라우저로 엽니다. 요약 표만 다시 만들려면:

```bat
.venv\Scripts\python -m analysis.summarize runs\폴더이름
```

Ubuntu에서는 경로를 슬래시로 씁니다 (보고서 · 요약):

```bash
.venv/bin/python -m analysis.report runs/폴더이름
.venv/bin/python -m analysis.summarize runs/폴더이름
```

<a id="safety"></a>
## 13 안전 한계 (Safety 탭)

장치 프로세스가 로드셀 샘플마다 검사하고, 넘으면 로봇을 바로 보호정지시킵니다. 화면이 멈춰도 동작합니다.

| 항목 | 기본 한계 | 뜻 |
|---|---|---|
| 누르는 힘 | 6 N | 압자가 누르는 힘 |
| 횡방향 힘 | 2 N | 옆으로 미는 힘. 미끄러짐이나 중심에서 벗어남 |
| 토크 | 0.15 N·m | \|Tx\|, \|Ty\| |
| 힘 상승률 | 200 N/s | 갑자기 세게 부딪힘 |
| 압입 깊이 | 1.5 mm | 접촉한 곳에서 더 들어간 거리 |
| 데이터 끊김 | 100 ms | 로드셀 값이 이 시간 동안 안 들어옴 |
| 과부하 비트 | 0xFF | 로드셀이 보내는 과부하 표시 |
| 경고 | 80 % | 누르는 힘이 한계의 80 %를 넘으면 멈추지 않고 알림만 |

<img src="guide_img/06_safety.png" alt="Safety 탭" width="426">

_Safety 탭. 위 LOAD-CELL LIMITS에서 한계를 바꾸고 Apply limits를 누릅니다. 시뮬레이션 모드는 누르는 힘 한계가 3 N으로 낮춰져 있고, 실제 장비 모드는 6 N(config.yaml)으로 시작합니다. 맨 아래 SIMULATION TESTS는 시뮬레이션 모드에만 있습니다._

- 값을 바꾸고 <kbd>Apply limits</kbd>를 누릅니다. 움직이는 중에는 못 바꿉니다. 바꾼 값은 `events.csv`와 `meta.json`에 남습니다.
- <kbd>Also watch while idle</kbd>(기본 켬): 프로그램이 로봇을 움직이지 않을 때(펜던트 조그, 프리드라이브)도 힘·횡력·토크·상승률·과부하를 봅니다.
- 영점을 다시 잡는 약 0.15초 동안은 로드셀이 원래 값(툴 무게, 장착 예압)을 내므로 힘 검사를 쉽니다. 이때 로봇은 서 있고, 과부하·끊김·STOP은 그대로 봅니다. 이 로드셀은 원래 값이 횡력 30 N, Fz 27 N 정도라 꼭 필요합니다.
- 데이터 끊김 동안에는 힘을 모르므로 2 mm/s로 누르던 중이면 최대 약 0.2 mm 더 들어갈 수 있습니다.

<a id="trouble"></a>
## 14 오류가 날 때

| 화면 문구 | 뜻 | 할 일 |
|---|---|---|
| `Could not connect to 192.168.10.2` | PC가 로봇에 닿지 않음 | 이더넷 케이블, 로봇 부팅, 펜던트 네트워크 IP 확인. PC 이더넷이 192.168.10.x인지 확인 |
| `Could not open the RFT on COM3` · `No data from the RFT` | 로드셀 포트를 못 열거나 데이터가 없음 | USB와 전원 확인. 장치 관리자에서 COM 번호가 바뀌었으면 `config.yaml`의 `rft.port` 수정. Ubuntu는 [Ubuntu에서만 나는 문제](#ubuntu-trouble) 참고 |
| `Robot control script is not running` · `setTcp refused` | 로봇에 올린 제어 스크립트가 멈춤 | 펜던트가 **Remote**인지, 보호정지 상태가 아닌지 확인 후 다시 누르거나 Recover. 버튼을 누를 때 자동으로 다시 올라감 |
| `Pose outside the safety limits` | 로봇 자체 안전 설정(안전 평면, 툴 위치, 관절 제한)이 그 자세를 막음 | <kbd>Scan robot boundary</kbd>로 어디가 막혔는지 그림으로 확인. 풀려면 펜던트 Installation → Safety에서 Planes · Tool Position · Joint Limits 수정 (프로그램에서는 풀 수 없음) |
| `No contact after … mm of travel` | Max descent만큼 내려가도 센서에 닿지 않음 | 시작 높이가 너무 높았거나 좌표계가 틀림. 시작 높이를 낮추거나 Max descent를 늘림. 계속 나면 다시 티칭 |
| `Indentation depth 1.50 mm > 1.50 mm` | 접촉점에서 1.5 mm 넘게 들어감 | 접촉 위치를 잘못 잡았을 가능성이 큼. 다시 티칭하고 Dry run으로 확인 |
| `Press depth … is deeper than the indentation depth limit` | 접촉 탐색을 끈 측정의 Press depth가 압입 깊이 한계보다 깊음. 로봇은 움직이지 않음 | Press depth를 줄이거나, 정말 필요하면 Safety 탭에서 Indentation depth 한계를 올림 |
| `Press force … > 6.00 N` · `Force rising … N/s` | 너무 세게 누르거나 부딪힘 | 원인 확인 후 Recover. 목표 힘이 높으면 낮춤 |
| `Lateral force …` · `Torque …` | 옆으로 밀림, 미끄러짐, 탁셀 가장자리를 누름 | 압자 자세(Normal to sensor surface)와 탁셀 위치 확인 |
| `Load-cell data gap … ms` | 로드셀 데이터가 100 ms 넘게 안 들어옴 | USB 케이블 확인. 다른 무거운 프로그램을 닫음 |
| `Program closed during a job` | 작업 중에 창을 닫아 로봇을 세움 | 펜던트에서 보호정지를 푼 뒤 다시 켬 |
| `Will not align while in contact` | 접촉 중에는 자세를 안 돌림 | +Z로 조금 올린 뒤 다시 |
| `Waypoints outside the safety limits` | 경로 일부가 로봇 안전 설정 밖 | 빨간 점을 빼거나 펜던트 안전 설정 확인 |

<a id="rft-test"></a>
> [!TIP]
> **로드셀만 따로 시험하기**: 로봇 없이 로드셀 수신률과 깨진 패킷만 볼 때 (10분):
> ```bat
> .venv\Scripts\python -m tools.rft_rate_test --port COM3 --seconds 600
> ```
> Ubuntu:
> ```bash
> .venv/bin/python -m tools.rft_rate_test --port /dev/ttyUSB0 --seconds 600
> ```

<a id="config"></a>
## 15 설정 파일 (config.yaml)

프로그램 폴더의 `config.yaml`을 메모장(Ubuntu: 텍스트 편집기)으로 열어 고칩니다. 고친 뒤에는 프로그램을 다시 켭니다. 지금 이 장비에 맞춘 주요 값입니다.

| 항목 | 값 | 설명 |
|---|---|---|
| `ur.ip` | `192.168.10.2` | 로봇 IP |
| `ur.freq` | `500` | UR5e는 500, CB3는 125 |
| `ur.tcp` | `[-0.05, 0, 0.06, 0, 0, 0]` | 플랜지 → 압자 끝 [m]. 펜던트 TCP hexsenbig과 같게 |
| `ur.payload_kg`, `ur.cog` | `0.35`, `[0, 0, 0.045]` | 툴 무게와 무게중심. 펜던트 Payload와 같게 맞출 것 |
| `rft.port` | `COM3` | 로드셀 포트 (Windows) |
| `rft.port_linux` | `/dev/ttyUSB0` | 로드셀 포트 (Ubuntu). [Ubuntu에서 쓰기](#ubuntu)의 5에서 확인 |
| `rft.rate_hz` | `200` | 로드셀 출력 주기 (실측) |
| `rft.press_sign` | `-1` | 압자를 손으로 눌렀을 때 Fz가 음수면 -1, 양수면 +1. Live 힘이 누를 때 양수로 나와야 함 |
| `sensor.pitch_mm` | `6.0` | 탁셀 간격 |
| `motion.f_contact` | `0.3` | 접촉 판정 힘 [N]. 로드셀 잡음이 ±0.15 N(최대 0.4 N)이라 0.1이면 공중에서 접촉으로 봄 |
| `motion.contact_hold_s` | `0.03` | 접촉 판정 힘을 이 시간 동안 계속 넘어야 접촉 |
| `motion.max_probe_travel` · `max_teach_travel` | `null` | 접촉을 찾으며 내려갈 최대 거리 [m]. null = 닿을 때까지. 화면의 Max descent로 바꾸면 그 값이 우선 |
| `motion.z_safe` · `z_near` | `0.005` · `0.001` | 탁셀 위 대기 높이 · 빠른 하강이 끝나는 높이 [m] |
| `motion.v_probe` | `0.001` | 접촉을 찾는 속도 [m/s] |
| `motion.kp` | `0.0004` | 힘 제어 이득 [m/s per N]. 힘이 출렁이면 낮추고, 너무 느리면 조금씩 올림 |
| `safety.*` | 위 안전 한계 표 | 프로그램을 켤 때의 기본 한계. 실행 중에는 Safety 탭에서 바꿈 |
| `protocol.*` | 0.5, 1, 2, 3 N … | 켤 때 Protocol 칸에 채워지는 값 |
| `protocol.contact_search` · `press_depth` | `true` · `0.0003` | 접촉 탐색 켬 · 끔과 끈 때 누르는 깊이 [m]의 처음 값. 화면에서 바꾸면 그 값을 기억해 우선 |
| `logging.root` · `name` | `runs` · `session` | 기본 저장 폴더와 이름 |

<a id="ubuntu"></a>
## 16 Ubuntu에서 쓰기

같은 프로그램과 같은 `config.yaml`을 Ubuntu 22.04.5 LTS에서도 씁니다. 처음 한 번 아래 준비를 하고, 그다음부터는 [프로그램 켜기](#launch)의 Ubuntu 명령으로 켭니다. 앞 장의 명령은 Windows 기준이니 아래 표대로 바꿔 씁니다.

> [!WARNING]
> **Ubuntu에서는 아직 실제 장비로 돌려 보지 않았습니다.** 처음에는 시뮬레이션(`./run_gui.sh`)으로 전체 흐름을 한 번 돌리고, 실제 장비는 [첫 동작 확인](#first)부터 낮은 속도로 합니다.

| | Windows | Ubuntu |
|---|---|---|
| 명령 창 열기 | 탐색기 주소창에 `cmd` | 파일에서 폴더 빈 곳 오른쪽 클릭 → 터미널에서 열기 |
| 프로그램 켜기 | `run_gui.bat` | `./run_gui.sh` |
| Python | `.venv\Scripts\python` | `.venv/bin/python` |
| 폴더 경로 | `runs\폴더이름` | `runs/폴더이름` |
| 로드셀 포트 | `rft.port` = `COM3` | `rft.port_linux` = `/dev/ttyUSB0` |
| 장치 프로세스 우선순위 | '높음' | nice −10 (아래 4에서 허락해야 함) |
| 화면 글꼴 | Segoe UI · Cascadia Mono | Ubuntu · DejaVu Sans Mono (한글은 Noto Sans CJK) |
| 저장 폴더·이름 기억 | Windows 사용자 설정 | `~/.config/CapChar/CapChar.conf` |
| <kbd>Open folder</kbd> | 탐색기 | 파일 (기본 파일 관리자) |

### 처음 한 번 준비

1. **폴더 받기**: GitHub에서 받습니다(`git clone https://github.com/YechanE/capchar.git`). Windows PC의 폴더를 복사해 왔다면 `.venv`와 `.venv_from_other_pc` 폴더는 Windows용이라 Ubuntu에서 쓸 수 없으니, 프로그램 폴더의 터미널에서 지웁니다.
   ```bash
   rm -rf .venv .venv_from_other_pc
   ```
2. **필요한 패키지 설치**: `libxcb-cursor0`가 없으면 프로그램 창이 뜨지 않습니다 (터미널에 `Could not load the Qt platform plugin "xcb"`). 글꼴은 화면 Event log와 분석 보고서 그림의 한글용입니다.
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-pip libxcb-cursor0 fonts-noto-cjk fonts-nanum
   ```
3. **Python 환경 만들기** (프로그램 폴더의 터미널에서): Ubuntu에 들어 있는 Python 3.10으로 새로 만듭니다. 인터넷이 필요하고 몇 분 걸립니다. 로봇 연결용 ur_rtde도 컴파일 없이 설치됩니다.
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements.txt
   ```
4. **로드셀 포트 권한과 우선순위 허락**: 아래 두 명령을 실행한 뒤 **로그아웃했다가 다시 로그인**해야 적용됩니다.
   ```bash
   sudo usermod -aG dialout $USER
   echo "$USER - nice -10" | sudo tee /etc/security/limits.d/capchar.conf
   ```
   다시 로그인한 뒤 새 터미널에서 `groups`에 `dialout`이 있고 `ulimit -e`가 `30`이면 둘 다 적용된 것입니다 (아니면 재부팅).

   우선순위를 허락하지 않아도 프로그램은 돌지만, 장치 프로세스가 보통 우선순위로 돌아 PC가 바쁠 때 `Load-cell data gap` 정지가 날 수 있습니다. 기록 폴더의 `meta.json`에서 `device_process_priority`가 `nice -10`이면 적용된 것이고, `unchanged (nice -10 not permitted)`면 안 된 것입니다.

   ur_rtde가 켤 때 실시간 우선순위를 얻지 못했다는 경고를 내면 같은 파일에 `$USER - rtprio 99` 줄도 넣습니다.
5. **로드셀 포트 이름 확인**: USB를 꽂고 아래 명령으로 이름을 본 뒤 `config.yaml`의 `rft.port_linux`에 넣습니다. `/dev/ttyUSB0` 또는 `/dev/serial/by-id/usb-FTDI_…`를 쓰며, 뒤엣것은 USB를 꽂는 순서가 바뀌어도 그대로입니다.
   ```bash
   ls -l /dev/serial/by-id/
   ```
   꽂자마자 `/dev/ttyUSB0`가 사라지면 Ubuntu 22.04의 점자 단말 서비스(brltty)가 FTDI 장치를 가져간 것입니다. `sudo apt remove brltty` 후 다시 꽂습니다.
6. **USB 지연 줄이기** (필요할 때만): [로드셀만 따로 시험하기](#rft-test)에서 묶음 간격이 8 ms를 넘으면 합니다. Linux FTDI 드라이버 기본값은 16 ms인데, 아래 규칙을 넣으면 1 ms로 고정됩니다.
   ```bash
   echo 'ACTION=="add", SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"' | sudo tee /etc/udev/rules.d/99-ftdi-latency.rules && sudo udevadm control --reload-rules
   ```
   USB를 다시 꽂은 뒤 `cat /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`가 `1`이면 적용된 것입니다.
7. **로봇 네트워크**: 로봇과 연결한 유선 랜을 설정 → 네트워크 → 유선 → IPv4 → 수동으로 바꾸고, 주소 `192.168.10.100`, 넷마스크 `255.255.255.0`을 넣습니다. `ping 192.168.10.2`로 확인합니다.
8. **켜기**: [프로그램 켜기](#launch)의 Ubuntu 명령으로 켭니다. `Permission denied`가 나면 실행 권한을 한 번 줍니다: `chmod +x run_gui.sh` (또는 `bash run_gui.sh`로 켬).

<a id="ubuntu-trouble"></a>
### Ubuntu에서만 나는 문제

| 증상 | 할 일 |
|---|---|
| 창이 안 뜨고 터미널에 `Could not load the Qt platform plugin "xcb"` | 위 2의 패키지 설치 (`libxcb-cursor0`) |
| `Could not open the RFT on /dev/ttyUSB0`, 터미널에 `Permission denied` | 위 4의 `dialout` 그룹 추가 후 다시 로그인 |
| 같은 문구, 터미널에 `Could not exclusively lock port` | 앞서 켠 CapChar가 아직 포트를 쥐고 있음. 이전 창과 터미널을 모두 닫고 다시 켬 |
| 같은 문구, 터미널에 `No such file or directory` | 위 5로 포트 이름 확인. 꽂자마자 사라지면 brltty 제거 |
| 분석 보고서 그림의 한글이 네모로 나옴 | 위 2의 글꼴 설치 후 `rm -rf ~/.cache/matplotlib` 하고 다시 실행 (matplotlib이 처음 실행 때 글꼴 목록을 저장해 둠) |

---

<sub>CapChar · 2026-10-26 실제 장비(UR5e, RFT on COM3)에서 확인한 값 기준. Ubuntu 절차(16장)는 아직 실제 Ubuntu PC에서 확인하지 않았습니다.</sub>
