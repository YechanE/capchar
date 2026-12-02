# Slip_detection_realtime

GW_Tactile 16 taxel 스트림에서 실시간으로 **idle / contact / SLIP** 판정. 모델은 `TIPA_Slip/train_nn.py` 로 학습한 작은 1D CNN 5개의 앙상블 (0.5 s 윈도우, 개당 37k 파라미터, CPU 추론 합계 ~2 ms/프레임 — 프레임 간격 8.4 ms).

```
pip install -r requirements.txt
python gui.py                                 # GUI: 포트 고르고 [연결] (시작 2 s 동안 센서에서 손 떼기 = baseline)
python gui.py --sim ../TIPA_Slip/data/261104_slip_pen/trial_003_tac.csv   # 센서 없이 녹화 파일 반복 재생
python realtime.py --tac COM7                 # 커맨드라인 버전
python replay.py recordings/<파일>_tac.csv --plot                          # 녹화 파일을 프레임 단위로 다시 돌려 그림
```

## GUI (`gui.py`)
- 맨 위: **IDLE** (회색) / **CONTACT** (파랑 — 접촉 중, slip 아님) / **SLIP** (빨강, 짧은 경보도 0.6 s 유지)
- 왼쪽: 4x4 택타일 Δ/scale, 최근 slip 경보 목록 (시각, 접촉 시작 후 몇 ms 에 떴는지, P(slip))
- 오른쪽: 최근 10 s 의 P(slip) / P(stable) / 임계값, 판정 상태 띠, 누르는 세기 (최대 |Δ|/scale)
- 아래: `Baseline 다시 (b)`, `● 녹화 (r)` — raw 를 `recordings/<날짜_시각>_<라벨>_tac.csv` 로 저장 (`TIPA_Slip` 의 `trial_NNN_tac.csv` 와 같은 형식), 임계값 / holdoff 슬라이더
- **오경보가 나면 그 상황을 녹화해 두기**: `replay.py` 로 다시 돌려 볼 수 있고, 라벨(stable/slip)을 골라 녹화하면 다음 학습 데이터로도 쓸 수 있다.

## 파일
| 파일 | 내용 |
|---|---|
| `gui.py` | tkinter GUI (센서 읽기·판정은 별도 스레드) |
| `realtime.py` | 커맨드라인 버전. 로봇 연동은 `on_slip()` 만 고치면 됨. `SimTactile` (녹화 파일 재생) 도 여기 |
| `slipnet.py` | 모델 정의, 전처리, 판정 규칙 (`SlipDetector`). 하드웨어 무관 — 다른 코드에선 프레임마다 `push(raw16)` |
| `replay.py` | 녹화 파일 재생. 옆에 `_labeled.csv` 가 있으면 검출률/지연/오경보, 채널 배치 일치 확인 |
| `model/model_s0..s4.pt` | 배포용 앙상블 (TIPA_Slip 13 trial 전부, seed 0~4: `python train_nn.py --split all --seed N`) |
| `driver/` | `TIPA_Slip/tactile.py` + ref CLI 복사본 (이 폴더만으로 동작) |

## 판정 규칙
1. 모델 예측이 idle 을 벗어난 시점 = 접촉 시작
2. 접촉 시작 후 `holdoff` (0.15 s) 동안 경보 금지 — 접촉 초반엔 slip/stable 구분 정보가 없음
3. 그 뒤 P(slip) >= `thr` (0.9) 가 `k` (3) 프레임 연속이면 SLIP
4. 경보가 꺼졌다 0.5 s 안에 다시 켜지면 같은 slip 으로 봄 (경보 목록 / `on_slip` 이 한 번만)

## 성능 (학습에 안 쓴 trial 5개: slip 접촉 56, stable 접촉 49 — 지연은 라벨상 접촉 시작부터)

| 모델 | slip 검출 | 지연 중앙값 | stable 오경보: 그대로 | 0.5배 세기 | 0.2배 세기 |
|---|---|---|---|---|---|
| 이전 (단일 모델, seed 3개 범위) | 91~100% | 160~177 ms | 10~20% | 24~35% | 57~80% |
| **현재 (press 증강, 5개 앙상블)** | **96%** | **160 ms** | **10%** | **10%** | **18%** |

"0.5배 / 0.2배 세기" = 노이즈는 그대로 두고 누르는 성분만 줄인 stable 접촉 (가볍게 누른 경우 흉내).
이전 모델은 **가볍게 누르기만 해도 slip** 으로 봤다: 수집 때 slip trial 은 약하게 (Δ/scale 2~5), stable trial 은 세게 (6~11) 눌러서
"신호가 작고 노이즈가 상대적으로 크면 slip" 이라는 지름길을 배움. 학습 때 누르는 성분 크기를 0.15~1.5배로 바꾸는 증강 (`train_nn.py` 기본) 으로 줄였다.

holdoff 를 줄이면 빨라지지만 stable 오경보가 늘어난다 (단일 모델 기준: 0 ms 에서 지연 ~60 ms / 오경보 ~40%, 300 ms 면 짧은 slip 을 놓쳐 검출 ~60%).

## 주의 / 남은 문제
- **데이터 한계가 가장 큼**: 13 trial, 한 날, 손가락/펜/종이컵. 아래 상황은 데이터에 없어서 오경보 가능성이 높다 → GUI 로 녹화해서 모으기
  - 가볍게 누르고 오래 (3 s 이상) 유지 — 학습한 stable 접촉은 최대 ~3 s
  - 세게 누른 채 미끄러뜨리기, 오래 쥐고 있다가 미끄러지는 경우 (지금은 누르자마자 미끄러뜨린 것만 있음)
  - 이 조건들로 stable / slip trial 을 몇 개씩 모아 `TIPA_Slip` 에서 라벨링·재학습하는 것이 근본 해결
- **baseline**: 시작할 때 아무것도 닿지 않아야 함. 상태줄 `baseline 편차` 가 1 을 넘으면 `b`. idle 동안은 시정수 20 s 로 천천히 따라감.
- **채널 배치**: `slipnet.py` 의 `CHIP_BLOCK` / `CH_POS` 는 `TIPA_Slip/label.py` 와 같아야 함. 배치를 고치면 `label.py` 재실행 -> 재학습 -> `model/` 교체.
