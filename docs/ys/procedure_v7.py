"""procedure_v7.py -> procedure_v7.png (2026-11-21, user: "시간순서대로 j,f,l이 어떻게 절차와 정책으로 움직이는지 ... 각 절차나 정책 단계마다
베이스라인에서 테스트 완료한 범위도 표시"). baseline v7 one game, 20 g, timed from a recorded game (v7-2, real conditions, seed 1, s48 rec).
Top: three lanes (L, F, J): procedure steps (boxes) over the policy in use (bars). Bottom: one card per step: what, sensors, tested range, real-robot prep.
Run: python3 docs/ys/procedure_v7.py"""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
POL = {"velstand": "#9e9e9e", "rope14": "#2e86c1", "J": "#e67e22"}  # policy bar colours
NEW = "#1e8449"  # steps added in v7 (7-48, 7-50)
T_END = 42.0
# (number, lanes, t0, t1, short label, new in v7)
STEPS = [("①", "LF", 0.0, 1.0, "손잡이\n물기", False), ("②", "LF", 1.0, 8.0, "작업 위치로\n(뒤로 → 돌기 → 앞으로 → 마주 보기)", False),
         ("③", "L", 8.0, 10.4, "L 뒷걸음\n(발 세기)", False), ("④", "F", 10.4, 12.3, "F 뒷걸음\n카메라 간격", True), ("④", "L", 10.4, 12.3, "F 공 보며\n제자리 돌기", True),
         ("⑤", "LF", 12.3, 14.1, "멈춤\n확인", False), ("⑥", "LF", 14.1, 17.1, "시험 돌리기\n3 s, 무게 재기", True), ("⑦", "LF", 17.1, 18.1, "설정\n바꿈", True),
         ("⑩", "LF", 18.1, 38.9, "줄 돌리기 (표의 원 크기·박자)", False), ("⑪", "LF", 38.9, 39.4, "", False),
         ("⑥", "J", 14.0, 14.3, "", False), ("⑧", "J", 14.3, 21.3, "서서 기다리기\n(머리 정면, 자이로·발 세기)", False), ("⑨", "J", 21.3, 23.5, "넘김 → 출발\n→ 들어가며 L 쪽으로", False),
         ("⑩", "J", 23.5, 38.9, "줄넘기 (넘은 줄 20 = 끝, 10 = 성공)", False), ("⑪", "J", 38.9, 39.4, "", False)]
LANES = {"L": 2, "F": 1, "J": 0}
POLBAR = {"L": [(0, 14.1, "velstand (걷기·서기)", "velstand"), (14.1, 39.4, "rope14 (줄 돌리기, L용)", "rope14"), (39.4, T_END, "", "rope14")],
          "F": [(0, 14.1, "velstand (걷기·서기)", "velstand"), (14.1, 39.4, "rope14 (줄 돌리기, F용)", "rope14"), (39.4, T_END, "", "rope14")],
          "J": [(0, 21.3, "velstand (서서 기다리기)", "velstand"), (21.3, 38.98, "J 정책: v7-1 = R14@6950 · v7-2 = P1b@6100", "J"), (38.98, T_END, "velstand", "velstand")]}
EVENTS = [(14.1, "J 시작 소리"), (17.1, "무게 21.5 g 추정"), (21.3, "J 정책으로 넘김"), (22.9, "J 출발 →"), (23.5, "  자리 도착"), (38.9, "J 끝 소리")]

# cards: (number, title, what (procedure / policy), sensors, tested range (baseline v7, 7-51 unless noted), real-robot prep)
CARDS = [("①", "손잡이 물기", "거치대(작업 구역 밖)의 손잡이를 L·F가 묾", "-", "넓혀 시험 안 함\n(시뮬은 거치대가 손잡이를 부리 높이에 둠)", "손잡이 거치대 (지그)"),
         ("②", "작업 위치로", "10 cm 뒤로 → 90° 돌기 → 앞으로 → 다시 마주 보기", "발 세기(odometry), 자이로 방향", "참값 없는 잣대: 자기 위치는 발 세기만,\n방향 틀어짐 0.3°/s", "바닥 표시 (거치대·작업선)"),
         ("③", "L 뒷걸음", "L이 자기 자리까지 뒤로 (거리는 발 세기)", "발 세기", "위와 같음", "-"),
         ("④", "F 뒷걸음 + L 돌기\n(lk2, 7-48)", "F: 카메라로 본 L 손잡이 끝까지 간격이 목표에 오면 멈춤\nL: F 공이 1.5° 넘게 비껴 보이면 제자리 돌기", "F·L 머리 카메라 (30 Hz)", "간격 읽기 오차 2.3~2.8 mm.\n카메라 놓침·지연 범위는 J 카메라만 점검", "카메라 보정값 L +1.1°, F +10°를\n지그로 한 번 재기"),
         ("⑤", "멈춤 확인", "둘 다 1 s 넘게 가만히 → J가 시작 소리", "몸 속도", "-", "-"),
         ("⑥", "시험 돌리기\n(7-50)", "시작 소리에 L·F가 같은 시계로 줄 돌리기 시작.\n3 s 동안 자기 센서 48칸 × 2로 무게 추정", "L·F 관절·자세·지난 동작\n(귀로 시작 소리)", "무게 추정 12~30 g, 오차 sd 2.1 g\n박자 어긋남 ±10° (귀 오차)", "저울로 잰 줄 몇 개로 추정식 치우침\n맞추기, 마이크로 시작 소리 듣기"),
         ("⑦", "설정 고르기\n(7-49 표)", "추정 무게로 간격·원 크기·박자를 표에서 고름.\n넓혀야 하면(무거운 줄) 멈추고 F가 다시 물러남", "-", "줄 15~28 g (학습 범위)\n10·30 g은 학습 밖 (10 g 0%, 30 g 81%)", "실물 줄 무게는 정하지 않음"),
         ("⑧", "J 기다리기", "줄 옆 12~20 cm에서 머리를 정면(자리 쪽)으로\n두고 서서 대기, 서 있는 동안 자이로 필터.\nL의 공은 아직 카메라 시야 밖", "자이로, 발 세기,\nL·F가 보낸 위치 (자리)", "IMU 기울기 0~4°,\nJ 방향 오차 2° + 0.3°/s (참값 없는 잣대)", "L·F → J 통신 (위치 보내기)"),
         ("⑨", "J 출발·입장", "시작 소리 6.2 s 뒤부터 줄 위상 20~60°에 출발.\n발 세기로 걸어 들어가며 L 쪽으로 돌고,\n그때부터 카메라(L의 공)로 위치를 고침", "J 발 세기, 카메라", "출발 위상 0~80°, 명령 지연 15~35 ms,\n카메라 놓침 0~20%·지연 40~100 ms", "명령 지연 재기\n(20 ms 이하면 v7-2)"),
         ("⑩", "줄넘기", "J 정책이 박자 시계에 맞춰 뜀.\n오른발 들 때마다 '톡' 소리", "J 몸 센서, 시계, 카메라", "J 전압 6.5~8.2 V, 발 마찰 0.7~1.3,\n몸무게 ±5%, 약한 밀기", "-"),
         ("⑪", "끝 소리·멈춤", "걸리거나 20줄이면 J가 끝 소리 →\n0.1 s 뒤 L·F가 0.4 s에 걸쳐 원을 0으로", "L·F 귀", "-", "마이크로 끝 소리 듣기")]

fig = plt.figure(figsize=(25, 16.5))
fig.text(0.012, 0.975, "baseline v7 한 판의 순서: 줄 20 g, 실물 조건 (시간은 기록한 v7-2 한 판, 시드 1)", fontsize=19, weight="bold")
fig.text(0.012, 0.952, "칸 = 절차 (정책 바깥의 규칙),  아래 막대 = 그때 쓰는 정책 (신경망),  초록 테두리 = v7에서 더한 절차 (7-48 lk2, 7-49 표, 7-50 시험 돌리기)", fontsize=12.5, color="#333")
ax = fig.add_axes([0.06, 0.60, 0.92, 0.33]); ax.set_xlim(0, T_END); ax.set_ylim(-0.6, 3.0)
for nm, y in LANES.items():
  ax.text(-0.6, y + 0.32, {"L": "L\n(리더)", "F": "F\n(팔로워)", "J": "J\n(점퍼)"}[nm], ha="right", va="center", fontsize=14, weight="bold")
  for t0, t1, lab, k in POLBAR[nm]:
    ax.add_patch(plt.Rectangle((t0, y - 0.02), t1 - t0, 0.13, fc=POL[k], ec="white", lw=1))
    if lab: ax.text(t0 + 0.2, y + 0.045, lab, va="center", fontsize=9, color="white", weight="bold")
for n, ln, t0, t1, lab, new in STEPS:
  for c in ln:
    y = LANES[c] + 0.16; w = t1 - t0
    ax.add_patch(FancyBboxPatch((t0 + 0.04, y), w - 0.08, 0.56, boxstyle="round,pad=0,rounding_size=0.12", fc="#eaf5ec" if new else "#f4f6f7", ec=NEW if new else "#7f8c8d", lw=2.2 if new else 1.2))
    if w >= 0.9: ax.text(t0 + w / 2, y + 0.42, n, ha="center", va="center", fontsize=12, weight="bold", color=NEW if new else "#333")
    if lab and w >= 0.9: ax.text(t0 + w / 2, y + 0.2, lab, ha="center", va="center", fontsize=8.6 if w < 3 else 9.5, linespacing=1.1)
    elif w < 0.9: ax.text(t0 + w / 2, y + 0.66, n, ha="center", va="bottom", fontsize=11, weight="bold", color=NEW if new else "#333")
for t, lab in EVENTS:
  ax.axvline(t, color="#c0392b", lw=0.9, ls=":", zorder=0); ax.text(t, 2.70 if lab.endswith("→") else 2.88, lab, rotation=0, ha="right" if lab.endswith("→") else "left" if lab.startswith(" ") else "center", va="bottom", fontsize=9.5, color="#c0392b",
                                                                     bbox=dict(fc="white", ec="none", pad=1))
ax.annotate("무거운 줄 (지금보다 20 mm 넘게 넓혀야 할 때, 대략 22.5 g 이상):\n원을 0.5 s에 멈추고 → 1.5 s 서서 → F가 카메라로 다시 물러나 → ⑤로 돌아가 시작 소리",
            xy=(17.6, 1.2), xytext=(0.3, 0.55), fontsize=9.5, color=NEW, arrowprops=dict(arrowstyle="->", color=NEW, lw=1.6, connectionstyle="arc3,rad=0.3"),
            bbox=dict(fc="white", ec=NEW, boxstyle="round,pad=0.3"))
ax.set_yticks([]); ax.set_xlabel("판이 시작된 뒤 시간 (s)", fontsize=11); ax.set_xticks(range(0, 43, 2))
for s in ("left", "right", "top"): ax.spines[s].set_visible(False)
for i, (k, lab) in enumerate((("velstand", "velstand: 걷기·서기 정책 (L·F·J 같은 것)"), ("rope14", "rope14: 줄 돌리기 정책 (L용·F용, 20 g로 학습)"), ("J", "J 정책: 줄넘기 (v7-1 R14, v7-2 P1b)"))):
  fig.add_artist(plt.Rectangle((0.06 + 0.25 * i, 0.555), 0.012, 0.012, fc=POL[k], transform=fig.transFigure)); fig.text(0.076 + 0.25 * i, 0.556, lab, fontsize=11)

# cards
cols, rows = 6, 2; cw, chh, x0, y0 = 0.158, 0.245, 0.012, 0.035
hdr = ["하는 일", "쓰는 센서", "시험한 범위 (baseline v7)", "실물 시험 전 준비"]
for i, (n, t, what, sen, rng, prep) in enumerate(CARDS):
  r, c = divmod(i, cols); x = x0 + c * (cw + 0.006); y = y0 + (rows - 1 - r) * (chh + 0.012)
  new = n in ("④", "⑥", "⑦"); ec = NEW if new else "#7f8c8d"
  fig.add_artist(FancyBboxPatch((x, y), cw, chh, boxstyle="round,pad=0,rounding_size=0.006", fc="#fbfcfc", ec=ec, lw=2.0 if new else 1.0, transform=fig.transFigure))
  fig.text(x + 0.006, y + chh - 0.008, f"{n} {t}", fontsize=14, weight="bold", va="top", color=NEW if new else "#222", linespacing=1.05)
  for j, (h, v) in enumerate(zip(hdr, (what, sen, rng, prep))):
    yy = y + chh - 0.052 - j * 0.048
    fig.text(x + 0.006, yy, h, fontsize=10, color="#c0392b" if j == 2 else "#7f8c8d", weight="bold", va="top")
    fig.text(x + 0.006, yy - 0.015, v, fontsize=10.2, va="top", color="#111", linespacing=1.15)
x = x0 + 5 * (cw + 0.006)
fig.text(x + 0.004, y0 + chh - 0.008, "범례와 출처", fontsize=12.5, weight="bold", va="top")
fig.text(x + 0.004, y0 + chh - 0.04, "시험한 범위: 7-51 전체 조건 점검 (v7-1 34점,\nv7-2 7점, 점마다 256판)에서 나빠진 곳 없음.\n"
         "학습 밖(10·30 g, 위치 오차 1.5배)은 판정에 안 씀.\n\n실물 조건: 명령 지연 15~30 ms, IMU 기울기 0~2°,\n카메라 놓침 5%, 실물 카메라 시야.\n"
         "참값 없는 잣대: 위 + J·L·F가 참값을 모름\n(발 세기, 자이로 틀어짐, 귀 오차).\n\n성공률 (20 g, 실물 조건, 512판):\nv7-1 62.3%, v7-2 67.2%",
         fontsize=10.2, va="top", linespacing=1.25)
fig.savefig(os.path.join(HERE, "procedure_v7.png"), dpi=110)
