"""history_v7.py -> history_v7.png, baseline_lineage_v7.png: the whole model history up to 2026-11-24 and the baseline family tree up to v7.
history_v7.png = history_v6.png (kept as is: up to 2026-11-17) stacked on a new part:
  A. 2026-11-17 .. 11-21 (STAGES 7-43 .. 7-51), baseline v6 -> v7: one card per step (kept / dropped), v6-x vs v7-x per rope mass (7-50,
     fresh seeds 25-28) and on the two yardsticks (7-51, seeds 33-36).
  B. 2026-11-21 .. 11-24 (7-52 .. 7-54), after v7, evaluation only: one card per step, the baselines' numbers when each was decided,
     J's spot without radio (7-53) and J's camera per board (7-54).
baseline_lineage_v7.png = baseline_lineage_v6.png plus the two v7s (same J weights + two L·F procedures).
Run: python3 docs/ys/history_v7.py (before 2026-11-24 this file drew part A alone as history_v7.png)"""
import os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from history_v4 import J2, J4, LF, USER, card, path   # also registers the NanumSquare fonts the older figures use
HERE = os.path.dirname(os.path.abspath(__file__))
SQUARE = plt.rcParams["font.family"]; plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
KEEP, DROP, INFO = "#1e8449", "#c0392b", "#2e86c1"
C1, C2, G1, G2 = "#1f77b4", "#ff7f0e", "#bbbbbb", "#dddddd"
W, H = 20.0, 22.2
fig = plt.figure(figsize=(W, H))


def A(x, y, w, h):  # axes in inches from the top-left corner
  return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def cards(y, h, rows, title):
  fig.text(0.01, 1 - y / H, title, fontsize=14, weight="bold", va="top")
  ax = A(0.2, y + 0.5, W - 0.4, h); n = len(rows); ax.set_xlim(0, n); ax.set_ylim(0, 1); ax.axis("off")
  ax.annotate("", xy=(n - 0.02, 0.93), xytext=(0.02, 0.93), arrowprops=dict(arrowstyle="-|>", color="#999", lw=2))
  for i, (st, d, t, ls, c, v) in enumerate(rows):
    x = i + 0.05; ax.add_patch(plt.Rectangle((x, 0.08), 0.9, 0.78, fc="white", ec=c, lw=2.2))
    ax.text(x + 0.45, 0.97, d, ha="center", fontsize=10, color="#555")
    ax.text(x + 0.45, 0.80, st, ha="center", fontsize=13, weight="bold", color=c)
    ax.text(x + 0.45, 0.70, t, ha="center", fontsize=9.6 if n > 6 else 11, weight="bold")
    for j, l in enumerate(ls): ax.text(x + 0.45, 0.55 - 0.11 * j, l, ha="center", fontsize=8.6 if n > 6 else 10, color="#222")
    ax.add_patch(plt.Rectangle((x + 0.1, 0.12), 0.7, 0.1, fc=c, ec="none")); ax.text(x + 0.45, 0.17, v, ha="center", va="center", fontsize=9.5 if n > 6 else 10.5, color="white", weight="bold")


HND = {}  # legend handles per axes (empty bars give no colour)


def grouped(ax, cats, series, title, ylim=85, fs=8):
  m = len(series); w = 0.8 / m
  for j, (lab, col, vals, hatch) in enumerate(series):
    xs = [i + (j - (m - 1) / 2) * w for i in range(len(cats))]
    for xx, y in zip(xs, vals):
      if y is None: ax.text(xx, 1, "안 잼", ha="center", fontsize=7.5, color="#999", rotation=90); continue
      ax.bar(xx, y, w, color=col, hatch=hatch, ec="white" if not hatch else col, lw=0 if not hatch else 0.5, alpha=0.55 if hatch else 1)
      ax.text(xx, y + 1, f"{y:.0f}", ha="center", fontsize=fs)
    HND.setdefault(id(ax), []).append(Patch(fc=col, hatch=hatch, alpha=0.55 if hatch else 1, label=lab))
  ax.set_xticks(range(len(cats)), cats, fontsize=9.5); ax.set_ylim(0, ylim); ax.grid(alpha=0.3, axis="y"); ax.set_title(title, fontsize=10.5)
  ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- A. baseline v6 -> v7 (11-17 .. 11-21)
CARDS_A = [("7-43", "11/17 오전", "L·F 처음부터 학습 기획", ["LF3·LF4 손잡이가", "시계에서 약 50° 밀림", "→ 거르기 지표 정정"], INFO, "참고"),
           ("7-44", "11/17 오후", "L·F 이어 학습 LF5·LF6·LF6s", ["J 없는 잣대 ±5°로 좋았지만", "풀세트에서 L·F 넘어짐"], DROP, "버림"),
           ("7-45", "11/17 밤", "밤 작업 5가지", ["F 저장본 설정 누락 고침", "무게별 박자 보정", "22.5~28 g 4~50 → 59~69%"], INFO, "참고"),
           ("7-46", "11/18 오전", "J 고정, L·F 다시 학습", ["4번 모두 줄 돌리기 불안정", "풀세트 0~4%"], DROP, "버림"),
           ("7-47", "11/18 오후", "L·F 얼리고 박자 명령만", ["+2~7%p (25 g만)", "탐침: L·F 센서로 무게가 보임"], INFO, "참고"),
           ("7-48", "11/18~19", "걸어 나가기 lk2", ["F가 카메라 간격으로 멈춤", "20 g 58.1 → 62.8% (+4.7)"], KEEP, "v7에 들어감"),
           ("7-49", "11/20", "원래 문제로: 무게별 표", ["간격·원·박자를 무게마다", "무게를 알면 15~28 g 34~80%"], KEEP, "v7에 들어감"),
           ("7-50", "11/21 새벽", "시험 돌리기 (무게 스스로 재기)", ["줄 3 s 돌려 무게 추정", "(오차 2.1 g)", "15~28 g 4~58 → 15~68%"], KEEP, "v7에 들어감"),
           ("7-51", "11/21", "전체 조건 점검", ["33개 조건 + 참값 없는 잣대", "나빠짐 0 → baseline v7"], KEEP, "baseline v7")]
fig.text(0.5, 1 - 0.25 / H, "baseline v6 이후의 히스토리 (2026-11-17 ~ 11-24): baseline v7-1·v7-2와 그 뒤의 실물 전 점검", ha="center", va="top", fontsize=18, weight="bold")
fig.text(0.5, 1 - 0.68 / H, "카드 색: 초록 = baseline에 들어감, 빨강 = 버림, 파랑 = 참고(측정·정정), 보라 = 사용자 결정 대기. 성공률은 풀세트 10줄 이상, 모두 시뮬레이션.",
         ha="center", va="top", fontsize=11, color="#444")
cards(1.2, 4.6, CARDS_A, "A. baseline v6 → v7 (11-17 ~ 11-21): L·F를 다시 학습하는 길(빨강, 버림)에서, 학습 없이 L·F의 자리와 설정을 맞추는 길(초록)로")
MS = ["15 g", "17.5 g", "20 g", "22.5 g", "25 g", "28 g"]
V = {"v6-1": [3.5, 27.7, 58.4, 48.0, 23.8, 7.0], "v7-1": [14.5, 34.4, 59.4, 53.1, 58.4, 67.6],
     "v6-2": [2.7, 43.4, 65.6, 45.7, 15.6, 7.8], "v7-2": [11.7, 46.1, 70.7, 54.7, 64.1, 69.5]}
for k, (a, b) in enumerate((("v6-1", "v7-1"), ("v6-2", "v7-2"))):
  ax = A(0.9 + 6.6 * k, 7.05, 5.8, 3.6)
  grouped(ax, MS, [(f"baseline {a}", G1, V[a], None), (f"baseline {b}", C1 if k == 0 else C2, V[b], None)],
          f"줄 무게별 (실물 조건, 새 시드 25~28, {'512' if k == 0 else '256'}판씩, 7-50)")
  ax.set_ylabel("성공률 (%, 10줄 이상)"); ax.legend(handles=HND[id(ax)], fontsize=9, loc="upper left")
ax = A(14.3, 7.05, 5.3, 3.6)
grouped(ax, ["실물 조건\n20 g", "참값 없는 잣대\n20 g"], [("baseline v6-1", G1, [61.1, 45.5], None), ("baseline v7-1", C1, [62.3, 46.9], None),
        ("baseline v6-2", G2, [66.0, 45.5], None), ("baseline v7-2", C2, [67.2, 49.6], None)], "20 g 잣대 (새 시드 33~36, 512판씩, 7-51)\n33개 조건 점검: 나빠짐 0")
ax.legend(handles=HND[id(ax)], fontsize=8.5, ncol=2, loc="upper right")

# ---------------------------------------------------------------- B. after v7 (11-21 .. 11-24), evaluation only
CARDS_B = [("7-52", "11/21 밤", "한 판의 순서 그림·풀사이클 영상", ["procedure_v7.png (11단계)", "찾음: lk2의 F 멈춤 여유 설정이", "v7 플래그에 빠짐 (7-53: 구분 안 됨)"], INFO, "참고"),
           ("7-53", "11/23", "J 자리를 통신 없이 알 수 있나", ["걷기 목표 -15, 치우침 빼기 -9.5%p,", "기다리며 직접 재기 -11~-28%p", "→ 통신(BLE) 유지, 치우침 빼기는 대비책"], DROP, "통신 없는 방법 버림"),
           ("7-53", "11/23", "카메라를 90° 돌려 가로로 달기", ["실물 조건 +11.9 / +7.2%p", "표준 잣대 묶음 나빠짐 0", "@사용자: 장착은 바꾸지 않음"], USER, "장착 안 바꿈"),
           ("7-54", "11/23 밤~24", "장착 그대로, 보드별 실제 카메라", ["시제품 보정값 그대로 26 / 44% (잣대가 후함)", "시제품 4:3 모드 70 / 72%", "베타 보드 67 / 75%, 나빠짐 0"], USER, "J 보드 결정 대기"),
           ("지금", "11/24", "baseline v7-1·v7-2 유지", ["정할 것: J가 쓸 보드,", "실물 명령 지연 (v7-1 / v7-2)", "런타임은 로봇이 생길 때까지 보류"], USER, "사용자 결정 대기")]
cards(11.55, 4.4, [(s, d, t, [l.lstrip("@") for l in ls], c, v) for s, d, t, ls, c, v in CARDS_B],
      "B. baseline v7 이후 (11-21 ~ 11-24): 학습 없이 평가만, 실물로 가기 전에 L·F → J 통신과 J의 카메라 점검")
BL = ["v3", "v4", "v5-1", "v5-2", "v6-1", "v6-2", "v7-1", "v7-2"]
REAL = [41.0, 46.5, 55.7, 62.3, 61.1, 66.0, 62.3, 67.2]; TF = [None, 10.5, 19.8, 22.6, 45.5, 45.5, 46.9, 49.6]
ax = A(0.9, 17.2, 7.6, 3.9); xs = range(len(BL))
ax.bar([x - 0.2 for x in xs], REAL, 0.4, color=[J2, J4, J4, J2, J4, J2, C1, C2], label="실물 조건")
ax.bar([x + 0.2 for x in xs], [t or 0 for t in TF], 0.4, color=[J2, J4, J4, J2, J4, J2, C1, C2], alpha=0.45, hatch="//", label="참값 없는 잣대")
for x, r, t in zip(xs, REAL, TF):
  ax.text(x - 0.2, r + 1, f"{r:.0f}", ha="center", fontsize=8.5)
  ax.text(x + 0.2, (t or 0) + 1, f"{t:.0f}" if t else "안 잼", ha="center", fontsize=8.5 if t else 7.5, color="#222" if t else "#999")
ax.set_xticks(list(xs), [f"baseline\n{b}" for b in BL], fontsize=9); ax.set_ylim(0, 85); ax.grid(alpha=0.3, axis="y")
ax.legend(handles=[Patch(fc="#888", label="실물 조건"), Patch(fc="#888", alpha=0.45, hatch="//", label="참값 없는 잣대")], fontsize=9, loc="upper left")
ax.set_ylabel("성공률 (%, 10줄 이상)"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("baseline을 정할 때 잰 숫자 (줄 20 g, 7-30 잣대 이후)\n시드: v3 1·2, v4·v5 21~24, v6·v7 33~36 (묶음이 다르면 ±3~6%p 흔들림)", fontsize=10.5)
ax = A(9.5, 17.2, 4.6, 3.9)
grouped(ax, ["보낸 위치\n(v7, 통신)", "걷기 목표", "걷기 목표\n+ 치우침 빼기", "기다리며\n직접 재기"],
        [("v7-1", C1, [48.2, 32.4, 38.9, 30.3], None), ("v7-2", C2, [49.6, 35.4, 40.0, 38.5], None)], "J 자리를 어디서 얻나 (참값 없는 잣대,\n시드 41~44, 512판씩, 7-53)", ylim=70)
ax.legend(handles=HND[id(ax)], fontsize=9, loc="upper right"); ax.tick_params(axis="x", labelsize=8.8)
ax = A(14.8, 17.2, 4.9, 3.9)
grouped(ax, ["지금 잣대\n(세로)", "가로로\n달기", "시제품\n보정값 그대로", "시제품\n4:3 모드", "베타\n보드"],
        [("v7-1", C1, [56.6, 68.6, 25.6, 69.9, 67.4], None), ("v7-2", C2, [65.6, 72.9, 43.6, 71.7, 75.2], None)], "J의 카메라 (실물 조건, 시드 41~44, 512판씩,\n7-53 가로로 달기, 7-54 보드별)")
ax.legend(handles=HND[id(ax)], fontsize=9, loc="upper left"); ax.tick_params(axis="x", labelsize=8.5)
fig.text(0.045, 1 - 21.75 / H, "숫자 출처: STAGES-ys.md 7-43 ~ 7-54 (막대 왼쪽 그림은 7-30 · 7-33 · 7-41 · 7-51). 시제품 = Radxa Zero 3W(카메라 90° 돌려 달림), 베타 = 커스텀 보드 첫 판(똑바로). "
         "그림 코드: docs/ys/history_v7.py", fontsize=10, color="#555")


def lineage():
  """baseline_lineage_v6.png plus the v7 row, in the older figures' font."""
  with plt.rc_context({"font.family": SQUARE}):
    lf = plt.figure(figsize=(20, 15.6)); ax = lf.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(-31, 52); ax.axis("off")
    TOP = 40
    v3 = card(ax, 12.5, TOP, "baseline v3", "2026-11-09 · 사용자 승인", J2,
              [("b", "J = D1Asky@5994"), ("n", "입장부터 줄넘기까지 한 정책"), ("g", "실물 조건 (7-30 잣대, 시드 1·2)"), ("b", "41%"),
               ("r", "한계: 위치 추정, 명령 지연, 줄 무게")], nrow=6)
    v4 = card(ax, 37.5, TOP, "baseline v4", "2026-11-11 · 사용자 결정", J4,
              [("b", "J = 재학습 7 @6493 = v3 + 500 it"), ("n", "학습 때 명령 지연 15~40 ms"), ("g", "실물 조건 (시드 21~24)"), ("b", "46.5%"),
               ("r", "한계: 줄 무게, 참값 없이 10%")], nrow=6)
    w1 = card(ax, 64.0, TOP, "baseline v5-1", "2026-11-16 · 사용자 결정", J4,
              [("b", "J = R14 @6950 = v4 + 457 it"), ("n", "이어 학습, 머리 기울임 벌점 없음"), ("g", "실물 조건 / 참값 없는 잣대 (시드 21~24)"),
               ("b", "55.7% / 19.8%"), ("r", "한계: 줄 15 g 3%, 25 g 21%")], w=23, nrow=6)
    w2 = card(ax, 88.5, TOP, "baseline v5-2", "2026-11-16 · 사용자 결정", J2,
              [("b", "J = 재학습 1 @6100 = v3 + 106 it"), ("n", "위치를 3~10 cm 틀리게 알고 학습"), ("g", "실물 조건 / 참값 없는 잣대 (시드 21~24)"),
               ("b", "62.3% / 22.6%"), ("r", "한계: 지연 30·35 ms에서 v4보다 낮음")], w=21, nrow=6)
    V6 = [("n", "+ J 자리 = L·F가 발로 센 자기 위치 (4-12)"), ("n", "+ 서 있는 동안 자이로 칼만 필터 (4-11)"), ("g", "참값 없는 잣대 (시드 21~24)")]
    x1 = card(ax, 64.0, 17, "baseline v6-1", "2026-11-17 · 사용자 결정", J4,
              [("b", "J = v5-1과 같은 가중치")] + V6 + [("b", "19.8 → 42.5%"), ("g", "실물 조건: v5-1과 같음 (55.7%)"), ("r", "실물에 필요: L·F → J 통신")], w=23, nrow=7)
    x2 = card(ax, 88.5, 17, "baseline v6-2", "2026-11-17 · 사용자 결정", J2,
              [("b", "J = v5-2와 같은 가중치")] + V6 + [("b", "22.6 → 43.4%"), ("g", "실물 조건: v5-2와 같음 (62.3%)"), ("r", "실물에 필요: L·F → J 통신")], w=21, nrow=7)
    V7 = [("n", "+ 걸어 나가기 lk2 (7-48)"), ("n", "+ 시험 돌리기로 줄 무게 재고 표에서 설정 (7-49·7-50)"), ("g", "실물 조건 / 참값 없는 잣대, 20 g (시드 33~36)")]
    y1 = card(ax, 64.0, -6, "baseline v7-1", "2026-11-21 · 사용자 결정 (나빠짐 0이면 올림)", C1,
              [("b", "J = v6-1과 같은 가중치 (R14 @6950)")] + V7 + [("b", "62.3% / 46.9%  (v6-1 61.1 / 45.5)"), ("g", "줄 15 / 25 / 28 g (실물 조건, 시드 25~28)"),
               ("b", "3.5 / 23.8 / 7.0 → 14.5 / 58.4 / 67.6%"), ("u", "실물 명령 지연이 20 ms보다 길면 이것"), ("r", "한계: 줄 15 g 15%, 지연 30~45 ms 31%")], w=23, nrow=10)
    y2 = card(ax, 88.5, -6, "baseline v7-2", "2026-11-21 · 사용자 결정 (나빠짐 0이면 올림)", C2,
              [("b", "J = v6-2와 같은 가중치 (P1b @6100)")] + V7 + [("b", "67.2% / 49.6%  (v6-2 66.0 / 45.5)"), ("g", "줄 15 / 25 / 28 g (실물 조건, 시드 25~28)"),
               ("b", "2.7 / 15.6 / 7.8 → 11.7 / 64.1 / 69.5%"), ("u", "실물 명령 지연 20 ms 이하면 이것"), ("r", "한계: 줄 15 g 12%, 지연 30~45 ms 5%")], w=21, nrow=10)
    for a, b, lab in ((w1, x1, "학습 없음: J 절차 2개"), (w2, x2, "학습 없음: J 절차 2개"), (x1, y1, "학습 없음: L·F 절차 2개"), (x2, y2, "학습 없음: L·F 절차 2개")):
      path(ax, [(a["x"], a["b"]), (a["x"], b["t"])], USER, ls=(0, (4, 2)), lw=2)
      ax.text(a["x"] + 0.6, (a["b"] + b["t"]) / 2, lab, ha="left", va="center", fontsize=9.5, color=USER)
    ax.text(26.0, 9.0, "baseline v6 = v5의 J 가중치 그대로 + J 절차 2개 (학습 없음)\n\n"
            "1. J가 설 자리: L·F에게 준 걷기 목표의 가운데 대신,\n    L·F가 발로 센 자기 위치·방향을 J에게 보낸다 (로봇 사이 통신)\n"
            "2. J가 서서 기다리는 동안 자이로 치우침을 칼만 필터로 추정해 뺀다\n\n"
            "실물 조건에서는 v5와 같고, 참값을 하나도 주지 않는 잣대에서만\n차이가 난다 (v5-1 +22.8%p, v5-2 +20.8%p).",
            ha="center", va="center", fontsize=10.5, color="#333", linespacing=1.45, bbox=dict(boxstyle="round,pad=0.8", fc="#f7f3fa", ec=USER, lw=1.2))
    ax.text(26.0, -16.0, "baseline v7 = v6의 J 가중치 그대로 + L·F 절차 2개 (학습 없음)\n\n"
            "1. 걸어 나가기 lk2: F가 카메라로 L 손잡이 끝까지 간격을 재며 멈추고,\n    L은 F의 공을 보며 제자리에서 돈다\n"
            "2. 시험 돌리기: 시작 소리 뒤 3 s 줄을 돌리며 L·F가 자기 센서로\n    줄 무게를 재고(오차 2.1 g), 무게별 표에서 간격·원 크기·박자를 고른다\n\n"
            "전체 조건 점검(7-51): 학습 범위 안 나빠짐 0, 줄 15·25·28 g 크게 좋아짐, 20 g은 같음.\n"
            "v7 뒤(7-52~7-54)는 평가만: 통신 유지, J 카메라는 보드 결정 대기.",
            ha="center", va="center", fontsize=10.5, color="#333", linespacing=1.45, bbox=dict(boxstyle="round,pad=0.8", fc="#f7f3fa", ec=USER, lw=1.2))
    path(ax, [(v3["r"], 31), (v4["l"], 31)], J2, lw=2.2); ax.text((v3["r"] + v4["l"]) / 2, 31.9, "+500 it", ha="center", va="bottom", fontsize=9, color=J2)
    path(ax, [(v4["r"], 31), (w1["l"], 31)], J4, lw=2.2); ax.text((v4["r"] + w1["l"]) / 2, 31.9, "+457 it", ha="center", va="bottom", fontsize=9, color=J4)
    path(ax, [(v3["x"], v3["t"]), (v3["x"], 44.0), (w2["x"], 44.0), (w2["x"], w2["t"])], J2, lw=1.8)
    ax.text(50, 44.6, "baseline v3 + 106 it (재학습 1, 11/10 학습, 11/15 저장본 훑기에서 찾음)", ha="center", va="bottom", fontsize=9.5, color=J2)
    ax.text(50, -26.8, "여덟 baseline 모두 L(앞, 빨간 공)·F(뒤)의 정책 = rope14@19200 그대로 (v7은 L·F의 절차만 더함). 줄 무게용 L·F 학습 LF2~LF7은 모두 버림.",
            ha="center", va="center", fontsize=11, fontweight="bold", color=LF)
    lf.text(0.5, 0.972, "베이스라인 계보도 (2026-11-24 현재): baseline v3 → v4 → v5-1 → v6-1 → v7-1, v3 → v5-2 → v6-2 → v7-2", ha="center", va="center", fontsize=18, fontweight="bold")
    lf.text(0.5, 0.947, "실선 = 가중치를 이어받아 계속 학습, 보라 점선 = 같은 가중치에 절차만 더함. 보라 글씨 = 사용자 결정. v1·v2와 그 앞은 baseline_lineage.png.", ha="center", va="center", fontsize=11, color="#444")
    lf.text(0.03, 0.02, "숫자 출처: STAGES-ys.md 7-30 ~ 7-51. 그림 코드: docs/ys/history_v7.py", fontsize=10, color="#555")
    lf.savefig(os.path.join(HERE, "baseline_lineage_v7.png"), dpi=100); plt.close(lf)


if __name__ == "__main__":
  import io
  buf = io.BytesIO(); fig.savefig(buf, dpi=110); plt.close(fig); buf.seek(0); bot = Image.open(buf).convert("RGB")
  top = Image.open(os.path.join(HERE, "history_v6.png")).convert("RGB"); assert top.width == bot.width, (top.size, bot.size)
  out = Image.new("RGB", (top.width, top.height + bot.height), "white"); out.paste(top, (0, 0)); out.paste(bot, (0, top.height))
  out.save(os.path.join(HERE, "history_v7.png")); bot.save(os.environ.get("PART", "/tmp/history_v7_part.png"))
  lineage(); print("saved", HERE + "/history_v7.png", out.size, HERE + "/baseline_lineage_v7.png")
