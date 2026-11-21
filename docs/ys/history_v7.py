"""history_v7.py -> history_v7.png: 2026-11-17 .. 11-21 (STAGES 7-43 .. 7-51), from baseline v6 to baseline v7.
Top: one card per step (what was tried, the number, kept / dropped). Bottom: v6-x vs v7-x per rope mass (7-50, fresh seeds 25-28)
and on the two yardsticks (7-51, seeds 33-36). Run: python3 docs/ys/history_v7.py"""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
KEEP, DROP, INFO = "#1e8449", "#c0392b", "#2e86c1"
# (step, date, title, lines, verdict colour, verdict word)
CARDS = [("7-43", "11/17 오전", "L·F 처음부터 학습 기획", ["LF3·LF4 손잡이가", "시계에서 약 50° 밀림", "→ 거르기 지표 정정"], INFO, "참고"),
         ("7-44", "11/17 오후", "L·F 이어 학습 LF5·LF6·LF6s", ["J 없는 잣대 ±5°로 좋았지만", "풀세트에서 L·F 넘어짐"], DROP, "버림"),
         ("7-45", "11/17 밤", "밤 작업 5가지", ["F 저장본 설정 누락 고침", "무게별 박자 보정", "22.5~28 g 4~50 → 59~69%"], INFO, "참고"),
         ("7-46", "11/18 오전", "J 고정, L·F 다시 학습", ["4번 모두 줄 돌리기 불안정", "풀세트 0~4%"], DROP, "버림"),
         ("7-47", "11/18 오후", "L·F 얼리고 박자 명령만", ["+2~7%p (25 g만)", "탐침: L·F 센서로 무게가 보임"], INFO, "참고"),
         ("7-48", "11/18~19", "걸어 나가기 lk2", ["F가 카메라 간격으로 멈춤", "20 g 58.1 → 62.8% (+4.7)"], KEEP, "v7에 들어감"),
         ("7-49", "11/20", "원래 문제로: 무게별 표", ["간격·원·박자를 무게마다", "무게를 알면 15~28 g 34~80%"], KEEP, "v7에 들어감"),
         ("7-50", "11/21 새벽", "시험 돌리기 (무게 스스로 재기)", ["줄 3 s 돌려 무게 추정", "(오차 2.1 g)", "15~28 g 4~58 → 15~68%"], KEEP, "v7에 들어감"),
         ("7-51", "11/21", "전체 조건 점검", ["33개 조건 + 참값 없는 잣대", "나빠짐 0 → baseline v7"], KEEP, "baseline v7")]
fig = plt.figure(figsize=(20, 11.5))
ax = fig.add_axes([0.01, 0.50, 0.98, 0.44]); ax.set_xlim(0, len(CARDS)); ax.set_ylim(0, 1); ax.axis("off")
ax.annotate("", xy=(len(CARDS) - 0.02, 0.93), xytext=(0.02, 0.93), arrowprops=dict(arrowstyle="-|>", color="#999", lw=2))
for i, (st, d, t, ls, c, v) in enumerate(CARDS):
  x = i + 0.05; ax.add_patch(plt.Rectangle((x, 0.08), 0.9, 0.78, fc="white", ec=c, lw=2.2))
  ax.text(x + 0.45, 0.97, d, ha="center", fontsize=10, color="#555")
  ax.text(x + 0.45, 0.80, st, ha="center", fontsize=13, weight="bold", color=c)
  ax.text(x + 0.45, 0.70, t, ha="center", fontsize=9.6, weight="bold", wrap=True)
  for j, l in enumerate(ls): ax.text(x + 0.45, 0.55 - 0.13 * j, l, ha="center", fontsize=8.6, color="#222")
  ax.add_patch(plt.Rectangle((x + 0.1, 0.12), 0.7, 0.1, fc=c, ec="none")); ax.text(x + 0.45, 0.17, v, ha="center", va="center", fontsize=9.5, color="white", weight="bold")
fig.text(0.01, 0.965, "baseline v6 → v7 (2026-11-17 ~ 11-21): L·F를 다시 학습하는 길(빨강, 버림)에서, 학습 없이 L·F의 자리와 설정을 맞추는 길(초록)로", fontsize=14, weight="bold")
MS = ["15 g", "17.5 g", "20 g", "22.5 g", "25 g", "28 g"]
V = {"v6-1": [3.5, 27.7, 58.4, 48.0, 23.8, 7.0], "v7-1": [14.5, 34.4, 59.4, 53.1, 58.4, 67.6],
     "v6-2": [2.7, 43.4, 65.6, 45.7, 15.6, 7.8], "v7-2": [11.7, 46.1, 70.7, 54.7, 64.1, 69.5]}
for k, (a, b) in enumerate((("v6-1", "v7-1"), ("v6-2", "v7-2"))):
  ax = fig.add_axes([0.05 + 0.33 * k, 0.07, 0.29, 0.34]); w = 0.38
  for j, (nm, col) in enumerate(((a, "#bbbbbb"), (b, "#1f77b4" if k == 0 else "#ff7f0e"))):
    xs = [m + (j - 0.5) * w for m in range(len(MS))]; ax.bar(xs, V[nm], w, color=col, label=f"baseline {nm}")
    for xx, y in zip(xs, V[nm]): ax.text(xx, y + 1, f"{y:.0f}", ha="center", fontsize=8)
  ax.set_xticks(range(len(MS)), MS); ax.set_ylim(0, 85); ax.set_ylabel("성공률 (%, 10줄 이상)"); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=0.3, axis="y")
  ax.set_title(f"줄 무게별 (실물 조건, 새 시드 25~28, {'512' if k == 0 else '256'}판씩, 7-50)", fontsize=10.5)
ax = fig.add_axes([0.72, 0.07, 0.26, 0.34]); Y = [("실물 조건\n20 g", 61.1, 62.3, 66.0, 67.2), ("참값 없는 잣대\n20 g", 45.5, 46.9, 45.5, 49.6)]; w = 0.2
for j, (lab, col, idx) in enumerate((("v6-1", "#bbbbbb", 1), ("v7-1", "#1f77b4", 2), ("v6-2", "#dddddd", 3), ("v7-2", "#ff7f0e", 4))):
  xs = [m + (j - 1.5) * w for m in range(len(Y))]; ys = [y[idx] for y in Y]; ax.bar(xs, ys, w, color=col, label=f"baseline {lab}")
  for xx, y in zip(xs, ys): ax.text(xx, y + 1, f"{y:.0f}", ha="center", fontsize=8)
ax.set_xticks(range(len(Y)), [y[0] for y in Y]); ax.set_ylim(0, 85); ax.legend(fontsize=8.5, ncol=2, loc="upper right"); ax.grid(alpha=0.3, axis="y")
ax.set_title("20 g 잣대 (새 시드 33~36, 512판씩, 7-51)\n33개 조건 점검: 나빠짐 0", fontsize=10.5)
fig.savefig(f"{HERE}/history_v7.png", dpi=110)
