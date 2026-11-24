"""overview_v7.py -> overview_v7.png (2026-11-24, user: "베이스라인 v7에 대해서 전체적으로 디테일을 정리한 이미지 ... 다른거 모르고 그 자료만
봐도 어떤 작업할건지 파악할 수 있어야해"). One page for a newcomer: the task, what baseline v7 is made of (policies + procedures, v7-1 vs
v7-2), one game in 11 steps, the numbers (standard set, rope mass, J's camera per board), the weak spots, the work left before a real test
(가 / 나 / 다 / 라 as in DEPLOY-ys.md) and what the user has to decide. Scene photo overview_v7_scene.png = two frames of the 7-52 film
(s48/film/v7_full_cycle.mp4 at 13.4 s and 52 s, cropped). Numbers: STAGES-ys.md 7-42 .. 7-54. Run: python3 docs/ys/overview_v7.py"""
import math, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
C1, C2 = "#1f77b4", "#ff7f0e"   # v7-1, v7-2 (as in history_v7)
NEW, RED, GREY, INK, USER = "#1e8449", "#c0392b", "#7f8c8d", "#222", "#8e44ad"
W, H = 24.0, 41.55
fig = plt.figure(figsize=(W, H))


def A(x, y, w, h):  # axes in inches from the top-left corner
  return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def T(x, y, s, **k):  # text in inches from the top-left corner
  k.setdefault("fontsize", 12); k.setdefault("color", INK); k.setdefault("va", "top")
  return fig.text(x / W, 1 - y / H, s, **k)


def head(y, n, title, sub=""):
  ax = A(0.4, y, W - 0.8, 0.55); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
  ax.add_patch(FancyBboxPatch((0, 0.08), 0.022, 0.84, boxstyle="round,pad=0,rounding_size=0.15", fc="#2c3e50", ec="none", transform=ax.transAxes))
  ax.text(0.011, 0.5, n, ha="center", va="center", color="white", fontsize=17, weight="bold")
  t = ax.text(0.032, 0.5, title, va="center", fontsize=19, weight="bold", color="#2c3e50")
  if sub:
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    ax.text(bb.x1 + 0.012, 0.48, sub, va="center", fontsize=12, color="#555")
  ax.plot([0, 1], [0.0, 0.0], color="#2c3e50", lw=1.2, transform=ax.transAxes, clip_on=False)


def box(x, y, w, h, ec="#bbb", fc="white", lw=1.2):
  ax = A(x, y, w, h); ax.axis("off")
  ax.add_patch(FancyBboxPatch((0.003, 0.003), 0.994, 0.994, boxstyle="round,pad=0,rounding_size=0.02", fc=fc, ec=ec, lw=lw, transform=ax.transAxes))
  return ax


def wilson(p, n, z=1.96):
  p /= 100; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return 100 * (c - h), 100 * (c + h)


def bars(ax, cats, series, n, ylim=90, fs=10.5):  # n = games per bar, or one per series
  m = len(series); w = 0.8 / m; ns = n if isinstance(n, list) else [n] * m
  for j, (name, col, vals) in enumerate(series):
    xs = [i + (j - (m - 1) / 2) * w for i in range(len(cats))]
    ax.bar(xs, vals, w * 0.95, color=col, label=name, zorder=2)
    for x, v in zip(xs, vals):
      lo, hi = wilson(v, ns[j]); ax.plot([x, x], [lo, hi], color="k", lw=0.9, zorder=3); ax.text(x, hi + 1.2, f"{v:.0f}", ha="center", fontsize=fs, zorder=3)
  ax.set_xticks(range(len(cats)), cats, fontsize=10.5); ax.set_ylim(0, ylim); ax.grid(axis="y", alpha=0.3, zorder=0)
  ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- title
T(0.4, 0.35, "baseline v7 한눈에 (2026-11-24 현재): 무엇을 하고, 무엇으로 되어 있고, 어디까지 왔고, 다음에 무엇을 하나", fontsize=24, weight="bold")
T(0.4, 0.95, "세 오리 줄넘기의 지금 기준 정책은 baseline v7-1과 v7-2입니다(2026-11-21 사용자 결정). 아래 숫자는 모두 시뮬레이션이고, 실물 시험은 아직 하지 않았습니다. "
  "실물 런타임 작업은 로봇이 생길 때까지 보류 중입니다.", fontsize=13, color="#444")

# ---------------------------------------------------------------- 1. task
Y = 1.6; head(Y, "1", "무엇을 하나", "세 마리가 줄넘기: 둘이 줄을 돌리고, 하나가 들어가 넘는다")
PW = 13.6; PH = PW * 520 / 1901
ax = A(0.4, Y + 0.8, PW, PH); ax.imshow(plt.imread(os.path.join(HERE, "overview_v7_scene.png"))); ax.axis("off")
T(0.5, Y + 0.88 + PH, "왼쪽: 걸어 나가 자리를 잡는 중 (F, J, L).   오른쪽: J가 돌고 있는 줄을 넘는 순간 (뒤는 F).   baseline v7-2, 줄 20 g, 실물 조건, 7-52 영상",
  fontsize=10.5, color="#555")
GY = Y + 1.25 + PH; box(0.4, GY, PW, 2.2, ec="#bbb", fc="#fafafa")
T(0.65, GY + 0.15, "이 그림에서 쓰는 말", fontsize=13, weight="bold", color="#444")
GLOSS = [("정책", "학습한 신경망. 센서 값을 받아 관절 목표를 냄"), ("절차", "정책 밖의 규칙: 언제 무엇을 켜고, 어디로 걷고, 무엇을 재나"),
         ("잣대", "성공률을 재는 시뮬 조건 묶음"), ("판 / 시드", "판 = 경기 한 번, 시드 = 무작위 조건의 번호"),
         ("95% 범위", "판 수가 정해져 생기는 흔들림. 차이가 이것보다 작으면 '구분 안 됨'"), ("발 세기", "걸음으로 자기 위치를 세는 추정 (odometry)"),
         ("시제품 / 베타", "J 머리의 보드: Radxa Zero 3W / 커스텀 보드 첫 판"), ("명령 지연", "정책이 명령을 낸 뒤 모터가 반응하기까지의 시간")]
for i, (k, s) in enumerate(GLOSS):
  x = 0.65 + 6.75 * (i % 2); y = GY + 0.6 + 0.38 * (i // 2)
  T(x, y, k, fontsize=11.5, weight="bold", color="#2c3e50"); T(x + 1.55, y, s, fontsize=11)
x0 = 14.5
ROWS = [("b", "로봇: Microduck"), ("", "약 800 g, 키 약 25 cm, 서보 모터 14개(다리 10, 목·머리 4), 머리에 카메라."),
        ("b", "역할 셋"),
        ("L", "L (리더): 줄 한쪽 손잡이를 부리로 물고 돌림. 손잡이 끝 빨간 공."),
        ("F", "F (팔로워): 다른 쪽 손잡이를 물고 L과 같은 박자로 돌림. 초록 공."),
        ("J", "J (점퍼): 줄 옆에서 기다리다 돌고 있는 줄 안으로 들어가 넘음."),
        ("", "J는 카메라로 L의 빨간 공과 머리 표식을 보고 자기 위치를 고침."),
        ("b", "한 판 (풀세트, 약 40 s)"),
        ("", "손잡이 물기 → 걸어 나가 자리 서기 → 시작 소리 → J 입장"), ("", "→ 줄넘기 → 끝 소리. 처음부터 끝까지 로봇 스스로."),
        ("b", "성공"), ("", "J가 출발한 뒤 걸리지 않고 10줄 이상 (20줄이면 끝)."),
        ("b", "방법"), ("", "MuJoCo 시뮬레이션에서 강화학습(PPO)으로 정책을 학습해"), ("", "실물로 옮김. 정책에는 실물에서 얻을 수 있는 정보만 넣음."),
        ("b", "원칙 (사용자)"), ("", "학습한 동작은 그대로 두고, 절차·설정으로 먼저 고침."), ("", "baseline은 실물 조건 성적으로만 정함.")]
yy = Y + 0.9
for k, s in ROWS:
  col = {"L": RED, "F": NEW, "J": "#d35400"}.get(k, INK)
  T(x0 + (0 if k == "b" else 0.25), yy, s, fontsize=13.5 if k == "b" else 12.3, weight="bold" if k else "normal", color=col)
  yy += 0.42 if k == "b" else 0.355

# ---------------------------------------------------------------- 2. what v7 is made of
Y = 9.05; head(Y, "2", "baseline v7을 이루는 것", "정책(학습한 신경망) + 절차(정책 밖의 규칙, 학습 없음)")
box(0.4, Y + 0.8, 11.4, 4.3, ec="#2e86c1")
T(0.65, Y + 0.95, "정책 (신경망)", fontsize=15, weight="bold", color="#2e86c1")
cols = [0.65, 2.45, 3.55, 8.3]
for c, s in zip(cols, ["정책", "누가", "하는 일", "체크포인트"]): T(c, Y + 1.5, s, fontsize=11.5, weight="bold", color="#555")
POLS = [("velstand", "L·F·J", "걷기·서기 (공식 정책)", "Hub velstand"), ("rope14", "L·F", "줄 돌리기 (줄 20 g으로 학습)", "rope14@19200"),
        ("J 정책 v7-1", "J", "입장부터 줄넘기까지 한 정책", "R14@6950"), ("J 정책 v7-2", "J", "같은 구조, 학습이 다름 (아래)", "P1b@6100")]
for i, r in enumerate(POLS):
  for c, s in zip(cols, r):
    T(c, Y + 1.95 + 0.42 * i, s, fontsize=12, weight="bold" if c == cols[0] else "normal",
      color=(C1 if "v7-1" in r[0] else "#c66a00" if "v7-2" in r[0] else INK) if c == cols[0] else INK)
T(0.65, Y + 3.75, "v7-1과 v7-2는 J 정책만 다르고 절차는 같습니다. J 입력 = 몸 센서 61칸 + 카메라 12칸.", fontsize=12, weight="bold")
T(0.65, Y + 4.1, "v7-1: 학습 때 명령 지연 15~40 ms를 넣음 → 지연에 강함 (30~45 ms에서 31%)", fontsize=11.5, color=C1)
T(0.65, Y + 4.42, "v7-2: 위치를 3~10 cm 틀리게 알고 학습 → 지연이 짧으면 더 높음 (30~45 ms에서 5%)", fontsize=11.5, color="#c66a00")
T(0.65, Y + 4.74, "고르는 규칙(사용자): 실물 J의 명령 지연이 20 ms 이하면 v7-2, 길면 v7-1", fontsize=11.5, weight="bold", color=USER)

box(12.1, Y + 0.8, 11.5, 4.3, ec=NEW)
T(12.35, Y + 0.95, "절차 (학습 없음): 언제 들어갔나", fontsize=15, weight="bold", color=NEW)
PROC = [("v3~v4", "J: 카메라로 본 L의 공·머리 표식으로 자기 위치 고치기, 서서 기다리기,", False),
        ("", "출발 창(줄 위상 20~60°에 출발), 발 세기로 위치 추정", False),
        ("v6", "J 자리 = L·F가 발로 센 자기 위치를 통신으로 받음 (4-12)", False),
        ("v6", "J가 서 있는 동안 자이로 치우침을 칼만 필터로 빼기 (4-11)", False),
        ("v7", "걸어 나가기 lk2: F가 카메라로 L까지 간격을 재며 멈추고,", True),
        ("", "L은 F의 공을 보며 제자리 돌기 (7-48)", True),
        ("v7", "시험 돌리기: 시작 뒤 3 s 줄을 돌리며 L·F가 줄 무게 추정 (오차 2.1 g, 7-50)", True),
        ("v7", "무게별 설정 표: 간격·원 크기·박자를 고름. 무거우면 F가 다시 물러남 (7-49)", True)]
yy = Y + 1.5
for tag, s, b in PROC:
  if tag: T(12.35, yy, tag, fontsize=11.5, weight="bold", color=NEW if tag == "v7" else GREY)
  T(13.2, yy, s, fontsize=11.8, weight="bold" if b else "normal"); yy += 0.4
T(12.35, Y + 4.78, "플래그", fontsize=9.5, color="#555")
T(13.0, Y + 4.8, "BEAT_W_STOP3D=1 BEAT_W_SETTLE_OFF=1.1,10 BEAT_W_LTRACK=1.5 BEAT_W_PROBE=docs/ys/probe/fit3.npz,docs/ys/probe/table.txt",
  fontsize=9.2, color="#555", family="DejaVu Sans Mono")

# lineage strip: arrows join the label boxes
ax = A(0.4, Y + 5.3, W - 0.8, 1.6); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 10)
ax.text(0, 9.7, "계보 (실선 = J 가중치를 이어받아 더 학습, 점선 = 같은 가중치에 절차만 더함)", fontsize=12, weight="bold", va="top", color="#444")
NODES = {"v3": (6, 3.9, "baseline v3\n11-09"), "v4": (24, 6.0, "v4  11-11\n+500 it, 지연 넣어 학습"), "v5-1": (44, 6.0, "v5-1  11-16\n+457 it"),
         "v6-1": (64, 6.0, "v6-1  11-17\n+ 절차 2 (4-11, 4-12)"), "v7-1": (86, 6.0, "v7-1  11-21\n+ 절차 3 (7-48~7-50)"),
         "v5-2": (44, 1.5, "v5-2  11-16\n+106 it, 위치 틀리게 학습"), "v6-2": (64, 1.5, "v6-2  11-17\n+ 절차 2"), "v7-2": (86, 1.5, "v7-2  11-21\n+ 절차 3")}
TX = {}
for k, (x, y, s) in NODES.items():
  col = C1 if k == "v7-1" else "#c66a00" if k == "v7-2" else "#555"
  TX[k] = ax.text(x, y, s, ha="center", va="center", fontsize=10.5, color=col, weight="bold" if k.startswith("v7") else "normal",
                  bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=2 if k.startswith("v7") else 1))
for a_, b_, ls in (("v3", "v4", "-"), ("v4", "v5-1", "-"), ("v5-1", "v6-1", "--"), ("v6-1", "v7-1", "--"), ("v3", "v5-2", "-"), ("v5-2", "v6-2", "--"), ("v6-2", "v7-2", "--")):
  ax.annotate("", xy=(0, 0.5), xycoords=TX[b_], xytext=(1, 0.5), textcoords=TX[a_], arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.5, ls=ls, shrinkA=4, shrinkB=4))

# ---------------------------------------------------------------- 3. one game
Y = 16.15; head(Y, "3", "한 판의 순서", "11단계, 초록 = v7에서 더한 절차. 시간은 기록한 v7-2 한 판(줄 20 g). 단계별 센서·시험 범위·실물 준비는 procedure_v7.png")
STEPS = [("①", "L·F", "손잡이 물기", ["거치대의 손잡이를", "부리로 묾"], "0 s", "velstand", False),
         ("②", "L·F", "작업 위치로", ["뒤로·돌기·앞으로·", "마주 보기 (발 세기)"], "1 s", "velstand", False),
         ("③", "L", "L 뒷걸음", ["자기 자리까지", "(발 세기)"], "8 s", "velstand", False),
         ("④", "L·F", "F 뒷걸음·L 돌기", ["F는 카메라로 간격", "재며 멈춤 (lk2)"], "10 s", "velstand", True),
         ("⑤", "L·F", "멈춤 확인", ["둘 다 1 s 가만히", "→ J가 시작 소리"], "12 s", "velstand", False),
         ("⑥", "L·F", "시험 돌리기", ["3 s 돌리며", "줄 무게 추정"], "14 s", "rope14", True),
         ("⑦", "L·F", "설정 고르기", ["무게별 표에서 고름.", "무거우면 F 다시 뒤로"], "17 s", "rope14", True),
         ("⑧", "J", "J 기다리기", ["줄 옆 12~20 cm에서 서서.", "자이로 필터, 자리는 통신"], "14~21 s", "velstand", False),
         ("⑨", "J", "J 출발·입장", ["줄 위상 20~60°에 출발,", "카메라로 위치 고침"], "21 s", "J", False),
         ("⑩", "L·F·J", "줄넘기", ["박자 시계에 맞춰 뜀.", "L·F는 계속 돌림"], "24~39 s", "J", False),
         ("⑪", "L·F·J", "끝 소리·멈춤", ["걸리거나 20줄이면", "끝 소리 → 원을 0으로"], "39 s", "velstand", False)]
POLC = {"velstand": ("#9e9e9e", "velstand"), "rope14": ("#2e86c1", "rope14 (L·F)"), "J": ("#e67e22", "J 정책")}
cw, gap = (W - 0.8 - 10 * 0.12) / 11, 0.12
for i, (n, who, name, ls, t, pol, new) in enumerate(STEPS):
  x = 0.4 + i * (cw + gap); ax = box(x, Y + 0.8, cw, 2.35, ec=NEW if new else "#999", fc="#eaf5ec" if new else "#f7f8f9", lw=2.4 if new else 1.2)
  ax.text(0.5, 0.9, f"{n} {name}", ha="center", va="center", fontsize=12.5, weight="bold", color=NEW if new else INK, transform=ax.transAxes)
  ax.text(0.5, 0.74, who + ("   ·  v7" if new else ""), ha="center", va="center", fontsize=10.5, color=NEW if new else GREY, weight="bold", transform=ax.transAxes)
  for j, l in enumerate(ls): ax.text(0.5, 0.53 - 0.15 * j, l, ha="center", va="center", fontsize=10.3, transform=ax.transAxes)
  c, pl = POLC[pol]; ax.add_patch(plt.Rectangle((0.06, 0.07), 0.88, 0.13, fc=c, ec="none", transform=ax.transAxes))
  ax.text(0.5, 0.135, "J 정책 (J), rope14 (L·F)" if n == "⑩" else pl, ha="center", va="center", fontsize=9.3, color="white", weight="bold", transform=ax.transAxes)
  T(x + cw / 2, Y + 3.25, t, ha="center", fontsize=10.5, color="#555")
T(0.4, Y + 3.65, "아래 막대 = 그 단계에서 움직이는 쪽이 쓰는 정책.  ⑥부터 ⑩까지 L·F는 rope14로 줄을 계속 돌리고, J는 ⑧까지 velstand로 서 있다가 ⑨에서 J 정책으로 넘어갑니다.",
  fontsize=11, color="#555")

# ---------------------------------------------------------------- 4. numbers
Y = 20.45; head(Y, "4", "성적 (시뮬레이션, 학습 없이 평가만)", "성공률 = 10줄 이상 넘은 판의 비율")
T(0.4, Y + 0.75, "잣대:  실물 조건 = 실물에서 생길 오차를 넣은 시뮬 (발 세기 위치 추정, 카메라 보정, 실물 카메라가 볼 수 있는 범위 가로 ±18.7°, 프레임 놓침 5%, IMU 장착 기울기 0~2°, 서서 기다리기).",
  fontsize=11.5, color="#333")
T(0.4, Y + 1.1, "          참값 없는 잣대 = 여기에 J가 참값을 하나도 모르게 함 (J 방향 틀어짐, L·F가 발로 센 위치, 귀 오차 등). 실물에 가장 가까움.   "
  "baseline을 정한 숫자(7-51, 시드 33~36, 512판): 실물 조건 62.3 / 67.2%, 참값 없는 잣대 46.9 / 49.6%, v6보다 나빠진 조건 0 (33개 중).", fontsize=11.5, color="#333")
ax = A(1.25, Y + 1.85, 10.6, 4.1)
SC = ["기준\n(실물 조건)", "명령 지연\n20 ms", "명령 지연\n30~45 ms", "줄 15 g", "줄 25 g", "약한 밀기", "카메라\n놓침 20%", "IMU 기울기\n0~4°"]
bars(ax, SC, [("baseline v7-1", C1, [57.4, 50.0, 31.2, 14.8, 60.9, 60.9, 59.8, 49.6]), ("baseline v7-2", C2, [64.1, 69.1, 5.1, 12.5, 67.6, 66.8, 65.6, 59.8])], 256, fs=10)
ax.legend(fontsize=10.5, loc="upper right", ncol=2); ax.tick_params(axis="x", labelsize=9.8); ax.set_ylabel("성공률 (%, 10줄 이상)\n검은 선 = 95% 범위", fontsize=11)
ax.set_title("① 표준 잣대 묶음: 조건을 하나씩 바꿔 재기 (시드 41·42, 256판씩, 7-54)", fontsize=12.5, weight="bold", loc="left")
ax.annotate("v7-2가 크게 떨어짐\n→ 지연을 재서 고름", xy=(2.2, 9), xytext=(2.9, 80), fontsize=10.5, color=RED, ha="center",
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
ax = A(12.75, Y + 1.85, 5.6, 4.1)
MS = ["15 g", "17.5 g", "20 g", "22.5 g", "25 g", "28 g"]
V71, V72 = [14.5, 34.4, 59.4, 53.1, 58.4, 67.6], [11.7, 46.1, 70.7, 54.7, 64.1, 69.5]
V61, V62 = [3.5, 27.7, 58.4, 48.0, 23.8, 7.0], [2.7, 43.4, 65.6, 45.7, 15.6, 7.8]
bars(ax, MS, [("v7-1", C1, V71), ("v7-2", C2, V72)], [512, 256], fs=9.5)
for i in range(6):
  for dx, v in ((-0.2, V61[i]), (0.2, V62[i])): ax.plot([i + dx - 0.17, i + dx + 0.17], [v, v], color="k", lw=2.2, zorder=4)
ax.plot([], [], color="k", lw=2.2, label="같은 J의 v6 (무게 맞춤 전)"); ax.legend(fontsize=9.5, loc="upper left")
ax.set_title("② 줄 무게별 (실물 조건, 시드 25~28, 7-50)", fontsize=12.5, weight="bold", loc="left")
ax = A(19.1, Y + 1.85, 4.5, 4.1)
BC = ["지금 잣대\n(세로 ±18.7°)", "시제품\n보정값 그대로", "시제품\n4:3 모드", "베타 보드"]
bars(ax, BC, [("v7-1", C1, [56.6, 25.6, 69.9, 67.4]), ("v7-2", C2, [65.6, 43.6, 71.7, 75.2])], 512, fs=9.5)
ax.tick_params(axis="x", labelsize=9.3); ax.legend(fontsize=9.5, loc="upper left")
ax.set_title("③ J의 보드에 따른 카메라 (7-54)", fontsize=12.5, weight="bold", loc="left")
T(0.95, Y + 6.62, "①의 참값 없는 잣대 (시드 41~44, 512판): v7-1 48.2%, v7-2 49.6%.   ②는 v7-1 512판, v7-2 256판.   ③은 실물 조건, 시드 41~44, 512판.   "
  "J 전류(뛰는 동안): 중앙 4.5~5.0 A, 상위 1% 10~11 A, 관절 끝 닿음 1.2~1.5회/s로 카메라·보드와 무관.", fontsize=10.8, color="#555")
T(0.95, Y + 6.95, "③ 시제품 보드(Radxa Zero 3W)는 카메라가 90° 돌려 달려 있고, 실물 보정값으로는 J의 왼쪽이 13.3°까지만 보여 들어가며 L의 공을 늦게 봅니다. "
  "센서를 4:3 모드(소프트웨어 설정)로 두면 회복. 베타 보드는 카메라가 똑바로 달려 넓게 봄.", fontsize=10.8, color="#555")

# ---------------------------------------------------------------- 5. weak spots
Y = 27.85; head(Y, "5", "약점 (시뮬에서 아는 것)")
WEAK = [("명령 지연", "30~45 ms면 v7-1 31%, v7-2 5%. 실물 지연을 아직 모름."),
        ("가벼운 줄", "15 g 12~15%, 17.5 g 34~46%. 10 g은 L·F가 넘어짐(학습 밖)."),
        ("참값 없는 잣대", "47~50%. J 방향(자이로 틀어짐, 놓을 때 방향)과 자리 오차가 큼."),
        ("J 카메라", "시제품 보드 그대로면 26 / 44% (지금 잣대가 후함, 7-54)."),
        ("통신", "L·F → J 자리 통신이 없으면 -9.5%p (걷기 목표 + 치우침 빼기, 7-53)."),
        ("런타임", "위 절차는 시뮬(ys_trio_scn.py)에만 있고 실물 코드에는 아직 없음.")]
for i, (k, s) in enumerate(WEAK):
  x = 0.6 + 11.7 * (i // 3); y = Y + 0.85 + 0.45 * (i % 3)
  T(x, y, k, fontsize=12.5, weight="bold", color=RED); T(x + 2.25, y, s, fontsize=12.2)

# ---------------------------------------------------------------- 6. work left
Y = 30.2; head(Y, "6", "실물 시험 전에 남은 일", "종류는 DEPLOY-ys.md와 같음: 가 학습 없이 / 나 실물에서 재기 / 다 재학습 / 라 큰 작업")
WORK = [("가", "학습 없이", [("J 보드에 맞춰 잣대의 카메라 범위 바꾸기 (7-54)", "보드 결정 대기"),
                          ("시제품이면 센서 4:3 모드를 baseline 8 후보로 (7-54)", "보드 결정 대기"),
                          ("박자 계산을 monotonic time으로 (3-1, 실물 전제)", "미착수")]),
        ("나", "실물에서 재기", [("J 명령 지연 → v7-1 / v7-2 고르기 (7-1)", "보류"),
                             ("실제 줄 무게, 시험 돌리기 추정식을 저울로 잰 줄 몇 개로 맞추기 (9-1)", "실물 시험 때"),
                             ("L·F 카메라 보정값 L +1.1°, F +10°를 지그로 재기 (7-48)", "실물 시험 때"),
                             ("J 자이로 틀어짐, 손으로 놓을 때 방향 오차 (4-11)", "실물 시험 때"),
                             ("시작·끝 소리 검출 지연 (3-2)", "보류"),
                             ("시제품이면 4:3 모드 사진 한 장으로 보이는 범위, 21 fps 지연 (7-54)", "보드 결정 뒤")]),
        ("다", "재학습", [("지금 계획 없음 (학습한 동작은 그대로 두는 원칙)", "-")]),
        ("라", "큰 작업 (런타임)", [("J 절차를 런타임으로: 카메라 12칸 관측, 카메라 위치 보정, 위치 보정 명령, 박자 시계, 소리 (1-3 / 2-2 / 4-3)", "보류 (설계 초안만)"),
                                 ("런타임 발 세기 고치기: 뛰는 동안 공중 구간 (1-2)", "계산 코드만, 연결 안 함"),
                                 ("L·F → J 자리 통신: BLE ChoraleBeacon에 8바이트 (4-12)", "보류"),
                                 ("L·F 절차: 걸어 나가기 lk2, 시험 돌리기, 설정 표 (7-48~7-50)", "보류"),
                                 ("시제품이면 mediad 센서 모드 4:3 (지금 pin_sensor_mode가 1920×1080으로 바꿈)", "보드 결정 뒤")])]
yy = Y + 0.8; KC = {"가": "#2e86c1", "나": "#d35400", "다": GREY, "라": USER}
for k, name, items in WORK:
  h = 0.4 * len(items) + 0.12; ax = box(0.4, yy, W - 0.8, h, ec=KC[k], fc="white", lw=1.4)
  ax.add_patch(plt.Rectangle((0, 0), 2.6 / (W - 0.8), 1, fc=KC[k], ec="none", transform=ax.transAxes))
  T(0.55, yy + h / 2, f"{k}. {name}", va="center", fontsize=13, weight="bold", color="white")
  for j, (s, st) in enumerate(items):
    T(3.25, yy + 0.1 + 0.4 * j, s, fontsize=12.2); T(20.3, yy + 0.1 + 0.4 * j, st, fontsize=12, weight="bold", color=KC[k])
  yy += h + 0.12

# ---------------------------------------------------------------- 7. decisions
Y = yy + 0.25; head(Y, "7", "정해 주실 것 (사용자)")
DEC = [("1. J가 쓸 보드", "시제품(Zero 3W) / 베타. 잣대의 카메라 설정과 baseline 8 후보가 정해짐 (시제품이면 4:3 모드, 베타면 지금 그대로). 지금 미정."),
       ("2. v7-1 / v7-2", "실물 명령 지연을 잰 뒤 고름 (20 ms 이하면 v7-2, 길면 v7-1)."),
       ("3. 런타임 작업 시작", "로봇이 생기면 6의 '라'부터 (지금 보류).")]
for i, (k, s) in enumerate(DEC):
  T(0.6, Y + 0.85 + 0.45 * i, k, fontsize=13, weight="bold", color=USER); T(3.6, Y + 0.85 + 0.45 * i, s, fontsize=12.5)

T(0.4, H - 0.5, "숫자 출처: STAGES-ys.md 7-42 ~ 7-54, DEPLOY-ys.md (제안 번호). 단계별 자세히: docs/ys/procedure_v7.png. 히스토리: docs/ys/history_v7.png. "
  "계보: docs/ys/baseline_lineage_v7.png. 그림 코드: docs/ys/overview_v7.py", fontsize=10.5, color="#666")
fig.savefig(os.path.join(HERE, "overview_v7.png"), dpi=100)
print("saved", os.path.join(HERE, "overview_v7.png"), "section 7 ends at", round(Y + 2.3, 2), "of", H)
