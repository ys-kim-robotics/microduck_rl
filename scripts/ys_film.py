"""ys_film.py (7-52) [out.mp4] [--test t_out,...]: one baseline v7-2 game (20 g, real conditions, rec r1) re-rendered as an edited 1080p film:
camera paths per step, slow / fast / frozen (bullet time) sim clock, cross-fades, head-camera insets, 3-D marks, a step bar; the 28 g branch from rec w1.
Run from the repo (uv run, MUJOCO_GL=egl)."""
import sys, os, math, json, wave, subprocess
import numpy as np, mujoco, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageFilter
X = os.environ["FILM_DIR"]; REPO = os.getcwd()  # FILM_DIR: rec/ (ys_fullset.py video REC=1: r1 = the game, w1 = the 28 g branch game) and film/ (output)
W, H, FPS, XF = 1920, 1080, 50, 0.5  # px, fps, s cross-fade
PW, PH = 576, 324  # head-camera inset
FN = "/usr/share/fonts/truetype/nanum/"
def F(n, s): return ImageFont.truetype(FN + n + ".ttf", s)
FT, FH, FB, FR, FS, FXL = F("NanumSquare_acEB", 44), F("NanumSquare_acB", 30), F("NanumBarunGothicBold", 26), F("NanumBarunGothic", 25), F("NanumBarunGothic", 21), F("NanumSquare_acEB", 96)
GREEN, ORANGE, BLUE, RED = (30, 132, 73), (230, 126, 34), (46, 134, 193), (192, 57, 43)

m = mujoco.MjModel.from_binary_path(f"{X}/rec/r1_g1.mjb")
m.vis.global_.offwidth, m.vis.global_.offheight = W, H; m.stat.extent = 1.5; m.vis.quality.offsamples = 8
m.vis.map.fogstart, m.vis.map.fogend = 2.0, 7.0; m.vis.rgba.fog[:] = (0.78, 0.84, 0.90, 1)
m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.55
FOV0 = 45.0; FOVP = 2 * math.degrees(math.atan(math.tan(math.radians(31)) * PH / PW))  # head camera: 62 deg wide (ys_trio_scn CAM_F)
d = mujoco.MjData(m); RM, RP = mujoco.Renderer(m, H, W), mujoco.Renderer(m, PH, PW)
for r_ in (RM, RP): r_.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
QUAT = [(m.jnt_qposadr[j] + (3 if m.jnt_type[j] == 0 else 0)) for j in range(m.njnt) if m.jnt_type[j] in (0, 1)]
BID = {w: m.body(w + "/trunk_base").id for w in ("robot", "turner", "partner")}
SID = {k: m.site(k).id for k in ("turner/stem_end", "partner/stem_end", "robot/head_camera", "partner/head_camera", "turner/head_camera")}
SKY = None


class Game:
  def __init__(s, nm):
    z = np.load(f"{X}/rec/{nm}_g1_rec.npz"); s.q, s.mp, s.mq, s.dt = z["q"], z["mp"], z["mq"], float(z["dt"])
    s.c = {k: z["row"][:, i] for i, k in enumerate(z["keys"])}; s.rec = json.loads(str(z["rec"])); s.n = len(s.q); s.t = s.c["t"]
    s.tp = float(s.t[np.argmax(s.c["ph"] == 20)])  # test swing start
    ev = lambda k: float(s.t[int(s.c[k][-1])]) if s.c[k][-1] >= 0 else None
    s.ks, s.kg, s.ka, s.kc = ev("ks"), ev("kg"), ev("ka"), ev("kc")
  def i(s, t): return int(np.clip(round(t / s.dt) - 1, 0, s.n - 1))
  def v(s, k, t): return s.c[k][s.i(t)]
  def set(s, t):  # the scene at sim time t (linear between steps, quaternions renormalised)
    f = np.clip(t / s.dt - 1, 0, s.n - 1); a = int(f); b = min(a + 1, s.n - 1); w = f - a
    q = s.q[a] * (1 - w) + s.q[b] * w
    for j in QUAT: q[j:j + 4] /= np.linalg.norm(q[j:j + 4])
    d.qpos[:] = q; d.mocap_pos[:] = s.mp[a]; d.mocap_quat[:] = s.mq[a]; mujoco.mj_forward(m, d)
  def snd(s, t0, t1):  # sound events (sim time, kind) in [t0, t1)
    k = np.nonzero(s.c["snd"])[0]; return [(float(s.t[i]), int(s.c["snd"][i])) for i in k if t0 <= s.t[i] < t1]


G1, GB = Game("r1"), Game("w1")
TB = np.loadtxt(f"{REPO}/docs/ys/probe/table.txt")


def sky():
  y = np.linspace(0, 1, H)[:, None, None]; top, hor = np.array([60, 98, 150]), np.array([199, 214, 230])
  return (top * (1 - y ** 0.6) + hor * y ** 0.6).repeat(W, 1).astype(np.uint8)


def cam_view(la, az, el, di):
  c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = la; c.azimuth, c.elevation, c.distance = az, el, di; return c


def project(p, view, w=W, h=H, fov=FOV0):
  la, az, el, di = view; az, el = math.radians(az), math.radians(el)
  f = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
  up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)]); rt = np.cross(f, up)
  q = np.asarray(p) - (np.asarray(la) - di * f); zz = q @ f; th = math.tan(math.radians(fov) / 2)
  if zz <= 1e-3: return None
  return w / 2 * (1 + (q @ rt) / zz / (th * w / h)), h / 2 * (1 - (q @ up) / zz / th)


def addg(scn, typ, size, pos, rgba, mat=None):
  if scn.ngeom >= scn.maxgeom: return None
  g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
  scn.ngeom += 1; return g


def line3(scn, a, b, wd, rgba):
  g = addg(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], rgba)
  if g is not None: mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, wd, np.asarray(a, float), np.asarray(b, float))


def render(R, view, marks=(), fov=FOV0):
  m.vis.global_.fovy = fov; R.update_scene(d, camera=cam_view(*view))
  for mk in marks: mk(R.scene)
  img = R.render().copy()
  blk = img.max(2) == 0; img[blk] = (SKY if R is RM else SKYP)[blk]
  return img


def head_view(site):  # free camera at the head camera site, looking along its x
  p = d.site_xpos[SID[site]].copy(); f = d.site_xmat[SID[site]].reshape(3, 3)[:, 0]
  return (p + 0.005 * f, math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(np.clip(f[2], -1, 1))), 0.005)


# ---------- 2-D drawing ----------
def rbox(dr, xy, fill, r=14, outline=None, w=2): dr.rounded_rectangle(xy, r, fill=fill, outline=outline, width=w)
def text_w(dr, s, f): b = dr.textbbox((0, 0), s, font=f); return b[2] - b[0]
def ease(u): u = min(1.0, max(0.0, u)); return u * u * (3 - 2 * u)
def lerp(a, b, u): return tuple(lerp(x, y, u) for x, y in zip(a, b)) if isinstance(a, (tuple, list, np.ndarray)) else a * (1 - u) + b * u
def fade(u, dur, a=0.6): return min(1.0, u * dur / a, max(0.0, (1 - u) * dur / a))


STEPS = [("①", "손잡이 물기"), ("②", "작업 위치로"), ("③", "L 뒷걸음"), ("④", "F 뒷걸음·L 돌기"), ("⑤", "멈춤 확인"), ("⑥", "시험 돌리기"), ("⑦", "설정 고르기"),
         ("⑧", "J 기다리기"), ("⑨", "J 출발·입장"), ("⑩", "줄넘기"), ("⑪", "끝 소리·멈춤")]
NEWV7 = {3, 5, 6}


def step_bar(dr, cur, alpha):
  x0, y0, gap = 40, H - 62, 6; cw = (W - 80 - gap * 10) / 11
  for i, (n, nm) in enumerate(STEPS):
    x = x0 + i * (cw + gap); on = i == cur; col = (GREEN if i in NEWV7 else ORANGE) if on else (25, 30, 38)
    rbox(dr, (x, y0, x + cw, y0 + 44), (*col, int((235 if on else 170) * alpha)), r=10, outline=(*(GREEN if i in NEWV7 else (110, 120, 130)), int(200 * alpha)), w=2 if i in NEWV7 else 1)
    s = f"{n} {nm}"; f = FS; dr.text((x + (cw - text_w(dr, s, f)) / 2, y0 + 9), s, font=f, fill=(255, 255, 255, int((255 if on else 170) * alpha)))


def chapter(dr, sh, u, alpha):
  i = sh["step"]; n, nm = STEPS[i]; col = GREEN if i in NEWV7 else ORANGE; a = int(255 * alpha)
  title = sh.get("title", f"{n} {nm}"); tw = text_w(dr, title, FT)
  rbox(dr, (36, 30, 36 + tw + 48, 106), (*col, int(225 * alpha)), r=16); dr.text((60, 44), title, font=FT, fill=(255, 255, 255, a))
  if sh.get("tag"): dr.text((40, 116), sh["tag"], font=FB, fill=(255, 255, 255, a), stroke_width=3, stroke_fill=(0, 0, 0, int(160 * alpha)))
  L = sh.get("lines", [])
  if L:
    lw = max(text_w(dr, s, FR) for _, s in L) + 200; y1 = H - 86; y0 = y1 - 22 - 40 * len(L)
    rbox(dr, (36, y0, 36 + lw, y1), (10, 14, 20, int(195 * alpha)), r=14)
    for j, (h, s) in enumerate(L):
      dr.text((58, y0 + 14 + 40 * j), h, font=FB, fill=(*((235, 120, 110) if h == "시험한 범위" else (150, 200, 255)), a)); dr.text((58 + 170, y0 + 14 + 40 * j), s, font=FR, fill=(255, 255, 255, a))


def clock(dr, sh, ts, alpha):
  a = int(255 * alpha); sp = sh.get("speed_label")
  s1 = f"t {ts:5.1f} s"; s2 = sp or ""; s0 = sh.get("corner", "baseline v7-2 · 줄 20 g · 실물 조건 · 시뮬레이션")
  w0 = text_w(dr, s0, FS); rbox(dr, (W - w0 - 64, 30, W - 36, 70), (10, 14, 20, int(170 * alpha)), r=10); dr.text((W - w0 - 50, 38), s0, font=FS, fill=(220, 230, 240, a))
  rbox(dr, (W - 470, 80, W - 36, 136), (10, 14, 20, int(170 * alpha)), r=10); dr.text((W - 454, 88), s1, font=FH, fill=(255, 255, 255, a))
  if s2: dr.text((W - 52 - text_w(dr, s2, FB), 94), s2, font=FB, fill=(255, 214, 102, a))


def tag3(dr, p, s, view, col=(255, 255, 255), alpha=1.0, dy=0.07):
  xy = project(np.asarray(p) + np.array([0, 0, dy]), view)
  if xy is None: return
  x, y = xy; w = text_w(dr, s, FS); rbox(dr, (x - w / 2 - 10, y - 40, x + w / 2 + 10, y - 8), (0, 0, 0, int(160 * alpha)), r=8); dr.text((x - w / 2, y - 37), s, font=FS, fill=(*col, int(255 * alpha)))


def pip(img, R_img, label, alpha, pos=(W - PW - 40, 150)):
  pi = Image.fromarray(R_img).convert("RGBA"); dr = ImageDraw.Draw(pi); dr.rectangle((0, 0, PW - 1, PH - 1), outline=(255, 255, 255, 255), width=4)
  dr.rounded_rectangle((8, 8, 16 + text_w(dr, label, FS) + 12, 44), 8, fill=(0, 0, 0, 170)); dr.text((20, 13), label, font=FS, fill=(255, 255, 255, 255))
  if alpha < 1: pi.putalpha(int(255 * alpha))
  img.alpha_composite(pi, pos)
  return pi


def reticle(img, p, R_view, pos, col, label):  # a ring on point p in the inset image (head camera)
  xy = project(p, R_view, PW, PH, FOVP)
  if xy is None or not (0 <= xy[0] < PW and 0 <= xy[1] < PH): return
  dr = ImageDraw.Draw(img); x, y = xy[0] + pos[0], xy[1] + pos[1]
  dr.ellipse((x - 26, y - 26, x + 26, y + 26), outline=(*col, 255), width=4); dr.text((x + 30, y - 14), label, font=FS, fill=(*col, 255), stroke_width=3, stroke_fill=(0, 0, 0, 200))


def gauge(dr, x, y, w, val, tgt, lo, hi, title, sub, alpha, true_v=None):
  a = int(255 * alpha); rbox(dr, (x - 16, y - 54, x + w + 16, y + 72), (10, 14, 20, int(190 * alpha)), r=12)
  dr.text((x, y - 46), title, font=FB, fill=(255, 255, 255, a))
  X_ = lambda v: x + (np.clip(v, lo, hi) - lo) / (hi - lo) * w
  dr.rectangle((x, y, x + w, y + 18), fill=(70, 80, 95, a)); dr.rectangle((x, y, X_(val), y + 18), fill=(*BLUE, a))
  dr.line((X_(tgt), y - 8, X_(tgt), y + 26), fill=(255, 214, 102, a), width=5); dr.text((X_(tgt) - 40, y + 26), f"멈춤 {tgt:+.0f}", font=FS, fill=(255, 214, 102, a))
  if true_v is not None: dr.polygon([(X_(true_v), y - 2), (X_(true_v) - 9, y - 16), (X_(true_v) + 9, y - 16)], fill=(150, 255, 160, a))
  dr.text((x + w - text_w(dr, sub, FS), y - 46), sub, font=FS, fill=(200, 215, 235, a))


def dial(dr, cx, cy, r, ph_deg, win, alpha, label):
  a = int(255 * alpha); rbox(dr, (cx - r - 30, cy - r - 60, cx + r + 30, cy + r + 50), (10, 14, 20, int(190 * alpha)), r=12)
  dr.text((cx - r - 14, cy - r - 52), label, font=FB, fill=(255, 255, 255, a))
  dr.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(200, 210, 220, a), width=3)
  dr.pieslice((cx - r, cy - r, cx + r, cy + r), -90 + win[0], -90 + win[1], fill=(*GREEN, int(190 * alpha)))
  t = math.radians(ph_deg - 90); dr.line((cx, cy, cx + r * math.cos(t), cy + r * math.sin(t)), fill=(255, 214, 102, a), width=6)
  dr.text((cx - 60, cy + r + 8), f"줄 위상 {ph_deg % 360:3.0f}°", font=FS, fill=(255, 255, 255, a))


# ---------- marks (3-D) ----------
def mk_gap(scn):  # line between the two stem ends (F's camera reading)
  line3(scn, d.site_xpos[SID["turner/stem_end"]], d.site_xpos[SID["partner/stem_end"]], 0.004, (0.2, 0.9, 1.0, 0.85))


def mk_spot(g, ts):
  def f(scn):
    sx, sy = g.v("sx", ts), g.v("sy", ts)
    if not np.isfinite(sx): return
    addg(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.05, 0.0012, 0], [sx, sy, 0.0012], (0.2, 0.85, 0.35, 0.55))
    if g.v("ks", ts) >= 0:
      p = d.xpos[BID["robot"]]; e = np.array([p[0] - g.v("dx", ts), p[1] - g.v("dy", ts), 0.003])  # drift = true - estimate
      addg(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.0015, 0], e, (1.0, 0.6, 0.1, 0.75))
      addg(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.0012, 0], [p[0], p[1], 0.0025], (1, 1, 1, 0.6))
  return f


# ---------- shots ----------
def P(w): return d.xpos[BID[w]].copy()
def TL(g, k, ts, tt): return {"kind": "t", "v": g.v(k, ts)}

SH = []  # each: game, t0, t1, dur, cam(u) -> view, step, ...
def shot(**k): k.setdefault("g", G1); SH.append(k)

g = G1; tp, ks, kg, ka, kc = g.tp, g.ks, g.kg, g.ka, g.kc
LINES = {0: [("하는 일", "거치대(작업 구역 밖)에 놓인 손잡이를 L·F가 부리로 묾"), ("정책", "L·F velstand (서기)"), ("실물 준비", "손잡이 거치대 지그")],
         1: [("하는 일", "10 cm 뒤로 → 90° 돌기 → 앞으로 → 다시 마주 보기"), ("센서", "발 세기(odometry), 자이로 방향"), ("정책", "L·F velstand (걷기)"),
             ("시험한 범위", "참값 없는 잣대: 위치는 발 세기만, 방향 틀어짐 0.3°/s")],
         2: [("하는 일", "L이 자기 자리까지 뒷걸음 (거리는 발 세기)"), ("정책", "L velstand (걷기)")],
         3: [("하는 일", "F: 카메라로 본 L 손잡이 끝까지의 간격이 목표에 오면 멈춤"), ("", "L: F의 공이 1.5° 넘게 비껴 보이면 제자리에서 돎"),
             ("정책", "L·F velstand (걷기) · 절차 lk2 (7-48)"), ("시험한 범위", "간격 읽기 오차 2.3~2.8 mm"), ("실물 준비", "카메라 보정값 L +1.1°, F +10° (지그로 한 번)")],
         4: [("하는 일", "둘 다 1 s 넘게 가만히 서면 J가 시작 소리를 냄"), ("정책", "L·F velstand (서기)")],
         5: [("하는 일", "시작 소리에 L·F가 같은 시계로 줄 돌리기 시작, 3 s 동안 무게 재기"), ("센서", "L·F 각자 48칸 (관절·자세·지난 동작) → 회귀식"),
             ("정책", "L·F rope14 (줄 돌리기) · 절차 7-50"), ("시험한 범위", "무게 12~30 g에서 추정 오차 sd 2.1 g, 박자 어긋남 ±10°"), ("실물 준비", "저울로 잰 줄 몇 개로 추정식 치우침 맞추기")],
         6: [("하는 일", "추정 무게로 표(7-49)에서 간격·원 크기·박자를 고름"), ("", "20 g 근처: 넓힐 필요 없음 → 시험 돌리기가 그대로 본 경기"),
             ("시험한 범위", "줄 15~28 g (학습 범위). 10 g 0%, 30 g 81% (학습 밖)")],
         7: [("하는 일", "J는 줄 옆 12~20 cm에서 머리를 정면(자리 쪽)으로 두고 서서 대기"), ("센서", "자이로, 발 세기 (L의 공은 아직 카메라 시야 밖)"), ("정책", "J velstand (서기)"),
             ("시험한 범위", "IMU 기울기 0~4°, J 방향 오차 2° + 0.3°/s (참값 없는 잣대)")],
         8: [("하는 일", "시작 소리 6.2 s 뒤부터, 줄 위상 20~60°에 출발해 걸어 들어감"), ("센서", "발 세기, 자리 앞에서 L 쪽으로 돈 뒤 카메라(L의 공)"), ("정책", "출발 1 s 전 J 정책으로 넘김 (v7-2: P1b@6100)"),
             ("시험한 범위", "출발 위상 0~80°, 명령 지연 15~35 ms, 카메라 놓침 0~20%·지연 40~100 ms"), ("실물 준비", "명령 지연 재기 (20 ms 이하면 v7-2, 아니면 v7-1)")],
         9: [("하는 일", "박자 시계에 맞춰 줄넘기, 오른발 들 때마다 '톡'"), ("정책", "J 정책 · L·F rope14"),
             ("시험한 범위", "J 전압 6.5~8.2 V, 발 마찰 0.7~1.3, 몸무게 ±5%, 약한 밀기")],
         10: [("하는 일", "걸리거나 20줄이면 J가 끝 소리 → 0.1 s 뒤 L·F가 0.4 s에 원을 0으로"), ("정책", "J velstand (서기) · L·F rope14")]}

tJ = 0.169
shot(t0=0.0, t1=1.2, dur=3.0, step=0, lines=LINES[0], cam=lambda u: lerp(((0, -0.5, 0.16), 62, -14, 0.55), ((0, -0.46, 0.14), 78, -20, 0.85), ease(u)))
shot(t0=1.2, t1=8.0, dur=4.6, step=1, lines=LINES[1], cam=lambda u: lerp(((0, -0.42, 0.12), 78, -20, 0.95), ((0, -0.12, 0.1), 112, -38, 1.7), ease(u)))
shot(t0=8.0, t1=10.4, dur=3.6, step=2, lines=LINES[2], cam=lambda u: (tuple(P("turner") * [1, 1, 0] + [-0.12, 0, 0.1]), lerp(78, 98, u), -16, 1.0))
shot(t0=10.4, t1=12.6, dur=4.4, step=3, lines=LINES[3], fgauge=True, pipF=True, marks="gap", cam=lambda u: (tuple(P("partner") * [1, 1, 0] + [0.12, 0, 0.12]), lerp(70, 98, ease(u)), -15, 0.95))
shot(t0=12.6, t1=tp, dur=2.6, step=4, lines=LINES[4], cam=lambda u: lerp(((0, -0.05, 0.12), -70, -22, 1.6), ((0, -0.08, 0.12), -90, -16, 1.3), ease(u)))
shot(t0=tp, t1=tp + 3.0, dur=4.5, step=5, lines=LINES[5], probe=True, cam=lambda u: ((0, -0.09, 0.14), lerp(-125, -70, ease(u)), lerp(-8, -16, u), 1.15))
shot(t0=tp + 3.0, t1=tp + 3.0, dur=4.0, step=6, lines=LINES[6], probe=True, frozen=True, cam=lambda u: ((0, -0.09, 0.14), lerp(-70, -25, ease(u)), lerp(-16, -30, ease(u)), lerp(1.15, 1.35, u)))
# the branch (other game, 28 g)
gb = GB; tbe = gb.tp + 3.0
shot(g=gb, t0=tbe - 0.4, t1=gb.ks + 0.8, dur=(gb.ks + 1.2 - tbe) / 2.0, step=6, branch=True, fgauge=True, marks="gap",
     title="⑦ 갈래: 무거운 줄이면", tag="다른 판 (줄 28 g, 같은 baseline v7-2, 기록한 첫 판)", corner="baseline v7-2 · 줄 28 g · 실물 조건 · 시뮬레이션",
     lines=[("하는 일", "추정 무게가 지금 간격보다 20 mm 넘게 넓혀야 한다고 하면:"), ("", "원을 0.5 s에 멈춤 → 1.5 s 서서 → F가 카메라로 다시 물러남 → 다시 시작 소리"),
            ("시험한 범위", "줄 22.5~28 g (학습 범위), 30 g (학습 밖)")],
     cam=lambda u: lerp(((-0.15, -0.08, 0.12), -100, -24, 1.5), ((-0.2, -0.08, 0.12), -75, -20, 1.4), ease(u)))
shot(t0=tp + 3.0, t1=kg - 0.3, dur=kg - 0.3 - tp - 3.0, step=7, lines=LINES[7], marks="spot", cam=lambda u: lerp(((0.0, 0.08, 0.13), 70, -10, 1.05), ((0.0, 0.12, 0.13), 100, -14, 0.8), ease(u)))
shot(t0=kg - 0.3, t1=kg, dur=1.2, step=8, lines=LINES[8], dialon=True, marks="spot", cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, -0.05, 0.1]), 30, -8, 0.8))
shot(t0=kg, t1=kg, dur=3.0, step=8, lines=LINES[8], dialon=True, frozen=True, marks="spot", tag="출발 순간 (멈춰 돌아보기)",
     cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, -0.05, 0.1]), lerp(30, -40, ease(u)), lerp(-8, -14, u), lerp(0.8, 0.7, u)))
shot(t0=kg, t1=ka + 0.6, dur=(ka + 0.6 - kg) / 0.4, step=8, lines=LINES[8], dialon=True, marks="spot",
     cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, -0.02, 0.1]), lerp(-40, -20, u), -8, 0.75))
# a mid-air instant for bullet time: J highest between ka + 4 and ka + 8
lo, hi = g.i(ka + 4), g.i(ka + 8); zz = []  # the rope's middle lowest and closest under J: the instant it passes the feet
for k in range(lo, hi):
  g.set(g.t[k]); rp = d.xpos[m.body("rope/rope_6").id]; zz.append(rp[2] + abs(rp[1] - P("robot")[1]))
tair = float(g.t[lo + int(np.argmin(zz))])
shot(t0=ka + 0.6, t1=tair - 1.2, dur=tair - 1.2 - ka - 0.6, step=9, lines=LINES[9], counter=True, marks="spot", pipJ=True, tag="J 머리 카메라: L의 공으로 자기 위치를 계속 바로잡음", cam=lambda u: ((0, -0.03, 0.12), lerp(-35, -15, u), -6, 0.9))
shot(t0=tair - 1.2, t1=tair, dur=4.8, step=9, counter=True, tag="0.25배 느리게: 줄이 J 발밑을 지나감", cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, 0, 0.07]), 90, -2, lerp(0.55, 0.48, u)))
shot(t0=tair, t1=tair, dur=3.4, step=9, counter=True, frozen=True, tag="줄이 발밑을 지나는 순간 (멈춰 돌아보기)", cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, 0, 0.09]), lerp(90, 200, ease(u)), lerp(-2, -12, u), 0.55))
shot(t0=tair, t1=tair + 5.0, dur=5.0, step=9, counter=True, cam=lambda u: ((0, -0.05, 0.1), lerp(60, 130, u), -50, 1.25))
shot(t0=tair + 5.0, t1=kc, dur=kc - tair - 5.0, step=9, counter=True, cam=lambda u: (tuple(P("robot") * [1, 1, 0] + [0, 0, 0.13]), lerp(-140, -120, u), -6, 0.6))
shot(t0=kc, t1=min(kc + 3.0, g.t[-1]), dur=3.5, step=10, lines=LINES[10], counter=True, cam=lambda u: lerp(((0, -0.04, 0.12), -120, -12, 0.8), ((0, -0.08, 0.1), -90, -30, 1.8), ease(u)))
TITLE, END = 5.0, 9.0


# ---------- frame ----------
def frame_of(sh, u):
  g = sh["g"]; ts = sh["t0"] + (sh["t1"] - sh["t0"]) * u; g.set(ts); view = sh["cam"](u); dur = sh["dur"]
  marks = []
  if sh.get("marks") == "gap" and g.v("ph", ts) in (6, 7): marks.append(mk_gap)
  if sh.get("marks") == "spot": marks.append(mk_spot(g, ts))
  img = Image.fromarray(render(RM, view, marks)).convert("RGBA"); al = fade(u, dur, 0.5)
  ov = Image.new("RGBA", img.size); dr = ImageDraw.Draw(ov)
  sp = (sh["t1"] - sh["t0"]) / dur
  sh["speed_label"] = "멈춤" if sh.get("frozen") else "실제 속도" if abs(sp - 1) < 0.05 else f"{sp:.2g}배 빠르게" if sp > 1 else f"{sp:.2g}배 느리게"
  for w_, nm, col in (("turner", "L (리더)", (255, 140, 140)), ("partner", "F (팔로워)", (150, 255, 160)), ("robot", "J (점퍼)", (255, 255, 255))):
    if sh["step"] in (9,) and w_ != "robot": continue
    tag3(dr, d.site_xpos[SID[w_ + "/head_camera"]], nm, view, col, al, 0.06)
  ph = int(g.v("ph", ts))
  if sh.get("fgauge") and ph in (6, 7, 13, 20, 8):
    gm, co = 1000 * g.v("gema", ts), 1000 * g.v("coast", ts); tg = -co
    tv = 1000 * (np.linalg.norm(d.site_xpos[SID["turner/stem_end"]] - d.site_xpos[SID["partner/stem_end"]]) - 0.60)
    if ph in (6, 7): gauge(dr, W - 620, 560, 560, gm, tg, -320, 140, "F가 카메라로 읽은 간격 (mm)", "0 = 0.60 m · ▲ 실제", al, tv)
    lx = g.v("lx", ts) > 0 and ph == 6
    if lx: rbox(dr, (W - 636, 450, W - 44, 494), (*ORANGE, int(220 * al)), r=10); dr.text((W - 620, 457), "L: F 공이 1.5° 넘게 비껴 보임 → 제자리 돌기", font=FS, fill=(255, 255, 255, int(255 * al)))
    if sh.get("branch"):
      mh = g.v("mhat", ts); s = None
      if ph == 20: s = f"시험 돌리기 → 추정 {mh:.1f} g (실제 28 g) → 표: 간격 {1000 * -TB[-1, 1]:+.0f} mm 더 넓게" if np.isfinite(mh) else "시험 돌리기 중"
      elif ph == 6: s = f"F가 다시 물러남: 멈춤 기준 {tg:+.0f} mm (처음엔 -40)"
      elif ph == 7: s = "둘 다 서면 다시 시작 소리"
      elif ph == 8: s = "다시 시작 소리 → 본 경기 (원 12 cm, 박자 표대로)"
      if s: w = text_w(dr, s, FH); rbox(dr, (W // 2 - w // 2 - 24, 170, W // 2 + w // 2 + 24, 226), (*GREEN, int(225 * al)), r=12); dr.text((W // 2 - w // 2, 180), s, font=FH, fill=(255, 255, 255, int(255 * al)))
  if sh.get("probe"):
    s_ = ts - g.tp; mh = g.v("mhat", ts); x, y = W - 640, 170; a = int(255 * al)
    rbox(dr, (x, y, W - 40, y + 380 if sh.get("frozen") else y + 120), (10, 14, 20, int(200 * al)), r=14)
    dr.text((x + 20, y + 14), "L·F가 줄을 돌리며 무게를 재는 중" if not np.isfinite(mh) else f"추정 무게 {mh:.1f} g  (실제 20 g)", font=FH, fill=(255, 255, 255, a))
    p = min(1, s_ / 3.0); dr.rectangle((x + 20, y + 70, x + 580, y + 92), fill=(70, 80, 95, a)); dr.rectangle((x + 20, y + 70, x + 20 + 560 * p, y + 92), fill=(*GREEN, a))
    dr.text((x + 470, y + 40), f"{min(s_, 3):.1f} / 3.0 s", font=FS, fill=(200, 215, 235, a))
    if sh.get("frozen") and np.isfinite(mh):
      dr.text((x + 20, y + 112), "표 (7-49)            무게   F 멈춤    원     박자", font=FS, fill=(180, 190, 205, a))
      for j, (mg, co, cr, ck) in enumerate(TB):
        yy = y + 144 + 30 * j; near = abs(mg - mh) < 2.6
        dr.text((x + 190, yy), f"{mg:5.1f} g   {1000 * -co:+4.0f} mm   {100 * cr:4.0f} cm   {ck:+4.0f}°", font=FS, fill=(*((255, 214, 102) if near else (210, 215, 225)), a))
      dr.text((x + 20, y + 330), "→ 넓힐 필요 없음: 시험 돌리기를 그대로 본 경기로", font=FB, fill=(150, 255, 160, a))
  if sh.get("pipF"):
    pv = head_view("partner/head_camera"); pim = render(RP, pv, fov=FOVP); pip(img, pim, "F 머리 카메라", 1.0)
    reticle(img, d.site_xpos[SID["turner/stem_end"]], pv, (W - PW - 40, 150), (255, 214, 102), "L 손잡이 끝")
  if sh.get("pipJ"):
    pv = head_view("robot/head_camera"); pim = render(RP, pv, fov=FOVP); pip(img, pim, "J 머리 카메라", 1.0)
    reticle(img, d.site_xpos[SID["turner/stem_end"]], pv, (W - PW - 40, 150), (255, 214, 102), "L의 빨간 공")
    if g.v("ks", ts) >= 0:
      e = 100 * math.hypot(g.v("dx", ts), g.v("dy", ts)); s = f"J 위치 추정 오차 {e:4.1f} cm   (주황 = J가 생각하는 자기 위치, 흰 = 실제, 초록 = 자리)"
      rbox(dr, (36, 150, 60 + text_w(dr, s, FS), 190), (10, 14, 20, int(190 * al)), r=10); dr.text((48, 157), s, font=FS, fill=(255, 255, 255, int(255 * al)))
  if sh.get("dialon"):
    lead = math.degrees(g.v("lead", ts)); dial(dr, W - 200, 300, 110, lead, (20, 60), al, "출발 창 (20~60°)")
    s = "출발!" if ts >= g.kg else "기다리는 중"
    if ts >= g.kg: dr.text((W - 270, 470), f"자리까지 {100 * g.v('ed', ts):4.1f} cm", font=FB, fill=(255, 255, 255, int(255 * al)))
    dr.text((W - 240, 470 if ts < g.kg else 520), s, font=FH, fill=(255, 214, 102, int(255 * al)))
  if sh.get("counter") and g.kg is not None and ts >= g.kg:
    n = int(g.v("n", ts)); ok = n >= 10; a = int(255 * al); y = 500 if sh.get("pipJ") else 150
    rbox(dr, (W - 290, y, W - 40, y + 180), (*(GREEN if ok else (10, 14, 20)), int(210 * al)), r=16)
    dr.text((W - 270, y + 10), "넘은 줄", font=FB, fill=(255, 255, 255, a)); dr.text((W - 270, y + 40), f"{n}", font=FXL, fill=(255, 255, 255, a)); dr.text((W - 150, y + 140), "10 = 성공", font=FS, fill=(230, 230, 230, a))
    pk = [tt for tt, kd in g.snd(ts - 0.25, ts + 1e-6) if kd == 2]
    if pk: tag3(dr, d.site_xpos[SID["robot/head_camera"]], "톡!", view, (255, 214, 102), al, 0.11)
    if g.kc is not None and 0 <= ts - g.kc < 1.0: tag3(dr, d.site_xpos[SID["robot/head_camera"]], "끝 소리!", view, (255, 160, 80), al, 0.13)
  if sh["step"] == 5 and 0 <= ts - g.tp < 1.0: tag3(dr, d.site_xpos[SID["robot/head_camera"]], "시작 소리!", view, (255, 214, 102), al, 0.13)
  chapter(dr, sh, u, al); clock(dr, sh, ts, al); step_bar(dr, sh["step"], 1.0)
  return np.asarray(Image.alpha_composite(img, ov).convert("RGB"))


def card(bg, big, lines, u, dur):
  im = Image.fromarray(bg).convert("RGBA").filter(ImageFilter.GaussianBlur(6)); ov = Image.new("RGBA", im.size, (5, 8, 14, 200)); dr = ImageDraw.Draw(ov)
  a = int(255 * fade(u, dur, 0.6)); dr.text((120, 200), big, font=F("NanumSquare_acEB", 72), fill=(255, 255, 255, a))
  for j, (s, c, f) in enumerate(lines): dr.text((124, 330 + 58 * j), s, font=f, fill=(*c, a))
  return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def main():
  global SKY, SKYP; SKY = sky(); SKYP = np.asarray(Image.fromarray(SKY).resize((PW, PH)))
  out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else f"{X}/film/v7_full_cycle.mp4"
  if "--test" in sys.argv:  # stills at given output seconds of each shot index: "i:u,..."
    for it in sys.argv[sys.argv.index("--test") + 1].split(","):
      i, u = it.split(":"); Image.fromarray(frame_of(SH[int(i)], float(u))).save(f"{X}/film/still_{i}_{u}.jpg", quality=90)
    return
  g = G1; G1.set(G1.kg + 6); bg0 = render(RM, ((0, -0.06, 0.12), -105, -18, 1.25)); G1.set(G1.t[-1]); bg1 = render(RM, ((0, -0.08, 0.1), -90, -30, 1.8))
  st = [0.0]
  for sh in SH: st.append(st[-1] + sh["dur"] - XF)
  t_title = TITLE; total = t_title + st[-1] + XF + END
  wr = imageio_ffmpeg.write_frames(f"{out}.noaudio.mp4", (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                                   output_params=["-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p"]); wr.send(None)
  SND = []; seen = set(); N = int(total * FPS)
  for sh_i, sh in enumerate(SH):  # sounds: each sim event once per game, at the output time of its first showing
    a0 = t_title + st[sh_i]
    if sh["t1"] > sh["t0"]:
      for tt, kd in sh["g"].snd(sh["t0"], sh["t1"]):
        key = (id(sh["g"]), round(tt, 3))
        if key not in seen: seen.add(key); SND.append((a0 + (tt - sh["t0"]) / (sh["t1"] - sh["t0"]) * sh["dur"], kd))
  lines0 = [("baseline v7-2 · 줄 20 g · 실물 조건 (시뮬레이션)", (220, 230, 240), FH), ("손잡이 물기부터 끝 소리까지 한 판 전체, 11단계", (220, 230, 240), FH),
            ("기록한 첫 판 (고르지 않음). 이 조건의 성공률 67.2% (512판)", (255, 214, 102), FR),
            ("초록 = v7에서 더한 절차 (lk2 걸어 나가기, 시험 돌리기, 무게별 표)", (150, 255, 160), FR)]
  r = G1.rec; GBr = GB.rec
  lines1 = [(f"이 판: 넘은 줄 {r['streak']} (20 = 끝까지), 무게 추정 {r['mhat']:.1f} g (실제 20 g)", (150, 255, 160), FH),
            (f"갈래 장면의 판 (28 g): 추정 {GBr['mhat']:.1f} g → F가 다시 물러남 → 넘은 줄 {GBr['streak']}", (220, 230, 240), FR),
            ("성공률 (10줄 이상, 실물 조건, 7-51): v7-2 20 g 67.2%, 28 g 71.5%, 15 g 9.8%", (220, 230, 240), FR),
            ("시험한 범위: 33개 조건 + 참값 없는 잣대에서 나빠진 곳 없음 (학습 범위 안)", (220, 230, 240), FR),
            ("실물 전 준비: 명령 지연 재기, 카메라 보정값 지그, 저울로 추정식 맞추기, L·F → J 통신", (255, 214, 102), FR)]
  for n in range(N):
    t = n / FPS; frs = []
    if t < t_title + XF: frs.append((card(bg0, "줄넘기 한 판, baseline v7", lines0, t / t_title, t_title), min(1, (t_title + XF - t) / XF) if t > t_title else 1))
    tt = t - t_title
    for i, sh in enumerate(SH):
      if st[i] <= tt < st[i] + sh["dur"]:
        u = (tt - st[i]) / sh["dur"]; w = min(1, (tt - st[i]) / XF) if i > 0 or True else 1
        if i == 0: w = min(1, max(0, tt / XF))
        frs.append((frame_of(sh, u), w))
    te = tt - st[-1] - XF + XF
    if te >= 0: frs.append((card(bg1, "정리", lines1, te / END, END), min(1, te / XF)))
    if not frs: continue
    acc = frs[0][0].astype(np.float32)
    for im, w in frs[1:]: acc = acc * (1 - w) + im.astype(np.float32) * w
    wr.send(np.ascontiguousarray(acc.astype(np.uint8)))
    if n % 250 == 0: print(f"frame {n}/{N}", flush=True)
  wr.close()
  sr = 48000; track = np.zeros(int((N / FPS + 2) * sr), np.float32); WAV = {}
  for nm in ("greet_0", "peck_2", "alarm_0"):
    with wave.open(f"{REPO}/scripts/ys_voice/{nm}.wav") as w_: WAV[nm] = np.frombuffer(w_.readframes(w_.getnframes()), dtype=np.int16).astype(np.float32) / 32768
  for at, kd in SND:
    nm = {1: "greet_0", 4: "greet_0", 2: "peck_2", 3: "alarm_0"}[kd]; s_ = WAV[nm] * (0.6 if kd == 2 else 0.8); j0 = int(at * sr); track[j0: j0 + len(s_)] += s_[: max(0, len(track) - j0)]
  with wave.open(f"{out}.wav", "wb") as w_:
    w_.setnchannels(1); w_.setsampwidth(2); w_.setframerate(sr); w_.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", f"{out}.noaudio.mp4", "-i", f"{out}.wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", out], check=True)
  os.remove(f"{out}.noaudio.mp4"); os.remove(f"{out}.wav"); print("done", out, f"{N / FPS:.1f} s, sounds {len(SND)}")


if __name__ == "__main__": main()
