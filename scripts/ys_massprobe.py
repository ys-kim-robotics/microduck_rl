"""ys_massprobe.py (7-50, was s46 massprobe.py) <npz> ...: can L and F tell the rope's mass from their own 48 proprioceptive inputs each (obt, TOBSLOG)?
Windows per game: walk = F walking out (ph 6, its last 1 s), still = both standing (ph 7, all of it), swing<t> = the first t s
after the start call (mean + first harmonic against the turners' clock, col 10). Ridge regression of the mass (g),
5-fold CV by game; and leave-one-mass-out (LOMO: the mass never seen in the fit, the interpolation check).
Mass from the file name (_m<digits>_). PROBE_OUT=<npz>: saves the swing fit (window SWING_S, all data)."""
import sys, os, re, numpy as np
WIN = os.environ.get("WINS", "walk,still,swing1,swing2,swing3").split(","); LAM = float(os.environ.get("LAM", "10"))
def mass(p): t = re.search(r"_m(\d+)_", os.path.basename(p)).group(1); return float("0." + t) * 1000
def feats(w, z):
  tr, ob, st = z["tr"], z["obt"].astype(np.float32), z["start"]; ph = tr[:, :, 5]; out = {}
  for e in range(ob.shape[1]):
    if w == "walk": k = np.nonzero(ph[:, e] == 6)[0]; k = k[-50:]
    elif w == "still": k = np.nonzero(ph[:, e] == 7)[0]
    else:
      if st[e] < 0: continue
      k = np.arange(st[e], st[e] + int(float(w[5:]) * 50)); k = k[k < len(ob)]
    if len(k) < 20 or not np.isfinite(ob[k, e]).all(): continue
    x = ob[k, e]
    if w.startswith("swing"):
      c = tr[k, e, 10]; x = np.concatenate([x.mean(0), (x * np.cos(c)[:, None]).mean(0) * 2, (x * np.sin(c)[:, None]).mean(0) * 2])
    else: x = x.mean(0)
    out[e] = x
  return out
def fit(A, B): A1 = np.c_[A, np.ones(len(A))]; return np.linalg.solve(A1.T @ A1 + LAM * np.eye(A1.shape[1]), A1.T @ B)
def pred(A, w): return np.c_[A, np.ones(len(A))] @ w
Z = [(mass(p), np.load(p)) for p in sys.argv[1:]]
for w in WIN:
  X, Y = [], []
  for m, z in Z:
    f = feats(w, z); X += list(f.values()); Y += [m] * len(f)
  X, Y = np.array(X), np.array(Y); mu, sd = X.mean(0), X.std(0) + 1e-6; Xz = (X - mu) / sd
  fo = np.random.default_rng(0).integers(0, 5, len(Y)); P = np.zeros_like(Y); Q = np.zeros_like(Y)
  for f in range(5): P[fo == f] = pred(Xz[fo == f], fit(Xz[fo != f], Y[fo != f]))
  for m in np.unique(Y): Q[Y == m] = pred(Xz[Y == m], fit(Xz[Y != m], Y[Y != m]))
  print(f"[{w}] games {len(Y)} features {X.shape[1]} ridge {LAM}: CV err sd {np.std(P - Y):.2f} g, LOMO err sd {np.std(Q - Y):.2f} g")
  for m in np.unique(Y):
    s = Y == m; print(f"  {m:5.1f} g n {s.sum():3d} | CV mean {P[s].mean():5.1f} sd {P[s].std():4.2f} | LOMO mean {Q[s].mean():5.1f} sd {Q[s].std():4.2f}")
  if os.environ.get("PROBE_OUT") and w == os.environ.get("SWING_S", "swing2"):  # undo the ridge's pull to the middle: CV prediction = c + d * truth, inverted
    d, c = np.polyfit(Y, P, 1); wf = fit(Xz, Y) / d; wf[-1] -= c / d; Pc = (P - c) / d
    print(f"  saved, de-shrunk: prediction = {c:.2f} + {d:.3f} x truth; after: CV err sd {np.std(Pc - Y):.2f} g, per-mass mean " + " ".join(f"{m:g}:{Pc[Y == m].mean():.1f}" for m in np.unique(Y)))
    np.savez(os.environ["PROBE_OUT"], w=wf, mu=mu, sd=sd)
