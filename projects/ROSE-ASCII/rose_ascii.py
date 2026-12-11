#!/usr/bin/env python3
"""
rose_ascii.py  -  a 3D rose that blooms out of ASCII dust
==========================================================
A real parametric rose surface (Paul Nylander's rose) is rotated in 3D, lit with
a key light, a rim light and a specular glint, z-buffered and turned into a grid
of 144 x 78 text cells.

  0.0 -  3.2  gather   thousands of points spiral in and build the stem and the bud
  3.2 - 10.0  bloom    the petals unfold while the camera slowly orbits
 10.0 - 16.2  glow     full bloom, a light sweeps over the petals, petals fall
 16.2 - 20.0  embers   the rose dissolves into embers that float up (loops to the start)

usage
  python rose_ascii.py out.mp4              # 720x1280, 60 fps, no sound
  python rose_ascii.py out.mp4 --range 0 400
  python rose_ascii.py --still 1 4 8 12 17  # PNG stills into ./stills
needs: python3, numpy, opencv-python, pillow, ffmpeg
"""
import numpy as np, cv2, math, sys, os, re, subprocess, argparse
from PIL import Image, ImageDraw, ImageFont

FPS, DUR = 60, 20.0
CW, CH, C, R = 5, 9, 144, 78
W, H = C * CW, R * CH                  # art area 720 x 704
FW, FH = 720, 1280
BW, BH = W // 2, H // 2                # z-buffer 360 x 352 (2 px per sample)
rs = np.random.RandomState(4)
HERE = os.path.abspath(__file__)


def find_font(*c):
    for p in c:
        if os.path.exists(p):
            return p
    raise SystemExit('font not found: ' + c[0])


F_MONO = find_font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono.ttf')


def sst(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sst5(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


# =============================================================== glyphs (same look as the heart video)
fnt_m = ImageFont.truetype(F_MONO, 8)


def glyph(ch):
    im = Image.new('L', (CW, CH), 0)
    ImageDraw.Draw(im).text((CW / 2, CH - 1.5), ch, font=fnt_m, fill=255, anchor='ms')
    return np.asarray(im, np.float32) / 255


_chars = list(".,:;'`-~+=/|ox?*X#%&8@$HBMW")
_gl = [glyph(c) for c in _chars]
_order = np.argsort([g.mean() for g in _gl])
atlas = np.stack([np.zeros((CH, CW), np.float32)] + [_gl[i] for i in _order])
NG = len(atlas)
CHIDX = {_chars[i]: 1 + k for k, i in enumerate(_order)}
SPARK = np.array([CHIDX[c] for c in ".,'+*"])

PAL_L = np.array([0, 0.35, 0.65, 0.9, 1.25], np.float32)
PAL_R = np.array([0.50, 1.0, 1.0, 1.0, 1.0], np.float32)
PAL_G = np.array([0.02, 0.09, 0.28, 0.58, 0.92], np.float32)
PAL_B = np.array([0.20, 0.34, 0.58, 0.76, 0.96], np.float32)


def pal(l):
    l = np.clip(l, 0, 1.25)
    return np.stack([np.interp(l, PAL_L, PAL_R), np.interp(l, PAL_L, PAL_G), np.interp(l, PAL_L, PAL_B)], -1).astype(np.float32)


RL = np.array([0, 0.18, 0.42, 0.70, 1.0, 1.25], np.float32)
RRr = np.array([0.12, 0.40, 0.82, 1.0, 1.0, 1.0], np.float32)
RGg = np.array([0.00, 0.02, 0.08, 0.30, 0.72, 0.93], np.float32)
RBb = np.array([0.04, 0.11, 0.26, 0.50, 0.82, 0.96], np.float32)


def pal_rose(l):
    l = np.clip(l, 0, 1.25)
    return np.stack([np.interp(l, RL, RRr), np.interp(l, RL, RGg), np.interp(l, RL, RBb)], -1).astype(np.float32)


rnd = rs.rand(R, C).astype(np.float32)
rnd2 = rs.rand(R, C).astype(np.float32)
phc = (rs.rand(R, C) * 6.28).astype(np.float32)


def glyph_layer(idx, rgb):
    a = atlas[idx].transpose(0, 2, 1, 3).reshape(H, W)
    return a[..., None] * np.repeat(np.repeat(rgb, CH, 0), CW, 1)


def idx_density(l, t, flick=0.08):
    step = np.floor(t * 7.0)
    jit = np.where(rnd2 < flick, np.sin(phc * 40 + step * 1.7) * 0.5 + 0.5, rnd)
    ii = np.clip(np.round(l * (NG - 1) + 1.3 * (jit - 0.5)), 0, NG - 1).astype(int)
    ii[l < 0.04] = 0
    return ii


# =============================================================== geometry: rose, stem, leaves, petals
KP = 38
GA = 2.399963
FK = np.arange(KP) / (KP - 1)
GRIDS = [(14 + int(72 * f), 10 + int(60 * f)) for f in FK]


def _grid(k):
    nu, nv = GRIDS[k]
    u = np.linspace(-1, 1, nu)[:, None] + 0 * np.linspace(0, 1, nv)[None, :]
    v = np.linspace(0, 1, nv)[None, :] + 0 * np.linspace(-1, 1, nu)[:, None]
    return u, v


def normals(P):
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    N = np.cross(du, dv)
    return N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)


def rose_geometry(op):
    """op 0 = tight bud, 1 = full bloom. Returns points and normals of all petals."""
    Ps, Ns = [], []
    for k in range(KP):
        f = FK[k]
        u, v = _grid(k)
        ok = float(sst5(np.clip(op * 1.7 - 0.7 * (1 - f), 0, 1)))
        amt = 0.15 + 0.85 * f ** 0.9
        phi0c = math.radians(4 + 10 * f)
        phi0o = math.radians(8 + 44 * f ** 1.2)
        phi = phi0c + (phi0o - phi0c) * ok * amt + 0.55 * (0.2 + 1.0 * f) * ok * v ** 2
        kap = 1.25 - 0.75 * f * ok
        L = 0.45 + 0.60 * f ** 0.9
        dv = 1.0 / (v.shape[1] - 1)
        sr, sh = np.sin(phi) * L * dv, np.cos(phi) * L * dv
        rv, hv = np.cumsum(sr, axis=1) - sr, np.cumsum(sh, axis=1) - sh
        w = L * (0.45 + 0.12 * f) * np.sin(math.pi * (0.10 + 0.86 * v)) ** 0.75 * (1 + 0.25 * v)
        lat = w * np.sin(kap * u) / kap
        wrap = w * (1 - np.cos(kap * u)) / kap
        rho = 0.015 + 0.10 * f + rv - np.cos(phi) * wrap
        z = -0.10 * f + hv + np.sin(phi) * wrap + 0.018 * L * np.sin(6 * u + 3 * k) * v ** 2 * ok
        a = k * GA
        X = rho * math.cos(a) - lat * math.sin(a)
        Y = rho * math.sin(a) + lat * math.cos(a)
        P = np.stack([X, Y, z], -1)
        Ps.append(P.reshape(-1, 3))
        Ns.append(normals(P).reshape(-1, 3))
    return np.concatenate(Ps), np.concatenate(Ns)


def rot_zyx(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# stem and leaves (static)
def make_stem():
    s = np.linspace(0, 1, 260)[:, None]
    a = np.linspace(0, 2 * math.pi, 9)[None, :]
    cx = 0.16 * np.sin(s * 3.1 + 0.4)
    cy = 0.10 * np.sin(s * 2.3 + 1.1)
    cz = -0.10 - 3.4 * s
    rad = 0.060 + 0.012 * s
    P = np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a), cz + 0 * a], -1)
    return P, s


def make_leaf(side, z0, size):
    u = np.linspace(0, 1, 40)[:, None]
    v = np.linspace(-1, 1, 14)[None, :]
    w = size * 0.30 * np.sin(math.pi * u ** 0.85) ** 0.9
    ax = side * (0.12 + size * 0.95 * u)
    P = np.stack([ax + 0 * v + w * v * 0.0 + (w * v) * 0.0, w * v, z0 + 0.0 * v - 0.22 * u ** 2 * size + 0.12 * (v ** 2) * w / (size * 0.30 + 1e-6) * 0.5 + 0.35 * size * u * 0.4], -1)
    P[..., 0] = ax + 0 * v + 0.0
    P[..., 1] = w * v * 1.0 + 0.0
    P[..., 0] += 0.0
    P[..., 2] = z0 + 0.75 * size * u - 0.45 * size * u ** 2 + 0.16 * (v ** 2) * (w / (size * 0.30))
    return P


STEM_P, STEM_S = make_stem()
LEAVES = [make_leaf(1, -1.30, 0.62), make_leaf(-1, -2.05, 0.55)]
# the stem sits under the bloom; shift it so it joins the base of the rose
STEM_P[..., 0] += 0.0


def build_static():
    parts = []
    # stem
    Ns = normals(STEM_P)
    n = STEM_P.shape[0] * STEM_P.shape[1]
    dly = np.repeat(0.8 * (1 - STEM_S), STEM_P.shape[1], axis=1).ravel()
    parts.append(dict(P=STEM_P.reshape(-1, 3), N=Ns.reshape(-1, 3), kind=np.ones(n, np.float32), dly=dly, ao=np.full(n, 0.8, np.float32),
                      edge=np.zeros(n, np.float32), z0=STEM_P[..., 2].ravel()))
    for k, LP in enumerate(LEAVES):
        Nl = normals(LP)
        m = LP.shape[0] * LP.shape[1]
        dl = np.repeat(0.9 * (1 - (LP[..., 2].mean() + 3.5) / 3.5 * 0.0) * 0 + 0.55 + 0.25 * k + 0.0 * LP[:, :1, 0], LP.shape[1], axis=1).ravel() + 0.35 * rs.rand(m)
        parts.append(dict(P=LP.reshape(-1, 3), N=Nl.reshape(-1, 3), kind=np.ones(m, np.float32), dly=dl, ao=np.full(m, 0.9, np.float32),
                          edge=np.zeros(m, np.float32), z0=LP[..., 2].ravel()))
    return parts


STATIC = build_static()
NS = sum(len(p['P']) for p in STATIC)

_U, _V, _F, _K = [], [], [], []
for _k in range(KP):
    _u, _v = _grid(_k)
    _U.append(_u.ravel()); _V.append(_v.ravel()); _F.append(np.full(_u.size, FK[_k])); _K.append(np.full(_u.size, _k))
ROSE_U, ROSE_V, ROSE_F, ROSE_K = [np.concatenate(x).astype(np.float32) for x in (_U, _V, _F, _K)]
NROSE = len(ROSE_U)
ROSE_DLY = (1.25 * (1 - ROSE_F) + 0.55 * rs.rand(NROSE)).astype(np.float32)
ROSE_EDGE = np.maximum(sst((ROSE_V - 0.78) / 0.22), 0.7 * sst((np.abs(ROSE_U) - 0.85) / 0.15)).astype(np.float32)
ROSE_TINT = (0.72 + 0.56 * np.random.RandomState(9).rand(KP)).astype(np.float32)[ROSE_K.astype(int)]

# scatter vectors for the gather effect and drift vectors for the ember effect
def scatter_vecs(n):
    d = rs.randn(n, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 2] *= 0.7
    return (d * rs.uniform(2.6, 6.5, (n, 1))).astype(np.float32)


SV_ROSE, SV_ST = scatter_vecs(NROSE), scatter_vecs(NS)
SW_ROSE = rs.uniform(1.5, 5.0, NROSE).astype(np.float32)
SW_ST = rs.uniform(1.5, 5.0, NS).astype(np.float32)
DRIFT_ROSE = np.stack([rs.randn(NROSE) * 0.9, rs.randn(NROSE) * 0.9, rs.uniform(2.0, 4.2, NROSE)], 1).astype(np.float32)
DRIFT_ST = np.stack([rs.randn(NS) * 0.9, rs.randn(NS) * 0.9, rs.uniform(2.0, 4.2, NS)], 1).astype(np.float32)
KEY_ROSE = rs.rand(NROSE).astype(np.float32)
KEY_ST = rs.rand(NS).astype(np.float32)

# falling petals
PG = (np.linspace(-1, 1, 11)[:, None], np.linspace(0, 1, 14)[None, :])


def petal_local():
    a, b = PG
    w = 0.17 * np.sin(math.pi * np.clip(0.10 + 0.88 * b, 0, 1)) ** 0.8
    X = a * w
    Y = b * 0.34 - 0.17 + 0 * a
    Z = 0.11 * (a ** 2) * (w / 0.17) - 0.07 * (b - 0.4) ** 2
    return np.stack([X, Y, Z], -1)


PET = petal_local()
PET_N = normals(PET)
PETALS = [dict(ts=9.6 + 0.50 * j + 0.2 * rs.rand(), az0=rs.rand() * 6.28, rad=rs.uniform(0.55, 1.05), z0=rs.uniform(0.25, 0.75),
               rot0=rs.rand(3) * 6.28, rotw=rs.uniform(-2.6, 2.6, 3), sway=rs.uniform(0.2, 0.6), ph=rs.rand() * 6.28,
               vz=rs.uniform(0.38, 0.55), swirl=rs.uniform(0.25, 0.7)) for j in range(15)]
PETAL_LIFE = 6.5

# =============================================================== camera + shading + z-buffer
SCALE_PX = 128.0           # buffer pixels per rose unit
CAMX, CAMY = BW / 2, 188.0


def camera(t):
    az = 0.9 + 0.27 * t
    el = math.radians(20 + 30 * float(sst((t - 2.8) / 7.5)) + 2.0 * math.sin(t * 0.4))
    return az, el


def project(P, Nn, az, el, scale, lift):
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    X, Y, Z = P[:, 0] * scale, P[:, 1] * scale, P[:, 2] * scale + lift
    x1 = ca * X - sa * Y
    y1 = sa * X + ca * Y
    sx = x1
    su = -se * y1 + ce * Z
    sd = ce * y1 + se * Z
    nx1 = ca * Nn[:, 0] - sa * Nn[:, 1]
    ny1 = sa * Nn[:, 0] + ca * Nn[:, 1]
    nr = nx1
    nu = -se * ny1 + ce * Nn[:, 2]
    nv = ce * ny1 + se * Nn[:, 2]
    flip = np.where(nv < 0, -1.0, 1.0)
    return sx, su, sd, nr * flip, nu * flip, nv * flip


KEYL = np.array([-0.45, 0.62, 0.64])
KEYL /= np.linalg.norm(KEYL)
FILL = np.array([0.75, -0.25, 0.35])
FILL /= np.linalg.norm(FILL)
RIML = np.array([0.15, 0.55, -0.82])
RIML /= np.linalg.norm(RIML)
HALF = KEYL + np.array([0, 0, 1.0])
HALF /= np.linalg.norm(HALF)


def shade(nr, nu, nv, ao, edge, depth, sweep):
    d = np.clip(nr * KEYL[0] + nu * KEYL[1] + nv * KEYL[2], 0, 1)
    f = np.clip(nr * FILL[0] + nu * FILL[1] + nv * FILL[2], 0, 1) * 0.22
    rim = np.clip(nr * RIML[0] + nu * RIML[1] + nv * RIML[2], 0, 1) ** 2 * 0.45
    sp = np.clip(nr * HALF[0] + nu * HALF[1] + nv * HALF[2], 0, 1) ** 38 * 0.85
    fog = 0.80 + 0.20 * sst((depth / SCALE_PX + 1.3) / 2.6)
    raw = (ao * (0.04 + 0.96 * d + f) + rim * 0.8 + sp * 0.6 + 0.42 * edge + 0.55 * sweep * (0.3 + d)) * fog
    return 0.88 * (1 - np.exp(-1.7 * raw))


def zbuffer(sx, su, sd, lum, kind):
    xi = (CAMX + sx * SCALE_PX).astype(int)
    yi = (CAMY - su * SCALE_PX).astype(int)
    o = np.argsort(sd)
    xi, yi, l, k = xi[o], yi[o], lum[o], kind[o]
    buf = np.zeros((BH, BW), np.float32)
    kb = np.zeros((BH, BW), np.float32)
    cov = np.zeros((BH, BW), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            x2, y2 = xi + dx, yi + dy
            ok = (x2 >= 0) & (x2 < BW) & (y2 >= 0) & (y2 < BH) & (l > 0.012)
            buf[y2[ok], x2[ok]] = l[ok]
            kb[y2[ok], x2[ok]] = k[ok]
            cov[y2[ok], x2[ok]] = 1.0
    return buf, kb, cov


def cell_pool(a):
    return cv2.resize(a, (C, R), interpolation=cv2.INTER_AREA)


# =============================================================== embers (cell level)
NE = 260
EM_X = rs.uniform(0, W, NE)
EM_Y = rs.uniform(0, H, NE)
EM_V = rs.uniform(10, 38, NE)
EM_PH = rs.rand(NE) * 6.28
EM_S = rs.uniform(0.5, 1.0, NE)


def ember_cells(t, strength):
    L = np.zeros((R, C), np.float32)
    y = (EM_Y - EM_V * t) % (H + 40) - 20
    x = EM_X + 14 * np.sin(t * 0.7 + EM_PH)
    ci, ri = (x / CW).astype(int), (y / CH).astype(int)
    ok = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
    tw = (0.5 + 0.5 * np.sin(t * 3.0 + EM_PH * 3)) ** 2
    np.maximum.at(L, (ri[ok], ci[ok]), (strength * EM_S * (0.25 + 0.75 * tw))[ok])
    return L


# =============================================================== frame
# --- scene: gather
def scene_params(t):
    op = float(sst5((t - 3.0) / 7.0)) * 0.9 + (0.015 * math.sin(t * 1.3) if t > 10 else 0)
    scale = 0.62 + 0.38 * float(sst((t - 2.4) / 8.0))
    return op, scale


def render(t):
    az, el = camera(t)
    op, scale = scene_params(t)
    lift = 0.0
    sweep_pos = ((t - 10.0) / 2.6) % 1.0
    sweep_on = float(sst((t - 9.6) / 0.6)) * (1 - float(sst((t - 15.8) / 0.6)))

    # --- rose points
    P, Nn = rose_geometry(op)
    e = sst5((t - 0.15 - ROSE_DLY * 0.75) / 1.25)
    ang = (1 - e) * SW_ROSE
    ca, sa = np.cos(ang), np.sin(ang)
    off = (1 - e)[:, None] * SV_ROSE
    offr = np.stack([ca * off[:, 0] - sa * off[:, 1], sa * off[:, 0] + ca * off[:, 1], off[:, 2]], 1)
    td = 16.2 + 2.1 * (1 - (P[:, 2] - P[:, 2].min()) / (np.ptp(P[:, 2]) + 1e-6)) * 0.0 + 2.2 * KEY_ROSE
    dd = sst((t - td) / 1.1)
    Pr = P + offr + dd[:, None] * DRIFT_ROSE
    vis = (KEY_ROSE < 0.06 + 0.94 * e ** 0.7).astype(np.float32)
    fade = np.clip(e, 0, 1) ** 1.4 * (1 - dd) ** 1.2 * vis
    boost = 1 + 1.6 * (1 - e) * e * 4 + 2.0 * dd * (1 - dd) * 4
    sx, su, sd, nr, nu, nv = project(Pr, Nn, az, el, scale, lift)
    ao = (0.08 + 0.92 * sst(ROSE_V * 1.25)) * (0.45 + 0.55 * ROSE_F ** 0.7) * (0.45 + 0.55 * sst((P[:, 2] + 0.15) / 0.9)) * (0.85 + 0.15 * (1 - np.abs(ROSE_U))) * ROSE_TINT * (0.80 + 0.20 * (1 - np.abs(ROSE_U))) * ROSE_TINT
    sweep = np.exp(-((((sx * 0.7 + su * 0.7) + 1.4) / 2.8 - (sweep_pos * 1.4 - 0.2)) / 0.10) ** 2) * sweep_on
    lum_r = shade(nr, nu, nv, ao, ROSE_EDGE, sd, sweep) * fade * boost
    kind_r = np.zeros(NROSE, np.float32)

    # --- stem and leaves
    Ps = np.concatenate([p['P'] for p in STATIC])
    Ns = np.concatenate([p['N'] for p in STATIC])
    dly = np.concatenate([p['dly'] for p in STATIC])
    aos = np.concatenate([p['ao'] for p in STATIC])
    es = sst5((t - 0.15 - dly * 0.8) / 1.25)
    angs = (1 - es) * SW_ST
    cs, ss = np.cos(angs), np.sin(angs)
    offs = (1 - es)[:, None] * SV_ST
    offs = np.stack([cs * offs[:, 0] - ss * offs[:, 1], ss * offs[:, 0] + cs * offs[:, 1], offs[:, 2]], 1)
    tds = 16.2 + 2.2 * KEY_ST
    dds = sst((t - tds) / 1.1)
    Pst = Ps + offs + dds[:, None] * DRIFT_ST
    sx2, su2, sd2, nr2, nu2, nv2 = project(Pst, Ns, az, el, 1.0, 0.0)
    lum_s = shade(nr2, nu2, nv2, aos, np.zeros_like(aos), sd2, 0 * aos) * 0.85 * (KEY_ST < 0.06 + 0.94 * es ** 0.7) * np.clip(es, 0, 1) ** 1.4 * (1 - dds) ** 1.2 * (1 + 1.4 * (1 - es) * es * 4)
    zlow = Ps[:, 2]
    lum_s = lum_s * (1 - sst((-zlow - 2.3) / 1.0))        # the stem melts into the dark at the bottom
    kind_s = np.ones(NS, np.float32)

    # --- falling petals
    pl_sx, pl_su, pl_sd, pl_l = [], [], [], []
    for pt in PETALS:
        u = t - pt['ts']
        if u < 0 or u > PETAL_LIFE:
            continue
        Rm = rot_zyx(*(pt['rot0'] + pt['rotw'] * u))
        loc = PET.reshape(-1, 3) @ Rm.T
        nl = PET_N.reshape(-1, 3) @ Rm.T
        aa = pt['az0'] + pt['swirl'] * u
        rr = pt['rad'] * (1 + 0.35 * u / PETAL_LIFE) + pt['sway'] * math.sin(u * 2.1 + pt['ph']) * 0.35
        base = np.array([rr * math.cos(aa), rr * math.sin(aa), pt['z0'] - pt['vz'] * u - 0.06 * u * u])
        pos = loc * 1.0 + base
        a_, b_, c_, d_, e_, f_ = project(pos, nl, az, el, scale, lift)
        al = float(sst(u / 0.3) * (1 - sst((u - (PETAL_LIFE - 1.4)) / 1.4))) * (1 - float(sst((t - 16.0) / 0.8)))
        lm = shade(d_, e_, f_, np.full(len(a_), 0.95, np.float32), np.full(len(a_), 0.5, np.float32), c_, 0 * a_) * al * 1.05
        pl_sx.append(a_); pl_su.append(b_); pl_sd.append(c_); pl_l.append(lm)
    sx_all = np.concatenate([sx, sx2] + pl_sx)
    su_all = np.concatenate([su, su2] + pl_su)
    sd_all = np.concatenate([sd, sd2] + pl_sd)
    l_all = np.concatenate([lum_r, lum_s] + pl_l)
    k_all = np.concatenate([kind_r, kind_s] + [np.zeros(len(a), np.float32) for a in pl_l])
    buf, kb, cov = zbuffer(sx_all, su_all, sd_all, l_all, k_all)

    # --- to cells
    cv_ = cell_pool(cov)
    lc = cell_pool(buf * cov) / (cv_ + 1e-4)
    kc = cell_pool(kb * cov) / (cv_ + 1e-4)
    alpha = np.clip(cv_ * 1.6, 0, 1)
    L = lc * alpha
    # local contrast (unsharp mask) so that the petal edges survive the conversion to characters
    Lb = cv2.GaussianBlur(L, (0, 0), 2.4)
    L = np.clip((L + 1.5 * (L - Lb)) * 1.0, 0, 1.25) * (alpha > 0.05)
    # embers and sparkles
    em_strength = 0.55 * float(sst((t - 0.2) / 1.0)) * (0.6 + 0.4 * float(sst((t - 3) / 3)))
    em = ember_cells(t, em_strength)
    spark = np.zeros((R, C), np.float32)
    use_em = (em > L * 0.9) & (em > 0.04)
    Lt = np.maximum(L, np.where(use_em, em, 0))
    idx = idx_density(np.clip(Lt, 0, 1.3), t)
    idx = np.where(use_em, SPARK[np.clip((em * 5).astype(int), 0, 4)], idx)
    rgb = pal_rose(Lt + 0.02)
    vio = np.array([0.80, 0.55, 1.0], np.float32)
    rgb = np.where((kc > 0.5)[..., None] & ~use_em[..., None], pal_rose(Lt * 0.8) * vio, rgb)
    rgb = np.where(use_em[..., None], np.array([1.0, 0.72, 0.60], np.float32) * np.clip(em * 1.6, 0, 1.1)[..., None], rgb)
    main = glyph_layer(idx, rgb)

    # --- glow
    h2 = cv2.resize(main, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    h4 = cv2.resize(h2, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    out = main + 0.40 * up(cv2.GaussianBlur(h2, (0, 0), 2.2)) + 0.50 * up(cv2.GaussianBlur(h2, (0, 0), 8.0)) + 0.55 * up(cv2.GaussianBlur(h4, (0, 0), 10.0))
    out = np.clip(out, 0, 1) ** 0.95
    fadev = np.ones(H, np.float32)
    fadev[H - 40:] = np.linspace(1, 0, 40)
    out *= fadev[:, None, None]
    n_vis = int((l_all > 0.012).sum())
    return (out * 255 + 0.5).astype(np.uint8), n_vis, op


# =============================================================== bottom panel: same look as the heart video
BG = (8, 7, 10)
TOK = re.compile(r'(#.*$)|("[^"]*"|\'[^\']*\')|(\b\d+\.?\d*(?:e-?\d+)?\b)|\b(def|return|import|from|for|in|if|else|elif|while|and|or|not|as|lambda|class|with|None|True|False|break|continue)\b|(?<=def )(\w+)|(\b[A-Za-z_][A-Za-z_0-9]*(?=\())')
fnt_c = ImageFont.truetype(F_MONO, 15)
fnt_s = ImageFont.truetype(F_MONO, 13)
LH = 24
CODE = open(HERE, encoding='utf-8').read().split('\n')
PADL = 20
COL_TXT = (170, 140, 152)


def build_code_image():
    n = len(CODE) + 2 * PADL
    im = Image.new('RGB', (FW, n * LH), BG)
    d = ImageDraw.Draw(im)
    adv = d.textlength('M', font=fnt_c)
    for i, line in enumerate(CODE):
        y = (i + PADL) * LH + LH // 2
        d.text((58, y), str(i + 1), font=fnt_c, fill=(95, 80, 92), anchor='rm')
        pos = 0
        for m in TOK.finditer(line):
            if m.start() > pos:
                d.text((78 + pos * adv, y), line[pos:m.start()], font=fnt_c, fill=COL_TXT, anchor='lm')
            if m.group(1):
                c = (98, 84, 96)
            elif m.group(2):
                c = (140, 190, 120)
            elif m.group(3):
                c = (235, 160, 110)
            elif m.group(4):
                c = (190, 140, 205)
            elif m.group(5):
                c = (232, 190, 130)
            else:
                c = (120, 170, 235)
            d.text((78 + m.start() * adv, y), m.group(0), font=fnt_c, fill=c, anchor='lm')
            pos = m.end()
        if pos < len(line):
            d.text((78 + pos * adv, y), line[pos:], font=fnt_c, fill=COL_TXT, anchor='lm')
    return np.asarray(im)


CODEIMG = None
SCENES = [(0.0, 'gather'), (3.2, 'bloom'), (10.0, 'glow'), (16.2, 'embers')]


def marks():
    m = {}
    for i, l in enumerate(CODE):
        mm = re.search(r'#\s*---\s*scene:\s*(\w+)', l)
        if mm:
            m[mm.group(1)] = i
    return m


def panel(t, frame, nvis, op):
    global CODEIMG
    if CODEIMG is None:
        CODEIMG = build_code_image()
    mk = marks()
    names = [n for _, n in SCENES]
    cur = max(i for i, (ts, _) in enumerate(SCENES) if t >= ts)
    t0 = SCENES[cur][0]
    t1 = SCENES[cur + 1][0] if cur + 1 < len(SCENES) else DUR
    a = mk.get(names[cur], 30)
    z = mk.get(names[cur + 1], a + 16) if cur + 1 < len(names) else min(a + 16, len(CODE) - 1)
    hi = a + (z - a - 1) * float(sst((t - t0) / (t1 - t0))) * 0.92
    hi_i = int(round(hi))
    CY0, HIY, PHT = 815, 994, FH - 815
    y0 = int(round((hi_i + PADL) * LH + LH / 2 - (HIY - CY0)))
    y0 = max(0, min(y0, CODEIMG.shape[0] - PHT))
    crop = CODEIMG[y0:y0 + PHT].copy()
    row_c = int(round((hi_i + PADL) * LH + LH / 2 - y0))
    r0, r1 = max(row_c - LH // 2, 0), row_c + LH // 2
    isbg = np.all(crop == np.array(BG, np.uint8), axis=-1)
    bar = np.zeros(PHT, bool)
    bar[r0:r1] = True
    crop[bar[:, None] & isbg] = (54, 18, 26)
    crop[r0:r1, 22:26] = (242, 108, 146)
    if int(t * 2) % 2 == 0 and 0 <= row_c < PHT:
        xe = int(min(78 + len(CODE[hi_i]) * 9.03, 704))
        crop[row_c - 8:row_c + 8, xe:xe + 8] = (242, 108, 146)
    fade = np.ones(PHT, np.float32)
    fade[:90] = np.linspace(0.18, 1, 90)
    fade[-70:] = np.linspace(1, 0.35, 70)
    crop = (np.array(BG, np.float32) + (crop.astype(np.float32) - np.array(BG, np.float32)) * fade[:, None, None]).astype(np.uint8)

    top = np.zeros((CY0 - H, FW, 3), np.uint8)
    top[:] = (0, 0, 0)
    im = Image.fromarray(top)
    d = ImageDraw.Draw(im)
    oy = H
    dim, val = (112, 100, 110), (205, 195, 205)

    def pairs(y, items):
        x = 42
        for lab, v in items:
            d.text((x, y - oy), lab, font=fnt_s, fill=dim, anchor='lm')
            x += d.textlength(lab + ' ', font=fnt_s)
            d.text((x, y - oy), v, font=fnt_s, fill=val, anchor='lm')
            x += d.textlength(v, font=fnt_s) + 3 * d.textlength(' ', font=fnt_s)

    d.text((42, 730 - oy), '@charan · 2026', font=fnt_s, fill=(128, 118, 126), anchor='lm')
    pairs(749, [('petals', str(min(15, sum(1 for p in PETALS if t > p['ts']))), ), ('bloom', '%.2f' % (op if t > 3 else 0.0)), ('spin', '%d' % (math.degrees(0.9 + 0.27 * t) % 360))])
    pairs(767, [('points', format(nvis, ','), ), ('scene', names[cur])])
    d.text((24, 798 - oy), '$', font=fnt_s, fill=dim, anchor='lm')
    d.text((40, 798 - oy), 'py rose.py', font=fnt_s, fill=(215, 205, 212), anchor='lm')
    d.text((696, 798 - oy), 'running · 60 fps', font=fnt_s, fill=(128, 118, 126), anchor='rm')
    d.line((22, 808 - oy, 698, 808 - oy), fill=(30, 24, 30), width=1)
    return np.concatenate([np.asarray(im), crop], 0)


fnt_t = ImageFont.truetype(F_MONO, 13)


def frame_image(fi):
    t = fi / FPS
    art, nvis, op = render(t)
    # timer, as in the heart video
    pil = Image.fromarray(art)
    d = ImageDraw.Draw(pil)
    d.ellipse((593, 26, 601, 34), fill=(255, 96, 140))
    d.text((612, 30), 't %05.2fs' % t, font=fnt_t, fill=(225, 115, 150), anchor='lm')
    return np.concatenate([np.asarray(pil), panel(t, fi, nvis, op)], 0)


# --- scene: embers
def run_video(out, f0, f1):
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '720x1280', '-r', str(FPS), '-i', '-',
                           '-an', '-c:v', 'libx264', '-crf', '16', '-preset', 'fast', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        wr.stdin.write(frame_image(fi).tobytes())
    wr.stdin.close()
    wr.wait()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?')
    ap.add_argument('--range', nargs=2, type=int)
    ap.add_argument('--still', nargs='+', type=float)
    a = ap.parse_args()
    if a.still:
        os.makedirs('stills', exist_ok=True)
        for t in a.still:
            Image.fromarray(frame_image(int(round(t * FPS)))).save(f'stills/rose_{t:05.2f}.png')
    else:
        f0, f1 = a.range if a.range else (0, int(round(DUR * FPS)))
        run_video(a.out or 'rose_ascii.mp4', f0, f1)
