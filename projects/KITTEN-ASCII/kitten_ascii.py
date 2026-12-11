#!/usr/bin/env python3
"""
kitten_ascii.py  -  a plush 3D kitten that chases yarn, made of text
=====================================================================
The kitten and the yarn ball are signed-distance models (smooth-blended ellipsoids, round
cones and capsules) ray-marched in numpy, lit with a soft key light, a pink rim light and
ambient occlusion, then converted into a grid of 144 x 78 characters.

  0.0 -  2.6  boot   matrix rain decodes the kitten, eyes closed
  2.6 -  6.0  wake   eyes open, ear twitches, a curious head tilt, a slow blink
  6.0 - 12.0  play   a yarn ball rolls in, wiggle, pounce, bat, chase, a tiny blep
 12.0 - 16.0  love   it faces you and does the slow blink (cat language for "i love you")
 16.0 - 18.0  loop   it dozes off and the rain takes it back (loops to the start)

usage
  python kitten_ascii.py out.mp4           # 720x1280, 60 fps, no sound
  python kitten_ascii.py out.mp4 --range 0 400
  python kitten_ascii.py --still 1 4 8 14  # PNG stills into ./stills
needs: python3, numpy, opencv-python, pillow, ffmpeg
"""
import numpy as np, cv2, math, sys, os, re, subprocess, argparse
from PIL import Image, ImageDraw, ImageFont

FPS, DUR = 60, 18.0
CW, CH, C, R = 5, 9, 144, 78
W, H = C * CW, R * CH                  # art area 720 x 702
FW, FH = 720, 1280
SS = 2                                 # ray samples per cell side
rs = np.random.RandomState(12)
HERE = os.path.abspath(__file__)


def find_font(*c):
    for p in c:
        if os.path.exists(p):
            return p
    raise SystemExit('font not found: ' + c[0])


F_MONO = find_font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono.ttf')
F_MONOB = find_font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf')


def sst(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sst5(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


# =============================================================== glyphs / palette (same look as the heart video)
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

PL = np.array([0, 0.18, 0.42, 0.70, 0.95, 1.25], np.float32)
PR = np.array([0.12, 0.40, 0.84, 1.0, 1.0, 1.0], np.float32)
PG = np.array([0.00, 0.02, 0.09, 0.34, 0.70, 0.90], np.float32)
PB = np.array([0.04, 0.11, 0.27, 0.50, 0.70, 0.84], np.float32)


def pal(l):
    l = np.clip(l, 0, 1.25)
    return np.stack([np.interp(l, PL, PR), np.interp(l, PL, PG), np.interp(l, PL, PB)], -1).astype(np.float32)


rnd = rs.rand(R, C).astype(np.float32)
rnd2 = rs.rand(R, C).astype(np.float32)
phc = (rs.rand(R, C) * 6.28).astype(np.float32)


def glyph_layer(idx, rgb):
    a = atlas[idx].transpose(0, 2, 1, 3).reshape(H, W)
    return a[..., None] * np.repeat(np.repeat(rgb, CH, 0), CW, 1)


def idx_density(l, t, flick=0.07):
    step = np.floor(t * 7.0)
    jit = np.where(rnd2 < flick, np.sin(phc * 40 + step * 1.7) * 0.5 + 0.5, rnd)
    ii = np.clip(np.round(l * (NG - 1) + 1.2 * (jit - 0.5)), 0, NG - 1).astype(int)
    ii[l < 0.04] = 0
    return ii


def idx_random(t, rate=14):
    step = int(t * rate)
    return 1 + ((np.arange(R)[:, None] * 73 + np.arange(C)[None, :] * 151 + step * 997 + (rnd * 1000).astype(int)) % (NG - 1))


# =============================================================== signed distance model
def ell(p, c, r):
    q = (p - c) / r
    k0 = np.sqrt((q * q).sum(1))
    k1 = np.sqrt(((q / r) ** 2).sum(1))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-5)


def cap(p, a, b, r):
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    d = pa - h[:, None] * ba
    return np.sqrt((d * d).sum(1)) - r


def round_cone(p, a, b, r1, r2):
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    x2 = ((pa * l2 - ba[None, :] * y[:, None]) ** 2).sum(1)
    y2, z2 = y * y * l2, z * z * l2
    k = rr * rr * x2
    return np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
                    np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1, (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


V = lambda *a: np.array(a, np.float32)
PIV = V(0, 0.22, 0.05)
C_CHEST, R_CHEST = V(0, 0.0, 0.05), V(0.34, 0.42, 0.32)
C_HAUNCH, R_HAUNCH = V(0, -0.30, -0.10), V(0.44, 0.38, 0.44)
HEAD_C, HEAD_R = V(0, 0.60, 0.12), V(0.55, 0.46, 0.46)
EYE_C = (V(-0.215, 0.67, 0.455), V(0.215, 0.67, 0.455))
NOSE_C = V(0, 0.555, 0.655)
EAR_BASE = (V(-0.28, 0.90, 0.06), V(0.28, 0.90, 0.06))
EAR_TIP = (V(-0.15, 0.31, -0.03), V(0.15, 0.31, -0.03))
TAIL_ROOT = V(0.10, -0.48, -0.40)
TAIL_PTS0 = [V(0, 0, 0), V(0.22, -0.02, -0.12), V(0.45, -0.04, -0.08), V(0.60, -0.02, 0.10), V(0.62, 0.06, 0.28), V(0.56, 0.22, 0.40)]
TAIL_RAD = [0.080, 0.076, 0.070, 0.064, 0.058]
BALL_R = 0.22
BALL_Y, BALL_Z = -0.74 + 0.22, 0.62


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def kitten_parts(q, S):
    P = {}
    cr = S['crouch']
    P['chest'] = ell(q, C_CHEST, R_CHEST * V(1, S['breath'] * (1 - 0.10 * cr), 1))
    P['haunch'] = ell(q, C_HAUNCH, R_HAUNCH * V(1 + 0.06 * cr, S['breath'] * (1 - 0.12 * cr), 1))
    bat = S['bat']
    for sx, n in ((-1, 'L'), (1, 'R')):
        b = bat if sx == 1 else 0.0
        P['fleg' + n] = cap(q, V(sx * 0.17, 0.04, 0.26), V(sx * 0.17 + 0.10 * b, -0.60 + 0.62 * b, 0.34 + 0.42 * b), 0.095)
        P['fpaw' + n] = ell(q, V(sx * 0.17 + 0.10 * b, -0.665 + 0.64 * b, 0.43 + 0.46 * b), V(0.115, 0.07, 0.15))
        P['hthigh' + n] = ell(q, V(sx * 0.33, -0.40, -0.06), V(0.22, 0.26, 0.34))
        P['hpaw' + n] = ell(q, V(sx * 0.28, -0.675, 0.28), V(0.11, 0.065, 0.18))
    hq = q + V(0, 0.12 * cr, 0)
    h = (hq - PIV) @ S['Rh'] + PIV
    P['head'] = ell(h, HEAD_C, HEAD_R)
    P['cheekL'] = ell(h, V(-0.37, 0.50, 0.24), V(0.20, 0.15, 0.20))
    P['cheekR'] = ell(h, V(0.37, 0.50, 0.24), V(0.20, 0.15, 0.20))
    P['muzzle'] = ell(h, V(0, 0.505, 0.54), V(0.16, 0.115, 0.14))
    P['chin'] = ell(h, V(0, 0.405, 0.50), V(0.09, 0.07, 0.09))
    for i, n in enumerate(('L', 'R')):
        e = (h - EAR_BASE[i]) @ S['Rear'][i]
        P['ear' + n] = round_cone(e, V(0, 0, 0), EAR_TIP[i], 0.165, 0.022)
    op = S['eye_open']
    P['eyeL'] = ell(h, EYE_C[0], V(0.112, 0.122 * op + 0.012, 0.075))
    P['eyeR'] = ell(h, EYE_C[1], V(0.112, 0.122 * op + 0.012, 0.075))
    P['nose'] = ell(h, NOSE_C, V(0.052, 0.040, 0.040))
    tl = S['tongue']
    P['tongue'] = ell(h, V(0, 0.415 - 0.02 * tl, 0.56 + 0.02 * tl), V(0.032, 0.010 + 0.006 * tl, 0.012 + 0.06 * tl))
    w = np.full(len(q), 9.0, np.float32)
    near = np.nonzero(((h - V(0, 0.5, 0.55)) ** 2).sum(1) < 0.55 ** 2)[0]
    if len(near):
        hn = h[near]
        wn = None
        for sx in (-1, 1):
            for k in (-1, 0, 1):
                c = cap(hn, V(sx * 0.17, 0.49, 0.60), V(sx * 0.50, 0.50 + 0.09 * k - 0.03, 0.66), 0.011)
                wn = c if wn is None else np.minimum(wn, c)
        w[near] = wn
    P['whisk'] = w
    t = q - TAIL_ROOT
    d = None
    pts = S['tail_pts']
    for i in range(len(pts) - 1):
        ci = cap(t, pts[i], pts[i + 1], TAIL_RAD[i])
        d = ci if d is None else smin(d, ci, 0.05)
    P['tail'] = d
    return P


def combine(P):
    fur = smin(P['chest'], P['haunch'], 0.20)
    for n in ('flegL', 'flegR'):
        fur = smin(fur, P[n], 0.10)
    for n in ('fpawL', 'fpawR', 'hpawL', 'hpawR'):
        fur = smin(fur, P[n], 0.09)
    for n in ('hthighL', 'hthighR'):
        fur = smin(fur, P[n], 0.14)
    head = smin(P['head'], P['cheekL'], 0.12)
    head = smin(head, P['cheekR'], 0.12)
    head = smin(head, P['muzzle'], 0.08)
    head = smin(head, P['chin'], 0.06)
    fur = smin(fur, head, 0.18)
    fur = smin(fur, P['earL'], 0.05)
    fur = smin(fur, P['earR'], 0.05)
    fur = smin(fur, P['tail'], 0.08)
    d = smin(fur, P['tongue'], 0.015)
    d = np.minimum(d, np.minimum(P['eyeL'], P['eyeR']))
    d = np.minimum(d, P['nose'])
    d = np.minimum(d, P['whisk'])
    return d


def kitten_sdf(q, S):
    return combine(kitten_parts(q, S))


def ball_sdf(p, S):
    return np.sqrt(((p - S['ballc']) ** 2).sum(1)) - BALL_R


# =============================================================== camera, rays, floor
CAM = V(0.0, 0.50, 5.1)
TARGET = V(0.0, 0.02, 0.0)
FLOOR_Y = -0.74
BOUND_C, BOUND_R = V(0, 0.05, 0), 1.45
_xs = ((np.arange(C * SS) + 0.5) / SS * CW).astype(np.float32)
_ys = ((np.arange(R * SS) + 0.5) / SS * CH).astype(np.float32)
PX, PY = np.meshgrid(_xs, _ys)
RW, RH = C * SS, R * SS


def make_rays(zoom):
    f = TARGET - CAM
    f /= np.linalg.norm(f)
    r = np.cross(f, V(0, 1, 0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    th = 0.30 / zoom
    nx = (PX - W / 2) / (H / 2) * th
    ny = -(PY - H / 2) / (H / 2) * th
    d = f[None, None, :] + nx[..., None] * r + ny[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return d.reshape(-1, 3).astype(np.float32)


# =============================================================== pose / animation
def bump(t, c, w):
    return math.exp(-((t - c) / w) ** 2)


def slow_blink(t, t0, dur):
    u = (t - t0) / dur
    if u < 0 or u > 1:
        return 0.0
    return float(sst(u / 0.35) * (1 - sst((u - 0.55) / 0.45)))


BALL_SEGS = [(6.0, 7.5, 2.4, 0.95), (8.65, 10.1, 0.95, -1.35), (10.45, 11.9, -1.35, 1.05), (16.2, 17.2, 1.05, 2.4)]


def ball_x(t):
    x = 2.4
    for t0, t1, x0, x1 in BALL_SEGS:
        if t >= t0:
            u = min(1.0, (t - t0) / (t1 - t0))
            x = x0 + (x1 - x0) * (1 - (1 - u) ** 3)
    return x


def pose(t):
    wake = float(sst((t - 2.4) / 0.9)) * (1 - float(sst((t - 16.2) / 0.8)))
    play = float(sst((t - 6.2) / 0.6)) * (1 - float(sst((t - 11.9) / 0.6)))
    love = float(sst((t - 11.9) / 0.8)) * (1 - float(sst((t - 16.0) / 0.6)))
    eye = float(sst((t - 2.4) / 0.7)) * (1 - float(sst((t - 16.3) / 0.7)))
    blink = 0.0
    for tb in (3.2, 7.0, 9.1, 11.0, 15.4):
        blink = max(blink, bump(t, tb, 0.07))
    slow = max(slow_blink(t, 4.7, 1.3), slow_blink(t, 13.2, 1.9))
    eye_open = eye * (1 - 0.92 * max(blink, slow)) * (1 + 0.08 * love)
    bx = ball_x(t)
    look = float(np.clip(bx / 1.5, -1, 1)) * play
    crouch = max(bump(t, 8.0, 0.40), bump(t, 10.0, 0.30))
    wiggle = 0.10 * math.sin(2 * math.pi * 7.0 * t) * crouch
    yaw = 0.40 * math.sin(0.5 * t) * (1 - love) * (1 - play) * float(sst((t - 0.5) / 1.5)) + 0.50 * look + wiggle
    hop = 0.15 * bump(t, 8.55, 0.14) + 0.15 * bump(t, 10.40, 0.14)
    bat = bump(t, 8.58, 0.12) + bump(t, 10.43, 0.12)
    head_roll = 0.10 * math.sin(0.9 * t) * wake + 0.40 * bump(t, 3.9, 0.5) + 0.26 * love * math.sin(1.1 * t + 0.4)
    head_pitch = 0.05 * math.sin(1.6 * t) * wake - 0.10 * (1 - eye) + 0.18 * crouch - 0.05 * love
    head_yaw = float(np.clip(0.30 * look - 0.35 * yaw, -0.9, 0.9)) + 0.08 * math.sin(0.7 * t + 1.0) * wake
    Rh = rot_z(head_roll) @ rot_x(head_pitch) @ rot_y(head_yaw)

    def twitch(t0):
        return 0.30 * math.sin(55 * (t - t0)) * math.exp(-((t - t0) / 0.10) ** 2)

    twL = twitch(3.3) + twitch(7.0) + twitch(11.0)
    twR = twitch(5.4) + twitch(9.2) + twitch(12.0)
    Rear = [rot_z(0.10 + twL + 0.12 * love) @ rot_x(0.0), rot_z(-0.10 + twR - 0.12 * love) @ rot_x(0.0)]
    wag = 0.45 * math.sin(2 * math.pi * 0.8 * t) * wake + 0.55 * math.sin(2 * math.pi * 2.0 * t) * play + 0.30 * math.sin(2 * math.pi * 1.1 * t) * love
    tail_pts = [rot_y(wag * i * 0.28) @ TAIL_PTS0[i] for i in range(len(TAIL_PTS0))]
    tongue = 0.9 * bump(t, 11.3, 0.30)
    vib = 0.004 * love * math.sin(2 * math.pi * 26 * t)
    breath = 1 + 0.014 * math.sin(2 * math.pi * 0.55 * t) + vib
    ballc = V(bx, BALL_Y, BALL_Z)
    Rball = rot_z(-bx / BALL_R) @ rot_x(0.35)
    return dict(Rh=Rh, Rear=Rear, tail_pts=tail_pts, tongue=float(tongue), breath=breath, eye_open=float(eye_open), yaw=yaw, hop=hop, crouch=crouch,
                bat=float(min(bat, 1.0)), wake=wake, play=play, love=love, wag=wag, blink=max(blink, slow), ballc=ballc, Rball=Rball, bx=bx, vib=vib)


# =============================================================== shading
KEY = V(-0.55, 0.78, 0.62)
KEY /= np.linalg.norm(KEY)
FILL = V(0.75, 0.10, 0.55)
FILL /= np.linalg.norm(FILL)
RIM = V(0.35, 0.55, -0.80)
RIM /= np.linalg.norm(RIM)


def scene_sdf(p, S, Ry, off):
    q = (p - off) @ Ry.T
    return np.minimum(kitten_sdf(q, S), ball_sdf(p, S))


def march(O, D, S, yaw, hop):
    N = len(D)
    oc = O - BOUND_C
    b = D @ oc
    c = oc @ oc - BOUND_R ** 2
    disc = b * b - c
    sq = np.sqrt(np.maximum(disc, 0))
    t0 = np.maximum(-b - sq, 0)
    t1 = -b + sq
    act = np.nonzero(disc > 0)[0]
    t = t0[act].copy()
    tmax = t1[act]
    hit = np.zeros(N, bool)
    th = np.zeros(N, np.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]], np.float32)
    off = V(0, hop, 0)
    idx = act
    Dsel = D[idx]
    for it in range(70):
        if len(idx) == 0:
            break
        p = O + Dsel * t[:, None]
        d = scene_sdf(p, S, Ry, off)
        h = d < 0.004
        if h.any():
            hit[idx[h]] = True
            th[idx[h]] = t[h]
        keep = (~h) & (t < tmax)
        t = t + np.maximum(d, 0.004) * 0.92
        keep &= t < tmax
        idx, t, tmax, Dsel = idx[keep], t[keep], tmax[keep], Dsel[keep]
    return hit, th, Ry, off


def shade_hits(O, D, hit, th, Ry, off, S, t_s):
    hi = np.nonzero(hit)[0]
    p = O + D[hi] * th[hi][:, None]
    e = 0.006
    ks = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float32)
    nw = np.zeros_like(p)
    for k in ks:
        nw += k * scene_sdf(p + k * e, S, Ry, off)[:, None]
    nw /= np.linalg.norm(nw, axis=1, keepdims=True) + 1e-9
    ao = np.ones(len(hi), np.float32)
    for dist, wgt in ((0.05, 1.0), (0.12, 0.6), (0.24, 0.35)):
        dd = scene_sdf(p + nw * dist, S, Ry, off)
        ao -= wgt * np.clip(dist - dd, 0, 1) * 1.6
    ao = np.clip(ao, 0.12, 1.0)
    q = (p - off) @ Ry.T
    P = kitten_parts(q, S)
    dk = combine(P)
    db = ball_sdf(p, S)
    is_ball = db < dk
    h = (q - PIV) @ S['Rh'] + PIV
    h[:, 1] += 0.0
    # ---- fur material
    w_muz = sst((0.03 - np.minimum(P['muzzle'], P['chin'])) / 0.08)
    w_paw = sst((0.05 - np.minimum(np.minimum(P['fpawL'], P['fpawR']), np.minimum(P['hpawL'], P['hpawR']))) / 0.08)
    w_chest = sst((q[:, 2] - 0.12) / 0.2) * sst((0.30 - q[:, 1]) / 0.3) * (1 - sst((q[:, 1] - 0.40) / 0.2))
    w_white = np.maximum.reduce([w_muz, w_paw, w_chest * 0.9])
    fore = sum(np.exp(-((h[:, 0] - xi) / 0.034) ** 2) for xi in (-0.15, 0.0, 0.15))
    fore = fore * sst((h[:, 1] - 0.80) / 0.06) * (1 - sst((h[:, 1] - 1.0) / 0.08)) * sst(h[:, 2] / 0.25)
    cheek = np.exp(-((np.abs(h[:, 0]) - 0.50) / 0.10) ** 2) * (0.5 + 0.5 * np.sin(h[:, 1] * 46)) * sst((h[:, 2]) / 0.2) * sst((0.60 - h[:, 1]) / 0.12)
    band = sst((np.sin(q[:, 1] * 21 + 2.0 * np.sin(q[:, 0] * 4.0) + 1.5) - 0.30) / 0.3)
    body_s = band * sst((np.abs(q[:, 0]) - 0.10) / 0.12) * (1 - sst((q[:, 1] - 0.30) / 0.2)) * (1 - w_chest)
    w_tail = sst((0.05 - P['tail']) / 0.05)
    ring = sst((np.sin(np.linalg.norm(q - TAIL_ROOT, axis=1) * 27) - 0.1) / 0.3) * w_tail
    stripe = np.clip(fore + 0.7 * cheek + 0.85 * body_s + 0.95 * ring, 0, 1)
    w_ear = sst((0.04 - np.minimum(P['earL'], P['earR'])) / 0.05)
    tip = sst((np.maximum(h[:, 1], 0) - 1.05) / 0.12)
    alb = (0.80 + 0.22 * w_white) * (1 - 0.55 * stripe * (1 - w_white)) * (1 - 0.40 * w_ear * tip)
    alb = alb * (0.93 + 0.07 * np.sin(55 * q[:, 0]) * np.sin(51 * q[:, 1]) * np.sin(57 * q[:, 2]))
    # ---- ball of yarn
    lb = (p - S['ballc']) @ S['Rball'].T
    yarn = 0.55 + 0.38 * (0.5 + 0.5 * np.sin(36 * (lb[:, 0] * 0.7 + lb[:, 1] * 0.5) + 5 * np.sin(9 * lb[:, 2])))
    alb = np.where(is_ball, yarn, alb)
    is_eye = (np.minimum(P['eyeL'], P['eyeR']) < 0.012) & ~is_ball
    is_nose = (P['nose'] < 0.012) & ~is_ball & ~is_eye
    is_tongue = (P['tongue'] < 0.010) & ~is_ball & ~is_eye & ~is_nose
    is_whisk = (P['whisk'] < 0.012) & ~is_ball & ~is_eye & ~is_nose
    # ---- lighting
    ndl = nw @ KEY
    key = np.clip((ndl + 0.30) / 1.30, 0, 1) ** 1.15
    fill = np.clip(nw @ FILL, 0, 1) * 0.28
    vdir = -D[hi]
    fres = (1 - np.clip((nw * vdir).sum(1), 0, 1)) ** 2.5
    rim = np.clip(nw @ RIM, 0, 1) * fres * 0.9 + fres * 0.18
    Hh = KEY + vdir
    Hh /= np.linalg.norm(Hh, axis=1, keepdims=True)
    sp = np.clip((nw * Hh).sum(1), 0, 1)
    lum = alb * (0.12 + 0.92 * key + fill) * (0.35 + 0.65 * ao) + rim * ao + sp ** 10 * 0.10
    # cat eyes: bright iris, dark slit pupil, big glint
    side = np.where(h[:, 0] < 0, 0, 1)
    ec = np.where(side[:, None] == 0, EYE_C[0][None, :], EYE_C[1][None, :])
    ex = (h[:, 0] - ec[:, 0]) / 0.112
    ey = (h[:, 1] - ec[:, 1]) / (0.122 * max(S['eye_open'], 0.05) + 0.012)
    rad = np.sqrt(ex * ex + ey * ey)
    pupil = (np.abs(ex) < 0.22) & (np.abs(ey) < 0.85) & (S['eye_open'] > 0.35)
    iris = 0.86 * (0.55 + 0.45 * key) * (1 - 0.65 * sst((rad - 0.70) / 0.30))
    eye_l = np.where(pupil, 0.03, iris) + sp ** 90 * 1.4
    eye_l = np.where(S['eye_open'] < 0.3, 0.05 + sp ** 60 * 0.5, eye_l)
    lum = np.where(is_eye, eye_l, lum)
    lum = np.where(is_nose, 0.55 + 0.3 * key, lum)
    lum = np.where(is_tongue, 0.62 + 0.3 * key, lum)
    lum = np.where(is_whisk, 0.50, lum)
    return hi, lum.astype(np.float32), (is_tongue | is_nose)


def floor_and_back(O, D, S, t, yaw):
    dy = D[:, 1]
    tf = np.where(dy < -1e-4, (FLOOR_Y - O[1]) / np.minimum(dy, -1e-4), -1)
    fx = O[0] + D[:, 0] * tf
    fz = O[2] + D[:, 2] * tf
    on = (tf > 0) & (np.abs(fx) < 40) & (fz > -30)
    r2 = fx * fx + (fz) ** 2
    pool = 0.34 * np.exp(-r2 / 3.0)
    shadow = 0.9 * np.exp(-((fx / 0.70) ** 2 + ((fz + 0.0) / 0.58) ** 2))
    shadow = np.maximum(shadow, 0.8 * np.exp(-(((fx - S['bx']) / 0.30) ** 2 + ((fz - BALL_Z) / 0.26) ** 2)))
    gx = np.abs((fx * 1.4) % 1 - 0.5)
    gz = np.abs((fz * 1.4) % 1 - 0.5)
    grid = ((gx > 0.47) | (gz > 0.47)).astype(np.float32) * 0.10 * np.exp(-r2 / 9.0)
    love = S['love']
    ring_r = ((t * 0.9) % 2.4)
    ripple = 0.35 * love * np.exp(-((np.sqrt(r2) - ring_r * 1.3) / 0.10) ** 2) * (1 - ring_r / 2.4)
    lumf = (pool * (1 - shadow) + grid + ripple) * on
    # backdrop badge: soft glow disc, dashed ring, sparkles
    nx = (PX.ravel() - W / 2) / (H / 2)
    ny = -(PY.ravel() - H * 0.46) / (H / 2)
    rr = np.sqrt(nx * nx + ny * ny)
    ang = np.arctan2(ny, nx)
    glow = 0.20 * np.exp(-(rr / 0.62) ** 2)
    ring = 0.28 * np.exp(-((rr - 0.80) / 0.010) ** 2) * (0.5 + 0.5 * np.sin(36 * ang + 0.5 * t)) ** 2
    ring2 = 0.14 * np.exp(-((rr - 0.88) / 0.008) ** 2) * (0.5 + 0.5 * np.sin(22 * ang - 0.8 * t)) ** 2
    back = (glow + ring + ring2) * (1 - on * 0.0)
    return np.maximum(lumf, back * (1 - np.clip(lumf * 4, 0, 1))).astype(np.float32)


def cells_from(a):
    return cv2.resize(a.reshape(RH, RW), (C, R), interpolation=cv2.INTER_AREA)


# =============================================================== effects at cell level
PAT = [np.array([[0, 1, 0, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], np.float32),
       np.array([[0, 1, 1, 0, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0]], np.float32)]
HEARTS = [dict(p=PAT[int(rs.rand() < 0.4)], x=rs.uniform(52, 100), y=rs.uniform(24, 34), ts=12.4 + rs.rand() * 3.6, dur=rs.uniform(2.6, 3.8),
               rise=rs.uniform(20, 32), amp=rs.uniform(2, 6), ph=rs.rand() * 6.28) for _ in range(20)]
SPARK_CELLS = [(int(rs.randint(2, R - 2)), int(rs.randint(2, C - 2)), rs.rand() * 6.28, 1.0 + rs.rand() * 2.5) for _ in range(150)]


def add_pattern(L, pat, y, x, a):
    h, w = pat.shape
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    fy, fx = y - y0, x - x0
    for dy, dx, ww in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        ya, xa = y0 + dy, x0 + dx
        if ya < 0 or xa < 0 or ya + h > R or xa + w > C:
            continue
        L[ya:ya + h, xa:xa + w] += pat * (a * ww)


def big_heart(t, amt):
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float32)
    px, py = (xx + 0.5) * CW, (yy + 0.5) * CH
    beat = 1 + 0.10 * math.exp(-8 * ((t * 1.2) % 1.0))
    S_ = 74.0 * beat * amt + 1e-3
    X = (px - 100) / S_
    Y = -(py - 330) / S_
    F = (X ** 2 + Y ** 2 - 1) ** 3 - X ** 2 * Y ** 3
    inside = (F <= 0).astype(np.float32)
    body = inside * (0.40 + 0.25 * np.sin(xx * 0.5 + t * 3) * np.sin(yy * 0.6 - t * 2))
    return np.clip(body + 0.55 * ((F > -0.05) & (F <= 0)), 0, 1.1).astype(np.float32)


def text_sprite(s, size=24, adv=15, hh=27):
    f = ImageFont.truetype(F_MONOB, size)
    im = Image.new('L', (adv * len(s), hh), 0)
    d = ImageDraw.Draw(im)
    for j, ch in enumerate(s):
        d.text((j * adv + adv / 2, hh - 6), ch, font=f, fill=255, anchor='ms')
    return np.asarray(im, np.float32) / 255


BUBBLES = [dict(s='mrrp?', t0=4.0, t1=5.5, r=10, c=104), dict(s='mew!', t0=8.75, t1=10.0, r=10, c=108), dict(s='purr...', t0=12.2, t1=13.3, r=10, c=102), dict(s='i love you', t0=13.7, t1=16.0, r=20, c=106)]
for b_ in BUBBLES:
    b_['spr'] = text_sprite(b_['s'])


def bubble_layers(t, idx, lum, main):
    for b in BUBBLES:
        if not (b['t0'] <= t <= b['t1'] + 0.4):
            continue
        n = len(b['s'])
        k = min(n, int((t - b['t0']) / 0.09) + 1)
        a = float(sst((t - b['t0']) / 0.2)) * (1 - float(sst((t - b['t1']) / 0.4)))
        wc = 3 * n + 4
        r0, c0 = b['r'], b['c']
        r1 = r0 + 7
        if c0 + wc >= C:
            c0 = C - wc - 1
        ids = np.zeros((R, C), bool)
        for c_ in range(c0, c0 + wc + 1):
            for r_ in (r0, r1):
                idx[r_, c_] = CHIDX['-']; lum[r_, c_] = 0.9 * a; ids[r_, c_] = True
        for r_ in range(r0 + 1, r1):
            for c_ in (c0, c0 + wc):
                idx[r_, c_] = CHIDX['|']; lum[r_, c_] = 0.9 * a; ids[r_, c_] = True
            lum[r_, c0 + 1:c0 + wc] = 0
            idx[r_, c0 + 1:c0 + wc] = 0
        for (r_, c_) in ((r0, c0), (r0, c0 + wc), (r1, c0), (r1, c0 + wc)):
            idx[r_, c_] = CHIDX['+']
        # little tail pointing to the puppy
        for i in range(3):
            idx[r1 + 1 + i, c0 + 3 - 2 * i - 1 + 2] = CHIDX['/']; lum[r1 + 1 + i, c0 + 3 - 2 * i - 1 + 2] = 0.9 * a
        y0, x0 = (r0 + 2) * CH, (c0 + 2) * CW
        sp = b['spr'][:, :15 * k]
        main[y0:y0 + 27, x0:x0 + 15 * k] += sp[..., None] * np.array([1.0, 0.86, 0.80], np.float32) * a


# =============================================================== frame
# --- scene: boot
RAIN_SP = (38 + 28 * rs.rand(C)).astype(np.float32)
RAIN_OFF = (0.5 * rs.rand(C)).astype(np.float32)
rowi = np.arange(R, dtype=np.float32)[:, None]
RAYD_CACHE = {}


def render(t):
    S = pose(t)
    zoom = 1.0 + 0.06 * float(sst((t - 12.0) / 3.5)) * (1 - float(sst((t - 16.0) / 1.0)))
    key = round(zoom, 3)
    if key not in RAYD_CACHE:
        RAYD_CACHE.clear()
        RAYD_CACHE[key] = make_rays(zoom)
    D = RAYD_CACHE[key]
    O = CAM
    hit, th, Ry, off = march(O, D, S, S['yaw'], S['hop'])
    lum_all = floor_and_back(O, D, S, t, S['yaw'])
    hi, lum_h, tongue = shade_hits(O, D, hit, th, Ry, off, S, t) if hit.any() else (np.zeros(0, int), np.zeros(0), np.zeros(0, bool))
    cov = np.zeros(RW * RH, np.float32)
    cov[hi] = 1
    lum_p = np.zeros(RW * RH, np.float32)
    lum_p[hi] = lum_h
    tong = np.zeros(RW * RH, np.float32)
    tong[hi] = tongue
    covc = cells_from(cov)
    lp = cells_from(lum_p)
    lf = cells_from(lum_all * (1 - cov))
    Lc = lp + lf
    tc = cells_from(tong)
    # unsharp mask keeps eyes, ears and paws readable
    Lb = cv2.GaussianBlur(Lc, (0, 0), 2.2)
    L = np.clip(Lc + 0.9 * (Lc - Lb) * covc, 0, 1.3)

    # rain decode in / out
    head_r = (t - RAIN_OFF) * RAIN_SP
    dd = head_r[None, :] - rowi
    revealed = dd >= 0
    t_out = 16.3
    erase = ((t - t_out) * RAIN_SP * 1.1)[None, :] - rowi if t > t_out else np.full((R, C), -1.0, np.float32)
    gone = erase >= 0
    vis = revealed & ~gone
    trail_in = np.where((dd >= 0) & (dd < 16), 1 - dd / 16, 0) * (t < 3.2)
    trail_out = np.where((erase >= 0) & (erase < 16), 1 - erase / 16, 0) * (t > t_out)
    trail = np.maximum(trail_in, trail_out).astype(np.float32)
    Lvis = np.where(vis, L, 0)
    flash = np.where(vis & (dd < 6) & (t < 3.2), 0.5 * (1 - dd / 6), 0)
    Lvis = Lvis * (1 + flash)

    # extras: hearts, big heart, sparkles
    ex = np.zeros((R, C), np.float32)
    for h_ in HEARTS:
        u = (t - h_['ts']) / h_['dur']
        if 0 < u < 1 and t < 16.2:
            al = float(sst(u / 0.15) * (1 - sst((u - 0.65) / 0.35)))
            add_pattern(ex, h_['p'], h_['y'] - h_['rise'] * u ** 0.85, h_['x'] + h_['amp'] * math.sin(h_['ph'] + u * 5), al * 1.0)
    bh = float(sst((t - 13.4) / 0.9)) * (1 - float(sst((t - 16.0) / 0.5)))
    if bh > 0.01 and t > 13.0:
        ex = np.maximum(ex, big_heart(t, bh) * bh)
    sp_ = np.zeros((R, C), np.float32)
    for (r_, c_, ph, sp) in SPARK_CELLS:
        tw = max(0.0, math.sin(t * sp + ph)) ** 10
        if tw > 0.05:
            sp_[r_, c_] = 0.7 * tw * float(sst((t - 2.0) / 1.0))

    Lt = np.maximum(Lvis, ex)
    use_sp = (sp_ > Lt) & (sp_ > 0.05)
    Lt = np.maximum(Lt, sp_)
    use_tr = (trail > Lt * 0.9) & (trail > 0.04)
    Lt = np.maximum(Lt, np.where(use_tr, trail * 0.8, 0))
    idx = idx_density(np.clip(Lt, 0, 1.3), t)
    idx = np.where(use_sp, SPARK[np.clip((sp_ * 5).astype(int), 0, 4)], idx)
    idx = np.where(use_tr, idx_random(t, 18), idx)
    lumd = Lt.copy()
    bubble_main = np.zeros((H, W, 3), np.float32)
    bubble_layers(t, idx, lumd, bubble_main)
    rgb = pal(lumd + 0.02)
    tmask = (tc > 0.4) & vis
    rgb = np.where(tmask[..., None], np.array([1.0, 0.22, 0.42], np.float32) * np.clip(lumd * 1.4, 0, 1.1)[..., None], rgb)
    rgb = np.where(use_tr[..., None], np.array([1.0, 0.45, 0.62], np.float32) * np.clip(Lt * 1.3, 0, 1)[..., None], rgb)
    main = glyph_layer(idx, rgb) + bubble_main

    # glow
    h2 = cv2.resize(main, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    h4 = cv2.resize(h2, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    out = main + 0.38 * up(cv2.GaussianBlur(h2, (0, 0), 2.0)) + 0.45 * up(cv2.GaussianBlur(h2, (0, 0), 7.0)) + 0.50 * up(cv2.GaussianBlur(h4, (0, 0), 9.0))
    out = np.clip(out, 0, 1) ** 0.95
    fadev = np.ones(H, np.float32)
    fadev[H - 30:] = np.linspace(1, 0, 30)
    out *= fadev[:, None, None]
    return (out * 255 + 0.5).astype(np.uint8), int(len(hi)), S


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
            c = (98, 84, 96) if m.group(1) else (140, 190, 120) if m.group(2) else (235, 160, 110) if m.group(3) else (190, 140, 205) if m.group(4) else (232, 190, 130) if m.group(5) else (120, 170, 235)
            d.text((78 + m.start() * adv, y), m.group(0), font=fnt_c, fill=c, anchor='lm')
            pos = m.end()
        if pos < len(line):
            d.text((78 + pos * adv, y), line[pos:], font=fnt_c, fill=COL_TXT, anchor='lm')
    return np.asarray(im)


CODEIMG = None
SCENES = [(0.0, 'boot'), (2.6, 'wake'), (6.0, 'play'), (12.0, 'love'), (16.0, 'loop')]


def marks():
    m = {}
    for i, l in enumerate(CODE):
        mm = re.search(r'#\s*---\s*scene:\s*(\w+)', l)
        if mm:
            m[mm.group(1)] = i
    return m


def panel(t, frame, nrays, S):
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

    mood = 'sleepy' if S['eye_open'] < 0.3 else 'playful' if S['play'] > 0.5 else 'purring' if S['love'] > 0.5 else 'curious'
    d.text((42, 730 - oy), '@charan · 2026', font=fnt_s, fill=(128, 118, 126), anchor='lm')
    pairs(749, [('tail', '%.2f' % abs(S['wag'])), ('pounce', '%.2f' % S['hop']), ('mood', mood)])
    pairs(767, [('rays', format(nrays, ',')), ('scene', names[cur])])
    d.text((24, 798 - oy), '$', font=fnt_s, fill=dim, anchor='lm')
    d.text((40, 798 - oy), 'py kitten.py', font=fnt_s, fill=(215, 205, 212), anchor='lm')
    d.text((696, 798 - oy), 'running · 60 fps', font=fnt_s, fill=(128, 118, 126), anchor='rm')
    d.line((22, 808 - oy, 698, 808 - oy), fill=(30, 24, 30), width=1)
    return np.concatenate([np.asarray(im), crop], 0)


fnt_t = ImageFont.truetype(F_MONO, 13)


def frame_image(fi):
    t = fi / FPS
    art, nrays, S = render(t)
    pil = Image.fromarray(art)
    d = ImageDraw.Draw(pil)
    d.ellipse((593, 26, 601, 34), fill=(255, 96, 140))
    d.text((612, 30), 't %05.2fs' % t, font=fnt_t, fill=(225, 115, 150), anchor='lm')
    return np.concatenate([np.asarray(pil), panel(t, fi, nrays, S)], 0)


# --- scene: loop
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
            Image.fromarray(frame_image(int(round(t * FPS)))).save(f'stills/kitten_{t:05.2f}.png')
    else:
        f0, f1 = a.range if a.range else (0, int(round(DUR * FPS)))
        run_video(a.out or 'kitten_ascii.mp4', f0, f1)
