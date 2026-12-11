#!/usr/bin/env python3
"""
ASCII heart animation  -  "I love you"
=========================================
Everything on screen is made of text characters on a 120x64 grid:

  0.0-0.9s  matrix-style rain "decodes" the phrase I love you
  1.5-2.4s  the phrase dissolves into flying characters
  2.1-6.3s  the characters stream into a heart that fills smoothly from the tip up
  6.3-18.8s a 3D-shaded ascii heart, orbiting light, heartbeat, sonar rings,
            "I love you" in 30 languages typed out letter by letter,
            the big phrase decodes in the middle
  18.8-23.8 glow wave, rising ascii hearts, twinkling stars

Usage
  python heart_ascii.py out.mp4                      # standalone 720x704 video
  python heart_ascii.py out.mp4 --src heart.mp4      # keep the code panel from the original video (720x1280)
  python heart_ascii.py out.mp4 --range 0 476        # render only frames 0..475 (for splitting long renders)
  python heart_ascii.py --still 0.5 1.8 4 9 21       # save PNG stills to ./stills

Needs: python3, numpy, opencv-python, pillow (with raqm not required), ffmpeg in PATH.
Fonts: DejaVu Sans Mono (+Bold) and Inter ExtraBold (falls back to DejaVu Sans Bold).
"""
import numpy as np, cv2, math, sys, os, subprocess, argparse
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ setup
FPS, DUR = 60, 23.8
CW, CH, C, R = 6, 11, 120, 64          # cell size and grid size
W, H = C * CW, R * CH                  # 720 x 704
rs = np.random.RandomState(21)


def find_font(*cands):
    for p in cands:
        if os.path.exists(p):
            return p
    raise SystemExit('font not found: ' + cands[0])


F_MONO = find_font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono.ttf', 'DejaVuSansMono.ttf')
F_MONOB = find_font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf', 'DejaVuSansMono-Bold.ttf')
F_BIG = find_font('/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf')


def sst(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sst5(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def lownoise(h, w, gh, gw, seed):
    r = np.random.RandomState(seed).rand(gh, gw).astype(np.float32)
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


# ------------------------------------------------------------------ heart geometry
CX, CY, SC = 360, 392, 246
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
Xp, Yp = (xx - CX) / SC, -(yy - CY) / SC
Fh = (Xp ** 2 + Yp ** 2 - 1) ** 3 - Xp ** 2 * Yp ** 3
hmask = (Fh <= 0).astype(np.uint8)
d_in = cv2.distanceTransform(hmask, cv2.DIST_L2, 5)
d_out = cv2.distanceTransform(1 - hmask, cv2.DIST_L2, 5)
signed = d_in - d_out
dsm = cv2.GaussianBlur(d_in, (0, 0), 10)
Z = 90 * np.sqrt(np.clip(dsm / 100, 0, 1))
gzy, gzx = np.gradient(Z)

ny = np.clip((Yp + 1) / 2.26, 0, 1)
kpx = 0.78 * ny + 0.14 * np.abs(Xp) / 1.14 + 0.08 * lownoise(H, W, 6, 6, 3)
ins = hmask > 0
kpx = ((kpx - kpx[ins].min()) / (kpx[ins].max() - kpx[ins].min())).astype(np.float32)

cy_px = ((np.arange(R) + 0.5) * CH).astype(int)
cx_px = ((np.arange(C) + 0.5) * CW).astype(int)
GY, GX = np.meshgrid(cy_px, cx_px, indexing='ij')
signed_c, din_c, k_c = signed[GY, GX], d_in[GY, GX], kpx[GY, GX]
X_c, Y_c = Xp[GY, GX], Yp[GY, GX]
sinA_c, cosA_c = np.sin(7 * X_c), np.cos(7 * X_c)
wpos_c = ((X_c * 0.7 - Y_c * 0.7 + 1.6) / 3.2)
inside_c = (signed_c > -2).astype(np.float32)
ring_c = np.exp(-np.maximum(din_c, 0) / 18.0) * inside_c
halo_c = np.exp(-np.maximum(-signed_c, 0) / 14.0) * (1 - inside_c) * (signed_c > -40)
_n = np.stack([-gzx[GY, GX], -gzy[GY, GX], np.ones((R, C), np.float32)], -1)
_n /= np.linalg.norm(_n, axis=-1, keepdims=True)
nx_c, ny_c, nz_c = _n[..., 0], _n[..., 1], _n[..., 2]
rad_c = np.hypot(X_c, (Y_c - 0.2) * 0.95)

rowi = np.arange(R, dtype=np.float32)[:, None]
colj = np.arange(C, dtype=np.float32)[None, :]
rnd = rs.rand(R, C).astype(np.float32)
rnd2 = rs.rand(R, C).astype(np.float32)
phc = (rs.rand(R, C) * 6.28).astype(np.float32)
spc = (0.8 + rs.rand(R, C) * 2.2).astype(np.float32)

# ------------------------------------------------------------------ glyph atlas (density sorted)
fnt_m = ImageFont.truetype(F_MONO, 10)


def glyph(ch, font=fnt_m):
    im = Image.new('L', (CW, CH), 0)
    ImageDraw.Draw(im).text((CW / 2, 9), ch, font=font, fill=255, anchor='ms')
    return np.asarray(im, np.float32) / 255


_chars = list(".,:;'`-~+=/|ox?*X#%&8@$HBMW")
_gl = [glyph(c) for c in _chars]
_order = np.argsort([g.mean() for g in _gl])
atlas = np.stack([np.zeros((CH, CW), np.float32)] + [_gl[i] for i in _order])
NG = len(atlas)

PAL_L = np.array([0, 0.35, 0.65, 0.9, 1.25], np.float32)
PAL_R = np.array([0.50, 1.0, 1.0, 1.0, 1.0], np.float32)
PAL_G = np.array([0.02, 0.09, 0.28, 0.58, 0.92], np.float32)
PAL_B = np.array([0.20, 0.34, 0.58, 0.76, 0.96], np.float32)


def pal(l):
    l = np.clip(l, 0, 1.25)
    return np.stack([np.interp(l, PAL_L, PAL_R), np.interp(l, PAL_L, PAL_G), np.interp(l, PAL_L, PAL_B)], -1).astype(np.float32)


def glyph_layer(idx, rgb, lum):
    a = atlas[idx].transpose(0, 2, 1, 3).reshape(H, W)
    col = np.repeat(np.repeat(rgb, CH, 0), CW, 1)
    return a[..., None] * col


def idx_density(l, t, flick=0.10):
    step = np.floor(t * 7.0)
    jit = np.where(rnd2 < flick, np.sin(phc * 40 + step * 1.7) * 0.5 + 0.5, rnd)
    ii = np.clip(np.round(l * (NG - 1) + 1.4 * (jit - 0.5)), 0, NG - 1).astype(int)
    ii[l < 0.04] = 0
    return ii


def idx_random(t):
    step = int(t * 14)
    return 1 + ((np.arange(R)[:, None] * 73 + np.arange(C)[None, :] * 151 + step * 997 + (rnd * 1000).astype(int)) % (NG - 1))


# ------------------------------------------------------------------ big phrase as characters
def text_cov(lines, size, base_y, gap):
    f = ImageFont.truetype(F_BIG, size)
    im = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(im)
    y = base_y
    for ln in lines:
        d.text((360, y), ln, font=f, fill=255, anchor='ms')
        y += gap
    a = np.asarray(im, np.float32) / 255
    return np.clip(cv2.resize(a, (C, R), interpolation=cv2.INTER_AREA) * 1.7, 0, 1)


cov_in = text_cov(['I love', 'you'], 190, 305, 205)      # intro phrase
cov_ce = text_cov(['I love', 'you'], 104, 330, 112)      # phrase inside the heart

T_HOLD, T_DISS = 1.5, 0.9
TF0, TF1, WF = 2.1, 6.3, 0.34
T_CENTER = 9.4

# rain that decodes the intro phrase
sp_in = (90 + 70 * rs.rand(C)).astype(np.float32)
off_in = (0.15 * rs.rand(C)).astype(np.float32)
tdc = (T_HOLD + T_DISS * (0.55 * colj / C + 0.45 * lownoise(R, C, 5, 8, 5))).astype(np.float32)
tdc = (T_HOLD + T_DISS * (tdc - tdc.min()) / (tdc.max() - tdc.min()) * 1.0 - 0).astype(np.float32)
sp_am = (7 + 14 * rs.rand(C)).astype(np.float32)
off_am = (rs.rand(C) * 90).astype(np.float32)
tgrad = np.stack([np.ones((R, 1)) * np.ones((1, C)), 0.84 - 0.52 * rowi / R * np.ones((1, C)) - 0.04 * colj / C, 0.66 + 0.12 * rowi / R + 0.12 * colj / C], -1).astype(np.float32)
tgrad[..., 1] = np.clip(0.86 - 0.62 * np.clip((rowi - 14) / 34, 0, 1) * np.ones((1, C)), 0, 1)

# ------------------------------------------------------------------ particles (intro characters -> heart)
lit = np.argwhere(cov_in > 0.30)
NP = len(lit)
P0 = np.stack([(lit[:, 1] + 0.5) * CW + rs.uniform(-3, 3, NP), (lit[:, 0] + 0.5) * CH + rs.uniform(-5, 5, NP)], 1).astype(np.float32)
td = tdc[lit[:, 0], lit[:, 1]]
iy, ix = np.nonzero(d_in > 12)
sel2 = rs.choice(len(ix), NP, replace=False)
P1 = np.stack([ix[sel2], iy[sel2]], 1).astype(np.float32)
_tt = np.linspace(TF0, TF1, 3000)
_pp = sst((_tt - TF0) / (TF1 - TF0))
Tarr = np.interp((kpx[iy[sel2], ix[sel2]] + 0.4 * WF) / (1 + WF), _pp, _tt)
o0, o1 = np.argsort(td), np.argsort(Tarr)
P0s, tds, P1s, Tas = P0[o0], td[o0], P1[o1], Tarr[o1]
launch = np.maximum(tds + 0.05, Tas - (1.1 + 0.8 * rs.rand(NP)))
Tas = np.maximum(Tas, launch + 0.9)
flight = (Tas - launch).astype(np.float32)
swirl = ((rs.rand(NP) * 2 - 1) * 0.7).astype(np.float32)
_d = P1s - P0s
Cp = (P0s + P1s) / 2 + np.stack([-_d[:, 1], _d[:, 0]], 1) * swirl[:, None] * 0.35
ph1, ph2 = rs.rand(NP) * 6.28, rs.rand(NP) * 6.28
boost_p = (0.6 + 0.7 * rs.rand(NP)).astype(np.float32)


def pstate(t):
    u = np.clip((t - launch) / flight, 0, 1)
    e = sst5(u)[:, None]
    pos = (1 - e) ** 2 * P0s + 2 * (1 - e) * e * Cp + e ** 2 * P1s
    pos = pos + np.stack([np.sin(ph1 + 2 * t), np.cos(ph2 + 2.3 * t)], 1) * 2.0 * (1 - sst(u * 8))[:, None]
    return pos, sst((t - tds) / 0.12) * (1 - sst((u - 0.82) / 0.18)) * boost_p


def particle_cells(t):
    idxs, ws = [], []
    for lag, lw in ((0, 1.0), (0.035, 0.6), (0.07, 0.4), (0.105, 0.25), (0.14, 0.12)):
        pos, vis = pstate(t - lag)
        w = vis * lw
        m = w > 0.01
        if not m.any():
            continue
        x, y, w = pos[m, 0] / CW - 0.5, pos[m, 1] / CH - 0.5, w[m]
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < C) & (yi >= 0) & (yi < R)
            idxs.append(yi[ok] * C + xi[ok])
            ws.append((ww * w)[ok])
    if not idxs:
        return np.zeros((R, C), np.float32)
    acc = np.bincount(np.concatenate(idxs), np.concatenate(ws), minlength=R * C).reshape(R, C)
    return np.clip(acc * 0.6, 0, 1.2).astype(np.float32)


# ------------------------------------------------------------------ words ("I love you" in 30 languages, ascii only)
LANGS = ["T'estimo", 'Maite zaitut', 'Ek is lief vir jou', 'Seni seviyorum', 'Mahal kita', 'Ich liebe dich', 'Te amo', "Je t'aime",
         'Ti amo', 'Eg elska thig', 'Wo ai ni', 'Saranghae', 'Ana behebak', 'Ami tomake bhalobashi', 'Dooset daram', 'As tave myliu',
         'Mi amas vin', 'Te dua', 'Eu te amo', 'Miluji te', 'Te iubesc', "S'agapo", 'Aloha au ia oe', 'Mikvarkhar', 'Kocham cie',
         'Es tevi milu', 'Jeg elsker deg', 'Ta gra agam duit', 'I love you', 'Ya tebya lyublyu']
fnt_w = ImageFont.truetype(F_MONOB, 20)
CW2, CH2 = 2 * CW, 2 * CH


def word_sprite(s):
    im = Image.new('L', (CW2 * len(s), CH2), 0)
    d = ImageDraw.Draw(im)
    for j, ch in enumerate(s):
        d.text((j * CW2 + CW2 / 2, 17), ch, font=fnt_w, fill=255, anchor='ms')
    return np.asarray(im, np.float32) / 255


cur_spr = word_sprite('_')
ce_lit = np.argwhere(cov_ce > 0.2)
prot = (ce_lit[:, 0].min() - 3, ce_lit[:, 0].max() + 3, ce_lit[:, 1].min() - 6, ce_lit[:, 1].max() + 6)
occ = np.zeros((R, C), bool)
occ[prot[0]:prot[1] + 1, prot[2]:prot[3] + 1] = True
words = []
order_ = [LANGS[i % 30] for i in range(90)]
order_.sort(key=lambda s: -len(s))
for s in order_:
    n2 = 2 * len(s)
    for _ in range(4000):
        r = int(rs.randint(4, R - 6))
        c0 = int(rs.randint(2, C - n2 - 2))
        if (din_c[r:r + 2, c0:c0 + n2] < 5).any():
            continue
        if occ[max(r - 1, 0):r + 3, max(c0 - 2, 0):c0 + n2 + 2].any():
            continue
        occ[r:r + 2, c0:c0 + n2] = True
        words.append(dict(s=s, n=len(s), r=r, c0=c0, spr=word_sprite(s),
                          col=np.array([(1.0, 0.45, 0.76), (1.0, 0.82, 0.92), (1.0, 0.42, 0.92), (1.0, 0.62, 0.80)][rs.randint(4)], np.float32),
                          ph=rs.rand() * 6.28))
        break
# second pass: greedy scan with short words to fill the gaps
_rest = sorted([LANGS[i % 30] for i in range(60)], key=len)
for s in _rest:
    if len(words) >= 60:
        break
    n2 = 2 * len(s)
    done = False
    for r in rs.permutation(np.arange(3, R - 5)):
        for c0 in rs.permutation(np.arange(2, C - n2 - 2))[:60]:
            r, c0 = int(r), int(c0)
            if (din_c[r:r + 2, c0:c0 + n2] < 5).any() or occ[max(r - 1, 0):r + 3, max(c0 - 2, 0):c0 + n2 + 2].any():
                continue
            occ[r:r + 2, c0:c0 + n2] = True
            words.append(dict(s=s, n=len(s), r=r, c0=c0, spr=word_sprite(s),
                              col=np.array([(1.0, 0.45, 0.76), (1.0, 0.82, 0.92), (1.0, 0.42, 0.92), (1.0, 0.62, 0.80)][rs.randint(4)], np.float32),
                              ph=rs.rand() * 6.28))
            done = True
            break
        if done:
            break
for wd in words:
    wd['rank'] = math.hypot((wd['c0'] + wd['n'] - 60) / 60.0, (wd['r'] - 32) / 20.0) + 0.35 * rs.rand()
for wd, rk in zip(words, np.argsort(np.argsort([w_['rank'] for w_ in words]))):
    wd['ta'] = 7.0 + 8.4 * rk / max(len(words) - 1, 1)
TYPE_DT = 0.05

# ------------------------------------------------------------------ rising ascii hearts and stars
PAT = [np.array([[0, 1, 0, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], np.float32),
       np.array([[0, 1, 1, 0, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0]], np.float32)]
fl = [dict(p=PAT[int(rs.rand() < 0.45)], x=rs.uniform(22, 98), y=rs.uniform(40, 56), ts=18.3 + rs.rand() * 3.6, dur=rs.uniform(2.6, 3.8),
           rise=rs.uniform(14, 26), amp=rs.uniform(2, 5), ph=rs.rand() * 6.28) for _ in range(18)]
star_mask = (signed_c < -22)
st_idx = np.argwhere(star_mask)
st_idx = st_idx[rs.choice(len(st_idx), 170, replace=False)]
st_ph, st_sp = rs.rand(170) * 6.28, 1.2 + rs.rand(170) * 2.5


def add_pattern(L, pat, y, x, a):
    h, w = pat.shape
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    fy, fx = y - y0, x - x0
    for dy, dx, ww in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        ya, xa = y0 + dy, x0 + dx
        if ya < 0 or xa < 0 or ya + h > R or xa + w > C:
            continue
        L[ya:ya + h, xa:xa + w] += pat * (a * ww)


def beat_pulse(t):
    T = 60 / 72
    ph = (t % T) / T
    return math.exp(-8 * ph) + 0.5 * math.exp(-8 * ((ph - 0.27) % 1.0)), ph


# ------------------------------------------------------------------ frame
def render(t):
    amp = float(sst((t - 6.6) / 1.5))
    pv, bph = beat_pulse(t)
    pulse = pv * amp
    gain = 1 + 0.20 * pulse
    wave_amp = float(sst((t - 18.5) / 0.8))
    wphase = ((t - 18.8) / 1.6) % 1.0
    wc = np.exp(-((wpos_c - (wphase * 1.5 - 0.25)) / 0.13) ** 2) * wave_amp

    lum = np.zeros((R, C), np.float32)
    lumR = np.zeros((R, C), np.float32)       # cells drawn with random characters (rain / scramble)
    tw = np.zeros((R, C), np.float32)         # tint weight for the intro phrase
    cw_ = np.zeros((R, C), np.float32)        # weight for the big centre phrase colour

    # --- intro: rain decodes the phrase
    if t < TF0 + 0.8:
        head = (t - off_in) * sp_in
        dd = head[None, :] - rowi
        amp_in = 1 - float(sst((t - 1.15) / 0.7))
        trail = np.where((dd >= 0) & (dd < 14), 1 - dd / 14, 0) * amp_in
        trail = np.where((dd >= 0) & (dd < 1.5), 1.2 * amp_in, trail)
        dec = (dd >= 0).astype(np.float32)
        flash = dec * np.exp(-(np.maximum(dd, 0) / sp_in[None, :]) / 0.16)
        fadein = float(sst(t / 0.12))
        txt = cov_in * dec * (1 - sst((t - tdc) / 0.22)) * fadein
        lum += np.clip(txt * (1.0 + 0.35 * flash), 0, 1.25)
        tw = np.clip(txt * 1.5, 0, 1)
        lumR = np.maximum(lumR, trail * 0.9 * (cov_in < 0.05))
        lum = np.maximum(lum, lumR * 0)  # keep text lum

    # --- heart
    lumH = np.zeros((R, C), np.float32)
    if t > TF0 - 0.05:
        p = float(sst((t - TF0) / (TF1 - TF0)))
        kt = k_c + 0.022 * (sinA_c * math.cos(3 * t) + cosA_c * math.sin(3 * t))
        q = (p * (1 + WF) - kt) / WF
        sc = sst5(q) * inside_c
        hl = np.exp(-((q - 0.30) / 0.24) ** 2) * inside_c * (1 - float(sst((p - 0.88) / 0.12)))
        a = 0.40 * t
        L = np.array([-0.50 * math.cos(0.8 * a) + 0.25 * math.sin(a), -0.55 + 0.18 * math.sin(1.3 * a), 0.70])
        L /= np.linalg.norm(L)
        Hh = L + np.array([0, 0, 1.0])
        Hh /= np.linalg.norm(Hh)
        diff = np.clip(nx_c * L[0] + ny_c * L[1] + nz_c * L[2], 0, 1)
        spec = np.clip(nx_c * Hh[0] + ny_c * Hh[1] + nz_c * Hh[2], 0, 1) ** 60
        shade = 0.16 + 0.44 * diff + 0.50 * spec + 0.05 * np.sin(phc + t * spc)
        lumH = sc * (shade + 0.42 * ring_c) * gain + 0.38 * hl
        lumH += halo_c * 0.34 * float(sst((p - 0.2) / 0.5)) * gain
        lumH += wc * sc * 0.16
        # sonar rings on every heartbeat
        if amp > 0.01:
            rr = bph * 1.9
            lumH += 0.55 * amp * np.exp(-((rad_c - rr) / 0.07) ** 2) * (1 - bph) ** 1.3 * (rad_c > 0.9)
        # twinkling stars
        if t > 2.6:
            tw_ = np.maximum(0, np.sin(t * st_sp + st_ph)) ** 8 * float(sst((t - 2.6) / 1.2))
            lumH[st_idx[:, 0], st_idx[:, 1]] += 0.6 * tw_
        # rising ascii hearts
        if t > 18.3:
            for h_ in fl:
                u = (t - h_['ts']) / h_['dur']
                if 0 < u < 1:
                    al = float(sst(u / 0.15) * (1 - sst((u - 0.65) / 0.35)))
                    add_pattern(lumH, h_['p'], h_['y'] - h_['rise'] * u ** 0.85, h_['x'] + h_['amp'] * math.sin(h_['ph'] + u * 5), al * 1.05)
        lum = np.maximum(lum, np.clip(lumH, 0, 1.25))

    # --- particles
    if 1.0 < t < TF1 + 0.6:
        lum = np.maximum(lum, particle_cells(t))

    # --- ambient rain, outside the heart
    if t > 1.9:
        d_ = (t * sp_am[None, :] + off_am[None, :] - rowi) % (R + 24)
        am = np.where(d_ < 16, 1 - d_ / 16, 0) * 0.08 * float(sst((t - 1.9) / 1.5)) * (signed_c < -14)
        lumR = np.maximum(lumR, am.astype(np.float32))

    # --- big phrase in the heart: scramble, then lock
    occ_w = np.zeros((R, C), bool)
    if t > T_CENTER:
        tdl = T_CENTER + 0.5 + 0.8 * (0.55 * colj / C + 0.45 * rnd)
        cl = cov_ce * float(sst((t - T_CENTER) / 0.3))
        locked = (t >= tdl).astype(np.float32)
        flash = locked * np.exp(-np.maximum(t - tdl, 0) / 0.25)
        scr = (cl > 0.2) & (locked < 0.5)
        lum_c = np.where(locked > 0.5, np.clip(cl * (1.05 + 0.4 * flash), 0, 1.25), 0)
        dimc = cv2.dilate(cl, np.ones((3, 3), np.uint8))
        lum = lum * (1 - 0.92 * np.clip(dimc * 1.5, 0, 1))
        lum = np.maximum(lum, lum_c)
        lum[scr] = 0.95
        lumR = np.where(scr, 0.95, lumR)
        cw_ = np.clip(cl * 1.4, 0, 1)

    # --- words: dim texture under them
    word_cells = []
    if t > 7.0:
        for wd in words:
            if t < wd['ta']:
                continue
            k = min(wd['n'], int((t - wd['ta']) / TYPE_DT) + 1)
            occ_w[wd['r']:wd['r'] + 2, wd['c0']:wd['c0'] + 2 * k + 2] = True
            word_cells.append((wd, k))
        lum = np.where(occ_w, lum * 0.0, lum)

    # --- compose characters
    use_rand = (lumR >= lum) & (lumR > 0.02)
    lum = np.maximum(lum, lumR)
    idx = np.where(use_rand, idx_random(t), idx_density(np.clip(lum, 0, 1.25), t))
    idx[lum < 0.04] = 0
    rgb = pal(lum + 0.03)
    if tw.any():
        rgb = rgb * (1 - tw[..., None]) + tw[..., None] * tgrad * np.clip(lum, 0, 1.2)[..., None]
    if cw_.any():
        rgb = rgb * (1 - cw_[..., None]) + cw_[..., None] * np.array([1.0, 0.86, 0.93], np.float32) * np.clip(lum, 0, 1.2)[..., None]
    main = glyph_layer(idx, rgb, lum)

    # --- typed words
    for wd, k in word_cells:
        r, c0 = wd['r'], wd['c0']
        y0, x0 = r * CH, c0 * CW
        boost = (0.88 + 0.12 * math.sin(t * 2.2 + wd['ph'])) * (1 + 0.3 * float(wc[r, min(c0 + wd['n'], C - 1)])) * gain
        main[y0:y0 + CH2, x0:x0 + CW2 * k] += wd['spr'][:, :CW2 * k, None] * wd['col'] * boost
        if k < wd['n'] and int(t * 7) % 2 == 0 or (t - wd['ta'] < wd['n'] * TYPE_DT + 0.5 and k >= wd['n'] and int(t * 7) % 2 == 0):
            kk = min(k, wd['n'] - 1) if k < wd['n'] else wd['n']
            if x0 + CW2 * (kk + 1) <= W:
                main[y0:y0 + CH2, x0 + CW2 * kk:x0 + CW2 * (kk + 1)] += cur_spr[..., None] * np.array([1, 0.9, 0.95], np.float32)

    # --- heartbeat zoom
    if pulse > 1e-3:
        s2 = 1 + 0.016 * pulse
        M = np.array([[s2, 0, CX * (1 - s2)], [0, s2, CY * (1 - s2)]], np.float32)
        main = cv2.warpAffine(main, M, (W, H), flags=cv2.INTER_LINEAR)

    # --- glow
    h2 = cv2.resize(main, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    h4 = cv2.resize(h2, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    out = main + 0.45 * up(cv2.GaussianBlur(h2, (0, 0), 2.2)) + 0.55 * up(cv2.GaussianBlur(h2, (0, 0), 8.0)) + 0.60 * up(cv2.GaussianBlur(h4, (0, 0), 10.0))
    out = np.clip(out, 0, 1) ** 0.95
    fade = np.ones(H, np.float32)
    fade[H - 30:] = np.linspace(1, 0, 30)
    out *= fade[:, None, None]
    return (out * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ output
fnt_t = ImageFont.truetype(F_MONO, 13)


def compose(top, t, orig=None):
    f = np.zeros((1280, 720, 3), np.uint8) if orig is None else orig.copy()
    f[:H] = top
    patch = Image.fromarray(f[14:50, 575:700].copy())
    d = ImageDraw.Draw(patch)
    d.ellipse((13, 12, 21, 20), fill=(255, 96, 140))
    d.text((32, 9), 't %05.2fs' % t, font=fnt_t, fill=(255, 110, 150))
    f[14:50, 575:700] = np.asarray(patch)
    return f


def run_video(out, f0, f1, src):
    full = src is not None
    size = '720x1280' if full else '720x704'
    rd = None
    if full:
        rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{f0 / FPS:.4f}', '-i', src, '-frames:v', str(f1 - f0), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                              stdout=subprocess.PIPE)
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-crf', '16', '-preset', 'fast', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        orig = None
        if full:
            raw = rd.stdout.read(720 * 1280 * 3)
            if len(raw) < 720 * 1280 * 3:
                break
            orig = np.frombuffer(raw, np.uint8).reshape(1280, 720, 3)
        fr = compose(render(fi / FPS), fi / FPS, orig)
        wr.stdin.write((fr if full else fr[:H]).tobytes())
    wr.stdin.close()
    wr.wait()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?')
    ap.add_argument('--src')
    ap.add_argument('--range', nargs=2, type=int)
    ap.add_argument('--still', nargs='+', type=float)
    a = ap.parse_args()
    if a.still:
        os.makedirs('stills', exist_ok=True)
        for t in a.still:
            Image.fromarray(compose(render(t), t)[:H]).save(f'stills/still_{t:05.2f}.png')
    else:
        f0, f1 = a.range if a.range else (0, int(round(DUR * FPS)))
        run_video(a.out or 'heart_ascii.mp4', f0, f1, a.src)
