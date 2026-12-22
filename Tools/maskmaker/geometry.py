"""Shapes in centimetres: the face shell, the wig, the wearer's neck and the wearer's own face points."""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator as P

import paint as pt

# half width, front depth and back depth of the shell by height (0 = eye line, -10.8 = chin tip)
_y = np.array([-10.0, -9.85, -9.5, -8.8, -7.8, -6.5, -5.0, -3.1, -1, 1.5, 4, 7, 10, 12.5, 14.4, 15.2])
_w = np.array([0, 1.0, 2.05, 3.55, 5.45, 7.35, 8.95, 10.25, 10.95, 11.25, 11.2, 10.5, 8.9, 6.7, 3.6, 0])
_f = np.array([7.3, 8.1, 8.7, 9.1, 9.15, 9.2, 9.4, 9.65, 9.75, 10.0, 10.35, 10.2, 9.0, 6.9, 3.6, -.4])
_b = np.array([7.3, 6.4, 5.3, 3.6, 1.3, -1.5, -4.5, -7.8, -10, -11.4, -12, -11.8, -10.6, -8.4, -4.9, -.4])
_c = np.array([7.3, 7.2, 6.8, 5.9, 4.2, 2.5, 1.1, 0, -.5, -.6, -.6, -.6, -.5, -.4, -.4, -.4])
W, F, B, C = (P(_y, v) for v in (_w, _f, _b, _c))
CHIN = -10.0
N = 2.25                      # superellipse: slightly flatter than a circle in front


def spow(v, p):
    return np.sign(v) * np.abs(v) ** p


def shell(relief, rows=900, front=760, back=90):
    """grid mesh; returns points, normals, faces, and the texture pixel of each vertex"""
    t = np.linspace(0, 1, rows)
    y = CHIN + (15.2 - CHIN) * (t - .055 * np.sin(2 * np.pi * t))          # more rows near both ends
    phi = np.concatenate([np.linspace(-np.pi / 2, np.pi / 2, front, endpoint=False),
                          np.linspace(np.pi / 2, 1.5 * np.pi, back, endpoint=False)])
    s, c = spow(np.sin(phi), 2 / N), spow(np.cos(phi), 2 / N)
    w, f, b, z0 = W(y)[:, None], F(y)[:, None], B(y)[:, None], C(y)[:, None]
    X = w * s[None]
    Y = np.repeat(y[:, None], len(phi), 1)
    Z = z0 + np.where(c[None] >= 0, (f - z0) * c[None], (z0 - b) * c[None])
    p = np.stack([X, Y, Z], -1)

    # sculpting: nose, sockets, cheeks, lips
    fr = np.clip((Z - z0) / (f - z0 + 1e-6), 0, 1)
    g = lambda x0, y0, sx, sy: np.exp(-((X - x0) / sx) ** 2 / 2 - ((Y - y0) / sy) ** 2 / 2)
    sy = np.where(Y > -3.3, .95, .36)
    nose = .66 * np.exp(-((X / (.40 + .13 * np.clip((-Y - 2.3), 0, 1.0))) ** 2) / 2) * np.exp(-((Y + 3.3) / sy) ** 2 / 2)
    nose += .16 * np.exp(-((X / .7) ** 2) / 2 - ((Y + 1.2) / 1.6) ** 2 / 2)
    d = nose - .55 * (g(pt.EX, .2, 2.5, 2.5) + g(-pt.EX, .2, 2.5, 2.5)) + .45 * (g(5.7, -4.7, 2.4, 1.7) + g(-5.7, -4.7, 2.4, 1.7))
    d += .10 * g(0, -6.35, .85, .26) + .13 * g(0, -7.2, .8, .28) - .07 * g(0, -7.75, 1.2, .26)
    p = p + normals(p) * (d * fr)[..., None]

    u = np.clip((p[..., 0] - pt.X0) * pt.PX, 0, pt.TW - 2).astype(np.float32)
    v = np.clip((pt.Y1 - p[..., 1]) * pt.PX, 0, pt.TH - 2).astype(np.float32)
    r = cv2.remap(relief, u, v, cv2.INTER_LINEAR) * (np.cos(phi)[None] > .12)
    p = p + normals(p) * r[..., None]
    n = normals(p)
    nr, nc = Y.shape
    i = np.arange(nr * nc).reshape(nr, nc)
    a, b2, c2, d2 = i[:-1], np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    faces = np.concatenate([np.stack([a, b2, d2], -1).reshape(-1, 3), np.stack([a, d2, c2], -1).reshape(-1, 3)])
    return (p.reshape(-1, 3).astype(np.float32), n.reshape(-1, 3).astype(np.float32), faces.astype(np.int32),
            np.stack([u, v], -1).reshape(-1, 2).astype(np.float32))


def normals(p):
    dv = np.gradient(p, axis=0)
    du = (np.roll(p, -1, 1) - np.roll(p, 1, 1)) / 2
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n[0], n[-1] = (0, -1, 0), (0, 1, 0)
    return n


def inside(x, y, z):
    """1 inside the shell"""
    yy = np.clip(y, CHIN, 15.2)
    w, f, b, c = W(yy), F(yy), B(yy), C(yy)
    dz = np.where(z >= c, f - c, c - b)
    return ((np.abs(x) / (w + 1e-3)) ** N + (np.abs(z - c) / (dz + 1e-3)) ** N < 1) & (y > CHIN) & (y < 15.2)


# ---------------------------------------------------------------- wig
SC, SR = np.array([0, 3.0, -.7]), np.array([11.9, 13.1, 12.3])          # scalp ellipsoid


def fall(psi0, y1, off, sweep=0.0, K=18, lean=0.0, th0=6.0, sil=None, th_end=None):
    """guide from the whorl over the scalp (psi 0 = front, + = image right), then hanging down to y1"""
    r = SR + [off, off * .8, off]
    te = np.pi / 2 if y1 < SC[1] else np.arccos(np.clip((y1 - SC[1]) / r[1], -1, 1))
    th = np.linspace(np.radians(th0), te, K if y1 >= SC[1] else K // 2)
    k, y = np.sin(th), SC[1] + r[1] * np.cos(th)
    if y1 < SC[1]:
        yh = np.linspace(SC[1], y1, K - K // 2 + 1)[1:]
        y = np.concatenate([y, yh])
        k = np.concatenate([k, sil(np.clip(yh, -45, 3)) if sil is not None else np.ones(len(yh))])
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(k * r[0]), np.diff(y)))])
    psi = psi0 + sweep * (s / s[-1]) ** 1.5
    zc = SC[2] - 2.8 * np.clip((y - 9) / 7, 0, 1) ** 1.5                  # the whorl sits a little behind the top
    G = np.stack([k * r[0] * np.sin(psi), y, zc + k * r[2] * np.cos(psi)], -1)
    G[:, 2] += lean * np.clip((2 - y) / 12, 0, 1.6)
    return G


def lock(rs, G, n, w, th, NP=22, root=.55, tip=.10, sharp=1.0, frizz=.10, wave=0.0, length=.34, round_=.85):
    """n strands around the guide G (K x 3). Returns points, surface normals"""
    K = len(G)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))])
    s /= s[-1]
    f = [P(s, G[:, i]) for i in range(3)]
    r, a = np.sqrt(rs.rand(n)), rs.rand(n) * 2 * np.pi
    te = 1 - length * r ** 1.6 * (.55 + .45 * rs.rand(n)) - .10 * length * rs.rand(n)     # outer strands end first: brush tips
    t = np.linspace(0, 1, NP)[None] * te[:, None]
    g = np.stack([q(t) for q in f], -1)
    T = np.stack([q.derivative()(np.clip(t, .001, .999)) for q in f], -1)
    T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9
    O = g - np.stack([np.zeros_like(t), np.minimum(g[..., 1], 4) - 1.5, np.full_like(t, -1.0)], -1)
    B2 = np.cross(T, O); B2 /= np.linalg.norm(B2, axis=-1, keepdims=True) + 1e-9
    Nn = np.cross(B2, T)
    Nn *= np.sign((Nn * O).sum(-1, keepdims=True))
    u, v = (r * np.cos(a))[:, None], (r * np.sin(a))[:, None]
    taper = (root + (1 - root) * np.clip(t / .30, 0, 1) ** .8) * (tip + (1 - tip) * np.clip((1 - t) / .52, 0, 1) ** (.85 * sharp))
    ph, fq = rs.rand(n)[:, None] * 6.28, (1.2 + 2.0 * rs.rand(n))[:, None]
    am = frizz * (.4 + rs.rand(n))[:, None] * t
    am = np.where(rs.rand(n)[:, None] < .025, am * 5, am)
    p = g + B2 * (u * taper * w / 2 + am * np.sin(6.28 * fq * t + ph))[..., None] + Nn * (v * taper * th / 2 + am * .8 * np.sin(6.28 * fq * 1.3 * t + ph * 2))[..., None]
    if wave:
        p = p + B2 * (wave * np.sin(6.28 * 1.55 * t + 1.0) * np.clip((t - .25) / .4, 0, 1))[..., None] + Nn * (.6 * wave * np.cos(6.28 * 1.55 * t + 1.0) * np.clip((t - .25) / .4, 0, 1))[..., None]
    nn = Nn * (.62 + .38 * np.clip(v, 0, 1))[..., None] + B2 * (u * round_)[..., None]
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    return p.astype(np.float32), nn.astype(np.float32)


def wig(m, dens=1.0):
    rs = np.random.RandomState(m['seed'])
    out, tone = [], []
    D = np.pi / 180
    style = m['style']
    sil = {'bob': P([-15, -13, -11, -7, -3, 0, 3], [.62, .72, .88, 1.05, 1.10, 1.06, 1.0]),
           'long': P([-45, -20, -8, -2, 3], [.98, .99, 1.03, 1.04, 1.0]),
           'tails': P([-45, -8, -4, 0, 3], [.7, .82, .95, 1.01, 1.0])}[style]
    end = {'bob': -12.0, 'long': -17.5, 'tails': -8.5}[style]

    def add(G, n, w, th, shade=None, **k):
        a = lock(rs, np.asarray(G, float), max(8, int(n * dens)), w, th, **k)
        out.append(a); tone.append(np.full(len(a[0]), rs.uniform(-1, 1) if shade is None else shade))

    def drop(psi, y1, off, sweep=0.0, **k):
        return fall(psi * D, y1, off, sweep * D, th0=rs.uniform(-7, 9), sil=sil, **k)

    # all round except the face: a full under layer, then separate locks on top
    for layer, (cnt, off, w, th, n) in enumerate([(34, .1, 3.9, 1.0, 600), (34, .8, 3.0, 1.0, 600), (40, 1.35, 1.9, .8, 330), (26, 1.8, 1.0, .5, 110)]):
        for i in range(cnt):
            psi = (i + rs.uniform(-.35, .35)) / cnt * 360 - 180
            a, sg = abs(psi), np.sign(psi)
            if a < 58:
                continue
            y1 = end + rs.uniform(-.8, .8) + (0, 0, 1.2, 2.4)[layer] * rs.uniform(.4, 1.6)
            add(drop(psi, y1, off, rs.uniform(-9, 9) - (sg * 6 if a < 85 else 0)), n, w, th, sharp=.8, frizz=(.10, .12, .16, .25)[layer], length=(.2, .3, .4, .5)[layer])

    # fringe
    hime = style == 'long'
    if hime:
        for off, cnt, w, n in ((.25, 15, 3.1, 620), (.6, 17, 2.4, 420), (.95, 23, 1.3, 190)):
            for i in range(cnt):
                psi = ((i + .5) / cnt * 2 - 1 + rs.uniform(-.03, .03)) * 51
                G = drop(psi, 3.75 + rs.uniform(-.22, .22) - .4 * abs(psi / 51) ** 3, off + rs.uniform(-.1, .1), rs.uniform(-3, 3), K=15)
                add(G, n, w, .55, tip=.85, sharp=.4, frizz=.06, length=.09, round_=.38)
    else:
        # broad pointed locks, longer between the eyes and towards the temples
        big = m['fringe']
        for psi, y1, w, sw in big:
            for off, ww, n, dy in ((.2, w * 1.3, 760, .5), (.6, w * 1.12, 620, 0), (1.05, w * .75, 330, .3), (1.35, w * .4, 120, .8)):
                G = drop(psi - sw * .5 + rs.uniform(-1.5, 1.5), y1 + dy + rs.uniform(-.2, .3), off, sw, K=16)
                G[:, 2] += .7 * np.linspace(0, 1, len(G)) ** 4
                add(G, n, ww, .8, tip=.03, sharp=.95, frizz=.06, length=.26)
        for i in range(26):                                           # fine strands in between
            psi = rs.uniform(-50, 50)
            G = drop(psi, 5.4 - 1.3 * abs(psi / 50) + rs.uniform(-1.0, 1.0), rs.uniform(.6, 1.5), rs.uniform(-9, 9), K=16)
            add(G, 42, .5, .35, tip=.05, frizz=.10, length=.5)

    # locks that frame the face
    side_end = {'bob': -9.6, 'long': -21.5, 'tails': -11.5}[style]
    k = 1 if style != 'long' else 1.6
    for sg in (-1, 1):
        for psi, off, w, n, dy, lean in ((63, .5, 2.7, 620, 0, .3), (56, .95, 1.9, 480, 1.5, .8), (70, 1.1, 2.3, 480, -1.4, .1), (50, 1.25, 1.0, 190, 3.8, 1.1), (59, 1.7, .8, 120, 2.6, .9)):
            G = drop(sg * psi, side_end + dy * k + rs.uniform(-.6, .6), off, sg * rs.uniform(-6, 3), lean=lean * (1 if style != 'long' else 1.5))
            add(G, n, w, .8, sharp=.95, frizz=.10, wave={'tails': .45, 'bob': .16}.get(style, 0), length=.4)

    if style == 'long':                                               # drapes over the chest
        for sg in (-1, 1):
            for i in range(10):
                G = drop(sg * (60 + i * 5.2), -25.5 + rs.uniform(-2.2, 1.6), .35 + .09 * i, -sg * (2 + 1.6 * i), lean=1.5 + .22 * i, K=20)
                add(G, 560, 2.7, 1.0, sharp=.8, frizz=.14, wave=.22)
    if style == 'tails':
        for sg in (-1, 1):
            tie = np.array([sg * 12.4, -5.6, .6])
            for i in range(15):                                       # hair pulled to the tie
                a = drop(sg * (72 + i * 7.2), -1.0, .55 + .3 * rs.rand(), K=12)
                add(np.vstack([a, a[-1] * .45 + tie * .55 + [0, .3, 0], tie]), 430, 2.6, .9, tip=.35, sharp=.6, frizz=.08, length=.01)
            for i in range(17):                                       # the tail itself
                an, r = i / 17 * 6.283 * 2.4, np.sqrt((i + .5) / 17)
                o = np.array([np.cos(an), 0, np.sin(an)]) * r
                y1 = -20.5 + rs.uniform(-2.4, 1.6)
                G = np.array([tie + o * .75, tie + [sg * 1.6, -1.3, .9] + o * 2.0, tie + [sg * 2.5, -4.2, 1.9] + o * 2.8,
                              tie + [sg * 2.4, -8.2, 2.7] + o * 2.7, tie + [sg * 1.5, (y1 + 5.6) * .84, 3.0] + o * 1.9, [tie[0] + sg * .6, y1, tie[2] + 2.9] + o * .8])
                add(G, 520, 2.1, 1.5, tip=.03, sharp=.85, frizz=.18, wave=.5, root=.5)
    pts = np.concatenate([a for a, _ in out]); nrm = np.concatenate([b for _, b in out]); tone = np.concatenate(tone)
    return pts, nrm, tone.astype(np.float32)


def ties(m):
    """scrunchies on the tails: torus mesh"""
    if m['style'] != 'tails':
        return None
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 160, endpoint=False), np.linspace(0, 2 * np.pi, 40, endpoint=False), indexing='ij')
    out, k = [], 0
    for sg in (-1, 1):
        r = .78 + .16 * np.sin(13 * a + .8 * np.sin(b)) + .07 * np.sin(29 * a)
        R = 1.25
        q = np.stack([(R + r * np.cos(b)) * np.cos(a), r * np.sin(b) * .95, (R + r * np.cos(b)) * np.sin(a)], -1)
        ax = np.array([sg * .42, -.86, .28]); ax /= np.linalg.norm(ax)
        e1 = np.cross(ax, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        p = q[..., :1] * e1 + q[..., 1:2] * ax + q[..., 2:] * e2 + [sg * 12.6, -5.9, .75]
        n = np.cross(np.roll(p, -1, 1) - np.roll(p, 1, 1), np.roll(p, -1, 0) - np.roll(p, 1, 0)); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        cen = np.array([sg * 12.6, -5.9, .75]) + R * (np.cos(a)[..., None] * e1 + np.sin(a)[..., None] * e2)
        n *= np.sign(((p - cen) * n).sum(-1, keepdims=True))
        i = np.arange(a.size).reshape(a.shape)
        i1, j1 = np.roll(i, -1, 0), np.roll(i, -1, 1)
        ij = np.roll(i1, -1, 1)
        out.append((p.reshape(-1, 3), n.reshape(-1, 3), np.concatenate([np.stack([i, i1, ij], -1).reshape(-1, 3), np.stack([i, ij, j1], -1).reshape(-1, 3)]) + k))
        k += a.size
    return (np.concatenate([o[0] for o in out]).astype(np.float32), np.concatenate([o[1] for o in out]).astype(np.float32),
            np.concatenate([o[2] for o in out]).astype(np.int32))


# ---------------------------------------------------------------- the wearer
# eyes, nose base, mouth, chin of the average adult face (MediaPipe canonical face model, cm), placed inside the shell
EYE0 = np.array([0, 2.6, 5.2])
_can = np.array([[-3.17, 2.63, 3.65], [3.17, 2.63, 3.65], [0, -2.09, 6.06], [0, -4.35, 5.10], [0, -9.40, 4.26]])
WEARER = _can - [0, 2.63, 3.65] + EYE0
PIVOT = np.array([0, -8.0, -4.8])


def body():
    """neck, a little slimmer than most people's so hair always overlaps the real one"""
    ys = np.linspace(-3, -40, 150)
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    p = np.stack([np.broadcast_to(4.7 * np.cos(a), (len(ys), len(a))), np.repeat(ys[:, None], len(a), 1), np.broadcast_to(-5.2 + 5.1 * np.sin(a), (len(ys), len(a)))], -1)
    n = normals(p)
    n *= np.sign((n * (p - np.stack([0 * p[..., 0], p[..., 1] - .1, 0 * p[..., 0] - 5.2], -1))).sum(-1, keepdims=True))
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    b, c, d = np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    f = np.concatenate([np.stack([i[:-1], b, d], -1).reshape(-1, 3), np.stack([i[:-1], d, c], -1).reshape(-1, 3)])
    return p.reshape(-1, 3).astype(np.float32), n.reshape(-1, 3).astype(np.float32), f.astype(np.int32)


# ---------------------------------------------------------------- plush animal head
def plush(m, dens=1.0):
    """fox: rounded head, muzzle and ears; returns skin mesh, fur strands with colours, and the glossy parts"""
    from skimage.measure import marching_cubes
    rs = np.random.RandomState(m['seed'])
    h = .34
    lo, hi = np.array([-20., -14, -17]), np.array([20., 28, 20])
    n = np.ceil((hi - lo) / h).astype(int)
    X, Y, Z = np.meshgrid(*(lo[i] + h * np.arange(n[i]) for i in range(3)), indexing='ij')

    def ell(c, r, x=X, y=Y, z=Z):
        q = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)
        return (q - 1) * min(r)
    smin = lambda a, b, k: (lambda t: b + (a - b) * t - k * t * (1 - t))(np.clip(.5 + .5 * (b - a) / k, 0, 1))
    d = ell((0, 2.2, -1.2), (15.0, 13.0, 13.4))
    d = smin(d, ell((8.2, -2.8, 2.4), (7.2, 6.6, 8.0)), 3.5); d = smin(d, ell((-8.2, -2.8, 2.4), (7.2, 6.6, 8.0)), 3.5)
    d = smin(d, ell((0, -3.4, 9.0), (6.0, 4.4, 6.6)), 3.2)
    for sg in (-1, 1):                                               # ears: flattened cones leaning out
        ax = np.array([sg * .27, .95, -.05]); ax /= np.linalg.norm(ax)
        fr = np.array([sg * .28, .0, .96]); fr -= ax * (fr @ ax); fr /= np.linalg.norm(fr)
        sd = np.cross(ax, fr)
        q = np.stack([X - sg * 8.7, Y - 10.2, Z + 1.0], -1)
        t, a, b = q @ ax, q @ sd, q @ fr
        k = np.clip(t / 13.2, 0, 1)
        low = np.sqrt(np.clip(1 - (np.clip(-t, 0, 9) / 6.5) ** 2, .02, 1))
        w, th = 6.0 * (1 - k ** 1.25) + .6, 1.9 * (1 - k) + .5
        w, th = w * low, th * (1 + .5 * (1 - low))
        hollow = 1.15 * np.exp(-(a / (.55 * w + .2)) ** 2) * np.clip(1 - k * 1.1, 0, 1) * np.clip(t / 4, 0, 1)
        e = (np.sqrt((a / w) ** 2 + ((b + hollow * (b > -.2)) / th) ** 2) - 1) * np.minimum(w, th)
        e = np.maximum(e, np.abs(t - 3.9) - 9.4)
        d = smin(d, e, 2.6)
    V, Fc, Nn, _ = marching_cubes(d, 0, spacing=(h, h, h))
    V = V + lo
    gr = np.stack(np.gradient(d, h), -1)
    from scipy.ndimage import map_coordinates
    nat = lambda p: (lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))(np.stack([map_coordinates(gr[..., i], ((p - lo) / h).T, order=1) for i in range(3)], 1))
    Nn = nat(V)

    # roots spread evenly by area
    tri = V[Fc]
    ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cnt = int(m.get('fur', 170000) * dens)
    f = np.searchsorted(np.cumsum(ar) / ar.sum(), rs.rand(cnt)).clip(0, len(Fc) - 1)
    u, v = rs.rand(2, cnt); fl = u + v > 1; u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
    p = tri[f, 0] + u[:, None] * (tri[f, 1] - tri[f, 0]) + v[:, None] * (tri[f, 2] - tri[f, 0])
    nr = nat(p)
    x, y, z = p.T
    ax_ = np.abs(x)
    s01 = lambda a, b, t: (lambda k: k * k * (3 - 2 * k))(np.clip((t - a) / (b - a), 0, 1))
    ear = s01(13.4, 15.2, y + .18 * (ax_ - 8))
    front = s01(-.05, .25, nr[:, 2])

    # markings
    o1, o2, wh, dk, pk = (np.array(pt.rgb(c)) ** 2.2 for c in (m['hair'][0], m['hair'][1], '#fff4e6', '#4b2a1e', '#f3b9a8'))
    jit = rs.normal(0, .35, cnt)
    cheek = s01(.6, -.6, y - (-.9 + .34 * (ax_ - 3.2) - .035 * np.clip(ax_ - 8, 0, 9) ** 2) + jit) * s01(-3.5, 1.0, z)
    bridge = s01(1.9, 1.1, ax_ + .35 * np.clip(y + 2.4, -3, 0) * -1 + jit * .4) * s01(-2.6, -1.6, y)
    white = np.clip(np.maximum(cheek * (1 - bridge), s01(-6.6, -8.0, y + jit)), 0, 1)
    brow = np.exp(-((ax_ - 4.9) / 1.15) ** 2 - ((y - 6.1) / .75) ** 2) * front
    white = np.maximum(white, np.clip(brow * 1.8, 0, 1))
    k = np.clip(.5 + rs.normal(0, .22, cnt) + .02 * (y - 4), 0, 1)[:, None]
    c = o1 * (1 - k) + o2 * k
    c = c * (1 - white[:, None]) + wh * white[:, None]
    blush = np.exp(-((ax_ - 9.4) / 1.9) ** 2 - ((y + 2.6) / 1.25) ** 2) * front
    c = c * (1 - .62 * blush[:, None]) + pk * np.array([1.0, .62, .55]) * .62 * blush[:, None]
    inner = ear * front * np.exp(-((ax_ - (8.9 + .285 * (y - 11))) / (2.9 * (1 - np.clip((y - 13) / 10.5, 0, 1)) + .3)) ** 4) * s01(20.4, 18.6, y)
    c = c * (1 - inner[:, None]) + (wh * .72 + pk * .28) * inner[:, None]
    tip = s01(18.6, 20.4, y + jit) * (1 - inner)
    c = c * (1 - tip[:, None]) + dk * tip[:, None]
    c *= (1 + rs.normal(0, .06, cnt))[:, None]

    # combed away from the nose, longer on the cheeks
    away = p - np.array([0, -1.0, 12.0]); away -= nr * (away * nr).sum(1, keepdims=True)
    away /= np.linalg.norm(away, axis=1, keepdims=True) + 1e-6
    comb = away + np.array([0, -.35, 0]) * (1 - ear)[:, None] + np.array([0, .9, 0]) * ear[:, None] + rs.normal(0, .22, (cnt, 3))
    ruff = s01(8.5, 13.5, ax_) * s01(4, -2, y)
    ln = 1.15 + 1.35 * ruff + .5 * inner - .25 * ear * (1 - inner)
    mz = np.exp(-((ax_ / 4.6) ** 4 + ((y + 3.0) / 3.8) ** 4)) * s01(8, 12, z)
    ln = ln * (1 - .66 * mz)
    ey = np.minimum(np.hypot((ax_ - 5.9) / 1.0, (y - 1.35) / 1.2), 9)
    ln = ln * (1 - .72 * s01(3.2, 1.9, ey) * front) * rs.uniform(.72, 1.12, cnt)
    keep = ~((ey < 1.35) & (z > 6)) & (y > -11.2)
    t = np.linspace(0, 1, 7)[None, :, None]
    d0 = nr * .62 + comb * .50
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    S = p[:, None] + (ln[:, None, None] * (d0[:, None] * t + (comb * .42 - nr * .22)[:, None] * t ** 2))
    S, c = S[keep], np.clip(c[keep], .004, .9)
    NN = np.repeat(nr[keep][:, None], 7, 1)

    # eyes, nose, mouth
    surf = lambda px, py: max(zz for zz in (Z[0, 0][np.where(d[int((px - lo[0]) / h), int((py - lo[1]) / h)] < 0)[0]]))
    parts = []
    def bead(cx, cy, r, push, col, squash=None):
        zc = surf(cx, cy); nn = nat(np.array([[cx, cy, zc]]))[0]
        a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 72, endpoint=False), np.linspace(0, np.pi, 40), indexing='ij')
        e = np.stack([np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), np.cos(b)], -1)
        if squash: e[..., 0] *= 1 - squash * np.clip(-e[..., 1], 0, 1) ** 1.2
        up = np.array([0, 1.0, 0]); rt = np.cross(up, nn); rt /= np.linalg.norm(rt); uu = np.cross(nn, rt)
        q = (e * r) @ np.stack([rt, uu, nn]) + [cx, cy, zc] + nn * push
        en = (e / np.array(r)) @ np.stack([rt, uu, nn]); en /= np.linalg.norm(en, axis=-1, keepdims=True)
        i = np.arange(a.size).reshape(a.shape); j = np.roll(i, -1, 0)
        fc = np.concatenate([np.stack([i[:, :-1], j[:, :-1], j[:, 1:]], -1).reshape(-1, 3), np.stack([i[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 3)])
        parts.append((q.reshape(-1, 3).astype(np.float32), en.reshape(-1, 3).astype(np.float32), fc.astype(np.int32), np.array(col, np.float32)))
        return np.array([cx, cy, zc]), nn, rt, uu
    for sg in (-1, 1):
        o, nn, rt, uu = bead(sg * 5.9, 1.35, (1.75, 2.15, .95), .25, (.022, .013, .010))
        for (a, b, r) in ((-.55, .75, .50), (.55, -.70, .22)):                       # painted lights, same side in both eyes
            q = o + rt * a + uu * b + nn * (.25 + .95 * np.sqrt(max(0, 1 - (a / 1.75) ** 2 - (b / 2.15) ** 2)) + .02)
            n0 = len(parts); bead(sg * 5.9, 1.35, (r, r * 1.12, .05), 0, (1.6, 1.6, 1.6))
            P0 = parts[n0]; parts[n0] = ((P0[0] - o + q).astype(np.float32), P0[1], P0[2], P0[3])
    bead(0, -1.75, (1.65, 1.12, .85), .35, (.022, .013, .010), squash=.45)
    zc = lambda px, py: surf(px, py) + .62
    line = lambda pts: np.array([[a, b, zc(a, b)] for a, b in pts])
    th = [line([(0, -2.6), (0, -3.1), (0, -3.6)]), line([(0, -3.6), (.7, -4.25), (1.6, -4.35), (2.4, -3.8)]), line([(0, -3.6), (-.7, -4.25), (-1.6, -4.35), (-2.4, -3.8)])]
    thread = [np.stack([P(np.linspace(0, 1, len(q)), q[:, i])(np.linspace(0, 1, 28)) for i in range(3)], 1) for q in th]
    from scipy.spatial import cKDTree
    base = c[cKDTree(S[:, 0]).query(V, k=8)[1]].mean(1)
    return (V.astype(np.float32), Nn.astype(np.float32), Fc.astype(np.int32), base.astype(np.float32)), S.astype(np.float32), NN.astype(np.float32), c.astype(np.float32), parts, np.array(thread, np.float32), (lo, h, d)
