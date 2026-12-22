"""Builds the mask pictures the app ships: every mask seen from a grid of head turns, with the wearer's face points."""
import ctypes as ct
import os
import time

import cv2
import numpy as np

import geometry as g
import paint as pt
from masks import MASKS

HERE = os.path.dirname(os.path.abspath(__file__))
L = ct.CDLL(os.path.join(HERE, 'librender.so'))
F32, I32 = np.ctypeslib.ndpointer(np.float32, flags='C'), np.ctypeslib.ndpointer(np.int32, flags='C')


class Grid(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ('nx', 'ny', 'nz')] + [(k, ct.c_float) for k in ('ox', 'oy', 'oz', 'h')]


class Buf(ct.Structure):
    _fields_ = [('w', ct.c_int), ('h', ct.c_int), ('z', ct.c_void_p), ('rgb', ct.c_void_p), ('id', ct.c_void_p)]


f = ct.c_float
L.vox.argtypes = [F32, ct.c_int, ct.c_int, f, F32, ct.POINTER(Grid)]
L.march.argtypes = [F32, ct.c_long, F32, ct.c_int, F32, F32, ct.POINTER(Grid), f, f, f, ct.c_int, f, f, F32]
L.shade_hair.argtypes = [F32, F32, ct.c_long, ct.c_int, F32, F32, F32, ct.c_int, F32, F32, F32, F32, F32]
L.raster_mesh.argtypes = [F32, F32, I32, ct.c_long, F32, F32, ct.c_int, ct.c_int, F32, ct.POINTER(Buf)]
L.raster_holdout.argtypes = [F32, F32, I32, ct.c_long, ct.POINTER(Buf)]
L.raster_strands.argtypes = [F32, ct.c_long, ct.c_int, F32, F32, ct.POINTER(Buf)]
L.resolve.argtypes = [ct.POINTER(Buf), ct.c_int, np.ctypeslib.ndpointer(np.uint8, flags='C')]

CAM = 150.0                                                   # camera distance, cm
c32 = lambda a: np.ascontiguousarray(a, np.float32)
lin = lambda h: np.array([v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in pt.rgb(h)], np.float32)


def cone(d, spread, n):
    """n directions around d"""
    d = np.array(d, float); d /= np.linalg.norm(d)
    a = np.cross(d, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
    k = np.arange(n); r = np.tan(np.radians(spread)) * np.sqrt((k + .5) / n); t = k * 2.39996
    v = d + a * (r * np.cos(t))[:, None] + b * (r * np.sin(t))[:, None]
    return c32(v / np.linalg.norm(v, axis=1, keepdims=True))


def sky(n):
    k = np.arange(n) + .5
    y = 1 - 1.55 * k / n; t = k * 2.39996; r = np.sqrt(np.clip(1 - y * y, 0, 1))
    return c32(np.stack([r * np.cos(t), y, r * np.sin(t)], 1))


KEY = cone((.42, .72, .92), 19, 8)
WIDE = cone((.35, .85, .75), 34, 18)                          # softer still for the shadow on the neck
SKY = sky(26)
KEYC, SKYC = c32([1.02, 1.0, .97]), c32([.80, .83, .88])


def rot(yaw, pitch):
    """+yaw: the nose goes to image right, +pitch: the nose goes down (degrees)"""
    a, b = np.radians([yaw, pitch])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return ry @ rx


class Mask:
    def __init__(self, key, dens=1.0):
        self.key, self.m = key, MASKS[key]
        m = self.m
        if m['style'] == 'plush':
            return self.init_plush(dens)
        self.tex, self.gloss, relief = pt.paint(m)
        self.P, self.N, self.Fc, self.uv = g.shell(relief)
        self.H, self.HN, tone = g.wig(m, dens)
        self.ties = g.ties(m)
        ns, self.np = self.H.shape[:2]
        rs = np.random.RandomState(1)
        a, b = lin(m['hair'][0]), lin(m['hair'][1])
        k = np.clip(.5 + .30 * tone + rs.normal(0, .17, ns), 0, 1.15)[:, None]
        self.alb = c32(np.clip((a * (1 - k) + b * k) * (1 + rs.normal(0, .06, ns))[:, None], .004, .95))
        # scalp under the wig is hair coloured
        x, y, z = self.P.T
        front = np.clip((z - 1.5) / 3.0, 0, 1)
        line = np.clip((y - (8.6 - .05 * x * x)) / 1.0, 0, 1)
        self.cap = c32(np.maximum(1 - front, line) * (y > -8.8))
        self.capc = c32(a * .62)
        # light blockers
        h = .3
        lo = np.minimum(self.H.reshape(-1, 3).min(0), [-13, -12, -14]) - 1
        hi = np.maximum(self.H.reshape(-1, 3).max(0), [13, 17, 13]) + 1
        n = np.ceil((hi - lo) / h).astype(int) + 1
        self.G = Grid(*map(int, n), *map(float, lo), h)
        self.hair = np.zeros((n[2], n[1], n[0]), np.float32)
        L.vox(c32(self.H), ns, self.np, 1.0, self.hair, self.G)
        self.hair /= h ** 3
        self.hair = cv2.GaussianBlur(self.hair.reshape(n[2] * n[1], n[0]), (3, 1), 0).reshape(n[2], n[1], n[0]).copy()
        zz, yy, xx = np.meshgrid(*(lo[i] + h * np.arange(n[i]) for i in (2, 1, 0)), indexing='ij')
        self.solid = c32(g.inside(xx, yy, zz + .35))
        self.kh = .024 * 38000 / ns
        # soft light from all around, once per mask
        self.domeH = self.dome(self.H[:, ::3].reshape(-1, 3), self.HN[:, ::3].reshape(-1, 3), .45, wrap=.45).reshape(ns, -1)
        t3, t = np.arange(self.np)[::3], np.arange(self.np)
        i = np.clip(np.searchsorted(t3, t, 'right') - 1, 0, len(t3) - 2); fr = np.clip((t - t3[i]) / 3, 0, 1)
        self.domeH = c32(self.domeH[:, i] * (1 - fr) + self.domeH[:, i + 1] * fr)
        self.grid = (900, 850)
        self.domeS = self.coarse(lambda P, N: self.dome(P, N, .55, wrap=.15))

    def init_plush(self, dens):
        (self.P, self.N, self.Fc, self.under), self.H, self.HN, self.alb, self.parts, self.thread, (lo, h, d) = g.plush(self.m, dens)
        ns, self.np = self.H.shape[:2]
        self.ties = None
        n = d.shape
        self.G = Grid(*n, *map(float, lo), h)
        self.hair = np.zeros(n[::-1], np.float32)
        L.vox(c32(self.H), ns, self.np, 1.0, self.hair, self.G)
        self.hair /= h ** 3
        self.solid = c32(np.clip(-d.transpose(2, 1, 0) / h - .5, 0, 1))
        self.kh = .0065 * 170000 / ns
        self.domeH = self.dome(self.H[:, ::3].reshape(-1, 3), self.HN[:, ::3].reshape(-1, 3), .35, wrap=.45).reshape(ns, -1)
        t = np.arange(self.np) / 3
        i = np.minimum(t.astype(int), 1); fr = t - i
        self.domeH = c32(self.domeH[:, i] * (1 - fr) + self.domeH[:, i + 1] * fr)

    def coarse(self, fn, step=3):
        """evaluate on every 3rd shell vertex and interpolate"""
        r, c = self.grid
        P, N = (a.reshape(r, c, 3)[::step, ::step] for a in (self.P, self.N))
        v = fn(P.reshape(-1, 3), N.reshape(-1, 3)).reshape(P.shape[0], P.shape[1], -1).astype(np.float32)
        yy, xx = np.meshgrid(np.arange(r) / step, np.arange(c) / step, indexing='ij')
        v = cv2.GaussianBlur(np.concatenate([v[:, -9:], v, v[:, :9]], 1), (0, 0), 1.7).reshape(P.shape[0], P.shape[1] + 18, -1)[:, 9:-9]
        v = np.concatenate([v, v[:, :1]], 1)
        o = np.stack([cv2.remap(v[..., i], c32(xx), c32(np.minimum(yy, v.shape[0] - 1)), cv2.INTER_LINEAR) for i in range(v.shape[2])], -1)
        return c32(o.reshape(r * c, -1))

    def see(self, P, D, start):
        out = np.empty((len(P), len(D)), np.float32)
        L.march(c32(P), len(P), D, len(D), self.hair, self.solid, self.G, start, .32, 1.10, 22, self.kh, 1.6, out)
        return out

    def dome(self, P, N, start, wrap):
        v = self.see(P, SKY, start)
        w = np.clip((N @ SKY.T + wrap) / (1 + wrap), 0, None) * (.55 + .45 * SKY[:, 1] + .15)
        return c32((v * w).sum(1) / (np.clip(SKY[:, 1] + wrap, 0, None) / (1 + wrap) * (.7 + .45 * SKY[:, 1])).sum())

    def draw_doll(self, R, KM, tr, scr, B):
        vis = self.coarse(lambda P, N: self.see(P, KM, .5))
        N = c32(self.N @ R.T); P = tr(self.P)
        nl = N @ KEY.T
        e = lambda w, p: (np.clip((nl + w) / (1 + w), 0, None) * vis ** p).mean(1)
        irr = np.stack([e(.34, .82), e(.17, 1.0), e(.12, 1.06)], 1) * KEYC * .92
        irr += self.domeS * SKYC * np.array([.62, .60, .60]) * [1.0, .985, .97] + .035
        dark = np.clip(1 - irr[:, 1:2] / .95, 0, 1)            # shaded skin turns warmer, not grey
        irr *= 1 + dark * [.20, -.02, -.07]
        V = np.array([0, 0, 1.0])
        hv = KEY + V; hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        nh = np.clip(N @ hv.T, 0, 1)
        spec = lambda a: ((a * a / (np.pi * ((nh * nh) * (a * a - 1) + 1) ** 2)) * vis).mean(1) * .045
        fres = (1 - np.clip(N[:, 2], 0, 1)) ** 4
        sk = spec(.30) * .55 + fres * self.domeS[:, 0] * .10
        ey = spec(.115) * .85 + self.domeS[:, 0] * .035 + fres * .2 * self.domeS[:, 0]
        A = c32(np.column_stack([irr, sk, ey, self.uv, self.cap]))
        L.raster_mesh(scr(P), A, self.Fc, len(self.Fc), self.tex, self.gloss, pt.TW, pt.TH, self.capc, B)
        if self.ties:
            p, n, fc = self.ties
            q, nn = tr(p), n @ R.T
            vt = self.see(p + n * .3, KM, .3)
            d = (np.clip((nn @ KEY.T + .3) / 1.3, 0, None) * vt).mean(1)[:, None] * KEYC + self.dome(p + n * .3, n, .3, .3)[:, None] * SKYC * .7
            fold = .8 + .2 * np.sin(np.arange(len(p)) // 40 % 160 / 160 * 2 * np.pi * 13)[:, None]
            uv = np.zeros((len(p), 2))
            L.raster_mesh(scr(q), c32(np.column_stack([d * fold, np.zeros((len(p), 2)), uv, np.ones(len(p))])), fc, len(fc), self.tex, self.gloss, pt.TW, pt.TH, c32(lin(self.m.get('tie', '#e8604c'))), B)

    def draw_plush(self, R, KM, tr, scr, B):
        blank, gl = np.zeros((4, 4, 3), np.float32), np.ones((4, 4), np.float32)
        z = lambda n, k: np.zeros((n, k), np.float32)
        L.raster_mesh(scr(tr(self.P)), c32(np.column_stack([self.under * .42, z(len(self.P), 4), np.ones(len(self.P))])), self.Fc, len(self.Fc), blank, gl, 4, 4, c32([1, 1, 1]), B)
        V = np.array([0, 0, 1.0])
        hv = KEY + V; hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        for p, n, fc, col in self.parts:
            q, nn = tr(p), n @ R.T
            d = np.clip(nn @ KEY.T, 0, None).mean(1)[:, None] * KEYC + (.55 + .35 * nn[:, 1:2]) * SKYC
            nh = np.clip(nn @ hv.T, 0, 1)
            sp = (.0169 / (np.pi * ((nh * nh) * (.0169 - 1) + 1) ** 2)).mean(1) * .05 + (1 - np.clip(nn[:, 2], 0, 1)) ** 4 * .22 + .012
            bright = col[0] > 1
            A = np.column_stack([np.where(bright, 1, d), sp * (not bright), sp * (not bright), z(len(p), 2), np.full(len(p), 0. if not bright else 1.)])
            L.raster_mesh(scr(q), c32(A), fc, len(fc), blank + (0 if bright else col), gl, 4, 4, c32(np.minimum(col, 1)), B)
        q = tr(self.thread)
        L.raster_strands(scr(q), len(q), q.shape[1], c32(np.full(q.shape, 1.) * [.07, .035, .025]), c32(np.full(q.shape[:2], .15) * self.k), B)

    def view(self, yaw, pitch, ppc, box, ss=3, neck=True):
        """box: (left, right, top, bottom) in cm; returns RGBA and the wearer's points in pixels"""
        R = rot(yaw, pitch)
        W, H = int(round((box[1] - box[0]) * ppc)), int(round((box[2] - box[3]) * ppc))
        z = np.full((H * ss, W * ss), -1e9, np.float32)
        rgb = np.zeros((H * ss, W * ss, 3), np.uint16)
        idb = np.zeros((H * ss, W * ss), np.uint8)
        B = Buf(W * ss, H * ss, z.ctypes.data, rgb.ctypes.data, idb.ctypes.data)
        tr = lambda p: (np.asarray(p, float) - g.PIVOT) @ R.T + g.PIVOT

        def scr(p, k=ss):
            s = CAM / (CAM - p[..., 2])
            return c32(np.stack([(p[..., 0] * s - box[0]) * ppc * k, (box[2] - p[..., 1] * s) * ppc * k, p[..., 2]], -1))

        self.k = ppc * ss
        KM = c32(KEY @ R)                                     # key light seen from the turned head
        (self.draw_plush if self.m['style'] == 'plush' else self.draw_doll)(R, KM, tr, scr, B)
        # wig
        ns = len(self.H)
        P = c32(tr(self.H)); N = c32(self.HN @ R.T)
        vk = self.see(self.H[:, ::2].reshape(-1, 3), KM, .38).reshape(ns, -1, len(KM))
        t = np.arange(self.np) / 2; i = np.minimum(t.astype(int), vk.shape[1] - 1); j = np.minimum(i + 1, vk.shape[1] - 1); fr = (t - i)[None, :, None]
        vk = c32(vk[:, i] * (1 - fr) + vk[:, j] * fr)
        C = np.empty_like(P)
        sp = c32(self.m.get('spec', (.16, 110, -.07, .52, 26, .11)))
        L.shade_hair(P, N, ns, self.np, self.alb, vk, KEY, len(KEY), self.domeH, c32(KEYC * 1.02), c32(SKYC * 1.02), sp, C)
        u = np.linspace(0, 1, self.np)
        fur = self.m['style'] == 'plush'
        C *= c32((.62 + .46 * u ** .7) if fur else .62 + .38 * np.clip(u / .22, 0, 1))[None, :, None]
        rad = (.021 * (1 - .78 * u ** 2)) if fur else .0135 * np.clip((1 - u) / .12, .35, 1)
        rad = c32(np.broadcast_to(rad[None], (ns, self.np)) * ppc * ss)
        L.raster_strands(scr(P), ns, self.np, C, rad, B)
        # the wearer's neck: hides the hair behind it and carries the mask's shadow
        p, n, fc = g.body()
        q = (p - g.PIVOT) @ R + g.PIVOT
        s = (self.see(q + (n @ R) * .4, c32(WIDE @ R), .4) * np.clip(n @ WIDE.T, .15, None)).sum(1) / np.clip(n @ WIDE.T, .15, None).sum(1)
        a2 = self.see(q + (n @ R) * .4, c32(SKY @ R), .4).mean(1)
        sh = np.clip(.62 * (1 - .65 * s - .35 * a2), 0, .58)
        fade = np.clip((p[:, 1] + 16.2) / 7.5, 0, 1)              # gone before the picture ends, soft towards the sides
        sh = sh * fade * fade * (3 - 2 * fade) * np.clip(n[:, 2], 0, 1) ** 1.6
        z0 = np.where(p[:, 1] > -7, p[:, 2] - 4 * (p[:, 1] + 7), p[:, 2])
        if neck:
            L.raster_holdout(scr(np.column_stack([p[:, :2], z0])), c32(sh), fc, len(fc), B)
        out = np.empty((H, W, 4), np.uint8)
        L.resolve(B, ss, out)
        return out, scr(tr(g.WEARER), 1)[:, :2]


BOX = {'bob': (-24, 24, 21, -20), 'long': (-25, 25, 21, -35), 'tails': (-27, 27, 21, -30), 'plush': (-25, 25, 30, -20)}   # roomy: build.py trims

