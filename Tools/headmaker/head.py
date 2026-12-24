"""a generated 3D head turned to the pictures the app needs
  python3 head.py name peek            the file as it came, from four sides and from above
  python3 head.py name find            where the eyes, nose tip and chin are -> work/name_fit.json (the head then stands as a mask does:
                                       eye line at 0, chin at -10 cm, nose tip 10 cm in front)
  python3 head.py name turns [y,p ..]  a few turns side by side, to look at
  python3 head.py name all             every turn, small, on one sheet
  python3 head.py name build id 이름    every turn the app needs, to ../../Masks/<id> (ORDER, COLOR and WORN set the rest of mask.json)
needs work/name.npz + work/name_tex.png from load.py; uses work/name_keep.npy (cut.py) and work/name_tex2.png (paint.py) when they are there"""
import json
import os, sys
TOOL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TOOL, '..', 'maskmaker'))
HERE = os.environ.get('HEADWORK', os.path.join(TOOL, 'work'))           # not in git: the 3D file as arrays, and what is worked out from them
os.makedirs(HERE, exist_ok=True)
import numpy as np, cv2
from PIL import Image
import maskmaker as mm, geometry as g
import tones
L = mm.L
L.raster_picture.argtypes = L.raster_mesh.argtypes
c32 = mm.c32
E = lambda k, v: float(os.environ.get(k, v))
name, what = sys.argv[1], sys.argv[2]

d = np.load(f'{HERE}/{name}.npz')
V0, F, UV = d['V'].astype(np.float64), np.ascontiguousarray(d['F'], np.int32), d['UV']
TEXF = f'{HERE}/{name}_tex2.png' if os.path.exists(f'{HERE}/{name}_tex2.png') and not os.environ.get('PLAIN') else f'{HERE}/{name}_tex.png'
img = np.asarray(Image.open(TEXF).convert('RGB'), np.float32) / 255
TH, TW = img.shape[:2]
lin = np.where(img <= .04045, img / 12.92, ((img + .055) / 1.055) ** 2.4)
tex = c32(np.where(lin > .7, .7 - .3 * np.log(1 - np.minimum((lin - .7) / .3, .96)), lin))     # undoes the renderer's own soft clip: the picture keeps its colours
al = np.ones((TH, TW), np.float32)
U = np.column_stack([UV[:, 0] * (TW - 1), (1 - UV[:, 1]) * (TH - 1)])                           # picture pixels; the file counts v from the bottom
vc = img[np.clip(U[:, 1].round().astype(int), 0, TH - 1), np.clip(U[:, 0].round().astype(int), 0, TW - 1)]   # each point's own colour
skin, iris = tones.skin_of(vc), tones.iris_of(vc)

fitf = f'{HERE}/{name}_fit.json'
fit = json.load(open(fitf)) if os.path.exists(fitf) else None
FLIP = np.diag([E('FX', 1), 1, E('FZ', 1)])                                                    # set FZ=-1 FX=-1 if the file faces away
if fit:
    V = (V0 @ np.array(fit['turn']).T - fit['origin']) * fit['scale']
else:
    V = V0 @ FLIP.T
    V = (V - (V.min(0) + V.max(0)) / 2) * (56 / np.ptp(V[:, 1]))                               # roughly head-sized, in cm


def attrs(n):
    return c32(np.column_stack([np.ones((n, 3)), np.zeros((n, 2)), U, np.zeros(n)]))


A = attrs(len(V))
# The inside of the hair round the neck lies in the head's own shadow: behind the jaw, below it, between the locks.
ramp = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
A[:, :3] *= (1 - E('INNER', .62) * ramp((-.5 - V[:, 2]) / 3.5) * ramp((-7.5 - V[:, 1]) / 2.5) * ramp((13.5 - np.abs(V[:, 0])) / 3))[:, None]
keepf = f'{HERE}/{name}_keep.npy'
if os.path.exists(keepf) and not os.environ.get('WHOLE'):
    F = np.ascontiguousarray(F[np.load(keepf)])                 # without the wearer's own neck and chest (cut.py)
A_in = A.copy(); A_in[:, :3] *= E('INSIDE', .42)               # the inside of the hair, where the cut lets one look in, is in shadow
# which way round a triangle that faces the camera runs: asked of the ones at the tip of the nose
k0 = np.argmax(V[:, 2] - 1e3 * (np.abs(V[:, 0]) > 1) - 1e3 * (np.abs(V[:, 1] + 3) > 3))
f0 = F[(F == k0).any(1)]
FRONT = np.sign(np.median(np.cross(V[f0[:, 1]] - V[f0[:, 0]], V[f0[:, 2]] - V[f0[:, 0]])[:, 2])) * -1     # screen y runs down
BOX = (-30, 30, 27, -42)
CAM = mm.CAM
def post():
    """the wearer's own neck, a little slimmer than most people's. It shows through a hole that begins well below the mask's
    chin: a real chin often sits lower than the mask's (a face seen from below, a long chin), and what the mask does not
    hide of it would hang out under the mask. From its chin down to the hole the mask shows its own inside, in shadow."""
    ys = np.linspace(-E('NECKHOLE', 13.5), -46, 100)
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    p = np.stack([np.broadcast_to(4.7 * np.cos(a), (len(ys), len(a))), np.repeat(ys[:, None], len(a), 1), np.broadcast_to(-5.2 + 5.1 * np.sin(a), (len(ys), len(a)))], -1)
    i = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    b, c, d = np.roll(i, -1, 1)[:-1], i[1:], np.roll(i, -1, 1)[1:]
    f = np.concatenate([np.stack([i[:-1], b, d], -1).reshape(-1, 3), np.stack([i[:-1], d, c], -1).reshape(-1, 3)])
    return c32(p.reshape(-1, 3)), np.ascontiguousarray(f, np.int32)


NECK = post()


def torso():
    """the front of the wearer's shoulders and chest, a little lower and slimmer than most people's: hair behind it is hidden,
    the locks that hang in front of it stay"""
    xs = np.arange(-21, 21.01, .5)
    t = np.linspace(0, 1, 70)
    top = -E('SHOULDER', 15.5) - 4.0 * (np.clip(np.abs(xs) - 4.7, 0, None) / 14.3) ** 1.2
    y = top[None] + (-46 - top[None]) * t[:, None]
    z = np.minimum(-1.0 + .30 * (-15.5 - y), 5.5) - .010 * xs[None] ** 2 + E('CHEST', 0)
    p = np.stack([np.broadcast_to(xs, y.shape), y, z], -1)
    i = np.arange(y.size).reshape(y.shape)
    f = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
    return c32(p.reshape(-1, 3)), np.ascontiguousarray(f, np.int32)


TORSO = torso()


def view(yaw, pitch, ppc, ss=3, neck=True, P=None, faces=None):
    P = V if P is None else P
    faces = F if faces is None else faces
    R = mm.rot(yaw, pitch)
    Wd, Ht = int(round((BOX[1] - BOX[0]) * ppc)), int(round((BOX[2] - BOX[3]) * ppc))
    z = np.full((Ht * ss, Wd * ss), -1e9, np.float32); rgb = np.zeros((Ht * ss, Wd * ss, 3), np.uint16); idb = np.zeros((Ht * ss, Wd * ss), np.uint8)
    B = mm.Buf(Wd * ss, Ht * ss, z.ctypes.data, rgb.ctypes.data, idb.ctypes.data)
    tr = lambda p: (np.asarray(p, float) - g.PIVOT) @ R.T + g.PIVOT

    def hang(p):
        t = np.clip((E('HANG0', -10) - p[:, 1]) / E('HANGLEN', 14), 0, 1); t = t * t * (3 - 2 * t)
        a, b = np.radians(yaw) * (1 - E('HANGYAW', .45) * t), np.radians(pitch) * (1 - E('HANGPITCH', .85) * t)
        q = p - g.PIVOT
        y1, z1 = q[:, 1] * np.cos(b) - q[:, 2] * np.sin(b), q[:, 1] * np.sin(b) + q[:, 2] * np.cos(b)
        return np.stack([q[:, 0] * np.cos(a) + z1 * np.sin(a), y1, -q[:, 0] * np.sin(a) + z1 * np.cos(a)], -1) + g.PIVOT

    def scr(p, k=ss):
        s = CAM / (CAM - p[..., 2])
        return c32(np.stack([(p[..., 0] * s - BOX[0]) * ppc * k, (BOX[2] - p[..., 1] * s) * ppc * k, p[..., 2]], -1))
    Sx = scr(hang(P))
    a, b, c = Sx[faces[:, 0]], Sx[faces[:, 1]], Sx[faces[:, 2]]
    out_ = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) * FRONT > 0
    fo, fi = np.ascontiguousarray(faces[out_]), np.ascontiguousarray(faces[~out_])
    L.raster_picture(Sx, A, fo, len(fo), tex, al, TW, TH, c32([1, 1, 1]), B)
    L.raster_picture(Sx, A_in, fi, len(fi), tex, al, TW, TH, c32([1, 1, 1]), B)
    if neck:                                                    # the wearer's own neck stays where it is and hides the hair behind it
        p, fc = NECK
        L.raster_holdout(scr(p), c32(np.zeros(len(p))), fc, len(fc), B)
        if E('TORSO', 1):
            L.raster_holdout(scr(TORSO[0]), c32(np.zeros(len(TORSO[0]))), TORSO[1], len(TORSO[1]), B)
    out = np.empty((Ht, Wd, 4), np.uint8)
    L.resolve(B, ss, out)
    if neck and E('TORSO', 1) and E('FEATHER', 1.8) > 0:
        s0 = CAM / (CAM + 2.0)
        xm = (((np.arange(Wd * ss) + .5) / (ppc * ss)) + BOX[0]) / s0
        ym = (BOX[2] - (np.arange(Ht * ss) + .5) / (ppc * ss)) / s0
        line = -E('SHOULDER', 15.5) - 4.0 * (np.clip(np.abs(xm) - 4.7, 0, None) / 14.3) ** 1.2
        t = np.clip((ym[:, None] - line[None]) / E('FEATHER', 1.8), 0, 1)
        plane = np.minimum(-1.0 + .30 * (-15.5 - ym[:, None]), 5.5) - .010 * xm[None] ** 2 + E('CHEST', 0)
        behind = (idb == 1) & (z < plane - .3) & (np.abs(xm)[None] > 4.2)
        fac = np.where(behind, t * t * (3 - 2 * t), 1.0).astype(np.float32)
        hit = (idb == 1).astype(np.float32)
        blk = lambda v: v.reshape(Ht, ss, Wd, ss).sum((1, 3))
        shade = blk((idb == 2) * (rgb[..., 0] / 32768.0))        # the shadow on the neck is not hair: it stays as drawn
        out[..., 3] = (np.clip((blk(fac * hit) + shade) / (ss * ss), 0, 1) * 255 + .5).astype(np.uint8)
    if neck and E('NECKSHADE', .6) > 0:
        # The head's shadow on the neck and the collar: deep right under the mask's lower edge, gone a hand lower, and
        # soft all round. It is laid over whatever shows there, by how far below the mask a place is (not by the shape
        # of a neck: every wearer's is different, and a shadow with a neck's outline drawn into it looks like a plate).
        a = out[..., 3].astype(np.float32) / 255
        r = max(1, int(round(.35 * ppc)))
        bulk = cv2.dilate(cv2.erode((a > .5).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)), np.ones((2 * r + 1, 2 * r + 1), np.uint8))   # not single strands
        below = np.empty((Ht, Wd), np.float32); run = np.full(Wd, 1e3, np.float32)
        for y in range(Ht):
            run = np.where(bulk[y] > 0, 0, run + 1 / ppc); below[y] = run
        soft = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
        deep = E('NECKSHADE', .6) * (1 - soft(below / E('SHADELEN', 4.5)))
        if E('JAWDEEP', 0) > 0:
            # A head with a bare neck: right under its jaw the shadow is whole, then thins out. A real jaw is wider and
            # often lower than a drawn one, and it would show beside the mask's chin; a mask's shell hides it the same way.
            # (Only as wide as the wearer's own chin and neck are left standing, SHADEWIDE: beside them is the room.)
            deep = np.maximum(deep, 1 - soft((below - E('JAWDEEP', 0)) / E('JAWFADE', 2.3)))
        deep = cv2.GaussianBlur(deep * (below < 1e3), (0, 0), .45 * ppc)
        xm, ym = (np.arange(Wd) + .5) / ppc + BOX[0], BOX[2] - (np.arange(Ht) + .5) / ppc
        zone = soft((E('SHADEWIDE', 9.0) - np.abs(xm)) / E('SHADEEDGE', 3.5))[None] * soft((E('SHADETOP', -10.5) - ym) / 2)[:, None] * soft((ym + 23.5) / 4)[:, None]
        sh = deep * zone * (1 - a)
        na = a + sh
        tone = np.array([float(v) for v in os.environ.get('SHADECOL', '0,0,0').split(',')], np.float32)
        out[..., :3] = ((out[..., :3] * a[..., None] + tone * sh[..., None]) / np.maximum(na, 1e-6)[..., None] + .5).astype(np.uint8)
        out[..., 3] = (np.clip(na, 0, 1) * 255 + .5).astype(np.uint8)
    # a lock whose upper part is hidden behind the shoulders must not hang in the air: only what is joined to the head stays
    n_, lab, st, _ = cv2.connectedComponentsWithStats((out[..., 3] > 12).astype(np.uint8), 8)
    if n_ > 2:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n_):
            if st[i, cv2.CC_STAT_AREA] < E('ISLAND', .25) * big:
                out[..., 3][lab == i] = 0
    return out, scr(tr(g.WEARER), 1)[:, :2]


def on_blue(im, pad=8):
    a = im[..., 3:].astype(np.float32) / 255
    o = (im[..., :3] * a + np.array([120, 150, 190]) * (1 - a)).astype(np.uint8)
    ys_, xs_ = np.where(im[..., 3] > 2)
    return o[max(0, ys_.min() - pad):ys_.max() + pad, max(0, xs_.min() - pad):xs_.max() + pad]


def row(outs, path):
    hh = max(o.shape[0] for o in outs)
    outs = [cv2.copyMakeBorder(o, 0, hh - o.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(120, 150, 190)) for o in outs]
    cv2.imwrite(path, np.hstack(outs)[..., ::-1], [1, 92]); print(path, np.hstack(outs).shape)


if what == 'peek':
    print('points', len(V), 'triangles', len(F), 'picture', (TW, TH), 'skin points', int(skin.sum()), 'violet points', int(iris.sum()))
    row([on_blue(view(y, 0, 14, neck=False)[0]) for y in (0, 90, 180, -90)] + [on_blue(view(0, 60, 14, neck=False)[0])], f'{HERE}/{name}_peek.jpg')
elif what == 'find':
    # eyes: the two clumps of violet points; x between them is the middle of the face
    P = V0 @ FLIP.T
    ip = P[iris]
    front = ip[:, 2] > np.percentile(ip[:, 2], 30)                # the violet that faces forward (not a stray fleck at the back)
    ip = ip[front]
    x0 = np.median(ip[:, 0])
    for _ in range(3):
        l, r = ip[ip[:, 0] < x0], ip[ip[:, 0] >= x0]
        x0 = (np.median(l[:, 0]) + np.median(r[:, 0])) / 2
    eye_y = (np.median(l[:, 1]) + np.median(r[:, 1])) / 2
    eye_x = (np.median(r[:, 0]) - np.median(l[:, 0])) / 2
    # the middle strip of skin, seen from the side: its front edge from the eyes down
    hw = .12 * eye_x
    strip = skin & (np.abs(P[:, 0] - x0) < hw) & (P[:, 2] > np.median(ip[:, 2]) - 3 * eye_x)
    sp = P[strip]
    ys = np.linspace(eye_y, eye_y - 6 * eye_x, 240)
    zf = np.array([sp[np.abs(sp[:, 1] - y) < (ys[0] - ys[1])][:, 2].max() if (np.abs(sp[:, 1] - y) < (ys[0] - ys[1])).any() else np.nan for y in ys])
    k_nose = int(np.nanargmax(zf)); nose_z, nose_y = zf[k_nose], ys[k_nose]
    # the chin: going down from the nose, the last place the front edge is still out in front before it falls back to the neck
    below = np.arange(len(ys)) > k_nose
    drop = np.where(below & (np.nan_to_num(zf, nan=-1e9) < nose_z - E('CHINBACK', 1.1) * eye_x))[0]
    k_chin = int(drop[0]) if len(drop) else len(ys) - 1
    chin_y, chin_z = ys[k_chin], np.nanmax(zf[max(k_nose, k_chin - 25):k_chin])
    scale = 10.0 / (eye_y - chin_y)
    print('eyes: half distance %.4f  y %.4f  middle x %.4f' % (eye_x, eye_y, x0))
    print('nose tip: y %.4f z %.4f   chin: y %.4f (front z %.4f)   scale %.3f cm per unit' % (nose_y, nose_z, chin_y, chin_z, scale))
    print('in cm: eye half distance %.2f, nose tip %.2f below the eyes, head %.1f wide %.1f tall %.1f deep' % (eye_x * scale, (eye_y - nose_y) * scale, *(np.ptp(P, 0) * scale)))
    json.dump(dict(turn=FLIP.tolist(), origin=[float(x0), float(eye_y), float(nose_z - E('NOSEZ', 10.0) / scale)], scale=float(scale)), open(fitf, 'w'))
    np.save(f'{HERE}/{name}_profile.npy', np.column_stack([ys, zf]))
elif what == 'turns':
    turns = [tuple(map(int, t.split(','))) for t in sys.argv[3:]] or [(0, 0), (18, 0), (30, 0), (44, 0), (60, 0), (-30, 11), (0, 24), (0, -24)]
    row([on_blue(view(y, p, 20, neck=bool(E('NECK', 1)))[0]) for y, p in turns], f'{HERE}/{name}_turns.jpg')
elif what == 'all':
    rows_ = []
    for pitch in (-24, -11, 0, 11, 24):
        cells = []
        for yaw in (-60, -44, -30, -18, -8, 0, 8, 18, 30, 44, 60):
            im = view(yaw, pitch, 9)[0]
            a = im[..., 3:].astype(np.float32) / 255
            cells.append((im[..., :3] * a + np.array([120, 150, 190]) * (1 - a)).astype(np.uint8))
        rows_.append(np.hstack(cells))
    cv2.imwrite(f'{HERE}/{name}_all.jpg', np.vstack(rows_)[..., ::-1], [1, 88]); print(np.vstack(rows_).shape)
elif what == 'build':
    mid, label = sys.argv[3], sys.argv[4]
    YAW, PITCH = (-60, -44, -30, -18, -8, 0, 8, 18, 30, 44, 60), (-24, -11, 0, 11, 24)
    folder = os.path.join(os.environ.get('MASKS', os.path.join(TOOL, '..', '..', 'Masks')), mid); os.makedirs(folder, exist_ok=True); views = []
    for yaw in YAW:
        for pitch in PITCH:
            im, pts = view(yaw, pitch, 38)
            a = im[..., 3] > 2
            x0, x1 = np.where(a.any(0))[0][[0, -1]]; y0, y1 = np.where(a.any(1))[0][[0, -1]]
            im = im[y0:y1 + 1, x0:x1 + 1]
            Image.fromarray(im).save(f'{folder}/{yaw}_{pitch}.webp', quality=84, method=5, alpha_quality=92)
            if yaw == 0 and pitch == 0:                     # face-on picture for the picker, as build.py makes it
                s_ = min(im.shape[:2]); left = (im.shape[1] - s_) // 2
                Image.fromarray(im[:s_, left:left + s_]).resize((320, 320), Image.LANCZOS).save(f'{folder}/thumb.webp', quality=88)
                # the mask's skin colour, for the wearer's own neck to be shown in: measured low on the face, left and
                # right just above the chin line, because that is where the neck meets it (the cheeks are a little lighter)
                q = np.array(pts) - [x0, y0]; size_ = np.hypot(*(q[4] - (q[0] + q[1]) / 2)); r_ = max(1, int(.04 * size_))
                spots = [im[int(q[4][1] - .08 * size_) - r_:int(q[4][1] - .08 * size_) + r_ + 1, int(q[4][0] + s_ * .10 * size_) - r_:int(q[4][0] + s_ * .10 * size_) + r_ + 1] for s_ in (-1, 1)]
                spots = np.concatenate([b[b[..., 3] == 255][:, :3] for b in spots])
                skin_tone = '#%02X%02X%02X' % tuple(int(round(v)) for v in np.median(spots, 0))
            views.append(dict(file=f'{yaw}_{pitch}.webp', yaw=yaw, pitch=pitch, size=[im.shape[1], im.shape[0]], points=[[round(float(x - x0), 1), round(float(y - y0), 1)] for x, y in pts]))
    json.dump(dict(id=mid, order=int(E('ORDER', 9)), name=label, color=os.environ.get('COLOR', '#c8673f'), skin=skin_tone, wornSize=E('WORN', 1), views=views), open(f'{folder}/mask.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    print('built', len(views), 'views')
