"""the drawn front view laid back onto the face of the generated 3D head: the head's own paint is smeared around the eyes and under the fringe
  python3 paint.py name drawing.png  ->  work/name_tex2.png (and work/name_paint.jpg to check by eye)
needs work/name.npz, work/name_tex.png, work/name_fit.json; the drawing is the square front view the 3D file was made from"""
import json
import os, sys
TOOL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TOOL, '..', 'maskmaker'))
HERE = os.environ.get('HEADWORK', os.path.join(TOOL, 'work'))           # not in git: the 3D file as arrays, and what is worked out from them
os.makedirs(HERE, exist_ok=True)
import numpy as np, cv2
from PIL import Image
import maskmaker as mm
L = mm.L
L.raster_picture.argtypes = L.raster_mesh.argtypes
c32 = mm.c32
E = lambda k, v: float(os.environ.get(k, v))
name, drawing = sys.argv[1], sys.argv[2]
d = np.load(f'{HERE}/{name}.npz'); fit = json.load(open(f'{HERE}/{name}_fit.json'))
V = (d['V'].astype(np.float64) @ np.array(fit['turn']).T - fit['origin']) * fit['scale']
F, UV = np.ascontiguousarray(d['F'], np.int32), d['UV']
tex8 = np.asarray(Image.open(f'{HERE}/{name}_tex.png').convert('RGB'))
TH, TW = tex8.shape[:2]
U = np.column_stack([UV[:, 0] * (TW - 1), (1 - UV[:, 1]) * (TH - 1)])
D8 = np.asarray(Image.open(drawing).convert('RGB'))
DH, DW = D8.shape[:2]
skin_of = lambda f: (f[..., 0] > .72) & (f[..., 1] > .58) & (f[..., 2] > .46) & (f[..., 0] - f[..., 2] < .42) & ~(f.min(-1) > .955)


def marks(im):
    """eye centres (left, right as seen) and the chin line of a face-on picture"""
    f = im.astype(np.float32) / 255; r, g, b = f[..., 0], f[..., 1], f[..., 2]
    iris = ((b > g + .12) & (r > g + .02) & (b > .3)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(iris, 8)
    two = sorted(tuple(cen[i]) for i in np.argsort(-st[1:, cv2.CC_STAT_AREA])[:2] + 1)
    cx = (two[0][0] + two[1][0]) / 2; ey = (two[0][1] + two[1][1]) / 2
    col = skin_of(f)[:, int(cx) - 6:int(cx) + 7].mean(1) > .5
    ys = np.where(col & (np.arange(len(col)) > ey))[0]
    gaps = np.where(np.diff(ys) > 3)[0]
    return two, float(ys[gaps[0]] if len(gaps) else ys[-1])    # the first break in the skin below the eyes is the chin line


def buf(w, h):
    z = np.full((h, w), -1e9, np.float32); rgb = np.zeros((h, w, 3), np.uint16); idb = np.zeros((h, w), np.uint8)
    return mm.Buf(w, h, z.ctypes.data, rgb.ctypes.data, idb.ctypes.data), z, rgb, idb


def fill(val, w):
    """spreads what is known (w > 0) into what is not, smoothly (push and pull through smaller and smaller copies)"""
    if w.min() > 0 or min(w.shape) < 4:
        return val
    h2, w2 = (w.shape[0] + 1) // 2, (w.shape[1] + 1) // 2
    ws = cv2.resize(w, (w2, h2), interpolation=cv2.INTER_AREA)
    vs = cv2.resize(val * (w[..., None] if val.ndim == 3 else w), (w2, h2), interpolation=cv2.INTER_AREA)
    vs = vs / np.maximum(ws[..., None] if val.ndim == 3 else ws, 1e-6)
    up = cv2.resize(fill(vs, (ws > 1e-6).astype(np.float32)), (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
    k = (w[..., None] if val.ndim == 3 else w) > 0
    return np.where(k, val, up)


white, one = np.ones((4, 4, 3), np.float32), np.ones((4, 4), np.float32)
plain = lambda col: c32(np.column_stack([col, np.zeros((len(col), 2)), np.ones((len(col), 2)), np.zeros(len(col))]))
lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
T = c32(lin(tex8.astype(np.float32) / 255))

# 1. the head face-on, flat (no perspective), at the drawing's size, moved and stretched until eyes and chin agree
(dl, dr), dchin = marks(D8)


def face_on(kx, ky, cx, cy):
    B, z, rgb, idb = buf(DW, DH)
    S = c32(np.column_stack([cx + V[:, 0] * kx, cy - V[:, 1] * ky, V[:, 2]]))
    A = c32(np.column_stack([np.ones((len(V), 3)), np.zeros((len(V), 2)), U, np.zeros(len(V))]))
    L.raster_picture(S, A, F, len(F), T, np.ones((TH, TW), np.float32), TW, TH, c32([1, 1, 1]), B)
    im = rgb.astype(np.float32) / 32768
    im = np.where(im <= .0031308, im * 12.92, 1.055 * np.clip(im, 0, None) ** (1 / 2.4) - .055)
    hit = idb > 0
    return np.where(hit[..., None], (np.clip(im, 0, 1) * 255).astype(np.uint8), 255).astype(np.uint8), z, hit


# the head's own eyes: the two clumps of violet on its surface (it already stands with the eye line at 0 and the chin at -10)
vc = tex8[np.clip(U[:, 1].round().astype(int), 0, TH - 1), np.clip(U[:, 0].round().astype(int), 0, TW - 1)].astype(np.float32) / 255
ir = (vc[:, 2] > vc[:, 1] + .12) & (vc[:, 0] > vc[:, 1] + .02) & (vc[:, 2] > .3) & (V[:, 2] > 2)
half = (np.median(V[ir & (V[:, 0] > 0), 0]) - np.median(V[ir & (V[:, 0] < 0), 0])) / 2
kx, ky = (dr[0] - dl[0]) / (2 * half), (dchin - (dl[1] + dr[1]) / 2) / 10.0
cx, cy = (dl[0] + dr[0]) / 2, (dl[1] + dr[1]) / 2
R8, zb, hit = face_on(kx, ky, cx, cy)
print('drawing: eyes', np.round(dl, 1), np.round(dr, 1), 'chin', dchin, ' px per cm: across %.2f, down %.2f' % (kx, ky))

# 2. what is left between the two is taken up by following the picture itself, and the drawing is bent onto the head's own grid
if E('FLOW', 0):
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    flow = cv2.GaussianBlur(dis.calc(gray(R8), gray(D8), None), (0, 0), E('FLOWSOFT', 5))
    flow = np.clip(flow, -E('FLOWMAX', 16), E('FLOWMAX', 16))
    gx, gy = np.meshgrid(np.arange(DW, dtype=np.float32), np.arange(DH, dtype=np.float32))
    Dw = cv2.remap(D8, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
else:
    Dw = D8

# 2b. the head's paint is duller than the drawing: hair and skin are brought to the drawing's colours (mean and spread, in Lab)
lab = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)


def hair_of(im):
    f = im.astype(np.float32) / 255; r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (r > g) & (g >= b - .02) & (r - b > .10) & (f @ np.array([.3, .59, .11], np.float32) < .72) & ~skin_of(f)


def spread(im, m):
    v = lab(im)[m]
    return v.mean(0), v.std(0)


tex0 = tex8.copy()
above = (np.arange(DH) < dchin)[:, None]
texL = lab(tex8)
moved = texL.copy()
for of, rows in ((hair_of, above), (lambda im: skin_of(im.astype(np.float32) / 255), True)):
    (md, sd), (mr, sr) = spread(D8, of(D8) & rows), spread(R8, of(R8) & hit & rows)
    k = np.clip(sd / sr, 1 / E('SPREADMAX', 1.8), E('SPREADMAX', 1.8))
    w = cv2.GaussianBlur(of(tex8).astype(np.float32), (0, 0), 1.5)[..., None] * E('RECOLOUR', 1)
    moved += w * ((texL - mr) * k + md - texL)
    print('colour: head', mr.round(1), '-> drawing', md.round(1), ' spread x', k.round(2))
tex8 = cv2.cvtColor(np.clip(moved, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

# 3. the face: from above the brows to the chin, between the cheeks; its skin as a smooth surface (also under the fringe) and a smooth skin colour
eye_d, eye_y, mid = dr[0] - dl[0], (dl[1] + dr[1]) / 2, (dl[0] + dr[0]) / 2
Lc = dchin - eye_y
zone = np.zeros((DH, DW), np.uint8)
cv2.ellipse(zone, (int(mid), int(eye_y + E('ZONEY', .22) * Lc)), (int(E('ZONEW', 1.04) * eye_d), int(E('ZONEH', .84) * Lc)), 0, 0, 360, 1, -1)
zone_soft = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), E('EDGE', 7))
Df = Dw.astype(np.float32) / 255
sk = (skin_of(Df) & hit & (zone > 0)).astype(np.uint8)
sk = cv2.erode(sk, np.ones((5, 5), np.uint8)).astype(np.float32)
zbase = cv2.GaussianBlur(fill(np.where(sk > 0, zb, 0).astype(np.float32), sk), (0, 0), 3)
skinfill = cv2.GaussianBlur(fill(Df * sk[..., None], sk).astype(np.float32), (0, 0), E('SKINSOFT', 7))

# 4. where on the head's own picture sheet each spot of the surface is, and which way it looks
n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
N = np.zeros_like(V)
for i in range(3): np.add.at(N, F[:, i], n)
N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
if np.median(N[V[:, 2] > np.percentile(V[:, 2], 99), 2]) < 0: N = -N       # the front of the face looks at the camera
lo, span = V.min(0), np.ptp(V, 0)
S = c32(np.column_stack([U, np.zeros(len(V))]))
B, z, rgb, idb = buf(TW, TH)
L.raster_picture(S, plain((V - lo) / span), F, len(F), white, one, 4, 4, c32([1, 1, 1]), B)
pos = rgb.astype(np.float32) / 32768 * span + lo; cov = idb > 0
B, z, rgb, idb = buf(TW, TH)
L.raster_picture(S, plain((N + 1) / 2), F, len(F), white, one, 4, 4, c32([1, 1, 1]), B)
nz = rgb[..., 2].astype(np.float32) / 32768 * 2 - 1
print('sheet covered: %.0f%%' % (cov.mean() * 100))

# 5. lay it on. Seen from the front and looking forward: the drawing. Skin hidden under the fringe, or turned away: plain skin.
px, py = (cx + pos[..., 0] * kx).astype(np.float32), (cy - pos[..., 1] * ky).astype(np.float32)
at = lambda im, how=cv2.INTER_LINEAR: cv2.remap(im, px, py, how, borderMode=cv2.BORDER_REPLICATE)
step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
ny = rgb[..., 1].astype(np.float32) / 32768 * 2 - 1
inz = at(zone_soft) * cov
wide = np.zeros((DH, DW), np.uint8)                               # a wider ring around the face where only plain skin is tidied
cv2.ellipse(wide, (int(mid), int(eye_y + .2 * Lc)), (int(1.26 * eye_d), int(.95 * Lc)), 0, 0, 360, 1, -1)
inz2 = np.clip(at(cv2.GaussianBlur(wide.astype(np.float32), (0, 0), E('EDGE', 7))) * cov - inz, 0, 1)
eyes = np.zeros((DH, DW), np.uint8)                               # the eyes with lids and lashes: there the drawing goes on whichever way the surface looks
for e in (dl, dr):
    cv2.ellipse(eyes, (int(e[0]), int(e[1] - .02 * eye_d)), (int(E('EYEW', .40) * eye_d), int(E('EYEH', .31) * eye_d)), 0, 0, 360, 1, -1)
eye = at(cv2.GaussianBlur(eyes.astype(np.float32), (0, 0), 4))
front = at(zb, cv2.INTER_NEAREST)
seen = pos[..., 2] > front - E('SEEN', .25)
near = np.abs(pos[..., 2] - front) < E('NEAR', .6)
hairlike = hair_of(tex0)
h = np.abs(pos[..., 2] - at(zbase))
on_skin = (h < E('SKINSURE', .12)) | ((h < E('SKINTHICK', .28)) & ~hairlike)
w_draw = inz * (eye * near + (1 - eye) * seen * step(nz, E('FACE0', .22), E('FACE1', .5)))
w_skin = (1 - w_draw) * (inz * on_skin * (1 - eye) + inz2 * on_skin * ~hairlike)
# under the jaw nothing was ever drawn: what skin is there is in the head's own shadow
skinlike = skin_of(tex0.astype(np.float32) / 255) & cov
under = cov * step(-ny, .08, .5) * (pos[..., 1] < -4.5) * (pos[..., 1] > -11.5) * (pos[..., 2] > -7) * (np.abs(pos[..., 0]) < 8.5)
w_jaw = (1 - w_draw - w_skin).clip(0, 1) * cv2.GaussianBlur(under.astype(np.float32), (0, 0), 3) * cov * E('JAW', 1.0)
covf = cov.astype(np.float32)
soft = lambda w: (cv2.GaussianBlur(w.astype(np.float32) * covf, (0, 0), 1.0) / np.maximum(cv2.GaussianBlur(covf, (0, 0), 1.0), 1e-4) * covf)[..., None]
w_draw, w_skin, w_jaw = soft(w_draw), soft(w_skin), soft(w_jaw)
new = at(Dw, cv2.INTER_CUBIC).astype(np.float32); plainskin = at(skinfill) * 255
# the rest of the skin (cheeks towards the ears, ears): the head's own paint, with its streaks smoothed away
sm = skinlike.astype(np.float32)
calm = cv2.GaussianBlur(tex8.astype(np.float32) * sm[..., None], (0, 0), E('CALM', 9)) / np.maximum(cv2.GaussianBlur(sm, (0, 0), E('CALM', 9)), 1e-4)[..., None]
base = tex8 + (calm - tex8) * (sm * E('CALMMIX', .8))[..., None]
head = (sm * (pos[..., 1] > -11) * (pos[..., 2] > -6) * E('PLAINMIX', .85))[..., None]    # cheeks towards the ears: the drawing's own skin colour carried on
base = base + (at(skinfill) * 255 - base) * head
shade = np.array([212., 158., 138.], np.float32)                 # the drawing's own shadow colour under the chin
out = base * (1 - w_draw - w_skin - w_jaw) + new * w_draw + plainskin * w_skin + shade * w_jaw
# between the patches of the sheet lie spare texels the renderer blends in at every patch edge: they take the colour of the patch beside them
out = fill((out * covf[..., None]).astype(np.float32), covf)
Image.fromarray(np.clip(out + .5, 0, 255).astype(np.uint8)).save(f'{HERE}/{name}_tex2.png')
print('of the covered sheet: %.1f%% now from the drawing, %.1f%% plain skin, %.1f%% shadow under the jaw' % tuple((w[..., 0] > .5).sum() / cov.sum() * 100 for w in (w_draw, w_skin, w_jaw)))
chk = np.hstack([D8, R8, Dw, (skinfill * 255).astype(np.uint8)])
cv2.imwrite(f'{HERE}/{name}_paint.jpg', cv2.resize(chk, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)[..., ::-1], [1, 88])
