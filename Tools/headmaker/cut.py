"""takes the wearer's own body out of a generated head: the neck stub and the smooth chest plate the generator puts between the hair locks
  python3 cut.py name  ->  work/name_keep.npy (which triangles stay) and work/name_cut.jpg to check by eye
needs work/name.npz, work/name_tex.png, work/name_fit.json"""
import json
import os, sys
TOOL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TOOL, '..', 'maskmaker'))
HERE = os.environ.get('HEADWORK', os.path.join(TOOL, 'work'))           # not in git: the 3D file as arrays, and what is worked out from them
os.makedirs(HERE, exist_ok=True)
import numpy as np, cv2
from PIL import Image
E = lambda k, v: float(os.environ.get(k, v))
name = sys.argv[1]
d = np.load(f'{HERE}/{name}.npz'); fit = json.load(open(f'{HERE}/{name}_fit.json'))
V = (d['V'].astype(np.float64) @ np.array(fit['turn']).T - fit['origin']) * fit['scale']
F, UV = d['F'], d['UV']
img = np.asarray(Image.open(f'{HERE}/{name}_tex.png').convert('RGB'), np.float32) / 255
TH, TW = img.shape[:2]
vc = img[np.clip(((1 - UV[:, 1]) * (TH - 1)).round().astype(int), 0, TH - 1), np.clip((UV[:, 0] * (TW - 1)).round().astype(int), 0, TW - 1)]
import tones
skin = tones.skin_of(vc)
K, X0, Y0 = 16, -20, 20
# how far forward the surface is at every spot, seen face-on without perspective
import maskmaker as mm
mm.L.raster_picture.argtypes = mm.L.raster_mesh.argtypes
W, H = 40 * K, 62 * K
zf = np.full((H, W), -1e9, np.float32); rgb_ = np.zeros((H, W, 3), np.uint16); id_ = np.zeros((H, W), np.uint8)
mm.L.raster_picture(mm.c32(np.column_stack([(V[:, 0] - X0) * K, (Y0 - V[:, 1]) * K, V[:, 2]])),
                    mm.c32(np.column_stack([np.ones((len(V), 3)), np.zeros((len(V), 2)), np.ones((len(V), 2)), np.zeros(len(V))])),
                    np.ascontiguousarray(F, np.int32), len(F), np.ones((4, 4, 3), np.float32), np.ones((4, 4), np.float32), 4, 4, mm.c32([1, 1, 1]),
                    mm.Buf(W, H, zf.ctypes.data, rgb_.ctypes.data, id_.ctypes.data))
zz = np.where(zf < -1e8, np.nan, zf)
row = lambda y: int(round((Y0 - y) * K)); colx = lambda x: int(round((x - X0) * K))

# the plate: a smooth sheet that leans forward on its way down. Its slope is read off the middle column.
TOP = E('PLATETOP', -15.0)
ys = np.arange(TOP - 1.5, -33.5, -.5)
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore')                                     # a row with no surface in it has no middle
    mid = np.array([np.nanmedian(zz[row(y), colx(-2.5):colx(2.5)]) for y in ys])
there = np.isfinite(mid)
CURVE = E('CURVE', .0056)
yy, xx = Y0 - (np.arange(H) + .5) / K, X0 + (np.arange(W) + .5) / K
plate, a, b = np.zeros((H, W), bool), 0.0, 0.0
if there.sum() >= 12 and np.isfinite(zz[row(-20), colx(0)]):           # a head with short hair comes with a neck stub and no plate
    b, a = np.polyfit(ys[there], mid[there], 1)
    print('plate: z = %.2f %+.3f*y - %.4f*x^2   (misfit in the middle column: %.2f cm)' % (a, b, CURVE, np.abs(a + b * ys - mid)[there].max()))
    sheet = a + b * yy[:, None] - CURVE * xx[None] ** 2
    h = zz - sheet
    flat = (np.abs(h) < E('FLAT', .75)) & (yy[:, None] < TOP + .4)
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(flat, connectivity=4)
    if lab[row(-20), colx(0)]:
        plate = lab == lab[row(-20), colx(0)]
        plate = cv2.dilate(plate.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
if plate.any():
    print('plate area: %.0f cm2, reaches y %.1f .. %.1f, x %.1f .. %.1f' % (plate.sum() / K / K, yy[plate.any(1)].min(), yy[plate.any(1)].max(), xx[plate.any(0)].min(), xx[plate.any(0)].max()))
else:
    print('no plate under this head')

px, py = np.clip(((V[:, 0] - X0) * K).astype(int), 0, W - 1), np.clip(((Y0 - V[:, 1]) * K).astype(int), 0, H - 1)
on_plate = plate[py, px] & (np.abs(V[:, 2] - (a + b * V[:, 1] - CURVE * V[:, 0] ** 2)) < E('THICK', 1.0)) & (V[:, 1] < TOP + .4)
# the neck: skin inside a post under the head (the jaw's underside in front of it stays)
post = np.hypot(V[:, 0], V[:, 2] + E('NECKZ', 4.5)) < E('NECKR', 6.8)
t = np.clip((-1.0 - V[:, 2]) / 2.5, 0, 1); t = t * t * (3 - 2 * t)
neck = post & (V[:, 1] < E('NECKTOP', -7.4) + E('NECKRISE', 2.2) * t) & (V[:, 2] < E('NECKFRONT', 1.6))
# the collar where neck and plate meet: whatever skin is left below the chin
lum = vc @ np.array([.3, .59, .11], np.float32)
hairy = tones.hair_of(vc)
neck |= (skin | (~hairy & (lum > .45))) & (V[:, 1] < -10.6) & (np.abs(V[:, 0]) < 13) & (V[:, 2] > -10) & (V[:, 2] < 3.5)
# a collar the generator has put round the neck stub (it does that for a head whose hair is short at the back): with
# COLLAR set, everything that close round the neck's axis below the chin goes. Not for hair that hangs round the neck.
if E('COLLAR', 0) > 0:
    neck |= (V[:, 1] < E('COLLARTOP', -9.0)) & (np.hypot(V[:, 0], V[:, 2] + E('NECKZ', 4.5)) < E('COLLAR', 0))
gone_v = on_plate | neck
gone = gone_v[F].sum(1) >= 2
# small bites out of the hair locks (where a lock lies as flat as the plate) are given back; only the big pieces go
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# the file repeats a point wherever its picture sheet has a seam: the same place counts as one point here
_, same = np.unique(np.round(d['V'].astype(np.float64) * 2e5).astype(np.int64), axis=0, return_inverse=True)
W = same.reshape(-1)[F]
print('points: %d, places: %d' % (len(V), W.max() + 1))


def pieces(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    n_, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(W.max() + 1, W.max() + 1)), directed=False)
    return lab[faces[:, 0]]


gi = np.where(gone)[0]
lab = pieces(W[gi]); cnt = np.bincount(lab)
small = cnt[lab] < E('BITE', 500)
gone[gi[small]] = False
print('given back: %d triangles in %d small bites' % (small.sum(), (cnt[np.unique(lab[small])] > 0).sum() if small.any() else 0))
keep = ~gone
# and no loose crumbs: bits of surface left hanging on nothing
ki = np.where(keep)[0]
lab = pieces(W[ki]); cnt = np.bincount(lab)
crumb = cnt[lab] < E('CRUMB', 150)
keep[ki[crumb]] = False
print('crumbs dropped: %d triangles' % crumb.sum())
np.save(f'{HERE}/{name}_keep.npy', keep)
print('triangles: %d kept, %d taken out (%d of them neck)' % (keep.sum(), gone.sum(), (neck[F].sum(1) >= 2).sum()))
chk = cv2.applyColorMap((np.nan_to_num((zz + 20) / 31, nan=0) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
chk[plate] = (chk[plate] * .4 + np.array([60, 60, 255]) * .6).astype(np.uint8)
cv2.imwrite(f'{HERE}/{name}_cut.jpg', chk, [1, 88])
