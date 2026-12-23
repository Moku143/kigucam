"""a generated 3D file (.glb) read into plain arrays: python3 load.py file.glb name  ->  work/name.npz + work/name_tex.png
needs: pip install trimesh"""
import os, sys
TOOL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TOOL, '..', 'maskmaker'))
HERE = os.environ.get('HEADWORK', os.path.join(TOOL, 'work'))           # not in git: the 3D file as arrays, and what is worked out from them
os.makedirs(HERE, exist_ok=True)
import numpy as np, trimesh
from PIL import Image

src, name = sys.argv[1], sys.argv[2]
scene = trimesh.load(src, process=False)
geoms = scene.dump(concatenate=False) if isinstance(scene, trimesh.Scene) else [scene]
print('parts:', len(geoms))
V, F, UV, k = [], [], [], 0
tex = None
for m in geoms:
    vis = m.visual
    mat = getattr(vis, 'material', None)
    img = getattr(mat, 'baseColorTexture', None) if mat is not None else None
    if img is None and mat is not None:
        img = getattr(mat, 'image', None)
    uv = getattr(vis, 'uv', None)
    print(' verts', len(m.vertices), 'faces', len(m.faces), 'uv', None if uv is None else uv.shape, 'texture', None if img is None else img.size,
          'material', type(mat).__name__, 'keys', [a for a in ('baseColorFactor', 'metallicFactor', 'roughnessFactor', 'emissiveFactor') if getattr(mat, a, None) is not None])
    if img is not None and tex is None:
        tex = img
    V.append(np.asarray(m.vertices, np.float32)); F.append(np.asarray(m.faces, np.int32) + k); UV.append(np.asarray(uv, np.float32) if uv is not None else np.zeros((len(m.vertices), 2), np.float32))
    k += len(m.vertices)
V, F, UV = np.concatenate(V), np.concatenate(F), np.concatenate(UV)
print('all: verts', V.shape, 'faces', F.shape, 'bounds', V.min(0).round(3), V.max(0).round(3), 'uv range', UV.min(0).round(3), UV.max(0).round(3))
np.savez(f'{HERE}/{name}.npz', V=V, F=F, UV=UV)
if tex is not None:
    tex.save(f'{HERE}/{name}_tex.png'); print('texture', tex.size, tex.mode)
