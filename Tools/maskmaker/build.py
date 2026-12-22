"""python3 build.py [mask ...]  ->  ../../Masks/<id>/{yaw}_{pitch}.webp, thumb.webp and mask.json"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from maskmaker import BOX, HERE, MASKS, Mask

YAW, PITCH = (-60, -44, -30, -18, -8, 0, 8, 18, 30, 44, 60), (-24, -11, 0, 11, 24)
PPC = 38                                        # pixels per cm
OUT = os.path.join(HERE, '..', '..', 'Masks')


def save_view(M, folder, yaw, pitch):
    """one head turn as a trimmed picture; returns its line in mask.json"""
    im, pts = M.view(yaw, pitch, PPC, BOX[M.m['style']], 3)
    a = im[..., 3] > 2
    assert not (a[0].any() or a[-1].any() or a[:, 0].any() or a[:, -1].any()), f'{M.key} {yaw} {pitch}: BOX is too small'
    x0, x1 = np.where(a.any(0))[0][[0, -1]]; y0, y1 = np.where(a.any(1))[0][[0, -1]]
    im = im[y0:y1 + 1, x0:x1 + 1]
    Image.fromarray(im).save(os.path.join(folder, f'{yaw}_{pitch}.webp'), quality=74 if M.m['style'] == 'plush' else 84, method=5, alpha_quality=92)
    if yaw == 0 and pitch == 0:                 # face-on picture for the picker
        s = min(im.shape[:2]); left = (im.shape[1] - s) // 2
        Image.fromarray(im[:s, left:left + s]).resize((320, 320), Image.LANCZOS).save(os.path.join(folder, 'thumb.webp'), quality=88)
    return dict(file=f'{yaw}_{pitch}.webp', yaw=yaw, pitch=pitch, size=[im.shape[1], im.shape[0]],
                points=[[round(float(x - x0), 1), round(float(y - y0), 1)] for x, y in pts])


if __name__ == '__main__':
    for key in sys.argv[1:] or MASKS:
        t = time.time()
        M, folder = Mask(key, 1.0), os.path.join(OUT, key)
        os.makedirs(folder, exist_ok=True)
        views = [save_view(M, folder, yaw, pitch) for yaw in YAW for pitch in PITCH]
        json.dump(dict(id=key, order=list(MASKS).index(key), name=M.m['name'], color=M.m['color'], views=views),
                  open(os.path.join(folder, 'mask.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
        print(f'{key}: {len(views)} views, {time.time() - t:.0f}s', flush=True)
