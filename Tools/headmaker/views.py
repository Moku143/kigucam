"""a sheet with several views of one head in a row (front, three-quarter, side, back) cut into separate square pictures
  python3 views.py sheet.png tag  ->  work/tag_front.png, tag_frontleft.png, tag_left.png, tag_back.png, and the two left ones mirrored as right
The 3D conversion takes front, back, left, right; paint.py takes the front one."""
import os, sys
import numpy as np
from PIL import Image, ImageOps
TOOL = os.path.dirname(os.path.abspath(__file__))
HERE = os.environ.get('HEADWORK', os.path.join(TOOL, 'work'))
os.makedirs(HERE, exist_ok=True)
sheet, tag = sys.argv[1], sys.argv[2]
im = Image.open(sheet).convert('RGB')
ink = np.asarray(im).astype(np.int16).min(axis=2) < 232            # anything that is not the white paper
col = ink.sum(axis=0)
runs, on, s = [], False, 0
for x, v in enumerate(col):
    if v > 3 and not on: on, s = True, x
    if v <= 3 and on:
        on = False
        if x - s > 200: runs.append((s, x))
if on: runs.append((s, im.width))
boxes = []
for x0, x1 in runs:
    ys = np.nonzero(ink[:, x0:x1].sum(axis=1) > 3)[0]
    boxes.append((x0, int(ys.min()), x1, int(ys.max()) + 1))
assert len(boxes) == 4, f'expected four views in a row, found {len(boxes)}'
side = max(max(b[2] - b[0], b[3] - b[1]) for b in boxes) + 160      # all views keep the sheet's own scale
for b, v in zip(boxes, ('front', 'frontleft', 'left', 'back')):
    c = im.crop(b)
    sq = Image.new('RGB', (side, side), (255, 255, 255))
    sq.paste(c, ((side - c.width) // 2, (side - c.height) // 2))
    sq.save(f'{HERE}/{tag}_{v}.png')
    if 'left' in v:
        ImageOps.mirror(sq).save(f'{HERE}/{tag}_{v.replace("left", "right")}.png')
print(tag, 'views', boxes, 'side', side)
