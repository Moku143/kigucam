"""python3 icon.py  ->  the app icon, from the first mask"""
import os

import numpy as np
from PIL import Image

from maskmaker import HERE, Mask, pt

im, _ = Mask('bori').view(-9, 4, 1024 / 30.4, (-15.2, 15.2, 16.4, -14.0), 3, neck=False)
a = im[..., 3:] / 255
out = os.path.join(HERE, '..', '..', 'KiguCam', 'Assets.xcassets', 'AppIcon.appiconset', 'icon.png')
Image.fromarray((im[..., :3] * a + np.array(pt.rgb('#FFD23F')) * 255 * (1 - a) + .5).astype(np.uint8)).save(out)
