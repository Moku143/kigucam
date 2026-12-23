"""telling skin, eyes and hair apart by colour (values 0..1, red green blue on the last axis)
IRIS says what colour this head's eyes are (violet, green or blue); HAIR whether its hair is warm (brown, auburn, blonde) or dark."""
import os
import numpy as np


def skin_of(f):
    return (f[..., 0] > .72) & (f[..., 1] > .58) & (f[..., 2] > .46) & (f[..., 0] - f[..., 2] < .42) & ~(f.min(-1) > .955)


def iris_of(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    kind = os.environ.get('IRIS', 'violet')
    if kind == 'green':
        return (g > r + .15) & (g > b + .04) & (g > .25)
    if kind == 'blue':
        return (b > r + .15) & (b > g + .04) & (b > .3)
    return (b > g + .12) & (r > g + .02) & (b > .3)


def hair_of(f):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = f @ np.array([.3, .59, .11], f.dtype)
    if os.environ.get('HAIR', 'warm') == 'dark':
        return (lum < .5) & ~skin_of(f) & ~iris_of(f)
    return (r > g) & (g >= b - .02) & (r - b > .10) & (lum < .72) & ~skin_of(f)
