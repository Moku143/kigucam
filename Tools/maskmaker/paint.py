"""Face paint for the doll masks: colour, gloss and relief maps, drawn in centimetres on the front of the face."""
import cairocffi as cairo
import cv2
import numpy as np

PX = 80                       # texture pixels per cm
X0, X1, Y0, Y1 = -12.0, 12.0, -12.5, 16.5
TW, TH = int((X1 - X0) * PX), int((Y1 - Y0) * PX)


def rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def layer(draw, blur=0.0):
    """premultiplied RGBA float layer; blur in cm"""
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, TW, TH)
    c = cairo.Context(s)
    c.scale(PX, -PX)
    c.translate(-X0, -Y1)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    draw(c)
    s.flush()
    a = np.frombuffer(s.get_data(), np.uint8).reshape(TH, TW, 4)[:, :, [2, 1, 0, 3]].astype(np.float32) / 255
    if blur:
        q = 4 if blur * PX > 12 else 1
        b = cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA) if q > 1 else a
        b = cv2.GaussianBlur(b, (0, 0), blur * PX / q)
        a = cv2.resize(b, (TW, TH), interpolation=cv2.INTER_LINEAR) if q > 1 else b
    return a


def over(base, l, k=1.0):
    base *= 1 - l[:, :, 3:] * k
    base += l[:, :, :3] * k


def smooth_path(c, pts, close=False, move=True):
    """Catmull-Rom through the points"""
    p = [np.array(q, float) for q in pts]
    n = len(p)
    get = (lambda i: p[i % n]) if close else (lambda i: p[min(max(i, 0), n - 1)])
    if move:
        c.move_to(*p[0])
    for i in range(n if close else n - 1):
        a, b, d, e = get(i - 1), get(i), get(i + 1), get(i + 2)
        c.curve_to(*(b + (d - a) / 6), *(d - (e - b) / 6), *d)
    if close:
        c.close_path()


def curve(pts, n=60):
    p = np.array(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(len(p) - 1):
        a, b, d, e = q[i], q[i + 1], q[i + 2], q[i + 3]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (d - a) * t + (2 * a - 5 * b + 4 * d - e) * t ** 2 + (3 * b - a - 3 * d + e) * t ** 3))
    return np.vstack(out + [p[-1:]])


def ribbon(c, pts, widths, n=60):
    """a stroke whose thickness changes along the way"""
    p = curve(pts, n)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    s = np.linspace(0, 1, len(p))
    w = np.interp(s, np.linspace(0, 1, len(widths)), widths)[:, None] / 2
    q = np.vstack([p + nrm * w, (p - nrm * w)[::-1]])
    c.move_to(*q[0])
    for v in q[1:]:
        c.line_to(*v)
    c.close_path()


# upper lid from the inner to the outer corner, then the lower lid back; u is outwards, v is up
EYES = {
    'round': dict(up=[(-2.75, -.75), (-2.5, .75), (-1.45, 2.2), (.25, 2.8), (1.9, 2.25), (2.95, .75)],
                  lo=[(3.0, -.15), (2.55, -1.75), (1.35, -2.75), (-.25, -3.0), (-1.7, -2.45), (-2.5, -1.65)],
                  wing=(3.75, .55), iris=(-.05, -.12, 2.2, 2.72)),
    'calm': dict(up=[(-2.8, -.6), (-2.45, .7), (-1.3, 1.75), (.35, 2.15), (2.0, 1.85), (3.15, .75)],
                 lo=[(3.2, -.05), (2.7, -1.55), (1.5, -2.5), (-.15, -2.75), (-1.65, -2.3), (-2.5, -1.45)],
                 wing=(4.05, .75), iris=(-.05, -.32, 2.1, 2.6)),
    'droopy': dict(up=[(-2.7, -.3), (-2.45, 1.05), (-1.3, 2.35), (.4, 2.7), (2.0, 1.85), (3.0, .15)],
                   lo=[(3.0, -.6), (2.5, -2.0), (1.2, -2.85), (-.4, -2.95), (-1.8, -2.2), (-2.5, -1.2)],
                   wing=(3.75, -.35), iris=(-.05, -.12, 2.2, 2.7)),
}
EX = 5.05                     # eye centre, cm from the middle


def paint(m):
    """returns albedo (linear), gloss 0..1, relief in cm; row 0 is the top"""
    e, skin = EYES[m['eye']], rgb(m['skin'])
    col = np.empty((TH, TW, 3), np.float32)
    col[:] = skin
    warm = m['blush']

    def opening(c, s):
        smooth_path(c, [(s * (EX + u), v) for u, v in e['up'] + e['lo']], close=True)

    # airbrushed warmth: sockets, cheeks, nose, chin
    def air(c):
        for s in (-1, 1):
            c.save(); c.translate(s * EX, .1); c.scale(3.5, 3.6)
            c.arc(0, 0, 1, 0, 7); c.restore()
            c.set_source_rgba(*warm, .30); c.fill()
    over(col, layer(air, .75))

    def blush(c):
        for s in (-1, 1):
            c.save(); c.translate(s * 6.7, -4.15); c.scale(2.15, 1.05); c.arc(0, 0, 1, 0, 7); c.restore()
            c.set_source_rgba(*warm, m.get('blushk', .62)); c.fill()
        c.save(); c.translate(0, -3.75); c.scale(.5, .28); c.arc(0, 0, 1, 0, 7); c.restore()
        c.set_source_rgba(*warm, .55); c.fill()
        c.save(); c.translate(0, -8.1); c.scale(1.0, .45); c.arc(0, 0, 1, 0, 7); c.restore()
        c.set_source_rgba(*warm, .32); c.fill()
    over(col, layer(blush, .62))
    if m.get('ticks'):
        def ticks(c):
            for s in (-1, 1):
                for k in range(3):
                    x = 5.9 + k * .75
                    ribbon(c, [(s * (x + .18), -3.75), (s * (x - .18), -4.45)], [.02, .1, .02])
                    c.set_source_rgba(*rgb(m['mouthc']), .5); c.fill()
        over(col, layer(ticks, .02))

    # eyes
    top, mid, bot = (rgb(h) for h in m['iris'])
    eyes = np.zeros((TH, TW, 4), np.float32)

    def white(c):
        for s in (-1, 1):
            opening(c, s)
            g = cairo.LinearGradient(0, 3, 0, -3)
            g.add_color_stop_rgba(0, .70, .72, .82, 1); g.add_color_stop_rgba(.32, .93, .94, .97, 1); g.add_color_stop_rgba(1, .985, .98, .985, 1)
            c.set_source(g); c.fill()

    ix, iy, rx, ry = e['iris']

    def iris(c):
        for s in (-1, 1):
            c.save(); opening(c, s); c.clip()
            c.translate(s * (EX + ix), iy); c.scale(rx, ry)
            c.arc(0, 0, 1, 0, 7); c.set_source_rgb(*(v * .55 for v in top)); c.fill()
            c.arc(0, 0, .925, 0, 7)
            g = cairo.LinearGradient(0, .95, 0, -.95)
            g.add_color_stop_rgb(0, *(v * .72 for v in top)); g.add_color_stop_rgb(.38, *top)
            g.add_color_stop_rgb(.62, *mid); g.add_color_stop_rgb(1, *bot)
            c.set_source(g); c.fill()
            # fibres, denser towards the bottom
            rs = np.random.RandomState(5)
            for k in range(130):
                a = rs.uniform(0, 2 * np.pi); r0, r1 = rs.uniform(.42, .6), rs.uniform(.68, .9)
                c.set_line_width(rs.uniform(.008, .022))
                c.move_to(np.cos(a) * r0, np.sin(a) * r0); c.line_to(np.cos(a) * r1, np.sin(a) * r1)
                if np.sin(a) < .15: c.set_source_rgba(1, 1, 1, rs.uniform(.05, .22))
                else: c.set_source_rgba(0, 0, 0, rs.uniform(.05, .16))
                c.stroke()
            c.restore()

    def pupil(c):
        for s in (-1, 1):
            c.save(); opening(c, s); c.clip()
            c.translate(s * (EX + ix), iy + .12); c.scale(rx * .40, ry * .43)
            c.arc(0, 0, 1, 0, 7); c.set_source_rgb(*(v * .16 for v in top)); c.fill(); c.restore()

    def glow(c):
        for s in (-1, 1):
            c.save(); opening(c, s); c.clip()
            c.translate(s * (EX + ix), iy - ry * .56); c.scale(rx * .62, ry * .26)
            c.arc(0, 0, 1, 0, 7); c.set_source_rgba(*(min(1, v * .35 + .72) for v in bot), .72); c.fill(); c.restore()

    def lidshade(c):
        for s in (-1, 1):
            c.save(); opening(c, s); c.clip()
            up = [(s * (EX + u), v) for u, v in e['up']]
            smooth_path(c, up)
            c.set_line_width(2.1); c.set_source_rgba(.12, .08, .16, .46); c.stroke(); c.restore()

    def shine(c):
        for s in (-1, 1):                      # the light sits on the same side in both eyes
            c.save(); opening(c, s); c.clip()
            cx, cy = s * (EX + ix), iy
            c.save(); c.translate(cx - rx * .36, cy + ry * .40); c.rotate(.35); c.scale(rx * .275, ry * .235); c.arc(0, 0, 1, 0, 7); c.restore()
            c.set_source_rgba(1, 1, 1, .97); c.fill()
            c.save(); c.translate(cx + rx * .42, cy - ry * .36); c.scale(rx * .12, ry * .10); c.arc(0, 0, 1, 0, 7); c.restore()
            c.set_source_rgba(1, 1, 1, .9); c.fill()
            c.save(); c.translate(cx + rx * .56, cy - ry * .16); c.scale(rx * .055, ry * .046); c.arc(0, 0, 1, 0, 7); c.restore()
            c.set_source_rgba(1, 1, 1, .8); c.fill()
            c.restore()

    lit = np.zeros((TH, TW), np.float32)
    for f, b in ((white, 0), (iris, .012), (pupil, .05), (glow, .22), (lidshade, .34), (shine, .012)):
        l = layer(f, b)
        lit = np.maximum(lit * (1 - l[:, :, 3]), l[:, :, 3] * {shine: 1, glow: .35}.get(f, 0))
        eyes[:] = eyes * (1 - l[:, :, 3:]) + l
    hole = layer(lambda c: [(opening(c, s), c.set_source_rgba(1, 1, 1, 1), c.fill()) for s in (-1, 1)])[:, :, 3]
    col *= 1 - hole[..., None]
    col += eyes[:, :, :3] * hole[..., None]

    # lashes, lid crease, brows
    lash = rgb(m['lash'])

    def lashes(c):
        for s in (-1, 1):
            q = lambda u, v: (s * (EX + u), v)
            up = curve(e['up'], 40)
            t = np.gradient(up, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
            n = np.stack([-t[:, 1], t[:, 0]], 1)
            k = np.linspace(0, 1, len(up))
            th = np.interp(k, [0, .08, .20, .45, .78, 1], np.array([0, .10, .30, .50, .66, .50]) * m.get('lashw', 1))[:, None]
            n0 = n * np.clip(k / .16, 0, 1)[:, None] * .10             # the inner end runs out to a point
            o, w = up + n * th, np.array(e['wing'])
            c.move_to(*q(*up[0]))
            for v in up[1:] - n0[1:]:
                c.line_to(*q(*v))
            c.curve_to(*q(*(up[-1] + (.10, -.35))), *q(*(w + (-.45, -.42))), *q(*(w + (.25, .30))))       # wing, underside
            c.curve_to(*q(*(w + (-.10, .22))), *q(*(o[-1] + (.18, .02))), *q(*o[-1]))                      # and back over the top
            for v in o[::-1][1:]:
                c.line_to(*q(*v))
            c.close_path(); c.set_source_rgb(*lash); c.fill()
            for a, ln, wd in ((.66, .62, .20), (.80, .86, .24), (.93, .80, .22)):                          # three swept spikes
                i = int(a * (len(up) - 1)); d = n[i] * .60 + t[i] * .15 + np.array([.75, .10]); d /= np.linalg.norm(d)
                b0 = o[i] - n[i] * .22; side = np.array([-d[1], d[0]])
                p0, p1, tip = b0 + side * wd, b0 - side * wd, b0 + d * (ln + .2) + side * .10
                c.move_to(*q(*p0)); c.curve_to(*q(*(p0 + d * ln * .45)), *q(*(tip - d * ln * .25 + side * .03)), *q(*tip))
                c.curve_to(*q(*(tip - d * ln * .35 - side * .05)), *q(*(p1 + d * ln * .35)), *q(*p1)); c.close_path(); c.fill()
            lo = [q(*v) for v in [(e['up'][-1][0] + .06, e['up'][-1][1] - .12)] + e['lo'][:4]]
            ribbon(c, lo, [.30, .26, .15, .09, .02]); c.set_source_rgba(*lash, .95); c.fill()
            lp = curve(e['lo'][:4], 30)
            for a in (.16, .34):
                v = lp[int(a * (len(lp) - 1))]
                ribbon(c, [q(*v), q(v[0] + .20, v[1] - .20), q(v[0] + .42, v[1] - .27)], [.15, .09, .01]); c.fill()
    L = layer(lashes, .010)
    over(col, L)

    def lines(c):
        for s in (-1, 1):
            up = e['up']
            cr = [(s * (EX + u), v) for u, v in curve(up[1:], 8)[4:] * [.98, 1] + [.12, 1.02]]
            ribbon(c, cr, [.01, .07, .09, .08, .01], 4); c.set_source_rgba(*rgb(m['mouthc']), .55); c.fill()
            br = m['brow']
            ribbon(c, [(s * (EX + u), v) for u, v in br['pts']], [.07, .34 * br.get('w', 1), .30 * br.get('w', 1), .05])
            c.set_source_rgba(*rgb(br['c']), .92); c.fill()
    over(col, layer(lines, .015))

    # mouth
    mc = rgb(m['mouthc'])
    recess = None
    if m['mouth'] == 'open':
        shape = [(-1.6, -6.02), (-.75, -5.94), (0, -6.0), (.75, -5.94), (1.6, -6.02), (1.12, -7.0), (0, -7.45), (-1.12, -7.0)]
        def inside(c):
            smooth_path(c, shape, close=True); c.save(); c.clip()
            c.set_source_rgb(.44, .10, .13); c.paint()
            c.save(); c.translate(0, -7.32); c.scale(1.0, .58); c.arc(0, 0, 1, 0, 7); c.restore(); c.set_source_rgb(.88, .42, .44); c.fill()
            smooth_path(c, [(-1.3, -5.92), (-.65, -6.17), (0, -6.24), (.65, -6.17), (1.3, -5.92)]); c.line_to(1.3, -5.6); c.line_to(-1.3, -5.6); c.close_path()
            c.set_source_rgb(.99, .98, .97); c.fill(); c.restore()
            smooth_path(c, shape, close=True); c.set_line_width(.085); c.set_source_rgb(*mc); c.stroke()
        over(col, layer(inside, .012))
        recess = layer(lambda c: (smooth_path(c, shape, close=True), c.set_source_rgba(1, 1, 1, 1), c.fill()), .03)[:, :, 3]
    else:
        up = {'smile': .30, 'calm': .10, 'cat': .16}[m['mouth']]
        def mouth(c):
            if m['mouth'] == 'cat':
                p = [(-1.25, -6.2), (-.65, -6.56), (0, -6.28), (.65, -6.56), (1.25, -6.2)]
            else:
                p = [(-1.3, -6.42 + up), (-.7, -6.52), (0, -6.54 - up * .25), (.7, -6.52), (1.3, -6.42 + up)]
            ribbon(c, p, [.03, .13, .10, .13, .03]); c.set_source_rgb(*mc); c.fill()
        def lip(c):
            c.save(); c.translate(0, -7.08); c.scale(.72, .19); c.arc(0, 0, 1, 0, 7); c.restore(); c.set_source_rgba(*warm, .85); c.fill()
        over(col, layer(lip, .13)); over(col, layer(mouth, .012))

    # relief: eyes sit back in the shell, lashes stand out
    H = -.42 * cv2.GaussianBlur(hole, (0, 0), .045 * PX) + .13 * cv2.GaussianBlur(L[:, :, 3], (0, 0), .03 * PX)
    if recess is not None:
        H -= .35 * recess
    gloss = np.clip(hole * (1 - L[:, :, 3]), 0, 1)
    col = np.clip(col, 0, 1)
    lin = np.where(col <= .04045, col / 12.92, ((col + .055) / 1.055) ** 2.4)
    lin *= 1 + 1.1 * lit[..., None] * hole[..., None]
    return lin.astype(np.float32), gloss.astype(np.float32), H.astype(np.float32)


if __name__ == '__main__':
    import sys
    from masks import MASKS
    for k in sys.argv[1:]:
        a, g, h = paint(MASKS[k])
        s = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)
        cv2.imwrite(f'/tmp/paint_{k}.png', (s[:, :, ::-1] * 255).astype(np.uint8))
