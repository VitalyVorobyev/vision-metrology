"""The operators under test, and what a user could do without the library.

Two kinds. `POSITION` operators return positions in one reduction; the harness maps them
back by the known offset, and looks at how they move about their own middle. `SHIFT` operators
compare a reduction with the one at offset (0, 0), and their error is against the known shift.
A value that the operator refuses to give is NaN.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
import vision_metrology as vm

NAN2 = np.full(2, np.nan)
HALF_LEN, HALF_WIDTH = 8., 3.
FIT = vm.FitConfig(loss='tukey', loss_scale=2.)
SHAPE_CONTRAST = vm.Contrast.raw(160.)   # a step of about 10 grey levels
WINDOW = 48
TEMPLATE = 64
SEARCH = 12
MOVE = (3, -2)       # whole pixels added to every shift


THRESHOLD = 1.       # grey levels per pixel, below the weakest edge of `places` at every sigma


def config(**kw):
    return vm.MeasureConfig(select='strongest', threshold=THRESHOLD, **kw)


CALIPERS = {
    'gradient peak, parabola (default)': config(),
    'gradient peak, log-parabola': config(locate=vm.Locate.gradient_peak('gaussian')),
    'gradient peak, centroid of radius 2': config(locate=vm.Locate.gradient_peak('centroid', 2)),
    'gradient peak, continuous, sigma 1': config(derivative='continuous'),
    'gradient peak, continuous, sigma 2.5': config(derivative='continuous', sigma=2.5),
    'half contrast': config(locate=vm.Locate.half_contrast()),
    'midpoint crossing': config(locate=vm.Locate.midpoint_crossing(min_contrast=5.)),
}
LINE_CALIPER = config()


def measure(caliper, image):
    try:
        edges = caliper.measure(image)
    except vm.MeasureRejected:
        return NAN2
    return np.array([edges[0].x, edges[0].y])


def rect(center, normal, cfg, half_len=HALF_LEN, half_width=HALF_WIDTH):
    return vm.Caliper.rect(tuple(center), float(np.arctan2(normal[1], normal[0])),
                           half_len, half_width, cfg)


def gradient_centroid(image, center, normal):
    """The baseline: average the same strip, take central differences, and the centroid of
    their magnitude within 3 px of the strongest."""
    t = np.arange(-HALF_LEN, HALF_LEN + .5)
    u = np.arange(-HALF_WIDTH, HALF_WIDTH + .5)
    x = center[0] + t[:, None]*normal[0] - u[None]*normal[1]
    y = center[1] + t[:, None]*normal[1] + u[None]*normal[0]
    g = np.abs(np.gradient(map_coordinates(image.astype(np.float32), [y, x], order=1,
                                           mode='nearest').mean(1)))
    k = int(g.argmax())
    w = slice(max(k - 3, 0), k + 4)
    return center + normal*(g[w] @ t[w] / g[w].sum())


def edge(image, center, normal):
    """{method: point} at one place."""
    out = {name: measure(rect(center, normal, cfg), image) for name, cfg in CALIPERS.items()}
    out['baseline: centroid of the gradient'] = gradient_centroid(image, center, normal)
    return out


def bar(image, center, normal, width):
    """(centre along the normal, width) of a bar, from the strongest edge of each sign."""
    cfg = vm.MeasureConfig(threshold=THRESHOLD, select='in_order', sequence=['rising', 'falling'])
    try:
        pairs = rect(center, normal, cfg, width/2 + 5, HALF_WIDTH).measure_pairs(image)
    except vm.MeasureRejected:
        pairs = []
    if not pairs:
        return NAN2
    p = pairs[0]
    return np.array([(np.array([p.cx, p.cy]) - center) @ normal, p.width])


def line(image, center, normal, half):
    """(distance along the normal at `center`, angle in degrees) of a line through ten
    calipers."""
    tangent = np.array([-normal[1], normal[0]])
    points = [measure(rect(center + u*tangent, normal, LINE_CALIPER, 6., 2.), image)
              for u in np.linspace(-half, half, 10)]
    points = np.array([p for p in points if np.isfinite(p[0])])
    if len(points) < 6:
        return NAN2
    try:
        f = vm.fit_line(points, FIT)
    except ValueError:
        return NAN2
    d = np.array([f.dx, f.dy])
    d = d if d @ tangent > 0 else -d
    offset = center - (f.px, f.py)
    m = np.array([d[1], -d[0]])  # the fit's own normal, on the side of `normal`
    return np.array([-(offset @ m)/(m @ normal), np.degrees(np.arctan2(d @ normal, d @ tangent))])


def circle(image, center, radius):
    """(cx, cy, r) from 32 radial calipers."""
    points = [measure(vm.Caliper.radial(tuple(center), radius, a, 6., 2., LINE_CALIPER), image)
              for a in np.arange(32)*2*np.pi/32]
    points = np.array([p for p in points if np.isfinite(p[0])])
    if len(points) < 16:
        return np.full(3, np.nan)
    try:
        f = vm.fit_circle(points, FIT)
    except ValueError:
        return np.full(3, np.nan)
    return np.array([f.cx, f.cy, f.r])


EDGE_TRACKER = vm.EdgeTracker(vm.EdgeTrackConfig('any', max_offset=6.))
BEAD_TRACKER = vm.BeadTracker(vm.BeadConfig(
    polarity='dark', min_width=3., max_width=14.,
    track=vm.BeadCaliper(max_offset=8., half_width=2., threshold=THRESHOLD),
    measure=vm.BeadCaliper(max_offset=3., half_width=1., step=.5, threshold=THRESHOLD)))


def track_edge(image, prior, closed):
    """The offset from the prior, per station."""
    r = EDGE_TRACKER.track(image, prior, closed=closed)
    return ((r.edge - r.points)*r.normals).sum(1)


def track_bead(image, prior):
    """(points, widths) per station of the refined curve."""
    r = BEAD_TRACKER.track(image, prior)
    return np.asarray(r.center, float), np.asarray(r.width, float)


# Shifts. A `corner` is the top-left pixel of a window in the reference; `cut` takes the
# search region of the current image, displaced by MOVE whole pixels.

def cut(image, corner, size, pad, move=(0, 0)):
    x, y = corner[0] - pad + move[0], corner[1] - pad + move[1]
    return image[y:y + size + 2*pad, x:x + size + 2*pad]


class Shifts:
    """One window of the reference, prepared for every shift operator."""

    def __init__(self, reference, corner):
        self.reference, self.corner = reference, corner
        self.pad = SEARCH + 4
        self.region = np.ascontiguousarray(cut(reference, corner, TEMPLATE, self.pad))
        box = (self.pad, self.pad, TEMPLATE, TEMPLATE)
        self.template = vm.CorrTemplate(self.region, box, vm.CorrTemplateConfig(rotation=False))
        self.models = {}
        try:
            model = vm.ShapeModel(self.region, box, vm.ShapeModelConfig(min_contrast=SHAPE_CONTRAST))
        except ValueError:
            model = None
        self.model = model
        self.matchers = {
            name: vm.ShapeMatcher(vm.ShapeSearchConfig(
                angle_range=(-.2, .2), min_contrast=SHAPE_CONTRAST, refinement=kind))
            for name, kind in (('ShapeMatcher, SingleFit (default)', 'single_fit'),
                               ('ShapeMatcher, LeastSquares', 'least_squares'))}
        c = self.pad + (TEMPLATE - WINDOW)//2
        self.window = (c, c, WINDOW, WINDOW)

    def run(self, image):
        """{method: (dx, dy) or NaN} from the reference to `image`, MOVE taken off; and
        {matcher: angle in degrees}."""
        scene = np.ascontiguousarray(cut(image, self.corner, TEMPLATE, self.pad, MOVE))
        move = np.array(MOVE, float)
        out, angles = {}, {}
        found = vm.find(self.template, scene)
        # The reference's own corner is the pixel (pad, pad); a match gives the centre.
        middle = self.pad + (TEMPLATE - 1)/2
        out['corr.find'] = NAN2 if found is None else np.array([found.x, found.y]) - middle + move
        out['prototype: corr.find, joint parabola'] = (
            NAN2 if found is None else self.joint(scene, found) - middle + move)
        for name, refine in (('corr.displacement, Lucas-Kanade (default)', vm.Refine.lucas_kanade()),
                             ('corr.displacement, quadratic', vm.Refine.none())):
            d = vm.displacement(self.region, scene, vm.DisplacementConfig(
                self.window, (SEARCH, SEARCH), refine))
            out[name] = np.array([d.dx, d.dy]) + move if d.status == 'accepted' else NAN2
        t = vm.TranslationEstimator().estimate(self.region, scene)
        out['TranslationEstimator'] = (np.array(t.shift) + move if t.status == 'accepted' else NAN2)
        out['baseline: phase correlation'] = phase_correlation(self.region, scene) + move
        for name, matcher in self.matchers.items():
            m = self.match(matcher, scene)
            out[name] = NAN2 if m is None else np.array([m.x, m.y]) - self.model.origin + move
            angles[name] = np.nan if m is None else np.degrees(m.angle)
        return out, angles

    def joint(self, scene, found):
        """The same peak as `corr.find`, interpolated by one quadratic in x and y with its
        cross term, where the library puts a parabola along each axis."""
        half = (TEMPLATE - 1)/2
        t = self.region[self.pad:self.pad + TEMPLATE, self.pad:self.pad + TEMPLATE].astype(float)
        t -= t.mean()
        scores = {}

        def score(x, y):
            if (x, y) not in scores:
                w = scene[y:y + TEMPLATE, x:x + TEMPLATE].astype(float)
                if min(x, y) < 0 or w.shape != t.shape:
                    return -1.
                w = w - w.mean()
                scores[x, y] = (t*w).sum()/np.sqrt((t*t).sum()*(w*w).sum() + 1e-9)
            return scores[x, y]

        x, y = np.rint([found.x - half, found.y - half]).astype(int)
        while True:
            r = np.array([[score(x + a, y + b) for a in (-1, 0, 1)] for b in (-1, 0, 1)])
            b, a = np.unravel_index(r.argmax(), r.shape)
            if (a, b) == (1, 1) or r[b, a] <= r[1, 1]:
                break
            x, y = x + a - 1, y + b - 1
        g = .5*np.array([r[1, 2] - r[1, 0], r[2, 1] - r[0, 1]])
        xy = .25*(r[2, 2] - r[2, 0] - r[0, 2] + r[0, 0])
        h = np.array([[r[1, 0] - 2*r[1, 1] + r[1, 2], xy], [xy, r[0, 1] - 2*r[1, 1] + r[2, 1]]])
        if np.linalg.eigvalsh(h)[1] >= 0:
            return NAN2
        return np.array([x, y]) + half - np.linalg.solve(h, g)

    def match(self, matcher, scene):
        found = matcher.find(scene, self.model) if self.model else []
        return found[0] if found else None


def phase_correlation(a, b):
    """The baseline: phase correlation under a Hann window, with a parabola through the peak."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = (np.fft.rfft2(w*(x - x.mean())) for x in (a.astype(float), b.astype(float)))
    c = fb*np.conj(fa)
    r = np.fft.irfft2(c/(np.abs(c) + 1e-9), a.shape)
    y, x = np.unravel_index(r.argmax(), r.shape)

    def refine(k, v):
        lo, mid, hi = v
        d = lo - 2*mid + hi
        return k + (0. if d == 0 else .5*(lo - hi)/d)

    h, wd = r.shape
    dy = refine(y, (r[y - 1, x], r[y, x], r[(y + 1) % h, x]))
    dx = refine(x, (r[y, x - 1], r[y, x], r[y, (x + 1) % wd]))
    return np.array([dx - wd if dx > wd/2 else dx, dy - h if dy > h/2 else dy])
