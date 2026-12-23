"""The harness on drawn images, where the answer is known. Needs no data."""
import numpy as np
import pytest

import operators as op
import places
import run
import stats
import synthetic
from reduce import average, offsets, quantize, to_output, to_source

N = 4
IJ = offsets(N)


def texture(x, y):
    """Smooth, with structure in every direction; `x` and `y` in source pixels."""
    return (128 + 30*np.sin(.061*x + .023*y) + 25*np.sin(.017*x - .071*y + 1)
            + 20*np.sin(.045*x + .052*y + 2) + 15*np.sin(.083*x - .037*y + .5))


@pytest.fixture(scope='module')
def reduced():
    y, x = np.mgrid[:600, :600].astype(float)
    source = texture(x, y)
    return source, [quantize(average(source, N, i, j)) for i, j in IJ]


def test_positions_map_to_the_pixels_that_were_averaged():
    y, x = np.mgrid[:64, :64].astype(float)
    for i, j in offsets(8):
        mean_x, mean_y = average(x, 8, i, j), average(y, 8, i, j)
        assert np.allclose(to_output([mean_x[2, 3], mean_y[2, 3]], 8, i, j), [3, 2])
        assert np.allclose(to_source([3, 2], 8, i, j), [mean_x[2, 3], mean_y[2, 3]])


def test_a_known_shift_comes_out_as_no_error(reduced):
    _, images = reduced
    window = op.Shifts(images[0], (40, 40))
    for (i, j), image in zip(IJ, images):
        found, _ = window.run(image)
        d = found['corr.displacement, Lucas-Kanade (default)']
        assert np.abs(d - (-i/N, -j/N)).max() < .01, (i, j, d)
    # The opposite sign is the mistake to catch.
    assert np.abs(d - (i/N, j/N)).max() > .5


def test_an_oracle_has_no_error_and_a_locked_one_is_seen():
    truth = 37.3
    exact = [to_output([truth, 0], N, i, j)[0] for i, j in IJ]
    back = [to_source([p, 0], N, i, j)[0]/N for p, (i, j) in zip(exact, IJ)]
    counts, (amplitude, scatter, rms) = stats.place(back, IJ, N, False)
    assert counts == (16, 0, 0) and max(amplitude, scatter, rms) < 1e-9
    locked = [p - .05*np.sin(2*np.pi*p) for p in exact]
    back = [to_source([p, 0], N, i, j)[0]/N for p, (i, j) in zip(locked, IJ)]
    _, (amplitude, _, _) = stats.place(back, IJ, N, False)
    assert abs(amplitude - .05) < 1e-6


def test_noise_alone_is_scatter_and_not_a_phase_bias():
    rng = np.random.default_rng(3)
    squares = [stats.harmonic(rng.normal(0, .1, 16), IJ, N) for _ in range(4000)]
    square, variance = np.mean(squares, axis=0)
    assert abs(variance - .01) < 5e-4 and abs(square) < 3e-4


def test_gross_and_lost_measurements_are_counted_apart():
    e = np.zeros(16)
    e[3], e[7] = 2., np.nan
    counts, (amplitude, scatter, rms) = stats.place(e, IJ, N, True)
    assert counts == (16, 1, 1) and max(amplitude, scatter, rms) < 1e-9
    e[:5] = np.nan
    assert np.isnan(stats.place(e, IJ, N, True)[1][0])


def test_a_turned_scene_gives_the_angle_and_the_position():
    """It bounds the resampling error too, which is in these numbers."""
    y, x = np.mgrid[:1200, :1200].astype(np.float32)
    source = np.full(x.shape, 60, np.float32)
    rng = np.random.default_rng(1)
    for cx, cy, r in zip(*rng.uniform(0, 1200, (2, 60)), rng.uniform(20, 60, 60)):
        source += 60*synthetic.step(r - np.hypot(x - cx, y - cy)).astype(np.float32)
    source = np.minimum(source, 250)
    rec, key = run.Record(), (N, 'box', 0)
    run.turned(rec, key, source, quantize(average(source, N, 0, 0)), N,
               {'corners': [(110, 110)]}, np.random.default_rng(0))
    e = np.array(rec.rows[(*key, 'turned', 'ShapeMatcher, LeastSquares', 'raw')])
    assert np.abs(e[:, :2]).max() < .02 and np.abs(e[:, 2]).max() < .03, e


def test_places_and_calipers_on_a_drawn_scene():
    source, circles = synthetic.scene(0, rows=2, columns=2)
    rng = np.random.default_rng(0)
    chosen = places.choose(source, N, rng)
    assert chosen['clean'] and chosen['lines']
    images = [quantize(average(source, N, i, j)) for i, j in IJ]
    for point, normal in chosen['lines']:
        e = [op.line(im, to_output(point, N, i, j), normal, places.LINE_HALF)[0] for (i, j), im in zip(IJ, images)]
        counts, (_, _, rms) = stats.place(e, IJ, N, False)
        assert counts[1:] == (0, 0) and rms < .08
    x, y, r = circles[0]
    for (i, j), image in zip(IJ, images):
        cx, cy, radius = op.circle(image, to_output((x, y), N, i, j), r/N)
        assert np.hypot(*(to_source((cx, cy), N, i, j) - (x, y)))/N < .02 and abs(radius - r/N) < .03
