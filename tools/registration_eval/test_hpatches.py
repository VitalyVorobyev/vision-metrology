"""HPatches evaluator geometry, on synthetic images; the dataset itself is not needed."""
import numpy as np

import hpatches as hp


def test_the_local_translation_and_the_departure_from_it():
    t, departure = hp.local_translation(np.array([[1, 0, 2.5], [0, 1, -1.], [0, 0, 1]]), (10, 20))
    assert np.allclose(t, [2.5, -1.]) and departure < 1e-9
    c, s = np.cos(.01), np.sin(.01)
    _, departure = hp.local_translation(np.array([[c, -s, 3.], [s, c, 1.], [0, 0, 1]]), (0, 0))
    assert departure > 1


def test_rectified_crop_follows_the_known_map():
    y, x = np.mgrid[:300, :500].astype(float)
    image = 100 + 30*np.sin(x*.21 + y*.13) + 20*np.cos(x*.07 - y*.19)
    m = hp.known_map('none', np.random.default_rng(1), 0.)
    current, valid = hp.rectified(image, np.eye(3), (40, 60), m)
    assert valid.all()
    p = np.array([100., 50.])
    q = m[:2, :2] @ p + m[:2, 2]
    expected = image[int(p[1]) + 60, int(p[0]) + 40]
    assert abs(hp.map_coordinates(current, [[q[1]], [q[0]]], order=3)[0] - expected) < .5
