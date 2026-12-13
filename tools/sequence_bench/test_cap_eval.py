"""Known-geometry checks for the public sequence end measurements."""
import numpy as np
import pytest

from cap_eval import errors, evaluate
from generate import generate


@pytest.mark.parametrize('name,at_cut', [
    ('cap-half-disc', None), ('cap-flat', 'weak'), ('cap-skewed', 'weak'),
    ('cap-clipped', 'unobserved'), ('cap-distractor', None),
])
def test_cap_presets(tmp_path, name, at_cut):
    pytest.importorskip('vision_metrology')
    generate(name, tmp_path)
    exact, = evaluate(tmp_path)
    assert exact['reject'] == at_cut
    if at_cut:
        assert exact['bias_px'] is None and exact['missing'] == exact['rays']
    else:
        assert exact['missing'] == 0 and exact['max_abs_px'] < 0.2
    inset, = evaluate(tmp_path, 5.)
    if name == 'cap-clipped':
        assert inset['reject'] == 'unobserved'
        assert inset['missing'] == inset['rays'] and inset['sigma_px'] is None
    else:
        assert inset['reject'] is None and inset['missing'] == 0
        assert abs(inset['bias_px']) < 0.16 and inset['sigma_px'] < 0.52
        assert inset['max_abs_px'] < 1.9


def test_dark_cap_and_visibility(tmp_path):
    pytest.importorskip('vision_metrology')
    from PIL import Image
    import json

    path = generate('cap-half-disc', tmp_path, invert=True)
    row, = evaluate(tmp_path)
    assert row['max_abs_px'] < 0.2
    frame = json.loads(path.read_text())['frames'][0]
    with Image.open(tmp_path / frame['image']) as image:
        Image.new('L', image.size, 0).save(tmp_path / frame['visibility'])
    row, = evaluate(tmp_path)
    assert row['reject'] == 'unobserved'
    assert row['missing'] == row['rays']


def test_signed_radius_excludes_anchors_and_missing_rays():
    # Unit semicircle approximated by a diamond. Central radius is one.
    label = dict(chord=[[0, -1], [0, 1]], rim=[[0, -1], [1, 0], [0, 1]], kind='half_disc')
    rim = [[0, -1], [9, 0], [0.75, 0], [9, 0], [0, 1]]
    metric, err = errors(label, rim, [1, np.nan, 1, np.nan, 1], 0.)
    assert metric == 'radial'
    assert err == pytest.approx([-0.25])
