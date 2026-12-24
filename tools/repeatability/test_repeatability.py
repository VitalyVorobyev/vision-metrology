"""The tools on data of known truth: a drawn part, and drawn numbers. No private data."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402
import measure  # noqa: E402


def test_the_model_separates_error_and_parts():
    rng = np.random.default_rng(1)
    own = np.array([0.1, 0.3, 0.2])
    y = np.array([5.0, 7.0, -2.0]) + rng.normal(0, 0.5, (4000, 1)) + rng.normal(0, own, (4000, 3))
    error, part, per_light = analyse.lights_model(y)
    assert abs(math.sqrt(error) - math.sqrt((own**2).mean())) < 0.01
    assert abs(math.sqrt(part) - 0.5) < 0.02
    assert np.allclose(np.sqrt(per_light), own, atol=0.03)


def test_moved_moves_a_blob_as_stated():
    y, x = np.mgrid[0:160, 0:200]
    blob = lambda cx, cy: 20 + 180*np.exp(-((x - cx)**2 + (y - cy)**2)/(2*4.0**2))
    image = np.rint(blob(90.0, 70.0)).astype(np.uint8)
    deg, tx, ty = 48.1, 5.12, 1.77
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    dx, dy = 90.0 - 99.5, 70.0 - 79.5
    truth = blob(c*dx - s*dy + 99.5 + tx, s*dx + c*dy + 79.5 + ty)
    assert np.abs(measure.moved(image, (deg, tx, ty)) - truth).max() < 2


def draw(radius, dark, bright, rng):
    """A plate of 150 x 90 px with a hole, blurred as a lens does, with noise."""
    y, x = np.mgrid[0:180, 0:240].astype(float)
    x -= 120.3 + rng.uniform(-1, 1)
    y -= 90.2 + rng.uniform(-1, 1)
    inside = np.minimum(np.minimum(75 - np.abs(x), 45 - np.abs(y)), np.hypot(x + 20, y) - radius)
    covered = 1/(1 + np.exp(-1.5*inside))
    image = bright + (dark - bright)*covered + rng.normal(0, 1, (180, 240))
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def test_the_chain_on_a_drawn_part(tmp_path):
    rng = np.random.default_rng(2)
    radii = [20 + 0.4*math.sin(2.4*k) for k in range(12)]
    lights = {"a": (40, 200), "b": (60, 160), "c": (190, 50)}
    manifest = {"teach": "0", "lights": {}, "bodies": {"plate": {
        "roi": [35, 35, 170, 110], "mask": [[255, [[35, 35], [205, 35], [205, 145], [35, 145]]]]}}}
    for name, (dark, bright) in lights.items():
        frames = {}
        for k, r in enumerate(radii):
            frames[str(k)] = str(tmp_path/f"{name}{k}.png")
            Image.fromarray(draw(r, dark, bright, rng)).save(frames[str(k)])
        manifest["lights"][name] = {"floor": {"plate": 200}, "frames": frames}
    out = {k: {"polarity": "falling" if k == "c" else "rising"} for k in lights}
    into = {k: {"polarity": "rising" if k == "c" else "falling"} for k in lights}
    line = lambda a, b: {"body": "plate", "kind": "line", "a": a, "b": b, "calipers": 8,
                         "half_len": 7, "half_width": 3, "loss": 0.5, "lights": out}
    manifest["features"] = {
        "hole": {"body": "plate", "kind": "circle", "center": [100, 90], "radius": 20,
                 "calipers": 12, "half_len": 7, "half_width": 3, "loss": 0.5, "lights": into},
        "top": line([190, 45], [50, 45]), "bottom": line([50, 135], [190, 135])}
    manifest["dimensions"] = {"hole diameter": ["diameter", "hole"],
                              "plate height": ["gap", "top", "bottom"],
                              "hole to top": ["point to line", "hole", "top"]}
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    run = lambda *args: subprocess.run([sys.executable, *map(str, args)], check=True, text=True,
                                       capture_output=True).stdout
    for split in ("dev", "test"):
        run(HERE/"measure.py", path, "--split", split, "--jobs", 2, "--out", tmp_path/split)
    table = analyse.read([tmp_path/"dev", tmp_path/"test"])
    truth = {"plate height": 90.0, "hole to top": 45.0}
    for (light, variant), rows in table.items():
        for part, r in rows.items():
            for d, v in r["values"].items():
                true = truth.get(d, 2*radii[int(part)])
                assert abs(v[0] - true) < 0.12, (
                    light, variant, part, d, v, true)
    frozen = analyse.freeze(table, manifest)
    dim = analyse.Dimension(table, "hole diameter", manifest, frozen)
    assert len(dim.parts) == 12
    assert abs(dim.part - 2*np.std(radii, ddof=1)) < 0.02
    assert dim.error < 0.05
    frozen_path = tmp_path/"frozen.json"
    run(HERE/"analyse.py", tmp_path/"dev", "--manifest", path, "--freeze", frozen_path)
    text = run(HERE/"analyse.py", tmp_path/"test", "--manifest", path, "--frozen", frozen_path)
    assert "hole diameter" in text


def test_a_wrong_edge_is_counted():
    """One value 3 px off under one light is wrong, and the check of its nominal value sees it."""
    feature = {"n": 8, "used": 8, "status": "converged"}
    manifest = {"lights": dict.fromkeys("abc"), "dimensions": {"d": ["diameter", "f"]}}
    table = {(lt, analyse.BASE): {str(p): {
        "light": lt, "features": {"f": feature},
        "values": {"d": [10 + 0.01*p + 3*(p == 4 and lt == "b"), 0.01]}} for p in range(9)}
        for lt in "abc"}
    frozen = {"d": dict.fromkeys("abc", [10.0, 1.0])}
    dim = analyse.Dimension(table, "d", manifest, frozen)
    count = analyse.failures(table, "d", dim)
    assert count["b"]["wrong"] == 1 and count["b"]["nominal value"] == 1
    assert count["b"]["wrong, accepted"] == 0 and count["a"]["wrong"] == 0
