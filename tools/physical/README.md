# Lengths and heights on real images

Measures two private sets of images with the library and compares the millimetres with the flat
targets. The rule, the results and their limits are in [the evidence](../../docs/evidence/physical.md).

| File | Holds |
|---|---|
| `targets.py` | finds the targets, with OpenCV and `ringgrid` |
| `camera.py` | calibration with OpenCV, triangulation |
| `table.py` | lengths, heights and mosaics on the table set |
| `laser.py` | heights of the stripe on the laser set |
| `hand_eye.py` | the scale of the laser set's plate from the robot |
| `stats.py` | intervals over whole poses, and the tables |
| `crops.py` | cuts the crops of the test in CI and prints its constants |

`--split dev` runs the poses on which the settings were chosen, and `--split test` the others. The
test split of both sets is spent: a change of a setting needs new images.
