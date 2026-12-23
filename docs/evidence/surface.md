# Surface inspection

How often a reference learned from good parts finds defective ones, against the difference to one
good part. The headline numbers are in the [performance guide](../performance.md), and the
[surface guide](../surface.md) says how to use it.

## Good and defective parts

**The learned reference beats the difference to one good part on held-out parts: the mean AUC is
higher by 0.113 (95% interval 0.068 to 0.164).** Part of that lead on product Q comes from how its good
and defective parts were recorded, not from defects. With the two affected conditions left out *and* the light
fitted, 0.056 remains (0.004 to 0.114).

Two private products, P and Q, each under three lights: L1 bright field, L2 dome, L3 dark field. A
part is labelled good or defective; no label says where the defect is, or under which light it shows.
The split is by part, by a hash of its name. 26 good and 14 (P) or 16 (Q) defective parts chose the
settings; the numbers below are from one run on the others, 24 good and 28 defective (P), 22 and 33
(Q). The method, the split and the controls are in [the tool](../../tools/surface_eval/README.md).
Images and part names are not distributed.

Each threshold is the one that at most one good development part exceeds. In brackets are 95% intervals.

| Condition | Missed, one part | Missed, learned | False alarms, one part | False alarms, learned | AUC, one part | AUC, learned |
|---|---|---|---|---|---|---|
| P L1 | 17/28 (42–76%) | 15/28 (36–70%) | 1/24 (1–20%) | 0/24 (0–14%) | 0.732 (0.588–0.857) | 0.882 (0.771–0.969) |
| P L2 | 9/28 (18–51%) | 3/28 (4–27%) | 2/24 (2–26%) | 3/24 (4–31%) | 0.891 (0.796–0.964) | 0.923 (0.832–0.988) |
| P L3 | 8/28 (15–47%) | 0/28 (0–12%) | 1/24 (1–20%) | 2/24 (2–26%) | 0.876 (0.771–0.958) | 0.982 (0.946–1.000) |
| Q L1 | 5/33 (7–31%) | 9/33 (15–44%) | 1/22 (1–22%) | 0/22 (0–15%) | 0.948 (0.886–0.988) | 0.967 (0.920–0.997) |
| Q L2 | 11/33 (20–50%) | 6/33 (9–34%) | 3/22 (5–33%) | 1/22 (1–22%) | 0.809 (0.690–0.912) | 0.963 (0.910–0.999) |
| Q L3 | 22/33 (50–80%) | 0/33 (0–10%) | 3/22 (5–33%) | 1/22 (1–22%) | 0.782 (0.645–0.898) | 1.000 (1.000–1.000) |
| P, any light | 2/28 (2–23%) | 0/28 (0–12%) | 4/24 (7–36%) | 4/24 (7–36%) | | |
| Q, any light | 3/33 (3–24%) | 0/33 (0–10%) | 6/22 (13–48%) | 2/22 (3–28%) | | |

Under Q L1 the learned reference missed more parts than the single one at these thresholds. No part
was lost by the shape matcher.

**The recording is a confounder on Q.** The median brightness of the whole part, which finds no
defect, tells good from defective development parts of Q with an AUC of 0.88 under L2 and 0.96 under
L3: under L3 the defective ones are about 8 grey levels darker. An AUC of 1.000 there is not a defect
detector's. Two controls were added after the development run and before the test run:

| AUC, learned minus one part | Test parts |
|---|---|
| All conditions (planned) | +0.113 (0.068 to 0.164) |
| All conditions, light fitted | +0.093 (0.046 to 0.145) |
| Without Q L2 and Q L3 | +0.077 (0.032 to 0.126) |
| Without Q L2 and Q L3, light fitted | +0.056 (0.004 to 0.114) |

**What is visible.** One observer looked at the defective development parts, reduced in size and beside
their deviation maps. A local defect showed on about half of P under L1 and L3 and three quarters
under L2, and on a third to a half of Q. On 3 of 14 parts of P and 8 of 16 of Q none showed under any
light. An alarm on such a part cannot be checked, so the rates above say which *parts* differ, not that
the defect was found.

**How many good parts.** AUC on the test parts, less that of the difference to one good part:

| Good parts | 3 | 5 | 10 | 26 |
|---|---|---|---|---|
| Difference | +0.005 (−0.043 to 0.056) | +0.027 (−0.027 to 0.080) | +0.072 (0.023 to 0.127) | +0.113 (0.068 to 0.164) |

**Settings, on development parts** (a prototype with the same definitions; mean AUC over the six
conditions, five folds, about 21 good parts):

| Variant | AUC |
|---|---|
| Both limits, the absolute one at 2 grey levels per unit of the relative one | 0.937 |
| The absolute one at 0 to 1, or at 4 | 0.939, 0.932 |
| The absolute limit alone | 0.855 |
| With a shift tolerance, in either form | 0.905 to 0.922 |
| With an offset, or gain and offset, fitted | at most 0.928 |
| One defective part among 20 good ones, against 20 good ones | 0.919, 0.945 |
| The same with the extremes of each pixel dropped | 0.935 |
| One defective part among 10 good ones, against 10 good ones | 0.889, 0.919 |
| The same with the extremes of each pixel dropped | 0.869 |

Smoothing changed nothing. Dropping the extremes helps with 20 parts and hurts with 10, and needs
the images again or more memory, so there is no robust variant.

## Known defects on a drawn part

Texture, bars and disks with sharp edges, noise of 3 grey levels, 20 good images. Disks of known contrast,
as a multiple of the noise, at random places. A region of 4 or more pixels is a find, at the limit that 5 of 100 good images
exceed. Each cell is 24 images, so it is uncertain by up to 20%, and about 5% is chance.

| Contrast / noise | 2 px | 5 px | 10 px | 20 px | 40 px |
|---|---|---|---|---|---|
| **Within 0.25 px of its place:** 2 | 4% | 12% | 75% | 100% | 100% |
| 3 | 4% | 92% | 100% | 100% | 100% |
| 5 | 17% | 100% | 100% | 100% | 100% |
| 10 | 71% | 100% | 100% | 100% | 100% |
| **Within 1 px, good images too:** 3 | 12% | 46% | 96% | 100% | 100% |
| 5 | 0% | 92% | 100% | 100% | 100% |
| **Good images within 0.25 px, inspected within 1 px:** 5 | 4% | 12% | 0% | 8% | 21% |
| 10 | 4% | 100% | 100% | 100% | 100% |
| **The same with `shift_tolerance` 1:** 3 | 12% | 67% | 100% | 100% | 100% |
| 5 | 8% | 92% | 100% | 100% | 100% |
| **Light changing by 15% and 10 levels:** 5 | 4% | 4% | 8% | 12% | 8% |
| 10 | 4% | 21% | 29% | 33% | 50% |
| **The same with `fit_light`:** 3 | 8% | 96% | 100% | 100% | 100% |
| 5 | 21% | 100% | 100% | 100% | 100% |
| **5 good images, within 0.25 px:** 3 | 0% | 21% | 54% | 96% | 100% |
| 5 | 8% | 96% | 100% | 100% | 100% |

A contrast equal to the noise is seldom found at any of these sizes. The two options matter when the inspected parts lie, or are lit, as
no good image was; the real parts above were not such a case.

## Thin lines: not in the library

**The rule set beforehand would have let a ridge detector in, and it was overridden after the result was
seen.** The rule: a higher AUC than the absolute difference to a local mean in at least two of three
classes. A ridge detector (Steger), as a prototype in numpy, met it in classes 2 and 4 of
[DAGM 2007](https://doi.org/10.5281/zenodo.12750201) (M. Wieler, T. Hahn and F. A. Hamprecht,
CC BY 4.0), whose defects look like lines. The development images were scored, 300 good and 45 defective
in each class. Every method chose its settings on the same images, so all AUCs are optimistic. In
brackets are 95% intervals.

| Class | Ridge | Local, absolute | Ridge minus it | Local, one side | Ridge minus it |
|---|---|---|---|---|---|
| 2 | 0.596 | 0.564 | +0.032 (−0.078 to 0.142) | 0.672 | −0.076 (−0.187 to 0.036) |
| 4 | 0.559 | 0.490 | +0.069 (−0.034 to 0.175) | 0.527 | +0.031 (−0.093 to 0.153) |
| 6 | 0.646 | 0.947 | −0.300 (−0.378 to −0.224) | 0.947 | −0.300 (−0.378 to −0.224) |

It is left out because both leads are within the noise and near chance, where neither method is of use, and
the one clear difference, in class 6, is against it. "One side" lets the threshold mark only bright or only
dark regions, a choice that the ridge detector has too. It was added after a first look at the results.

The test images were not scored, and neither was the place of the finds or the accuracy of position and
width. A stronger detector can still be judged on them.

## Cost

Instructions per pixel on arm64, 1280×1024:

| Operation | `u8` | `f32` |
|---|---|---|
| `local_stats`, radius 3, 15, 63 | 41, 42, 47 | 141, 141, 150 |
| `local_stats` with a mask, radius 15 | | 167 |
| `ReferenceModel::add` | 10 | |
| `SurfaceInspector::inspect` | 8 | 13 |
| with a mask | 28 | |
| with `fit_light` | 25 | |
| `SurfaceInspector::new`, without and with a shift tolerance of 1 px | 78, 1559 | |
