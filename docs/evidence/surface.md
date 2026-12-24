# Surface inspection

How often a reference learned from good parts finds defective ones, against the difference to one
good part. The headline numbers are in the [performance guide](../performance.md), and the
[surface guide](../surface.md) says how to use it.

## Good and defective parts

**The numbers show that good and defective parts are told apart, not that a defect was found:** a part is
labelled as a whole, and no label says where the defect is or under which light it shows. On held-out parts,
in the four conditions without a known difference in recording, a reference learned from 26 good parts has an
AUC 0.099 above that of the difference to one good part (95% interval 0.062 to 0.135).

Two private products, P and Q, each under a bright field, a dome and a dark field. The split is by part, by
a hash of its name. 26 good and 14 (P) or 16 (Q) defective parts chose the settings and the limits; the
tables are from the others, 24 good and 28 defective (P), 22 and 33 (Q). The method is in
[the tool](../../tools/surface_eval/README.md). Images and part names are not distributed.

| Condition | AUC, one part | AUC, learned | Difference | AUC, brightness alone |
|---|---|---|---|---|
| P, bright field | 0.742 (0.595 to 0.874) | 0.879 | +0.137 (0.038 to 0.237) | 0.598 (0.443 to 0.744) |
| P, dome | 0.892 (0.836 to 0.923) | 0.926 | +0.034 (−0.016 to 0.085) | 0.664 (0.510 to 0.801) |
| P, dark field | 0.838 (0.774 to 0.923) | 0.988 | +0.150 (0.088 to 0.221) | 0.732 (0.588 to 0.866) |
| Q, bright field | 0.865 (0.727 to 0.920) | 0.941 | +0.076 (0.014 to 0.131) | 0.590 (0.420 to 0.745) |
| *Q, dome: recording differs* | 0.846 (0.742 to 0.895) | 0.946 | +0.100 (0.045 to 0.161) | 0.722 (0.583 to 0.848) |
| *Q, dark field: recording differs* | 0.763 (0.612 to 0.879) | 1.000 | +0.237 (0.167 to 0.312) | 0.950 (0.880 to 0.999) |

- **One part:** each of the 26 good development parts in turn; the mean, and in brackets the lowest and
  the highest of them. The choice of that part matters as much as the method.
- **Difference:** learned less one part, with its 95% interval over test parts and over the choice of the one.
- **Brightness alone** is the median of the whole part, which finds no defect. Where it separated the
  *development* parts with an AUC above 0.8, good and defective parts were recorded differently: under Q's dark
  field the defective ones are about 8 grey levels darker. Those two conditions are no evidence for defects.
  Brightness is not at chance in the other four either, least so under P's dark field, and nothing but the
  median brightness was tested, so other differences in recording cannot be excluded.

| Condition | Missed, one part | Missed, learned | False alarms, one part | False alarms, learned | Relative limit |
|---|---|---|---|---|---|
| P, bright field | 16.5/28 (9 to 24) | 15/28 (36–70%) | 2.3/24 (0 to 7) | 0/24 (0–14%) | 8.1 |
| P, dome | 8.8/28 (7 to 10) | 3/28 (4–27%) | 1.3/24 (0 to 4) | 3/24 (4–31%) | 5.8 |
| P, dark field | 11.7/28 (6 to 19) | 1/28 (1–18%) | 1.5/24 (0 to 4) | 2/24 (2–26%) | 5.5 |
| Q, bright field | 12.5/33 (5 to 19) | 12/33 (22–53%) | 1.8/22 (0 to 5) | 0/22 (0–15%) | 6.2 |
| *Q, dome* | 11.6/33 (9 to 14) | 6/33 (9–34%) | 1.4/22 (0 to 3) | 1/22 (1–22%) | 5.7 |
| *Q, dark field* | 18.2/33 (13 to 24) | 1/33 (1–15%) | 2.1/22 (0 to 5) | 0/22 (0–15%) | 5.1 |

The limit is the one that at most one good development part exceeds, with a region of 16 px or more. The absolute
limit is twice the relative one, in grey levels. The percentages are 95% intervals.

**How many good parts.** The difference in AUC over the four conditions without a known difference in recording:

| Good parts | 3 | 5 | 10 | 26 |
|---|---|---|---|---|
| Learned less one part | −0.038 (−0.111 to 0.028) | +0.005 (−0.059 to 0.063) | +0.036 (−0.016 to 0.083) | +0.099 (0.062 to 0.135) |

Up to 10 parts, no gain is certain.

**The test parts were scored twice.** The first run compared with a single good part of each product, which
is one draw from the wide ranges above. The second averages over all of them. By mistake it also
aligned the parts with other edge thresholds of the shape model (600, 250 and 400 for the three lights, in place of
the 800, 150 and 600 chosen on development parts). Both methods and all limits of a run share its alignment.
The learned reference scored an AUC of 0.882, 0.923, 0.982 and 0.967 in the four conditions in the first
run, and 0.879, 0.926, 0.988 and 0.941 in the second; it missed 9 and then 12 of 33 under Q's bright field.

**What is visible.** One observer looked at the defective development parts, reduced in size and beside
their deviation maps. A local defect showed on about half of P under bright and dark field and three quarters
under the dome, and on a third to a half of Q. On 3 of 14 parts of P and 8 of 16 of Q none showed under
any light.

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

The AUC is that of the first run's alignment. Smoothing changed nothing. Dropping the extremes helps with 20 parts and hurts with 10, and needs
the images again or more memory, so there is no robust variant.

## Known defects on a drawn part

Texture, bars and disks with sharp edges, noise of 3 grey levels, 20 good images. The defects are disks at random
places, their contrast a multiple of the noise. Found means a region of 4 px or more above the limit that
5 of 100 good images exceed; the absolute limit is twice the relative one. Each cell is 24 images, so it is
uncertain by up to 20%, and about 5% is chance.

| Images | Relative limit | Contrast / noise | 2 px | 5 px | 10 px | 20 px | 40 px |
|---|---|---|---|---|---|---|---|
| Within 0.25 px of their place | 3.0 | 2 | 4% | 12% | 75% | 100% | 100% |
| | | 3 | 4% | 92% | 100% | 100% | 100% |
| | | 5 | 17% | 100% | 100% | 100% | 100% |
| | | 10 | 71% | 100% | 100% | 100% | 100% |
| Within 1 px, good ones too | 3.5 | 3 | 12% | 46% | 96% | 100% | 100% |
| | | 5 | 0% | 92% | 100% | 100% | 100% |
| Good ones within 0.25 px, inspected within 1 px | 8.4 | 5 | 4% | 12% | 0% | 8% | 21% |
| | | 10 | 4% | 100% | 100% | 100% | 100% |
| The same with `shift_tolerance` 1 | 2.3 | 3 | 12% | 67% | 100% | 100% | 100% |
| | | 5 | 8% | 92% | 100% | 100% | 100% |
| Light changing by 15% and 10 levels | 15.0 | 5 | 4% | 4% | 8% | 12% | 8% |
| | | 10 | 4% | 21% | 29% | 33% | 50% |
| 5 good images, within 0.25 px | 4.8 | 3 | 0% | 21% | 54% | 96% | 100% |
| | | 5 | 8% | 96% | 100% | 100% | 100% |

A contrast equal to the noise is seldom found at any of these sizes.

**Fixed limits.** 20 good images, a contrast of 3 times the noise, regions of 8 px or more. The highest limits
find nothing, and the lowest mark most good images:

| Absolute / relative | 5 px | 10 px | 20 px | 40 px | Good images marked |
|---|---|---|---|---|---|
| 10 / 5 | 0/16 | 0/16 | 0/16 | 0/16 | 0/100 |
| 8 / 4 | 0/16 | 4/16 | 14/16 | 16/16 | 0/100 |
| 6 / 3 | 8/16 | 16/16 | 16/16 | 16/16 | 0/100 |
| 5 / 2.5 | 15/16 | 16/16 | 16/16 | 16/16 | 1/100 |
| 4 / 2 | 16/16 | 16/16 | 16/16 | 16/16 | 63/100 |

**Chance.** The default limits, 0 and 5, on good images of the same part:

| Good images learned | Pixels marked | Largest region in 100 images |
|---|---|---|
| 5 | 0.97% | 4 px |
| 10 | 0.10% | 2 px |
| 20 | 0.01% | 1 px |

## A correction of the light: not in the library

A gain and an offset fitted to each image take a change of light out of the drawn part. But a stain on half of a
small bright area looks like a lower gain. A fit that refuses such an image, when more than a quarter of the
contrast on the dark or the bright side disagrees, also refused 98 of 156 good development images. The fit
that refused nothing lowered the mean AUC on the real parts, by 0.02 on the test parts of the first run.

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

## Thin lines at a chosen width: the rule

The question: does a detector of thin lines, such as scratches and cracks, at a width that the user chooses
find what the library's operators miss? This rule was written, and committed, before a candidate or a
baseline was scored for it. It is binding: the result decides, whatever it is.

**Data.** All settings come from development images. The test images are scored once, with one frozen
candidate.

| Set | What it shows | Development | Test |
|---|---|---|---|
| DAGM 2007, class 2 | A dark line about 4 px wide across a texture of lines in another direction; generated | 300 good, 45 defective | 700, 105 |
| DAGM 2007, class 4 | A faint dark line between the rays of a star; generated | 300, 45 | 700, 105 |
| [DamSegment](https://doi.org/10.17632/z5z6gtt5t4.1) | Photographs of cracks in concrete, 640×640 | 450 images | 1050 |
| DAGM 2007, class 6 | A dark band about 50 px wide. That is no thin line, and a ridge detector is known to lose on it: reported, and not part of the rule | 300, 45 | 700, 105 |

The DAGM test images have never been scored. Those of DamSegment have: a study of
[bead tracking](bead.md#real-data-bead-tracking-on-damsegment-cracks) used the whole set, and one of ridge filters
[as seeds](../../tools/bead_eval/README.md#acquisition-without-a-prior) too. No setting is taken from them.

**A find** is an 8-connected region of pixels above a threshold that is large or long enough. It hits when at
least half of it lies in the mark, widened by 3 px.

**Metrics.**
- *AUC per image*, for DAGM only: DamSegment has no image without a defect. The score of an image is the
  largest threshold at which it still has a find.
- *Found at a fixed false-alarm rate.* DAGM: the share of defective images with a hit, at the threshold
  that 5% of the good images exceed. DamSegment: the share of the centre line of the marks that
  lies within 3 px of a hit, averaged over images, at the threshold that gives one false find per
  400,000 pixels, which is about one per image. Finds on spalling, which DamSegment marks too, count neither way.

**Baselines**, from what the library has: the difference to a local mean, in grey levels or in units of the
local standard deviation; and a top-hat or black-hat. Both on one side, bright or dark, on the smoothed image,
with regions selected by area or by length. Every one of their settings is chosen for each set and each metric.
`ReferenceModel` is no baseline here: no two images show the same surface in the same place, so
there is nothing to learn pixel by pixel.

**The candidate** may adapt to a set only by what a user states: the width, the side and the shortest length.
All else has one value for all sets.

**The interval** is the 95% percentile interval of the paired difference, candidate less baseline, over 4000
bootstrap draws of the images (DAGM: good and defective apart). Every draw finds its own threshold. A lead is **clear of zero** when the whole interval is above zero.

**The detector enters the library when all of this holds on the test images:**
1. In classes 2 and 4, its lead over both baselines is clear of zero, in AUC and in the share found.
2. In classes 2 and 4, it finds at least half of the lines.
3. On DamSegment, the only photographs, its lead over both baselines in the share found is clear of zero.

If one fails, it does not.

**Changed after the development images were scored, and before the test images were:**
- A fourth condition is gone: not clearly worse on rendered scratches on plain metal, a set that was to be
  registered for this. The work was limited to sets registered before. On its development images the candidate
  was ahead, so the change does not help it.
- The first version kept the test images unscored if the best candidate failed on the development images. In
  class 4 a baseline misses 1 of 45 lines there, so that no lead in the share found can be clear of zero. That
  is a limit of 45 images, so the test images decide, with the conditions unchanged.
- All methods leave out the outer 4 px of an image: those of class 4 have a dark frame of one pixel.

## Cost

Instructions per pixel on arm64, 1280×1024:

| Operation | `u8` | `f32` |
|---|---|---|
| `local_stats`, radius 3, 15, 63 | 41, 42, 47 | 141, 141, 150 |
| `local_stats` with a mask, radius 15 | | 167 |
| `ReferenceModel::add` | 10 | |
| `SurfaceInspector::inspect` | 8 | 14 |
| with a mask | 30 | |
| `SurfaceInspector::new`, without and with a shift tolerance of 1 px | 63, 1534 | |
