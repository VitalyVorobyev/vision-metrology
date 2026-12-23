# ADR-0028: Surface inspection: a learned reference and a line detector

- Status: Draft
- Date: 2026-12-23

## Evaluation plan

Written before the first real image was scored. A change after that is marked as one.

### Question 1: does a reference learned from good parts beat one good image?

**Data.** Two private products, P and Q, each photographed under three lights (bright field, dome,
dark field), with a label per part, good or defective: 50 and 42 parts of P, 48 and 49 of Q. There
is no label of where a defect is, or in which light it shows.

**Split, by part.** Within each product and label, parts are ranked by
`sha256("surface-v1|<product>|<good or defective>|<part>")`, where `<part>` is the file stem. The first 26 good parts and the first third (rounded) of the
defective parts are for development, the rest are the test parts. All lights of a part stay on one
side.

**Alignment.** One shape model per product and light, taught on the first good development part, with
one rigid body in it. A part that is not found counts as an alarm, and is reported.

**Decision.** One part under one light raises an alarm when at least one 8-connected region of `A` or
more pixels deviates. A *miss* is a defective part without an alarm, a *false alarm* a good part with
one. The *score* of a part is the largest threshold at which it still raises an alarm. A second table
takes the alarm of a part under any of its three lights.

**Methods.**
- Baseline: the difference to the taught part, a fixed threshold in grey levels, with its own choice of
  `A`, of smoothing and of light correction.
- Learned: mean and spread of the good development parts, with an absolute and a relative rule.

**Settings chosen on development parts**, for the two methods with equal effort: the area `A`; a
Gaussian smoothing before the comparison; light correction (none, offset, gain and offset); the ratio
of the two rules; the shift tolerance and how it is provided (the spread learned with shifted copies, or the
local range of the reference); plain or robust statistics; the inspected region. The values are common to
all products and lights. Choice: the mean over the six conditions of the area under the ROC curve (AUC),
where every good part is scored against a reference that did not see it (five folds). Ties go to the
simpler setting.

**Threshold.** Per product, light and method: the smallest at which at most 1 of the 26 good
development parts, scored in folds, raises an alarm.

**The test run** is one run with frozen settings and the reference learned from all 26 good
development parts:
- misses and false alarms per product and light, with 95% Wilson intervals;
- AUC per product and light, with 95% bootstrap intervals over parts;
- **the primary result: the difference in AUC between the two methods, averaged over the six
  conditions**, with a bootstrap interval over parts that keeps the lights of a part together. The learned
  reference beats the baseline only if that interval lies above 0;
- the same with the first 3, 5 and 10 good parts.

What is visible is judged by eye on the defective *development* parts only.

**Frozen after the development run, before the test run.** Baseline: `A` = 4, no smoothing, no light
correction. Learned: `A` = 16, absolute limit = 2 grey levels times the relative one, no smoothing, no
light correction, no shift tolerance, plain mean and spread. Region: the part without its moving body.

**Added after the development run, before the test run.** On development parts of Q the median brightness
of the whole part alone separates good from defective: they were recorded differently, or are of another
lot. A lead there does not show that defects are found. The primary result stays as planned, and two
controls stand beside it: the learned reference with the light fitted, and the primary result without the
conditions in which brightness alone has an AUC above 0.8 on development parts.

### Question 2: does a ridge detector beat a local threshold on line-like defects?

**Data.** DAGM 2007 (CC BY 4.0), the classes 2, 4 and 6: those of the six development classes whose published
example shows a line. Artificial 512×512 textures with one labelled defect in each defective image.
Classes 7 to 10 stay untouched, as its authors ask. The split is `make_split.py`'s: 30% development, by
image, within class and label.

**Methods.** The ridge detector, scored by the strength of its strongest line of at least a minimum
length; the baseline is the absolute difference to a local mean, scored as in question 1.
Both choose their settings per class on development images by AUC, because each class is its own inspection task.

**Report** on the test images, once: AUC, misses and false alarms at the threshold that 5% of the good
development images exceed, and the share of defective images whose strongest line or region lies on the labelled
defect.

### Synthetic truth

Textured parts with known defects of 1 to 10 times the noise and 2 to 40 px, each part shifted by up to
1 px: detection rate per contrast and size at a stated number of false regions per image. For lines: position and
width against the truth, over the ratio of line width to scale and over unequal sides.

### What enters the library

- The learned reference, if on development parts its AUC is above the baseline's.
- The ridge detector, if on development images its AUC is above the local threshold's in at least two of
  the three classes.
- An option (robust statistics, light correction, either form of shift tolerance) only if it changes a result
  above. Of two forms that do the same, the cheaper.
