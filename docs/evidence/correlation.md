# Template search by correlation

How many copies `corr::find_topk` finds, and how its defaults were chosen. The limits are in
the documentation of `corr::find`.

## Method

Scenes of 1000×800 px hold copies of a template at known places: one copy, or four in every
third scene. The texture is Gaussian-smoothed noise that is a function of real coordinates, so
a turned copy at a fractional position is computed, not resampled. The blur σ is 0.7, 1, 1.5, 2,
3 or 4 px and the grey levels have a standard deviation of 25. A copy counts as found when one
of the `k` best matches, `k` being the number of copies, is within 2 px and 5° of it.

In a *look-alike* scene the background repeats the template's own pattern at weight 0.7, with
another texture on it.

Each number is the share of 576 copies, in 8 blocks of 72 with their own scenes. The standard
deviation between blocks is the spread to expect from another choice of 72 copies. A decimal
is given only where rounding would hide a lost copy.

## Recall

% found per template size in px, with default settings:

| Scene | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright copies | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| turned copies | 99.8 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| look-alike, upright | 99 | 100 | 100 | 100 | 100 | 98 | 100 | 100 | 100 | 100 | 100 | 100 |
| look-alike, turned | 92 | 97 | 97 | 96 | 99.5 | 91 | 100 | 100 | 99.8 | 100 | 100 | 99.7 |
| spread of the last row | 4 | 3 | 3 | 2 | 1 | 3 | 0 | 0 | 0.5 | 0 | 0 | 0.6 |

The hardest scenes are turned copies of 24 px templates among look-alikes at a blur of 0.7 px:
54% are found.

With one search, `beam_width: Some(8)`, look-alikes hide many copies, and a wrong place comes
back in their stead:

| Scene | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| look-alike, upright | 90 | 94 | 94 | 95 | 97 | 88 | 94 | 98 | 95 | 96 | 98 | 100 |
| look-alike, turned | 70 | 81 | 82 | 82 | 88 | 59 | 69 | 83 | 49 | 62 | 68 | 98 |

Version 0.4.4, whose coarsest level is 8 px and angle step 10°, on the same scenes:

| Scene | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright copies | 99.7 | 100 | 98 | 100 | 100 | 100 | 99 | 100 | 100 | 99.5 | 100 | 99 |
| turned copies | 100 | 100 | 92 | 99 | 100 | 99.8 | 89 | 99 | 99 | 85 | 99.7 | 84 |
| look-alike, upright | 73 | 83 | 52 | 63 | 77 | 67 | 44 | 72 | 56 | 36 | 46 | 69 |
| look-alike, turned | 86 | 91 | 60 | 74 | 84 | 76 | 56 | 74 | 66 | 46 | 60 | 67 |

## Time

Time of `corr::find` divided by that of 0.4.4, in a 2048×1536 image, for templates of these
sizes in px. Below 1 is faster. It is the CPU time of one thread, the best of two runs with
rotation and nine without, both versions in turn on the same scenes.

A result that stands out, on texture that does not resemble the template:

| | 16 | 20 | 23 | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright | 1.3 | 1.6 | 2.3 | 0.2 | 0.2 | 1.1 | 1.3 | 1.8 | 0.2 | 0.5 | 0.7 | 0.1 | 0.2 | 0.05 | 0.04 |
| with rotation | 1.2 | 1.2 | 1.4 | 0.07 | 0.07 | 1.2 | 1.0 | 1.2 | 0.07 | 0.9 | 1.2 | 0.1 | 0.4 | 0.1 | 0.2 |

A result in doubt, which is searched twice. The scene does not hold the target:

| | 16 | 20 | 23 | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright | 2.8 | 3.4 | 4.3 | 0.5 | 0.5 | 3.1 | 3.6 | 4.8 | 1.0 | 2.6 | 4.6 | 1.6 | 1.3 | 0.9 | 0.7 |
| with rotation | 2.3 | 2.3 | 2.5 | 0.1 | 0.1 | 2.2 | 2.1 | 2.6 | 0.3 | 3.9 | 3.8 | 1.5 | 5.7 | 3.5 | 4.9 |

Among look-alikes the time is near the first table or the second, as the scene has it. In the
one scene per size that was timed with rotation, 64 px took 3.3 times as long as 0.4.4 and
128 px 4.0 times, both searched twice.

## To repeat it

```bash
sweep="cargo test --release -p vision-metrology --test corr_recall -- --ignored --nocapture"
$sweep recall_sweep                    # the first table
RECALL_BEAM=8 $sweep recall_sweep      # the second
RECALL_REPEATS=5 $sweep time_sweep     # wall-clock ms, on an idle machine
```

`RECALL_SIZES`, `RECALL_TURNED`, `RECALL_BLOCKS`, `RECALL_SEED` and `RECALL_LEVELS` select other
scenes and settings. The rows for 0.4.4 are the same test at the tag `v0.4.4`, without its line
that sets `beam_width`.

## How the defaults were chosen

Every rule was fixed before its runs.

**The angle step and the first beam:** at least 97% of the copies at every size, upright and
turned, on texture that does not resemble the template, and of the settings that reach it the
fastest over all sizes in a 2048×1536 image. The candidates were an angle step at the coarsest
level of 10°, or one that moves the template's pixels by 0.8, 1.2, 1.6, 2.0 or 2.4 px rms, and
a beam of 4, 8 or 16.

- On 144 copies per size, every step but 2.4 px passed, and with 2.0 px every beam.
- The fastest, 2.0 px with a beam of 4, was run once on new scenes and failed: 96% of the
  turned copies at 24 px. It was rejected.
- Steps of 1.6 and 2.0 px with beams of 4, 8 and 16 were compared on 576 copies at 24, 48,
  96 and 192 px. All passed by two standard errors, the rejected one with 99%. The fastest of
  the others was 2.0 px with a beam of 8.

**The second search:** in look-alike scenes, no size may lose copies against 0.4.4, by two
standard errors of the paired difference and by 3 points. On other texture 97% must be found.
Of the settings that pass, the fastest on that other texture, and within 2% of it the one with
the higher recall among look-alikes. The leads were compared in a prototype on corrmatch, as
the test cannot set them. The candidates were beams of 64, 128 and 256; a lead over
the next place of less than 0.05, 0.1, 0.15, 0.2 or 0.3; and a second search also for scores
under 0.8 or 0.9, or not.

- They were compared on 432 copies at 24, 31, 48, 64, 96, 128 and 192 px. A beam of 64 lost
  copies at 31 px. All with 128 or 256 passed.
- Searching again for a low score found no more copies: a search that lost the target ends on
  places that score alike, so the lead is small already.
- 128 and 256 with a lead of 0.05 were the fastest, within 1% of each other. 256 found 99%
  among look-alikes and 128 found 98%.
- The first table is the only run of that choice on new scenes. It passes
  at every size.
