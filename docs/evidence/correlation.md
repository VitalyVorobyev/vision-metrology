# Template search by correlation

How many copies `corr::find_topk` finds, and how its defaults were chosen. The limits are in
the documentation of `corr::find`.

## Method

Scenes of 1000×800 px hold copies of a template at known places: one copy, or four in every
third scene. The texture is Gaussian-smoothed noise that is a function of real coordinates, so
a turned copy at a fractional position is computed, not resampled. The blur σ is 0.7, 1, 1.5, 2,
3 or 4 px and the grey levels have a standard deviation of 25. A copy counts as found when one
of the `k` best matches, `k` being the number of copies, is within 2 px and 5° of it.
Each number is a share of 288 copies.

In a *look-alike* scene the background repeats the template's own pattern at weight 0.7, with
another texture on it.

## Recall

% found per template size in px, with default settings:

| Scene | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright copies | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| turned copies | 98.3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| look-alike, upright | 88.5 | 96.5 | 92.7 | 95.1 | 95.5 | 85.4 | 93.4 | 99.3 | 93.8 | 98.6 | 99.3 | 100 |
| look-alike, turned | 68.1 | 81.9 | 80.6 | 82.6 | 88.9 | 64.6 | 74.7 | 81.9 | 50.7 | 68.1 | 72.2 | 97.9 |

The worst cell of the turned copies is 24 px at a blur of 4 px, with 92%.

The search of version 0.4.4, whose coarsest level is 8 px and angle step 10°, on the same scenes:

| Scene | 24 | 31 | 32 | 40 | 47 | 48 | 64 | 95 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upright copies | 100 | 100 | 97.9 | 100 | 99.7 | 100 | 96.9 | 100 | 100 | 97.9 | 100 | 98.6 |
| turned copies | 100 | 100 | 93.1 | 99.3 | 99.7 | 99.7 | 87.5 | 98.6 | 100 | 83.0 | 99.0 | 81.9 |
| look-alike, upright | 67.4 | 80.6 | 51.7 | 68.1 | 74.7 | 66.7 | 45.5 | 65.3 | 54.5 | 34.7 | 53.8 | 70.8 |
| look-alike, turned | 91.3 | 91.0 | 58.3 | 79.2 | 82.3 | 80.6 | 59.0 | 70.5 | 70.5 | 50.0 | 64.9 | 68.1 |

The defaults lose more turned copies in look-alike scenes than 0.4.4 did at 24, 31, 48 and 96 px.

What helps in look-alike scenes, on another 144 copies per size:

| Setting | upright, 48 / 64 / 96 / 128 px | turned, 48 / 64 / 96 / 128 px |
|---|---|---|
| default | 83 / 94 / 94 / 97 | 66 / 85 / 63 / 74 |
| `beam_width: 64` | 95 / 97 / 99 / 100 | 89 / 88 / 100 / 100 |
| one level fewer | 96 / 97 / 95 / 96 | 97 / 86 / 87 / 81 |
| `max_levels: 1` | 100 / 100 / 100 / 100 | not measured |

In a 2048×1536 image `beam_width: 64` takes 1.2 to 2 times as long with rotation and 2 to 4
times without. `max_levels: 1` takes about 90 to 500 times as long without rotation.

```bash
cargo test --release -p vision-metrology --test corr_recall -- --ignored --nocapture
```

## How the defaults were chosen

The rule was fixed before the runs: at least 97% of the copies at every size, upright and
turned, on texture that does not resemble the template, and of the settings that reach it the
fastest over all sizes in a 2048×1536 image. The candidates were an angle step at the coarsest
level of 10°, or one that moves the template's pixels by 0.8, 1.2, 1.6, 2.0 or 2.4 px rms, and
a beam of 4, 8 or 16.

- On 144 copies per size, every step but 2.4 px passed, and with 2.0 px every beam.
- The fastest, 2.0 px with a beam of 4, was run once on new scenes and failed: 96.2% of the
  turned copies at 24 px. It was rejected.
- Steps of 1.6 and 2.0 px with beams of 4, 8 and 16 were compared on 576 copies at 24, 48,
  96 and 192 px. All passed by two standard errors, the rejected one with 98.6%. The fastest of
  the others was 2.0 px with a beam of 8.
- The table above is its only run on a third set of scenes.
