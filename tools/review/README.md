# Review results by eye

A local page that shows what the library finds on real images and keeps your remarks. Each remark
has a place, a category and the command that makes the result again, so it can become a test.

## Start

Once, and after a change of the page or of the Rust code:

```bash
(cd tools/review/app && bun install && bun run build)
uv sync --project lab/backend --reinstall-package vision-metrology
```

Then:

```bash
uv run --project lab/backend python tools/review/run.py      # every case; under a minute
uv run --project lab/backend python tools/review/server.py   # opens http://127.0.0.1:8767
```

Read the question, look, and press **1** good, **2** acceptable or **3** wrong. The page goes on to
the next case. For a remark, click a place or drag a box, then press the letter of what is wrong.
**H** hides the results, **X** shows the other run, **?** lists every key. Feedback is saved as you
work, and two windows on one case keep the remarks of both. Under "Settings of this run", change a
value and run the case again.

```bash
uv run --project lab/backend python tools/review/summarize.py   # every remark, with its command
```

## Compare two versions

Run the cases from two environments. The page shows the two runs in turn or side by side.

```bash
uv run --no-project --with vision-metrology==0.5.0 --with pillow python tools/review/run.py --name 0.5.0
```

An operator that fails, for instance because an older version lacks a setting, is shown with its
message.

A stored result never changes. The same name again adds only the cases that the run lacks; other
settings, another image or another build need another name, and without `--name` the tool finds a
free one.

## Files

| Path | Holds | In git |
|---|---|---|
| `cases/<id>.json` | an operator, an image with its SHA-256, settings, the area to open at, one question | yes |
| `runs/<name>/<id>.json` | the complete result, in pixels of the image | no |
| `feedback/<id>.json` | verdict, remarks, and the library, settings and image of the runs they are about | yes |

`operators.py` has one function per operator. Nothing there or in the page thins or limits a
result: a gap on the screen is a gap in the result.

**Private cases** have the same three folders in `tools/private/review-cases/` of the main checkout
(`--private DIR` names another). The tool writes nothing about them anywhere else, and refuses to
write where git does not ignore it. `summarize.py --public` leaves them out.

## Add a case

Copy a file of the same operator in `cases/` and give it a new `id`, which is also its file name.

- `image`: a file in `docs/assets/sources/`, or a development image of a
  [registered data set](../datasets/README.md) as `data/<set>/...`. The tool refuses any other image
  in a public case. A private case has an absolute path.
- `sha256`: `shasum -a 256 <image>`.
- `settings`: only what differs from the defaults in `operators.py`.
- `area`: `[x, y, width, height]` to open at.
- `question`: one plain question, for which "good" means yes.
- Optional: `region` (whole pixels) runs the operator on a part of the image, `show` names the
  layers to show at first, `gain` brightens a dark picture on the screen, and `inputs` holds the
  good images and the `part` of `surface`, or the `prior` curve of `ribbon`.

Choose images that are likely to fail.

## Tests

```bash
uv run --project lab/backend --with pytest pytest tools/review -q
(cd tools/review/app && bun run lint && bun run test && bun run build)
```
