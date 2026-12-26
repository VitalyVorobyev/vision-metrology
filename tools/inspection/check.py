"""Check the frozen development suite without gating on wall-clock time."""
import json
import math
import sys
from pathlib import Path


def check(report):
    # targets, the taught one, and the ones known to be missed
    expected = {"pico2_pcb.png": (42, 6, [20]), "pcb_traces.png": (0, None, []), "bearing.png": (0, None, [])}
    if report.get("proposal_min_score") is not None:
        raise ValueError("the baseline uses one threshold")
    if not math.isclose(report["min_score"], 0.65, abs_tol=1e-7) or report["radius_px"] != 5:
        raise ValueError("unexpected recipe")
    for row in report["scenes"]:
        count, taught, missed = expected.pop(row["image"])
        assigned = [d for d in row["detections"] if d["target"] != taught]
        ids = set(range(count + int(taught is not None))) - {taught, *missed}
        if (row["targets"] != count or row["hits"] != len(ids) or row["taught"] != taught
                or row["extras"] or row["missed"] != missed or row["negative"] != (count == 0)
                or len(assigned) != len(ids) or {d["target"] for d in assigned} != ids
                or any(not (0 <= d["error_px"] <= 5 and abs(d["error_deg"]) < 8)
                       for d in assigned)):
            raise ValueError(f"inspection regression on {row['image']}")
    if expected:
        raise ValueError(f"missing scenes {list(expected)}")


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_text()))
