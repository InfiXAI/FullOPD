"""Validate the benchmark summary and 9-teacher loss CSVs."""
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = [
    "t_rollout",
    "t_teacher_exposed",
    "t_learner_recompute",
    "t_learner_backbone",
    "t_learner_kl_and_head",
    "t_weight_sync",
    "t_lifecycle",
]


def read(name):
    with (ROOT / "data" / name).open() as f:
        return list(csv.DictReader(f))


def main():
    summary = read("summary.csv")
    expected = {
        (f, length, n)
        for f in ("fullopd", "slime-sampled", "verl", "kdflow")
        for length in (4096, 32768)
        for n in (1, 2, 4)
    }
    assert len(summary) == 24
    assert {(r["framework"], int(r["response_tokens"]), int(r["teachers"])) for r in summary} == expected
    for r in summary:
        for k in PHASES + ["mean_step_s", "learner_cuda_allocated_peak_gib"]:
            v = float(r[k])
            assert math.isfinite(v) and v >= 0
        phase_sum = sum(float(r[k]) for k in PHASES)
        assert math.isclose(phase_sum, float(r["mean_step_s"]), abs_tol=1e-3), (r["framework"], phase_sum, r["mean_step_s"])

    points = defaultdict(dict)
    for r in read("loss_history.csv"):
        v = float(r["reverse_kl"])
        assert math.isfinite(v) and v >= 0
        step = int(r["step"])
        assert r["series"] not in points[step]
        points[step][r["series"]] = v
    assert set(points) == set(range(95))
    expected_series = {"total"} | {f"T{i}" for i in range(1, 10)}
    for step, pt in points.items():
        assert set(pt) == expected_series
        assert abs(pt["total"] - sum(v for k, v in pt.items() if k != "total")) < 1e-5, step

    forbidden = re.compile(r"/Users/|/work/|/lustre/|wandb\.ai|10\.(?:\d{1,3}\.){2}\d{1,3}", re.I)
    for path in (ROOT / "data").glob("*"):
        assert not forbidden.search(path.read_text()), f"Internal identifier in {path.name}"

    print("PASS: 24 benchmark cases, 95-step 9-teacher loss history, and anonymization checks.")


if __name__ == "__main__":
    main()
