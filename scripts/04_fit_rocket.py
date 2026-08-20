"""Fit the ROCKET baseline to the raw waveform, leave-one-subject-out.

Resumable. A full run is hours long, so each contrast and seed writes its
per-window scores first and appends to the ledger second; a ledger row therefore
always implies its scores exist, never the reverse. On startup every combination
already in the ledger is skipped, so an interrupted run continues where it
stopped and a partially written one is simply redone.

Needs the raw export, which is not distributed with this repository. The results
of the original run ship under results/, so the comparison against LightGBM can
be re-tested without refitting anything.

    python scripts/04_fit_rocket.py            # everything outstanding
    python scripts/04_fit_rocket.py --status   # what is done
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaze_dwi.config import (CONTRASTS, DRIVES, FEATURES_PATH, GAZE_COLS,
                             RAW_GAZE_CSV, RESULTS, ROCKET_N_KERNELS,
                             SEEDS)  # noqa: E402
from gaze_dwi.models import rocket_loso  # noqa: E402
from gaze_dwi.stats import per_subject_auc  # noqa: E402

LEDGER = RESULTS / "rocket_auc_ledger.csv"
SCORES_DIR = RESULTS / "rocket_window_scores"
COLUMNS = ["contrast", "seed", "subject", "n_windows", "n_pos", "n_neg",
           "per_subject_auc", "n_kernels"]


def completed() -> set[tuple[str, int]]:
    if not LEDGER.exists():
        return set()
    done = pl.read_csv(LEDGER)
    return {(r["contrast"], int(r["seed"]))
            for r in done.select(["contrast", "seed"]).unique().iter_rows(named=True)}


def append(rows: list[dict]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LEDGER.exists()
    with LEDGER.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true",
                        help="report progress and exit")
    parser.add_argument("--seeds", type=int, default=len(SEEDS),
                        help="how many seeds to run")
    args = parser.parse_args()

    seeds = SEEDS[:args.seeds]
    done = completed()

    if args.status:
        print(f"ledger: {LEDGER if LEDGER.exists() else '(not created yet)'}")
        for contrast in CONTRASTS:
            finished = sorted(s for c, s in done if c == contrast)
            print(f"  {contrast}: {len(finished)}/{len(seeds)} seeds {finished}")
        return

    if not RAW_GAZE_CSV.exists():
        raise SystemExit(
            f"{RAW_GAZE_CSV} not found.\n"
            "Fitting ROCKET needs the raw recordings, which are not distributed "
            "with this repository; see data/README.md. The results of the "
            "original run are already in results/."
        )

    grid = pl.read_parquet(FEATURES_PATH)
    raw = (pl.scan_csv(RAW_GAZE_CSV, infer_schema_length=10_000)
           .filter(pl.col("Drive").is_in(DRIVES))
           .select(["Subject", "Drive", *GAZE_COLS])
           .collect(engine="streaming"))
    X, subjects, drives, window_ids = rocket_loso.build_windows(raw, grid)
    print(f"{X.shape[0]} windows of {X.shape[2]} samples over {X.shape[1]} channels")

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    for contrast, spec in CONTRASTS.items():
        keep = np.isin(drives, spec["drives"])
        y = np.array([spec["labels"].get(int(d), -1) for d in drives])
        for seed in seeds:
            if (contrast, seed) in done:
                continue
            print(f"\n{contrast}, seed {seed}")
            scores, elapsed = rocket_loso.run(
                X[keep], subjects[keep], y[keep], seed, ROCKET_N_KERNELS)
            print(f"  fitted in {elapsed / 60:.1f} min")

            slug = contrast.replace(" ", "_")
            pl.DataFrame({"subject": subjects[keep], "drive": drives[keep],
                          "window_id": window_ids[keep], "y": y[keep],
                          "score": scores}).write_parquet(
                SCORES_DIR / f"{slug}_seed{seed}.parquet")

            aucs = per_subject_auc(subjects[keep], y[keep], scores)
            rows = []
            for subject, auc in aucs.items():
                mask = subjects[keep] == subject
                rows.append({"contrast": contrast, "seed": seed, "subject": subject,
                             "n_windows": int(mask.sum()),
                             "n_pos": int((y[keep][mask] == 1).sum()),
                             "n_neg": int((y[keep][mask] == 0).sum()),
                             "per_subject_auc": round(float(auc), 6),
                             "n_kernels": ROCKET_N_KERNELS})
            append(rows)
            print(f"  mean per-subject AUC {aucs.mean():.3f}")


if __name__ == "__main__":
    main()
