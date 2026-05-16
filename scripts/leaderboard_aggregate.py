#!/usr/bin/env python3
"""Compute the MTEB leaderboard aggregate for one model result directory.

This is the leaderboard aggregate we should use for Ogma result comparisons:

1. One score per leaderboard task, not one score per JSON record.
2. Multilingual / multi-subset tasks average the records present in the
   preferred split. For apples-to-apples comparisons, --reference-dir restricts
   the candidate to the exact split/subset records present in the reference.
3. CQADupstack individual subset files are collapsed into one
   CQADupstackRetrieval task.
4. The final aggregate is Mean(TaskType): mean within each MTEB task type, then
   mean across task types. This is the value that reproduces the PR #525
   leaderboard comment aggregate (e.g. micro = 52.1801).

Input may be either:
- a revision directory containing task JSONs + model_meta.json, or
- an MTEB output folder containing results/<model>/<revision>.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mteb

CQADUPSTACK_PREFIX = "CQADupstack"
CQADUPSTACK_SUFFIX = "Retrieval"
CQADUPSTACK_AGGREGATE = "CQADupstackRetrieval"
PREFERRED_SPLITS = ("test", "dev")
PREFERRED_SUBSETS = ("default", "en")
TASK_NAME_ALIASES = {
    # Local reruns used the older casing/name while PR #525 used current names.
    "ArXivHierarchicalClusteringP2P": "ArxivClusteringP2P",
    "ArXivHierarchicalClusteringS2S": "ArxivClusteringS2S",
}


@dataclass(frozen=True)
class TaskScore:
    task_name: str
    task_type: str
    score: float
    source_files: tuple[str, ...]


def resolve_revision_dir(path: Path) -> Path:
    """Return the directory that directly contains task JSON files."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    if (path / "model_meta.json").exists():
        return path

    candidates = sorted(path.glob("results/*/*/model_meta.json"))
    if len(candidates) == 1:
        return candidates[0].parent
    if len(candidates) > 1:
        raise ValueError(
            f"{path} contains multiple result revisions; pass one explicitly:\n"
            + "\n".join(str(candidate.parent) for candidate in candidates)
        )

    json_files = [p for p in path.glob("*.json") if p.name != "model_meta.json"]
    if json_files:
        return path

    raise ValueError(f"Could not find task JSONs under {path}")


def load_scores(path: Path) -> dict[str, list[dict]]:
    with path.open("r") as handle:
        return json.load(handle)["scores"]


def reference_selection(reference_path: Path | None) -> dict[str, set[str]] | None:
    """Return split -> hf_subsets to match from a reference task JSON."""
    if reference_path is None or not reference_path.exists():
        return None

    selected: dict[str, set[str]] = defaultdict(set)
    for split, records in load_scores(reference_path).items():
        if split not in PREFERRED_SPLITS:
            continue
        for record in records:
            selected[split].add(record.get("hf_subset", "default"))
    return dict(selected)


def selected_record_scores(
    path: Path,
    *,
    reference_path: Path | None = None,
) -> list[float]:
    """Select the leaderboard-relevant record(s) from one task JSON."""
    scores = load_scores(path)
    ref = reference_selection(reference_path)
    values: list[float] = []

    if ref:
        for split in PREFERRED_SPLITS:
            wanted_subsets = ref.get(split)
            if not wanted_subsets or split not in scores:
                continue
            for record in scores[split]:
                if record.get("hf_subset", "default") in wanted_subsets:
                    values.append(float(record["main_score"]))
        return values

    for split in PREFERRED_SPLITS:
        if split not in scores:
            continue
        # Match MTEB/PR-comment task aggregation: average the available records
        # for the preferred split. For comparisons, pass --reference-dir so the
        # candidate is restricted to exactly the reference split/subset records.
        return [float(record["main_score"]) for record in scores[split]]

    return values


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def task_type(task_name: str) -> str:
    return mteb.get_task(task_name).metadata.type


def is_cqadupstack_individual(task_name: str) -> bool:
    return (
        task_name.startswith(CQADUPSTACK_PREFIX)
        and task_name.endswith(CQADUPSTACK_SUFFIX)
        and task_name != CQADUPSTACK_AGGREGATE
    )


def find_task_file(result_dir: Path, task_name: str) -> Path | None:
    direct = result_dir / f"{task_name}.json"
    if direct.exists():
        return direct
    alias = TASK_NAME_ALIASES.get(task_name)
    if alias:
        alias_path = result_dir / f"{alias}.json"
        if alias_path.exists():
            return alias_path
    return None


def compute_task_scores(result_dir: Path, reference_dir: Path | None = None) -> list[TaskScore]:
    result_dir = resolve_revision_dir(result_dir)
    reference_dir = resolve_revision_dir(reference_dir) if reference_dir else None

    reference_task_names = None
    if reference_dir:
        reference_task_names = sorted(
            p.stem for p in reference_dir.glob("*.json") if p.name != "model_meta.json"
        )
        task_names = reference_task_names
    else:
        task_names = sorted(
            p.stem for p in result_dir.glob("*.json") if p.name != "model_meta.json"
        )

    output: list[TaskScore] = []
    cqa_values: list[float] = []
    cqa_sources: list[str] = []

    for task_name in task_names:
        if task_name == CQADUPSTACK_AGGREGATE:
            continue

        if is_cqadupstack_individual(task_name):
            task_file = find_task_file(result_dir, task_name)
            if task_file is None:
                continue
            ref_file = (reference_dir / f"{task_name}.json") if reference_dir else None
            values = selected_record_scores(task_file, reference_path=ref_file)
            if values:
                cqa_values.append(mean(values))
                cqa_sources.append(task_file.name)
            continue

        task_file = find_task_file(result_dir, task_name)
        if task_file is None:
            continue

        ref_file = (reference_dir / f"{task_name}.json") if reference_dir else None
        values = selected_record_scores(task_file, reference_path=ref_file)
        if not values:
            continue

        output.append(
            TaskScore(
                task_name=task_name,
                task_type=task_type(task_name),
                score=mean(values),
                source_files=(task_file.name,),
            )
        )

    if cqa_values:
        output.append(
            TaskScore(
                task_name=CQADUPSTACK_AGGREGATE,
                task_type=task_type(CQADUPSTACK_AGGREGATE),
                score=mean(cqa_values),
                source_files=tuple(cqa_sources),
            )
        )

    return output


def aggregate(scores: list[TaskScore]) -> tuple[float, dict[str, float], dict[str, int]]:
    by_type: dict[str, list[float]] = defaultdict(list)
    for score in scores:
        if not math.isnan(score.score):
            by_type[score.task_type].append(score.score)

    type_means = {name: mean(values) for name, values in sorted(by_type.items())}
    type_counts = {name: len(values) for name, values in sorted(by_type.items())}
    return mean(type_means.values()), type_means, type_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="Result directory to score")
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Optional result directory whose task names/splits/subsets define the comparison set",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a text report",
    )
    args = parser.parse_args()

    scores = compute_task_scores(args.result_dir, args.reference_dir)
    overall, type_means, type_counts = aggregate(scores)

    payload = {
        "result_dir": str(resolve_revision_dir(args.result_dir)),
        "reference_dir": str(resolve_revision_dir(args.reference_dir)) if args.reference_dir else None,
        "task_count": len(scores),
        "aggregate": overall,
        "aggregate_percent": overall * 100,
        "task_type_means": type_means,
        "task_type_counts": type_counts,
        "tasks": [score.__dict__ for score in sorted(scores, key=lambda item: item.task_name)],
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"result_dir: {payload['result_dir']}")
    if payload["reference_dir"]:
        print(f"reference_dir: {payload['reference_dir']}")
    print(f"tasks: {payload['task_count']}")
    print(f"leaderboard_aggregate: {overall:.6f} ({overall * 100:.4f})")
    print("task_type_means:")
    for name, value in type_means.items():
        print(f"  {name}: {value:.6f} ({value * 100:.4f}) n={type_counts[name]}")


if __name__ == "__main__":
    main()
