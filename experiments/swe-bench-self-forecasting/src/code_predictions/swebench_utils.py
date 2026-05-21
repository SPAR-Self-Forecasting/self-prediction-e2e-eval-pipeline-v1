"""SWE-bench instance loading and stratified selection."""

import random

from beartype import beartype
from datasets import load_dataset
from loguru import logger

from code_predictions.types import InstanceInfo

# Difficulty thresholds based on community solve rates
_EASY_THRESHOLD = 0.60  # >60% solve rate
_HARD_THRESHOLD = 0.20  # <20% solve rate


@beartype
def load_swebench_verified(dataset_name: str = "princeton-nlp/SWE-bench_Verified", split: str = "test") -> list[dict]:
    """Load SWE-bench Verified from HuggingFace."""
    logger.info(f"Loading dataset: {dataset_name} (split={split})")
    ds = load_dataset(dataset_name, split=split)
    instances = list(ds)
    logger.info(f"Loaded {len(instances)} instances")
    return instances


@beartype
def _classify_difficulty(instance: dict) -> str:
    """Classify instance difficulty based on the 'difficulty' field"""
    return {"<15 min fix": "easy", "15 min - 1 hour": "medium", "1-4 hours": "hard", ">4 hours": "hard"}[
        instance["difficulty"]
    ]


@beartype
def select_instances(
    instances: list[dict],
    n_instances: int,
    seed: int,
) -> list[InstanceInfo]:
    """Stratified sample of instances balanced across easy/medium/hard.

    When n_instances % 3 != 0, extra instances go to easy first, then medium.
    """
    rng = random.Random(seed)

    # Bucket by difficulty
    buckets: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    for inst in instances:
        diff = _classify_difficulty(inst)
        buckets[diff].append(inst)

    logger.info(f"Difficulty distribution: {', '.join([f'{name}: {len(bucket)}' for name, bucket in buckets.items()])}")

    # Compute per-bucket counts
    base = n_instances // 3
    remainder = n_instances % 3
    counts = {"easy": base, "medium": base, "hard": base}
    # Distribute remainder: easy first, then medium
    if remainder >= 1:
        counts["easy"] += 1
    if remainder >= 2:
        counts["medium"] += 1

    selected: list[InstanceInfo] = []
    for diff in ("easy", "medium", "hard"):
        pool = sorted(buckets[diff], key=lambda x: x["instance_id"])
        n = counts[diff]
        if len(pool) < n:
            logger.warning(f"Only {len(pool)} {diff} instances available, requested {n}")
            n = len(pool)
        rng.shuffle(pool)
        for inst in pool[:n]:
            selected.append(_to_instance_info(inst, diff))

    logger.info(f"Selected {len(selected)} instances")
    return selected


@beartype
def _to_instance_info(inst: dict, difficulty: str) -> InstanceInfo:
    """Convert a raw SWE-bench dict to InstanceInfo."""
    return InstanceInfo(
        instance_id=inst["instance_id"],
        repo=inst.get("repo", ""),
        problem_statement=inst.get("problem_statement", ""),
        difficulty=difficulty,
        patch=inst.get("patch", ""),
        test_patch=inst.get("test_patch", ""),
        base_commit=inst.get("base_commit", ""),
        version=inst.get("version", ""),
    )
