"""Calibrate replacement interference offline, with a disjoint set of drafts for validation."""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import recommender_service as service
from backend.recommendation_reranker import PLANNED_BAN_STATS_PATH
from backend.runtime_paths import RAW_MATCH_HISTORY_PATH

SEED = 30945
SPLIT_SIZE = 150
MIN_OBSERVATIONS = 50


def simulation_inputs(match, order, target_index, encoders):
    first = match["first_pick_side"]
    me = first if order < 10 else ("enemy" if first == "ally" else "ally")
    other = "enemy" if me == "ally" else "ally"
    picks = sorted(match["draft"], key=lambda pick: pick["order"])[:order - 1]
    opponents = [pick["hero"] for pick in picks if pick["side"] == other]
    target = opponents[target_index]
    arrays = service.build_inference_arrays(
        encoders,
        user_picks=[pick["hero"] for pick in picks if pick["side"] == me],
        enemy_picks=opponents,
        first_pick_team="My Team" if order < 10 else "Enemy Team",
        ally_preban=match[me + "_preban"],
        enemy_preban=match[other + "_preban"],
        warfare_rules="ANY",
    )
    slot = next(i for i, pick in enumerate(picks) if pick["hero"] == target and pick["side"] == other)
    heroes = service.eligible_replacements(arrays, encoders)
    ids = [encoders.hero_id(h) for h in heroes]
    return ids, service.build_replacement_batch(arrays, encoders, slot, ids, include_full=False)


def simulate(matches, order, rng, encoders):
    # Draw only from legal slots. The third enemy pick is protected.
    targets = [0, 1, 3, 4] if order == 10 else [0, 1, 3]
    for start in range(0, len(matches), 10):
        group = [
            simulation_inputs(match, order, rng.choice(targets), encoders)
            for match in matches[start:start + 10]
        ]
        arrays = {key: np.concatenate([a[key] for _, a in group]) for key in group[0][1]}
        predictions = service._predict_transformer_batch(arrays, "ANY", None)
        offset = 0
        for ids, _ in group:
            probs = predictions[offset:offset + len(ids)]
            offset += len(ids)
            probs[np.arange(len(ids)), ids] = np.nan
            yield ids, probs


def median_distribution(probs):
    center = np.nanmedian(probs, axis=0)
    return center / center.sum()


def interference(ids, probs):
    # Compare on identical supports: a stand-in cannot be selected in its own row.
    reference = np.tile(median_distribution(probs), (len(ids), 1))
    reference[np.arange(len(ids)), ids] = 0
    reference /= reference.sum(axis=1, keepdims=True)
    return np.abs(np.nan_to_num(probs) - reference).sum(axis=1) / 2


def calibrate(samples, order, encoders):
    observations = defaultdict(list)
    for _ in range(SPLIT_SIZE):
        ids, probs = next(samples)
        for hero_id, distance in zip(ids, interference(ids, probs)):
            observations[encoders.id_to_hero[hero_id]].append(distance)
    rows = []
    for hero, values in observations.items():
        if len(values) < MIN_OBSERVATIONS:
            continue
        mean, p90 = np.mean(values), np.quantile(values, 0.9)
        rows.append(dict(order=order, hero=hero, samples=len(values), mean=round(float(mean), 8),
                         p90=round(float(p90), 8), score=round(float(0.7 * mean + 0.3 * p90), 8)))
    return sorted(rows, key=lambda row: (row["score"], row["hero"]))


def validate(samples, rows, encoders):
    scores = {row["hero"]: row["score"] for row in rows}
    stats = service.load_hero_appearance_stats()
    errors = []
    for ids, probs in samples:
        eligible = [encoders.id_to_hero[i] for i in ids]
        popular = sorted(eligible, key=lambda h: (-stats[h].appearance_count, h))
        old = [encoders.hero_id(h) for h in popular[:service.PLANNED_BAN_SIMULATIONS]]
        new = service.select_replacements(eligible, encoders, scores)
        if len(new) != service.PLANNED_BAN_SIMULATIONS:
            raise ValueError("Insufficient replacement diversity")
        center = median_distribution(probs)
        errors.append([
            np.abs(median_distribution(probs[[ids.index(i) for i in group]]) - center).sum() / 2
            for group in (old, new)
        ])
    return np.mean(errors, axis=0)


def main():
    service.load_recommender()
    encoders = service.transformer_encoders
    rng = random.Random(SEED)
    with RAW_MATCH_HISTORY_PATH.open(encoding="utf-8") as file:
        matches = rng.sample([json.loads(line) for line in file if line.strip()], 2 * SPLIT_SIZE)
    rows = []
    for order in (8, 9, 10):
        samples = simulate(matches, order, rng, encoders)
        ranked = calibrate(samples, order, encoders)
        old, new = validate(samples, ranked, encoders)
        print(f"Pick {order}, {len(ranked)} scored heroes, held-out median TV distance {old:.3%} -> {new:.3%}")
        rows.extend(ranked)
    with PLANNED_BAN_STATS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["order", "hero", "samples", "mean", "p90", "score"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
