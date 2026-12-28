import csv
import json
import logging
import os
import sys
from collections import OrderedDict
from collections.abc import Container
from pathlib import Path


os.environ.setdefault("TF_USE_LEGACY_KERAS", "True")

import numpy as np
import tensorflow as tf
from flask import Flask, abort, jsonify, request, send_from_directory

from . import final_ban_recommender as bans
from . import joint_ban_pick
from .first_pick_recommender import is_first_pick_recommendation_turn, recommend_first_pick
from .final_ban_recommender import planning_pick_order, recommend_final_bans_from_lists, suggest_planned_ban
from .preban_recommender import parse_first_pick_side, parse_top_k, recommend_prebans, resolve_preban_first_pick_side
from .recommendation_reranker import (
    PLANNED_BAN_FULL_WEIGHTS,
    load_hero_appearance_stats,
    load_planned_ban_scores,
    rerank_candidates,
    reset_cached_stats as reset_reranker_stats,
)
from .runtime_diagnostics import (
    build_hero_debug_payload,
    build_runtime_debug_payload,
    collect_recommend_debug,
    validate_loaded_encoders,
    validate_transformer_artifact_paths,
)
from .runtime_paths import (
    APP_BASE_DIR,
    ELEMENT_ICON_DIR,
    FRONTEND_DIST_DIR,
    HERO_DETAILS_PATH,
    PORTRAIT_DIR,
    ROLE_ICON_DIR,
    WORKFLOW_DIR,
)

if str(WORKFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_DIR))

from transformer_draft_data import (  # noqa: E402
    DraftEncoders,
    TRANSFORMER_ENCODERS_PATH,
    TRANSFORMER_TRAINING_REPORT_PATH_WARFARE,
    TRANSFORMER_WEIGHTS_PATH_WARFARE,
    WARFARE_RULE_ANY,
    WARFARE_RULE_ORDER,
    blend_concrete_rule_probabilities,
    build_inference_arrays,
    clone_inference_arrays_with_rule,
    compute_warfare_rule_priors,
    mask_and_normalize_probs,
    normalize_warfare_rules_param,
)
from transformer_draft_model import (
    arrays_to_model_inputs,
    assign_keras3_layer_weights,
    build_transformer_draft_model,
)  # noqa: E402


PLANNED_BAN_SIMULATIONS = 8
MIN_REPLACEMENT_APPEARANCES = 500
MAX_REPLACEMENTS_PER_ROLE = 2
TRANSFORMER_MODEL_PATH = TRANSFORMER_WEIGHTS_PATH_WARFARE
TRANSFORMER_VARIABLES_PATH = TRANSFORMER_ENCODERS_PATH

# CeciliaBot / legacy scraper codes that differ from hero_details.csv
HERO_DETAIL_ALIASES = {
    "c0002": "c1005",  # Mercedes
}

app = Flask(__name__)
logging.basicConfig(
    filename=APP_BASE_DIR / "recommender_service.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

transformer_model = None
transformer_encoders = None
available_heroes = {}
_recommendation_cache: OrderedDict[tuple, dict[str, object]] = OrderedDict()


def recommendation_cache_max_size() -> int:
    raw = os.environ.get("RECOMMENDER_CACHE_SIZE", "512")
    try:
        return max(int(raw), 1)
    except ValueError:
        return 512


def recommendation_cache_key(
    *,
    user_picks: list[str],
    enemy_picks: list[str],
    ally_preban: list[str],
    enemy_preban: list[str],
    first_pick_team: str,
    warfare_rules: str,
    planned_ban: str | None = None,
) -> tuple:
    """Cache key uses normalized pick lists; preban codes are sorted for stable matching."""
    return (
        tuple(user_picks),
        tuple(enemy_picks),
        tuple(sorted(ally_preban)),
        tuple(sorted(enemy_preban)),
        first_pick_team,
        warfare_rules,
        reranker_enabled(),
        debug_recommendations_enabled(),
        planned_ban,
    )


def get_cached_recommendation(key: tuple) -> dict[str, object] | None:
    cached = _recommendation_cache.get(key)
    if cached is None:
        return None
    _recommendation_cache.move_to_end(key)
    return cached


def store_cached_recommendation(key: tuple, payload: dict[str, object]) -> None:
    _recommendation_cache[key] = payload
    _recommendation_cache.move_to_end(key)
    while len(_recommendation_cache) > recommendation_cache_max_size():
        _recommendation_cache.popitem(last=False)


def clear_recommendation_cache() -> None:
    _recommendation_cache.clear()


def reranker_enabled() -> bool:
    return os.environ.get("RECOMMENDER_RERANKER", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def debug_recommendations_enabled() -> bool:
    return os.environ.get("RECOMMENDER_DEBUG", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def maybe_rerank_transformer_recommendations(
    *,
    top_10_heroes: list[str],
    top_10_rates: list[float],
    hero_probs: np.ndarray,
    arrays: dict[str, np.ndarray],
    user_team_picks: list[str],
    enemy_team_picks: list[str],
    unavailable_heroes: set[str],
    first_pick_team: str,
    planned_ban: str | None = None,
) -> dict[str, object]:
    if not reranker_enabled() or not top_10_heroes or transformer_encoders is None:
        return {
            "top_10_heroes": top_10_heroes,
            "top_10_rates": top_10_rates,
        }

    bucket_id = int(arrays["current_position_bucket_id"][0])
    position_bucket = transformer_encoders.id_to_position_bucket[bucket_id]
    if position_bucket == "1":
        return {
            "top_10_heroes": top_10_heroes,
            "top_10_rates": top_10_rates,
        }

    model_scores = {
        hero: float(hero_probs[transformer_encoders.hero_to_id.get(hero, 1)])
        for hero in top_10_heroes
    }
    rerank_result = rerank_candidates(
        candidates=top_10_heroes,
        model_scores=model_scores,
        ally_picks=user_team_picks,
        enemy_picks=enemy_team_picks,
        unavailable_heroes=unavailable_heroes,
        position_bucket=position_bucket,
        first_pick_team=first_pick_team,
        top_k=10,
        planned_ban=planned_ban,
    )
    payload: dict[str, object] = {
        "top_10_heroes": rerank_result["top_10_heroes"],
        "top_10_rates": rerank_result["top_10_rates"],
        "reranker_enabled": True,
        "reranker_applied": rerank_result["used_reranker"],
    }
    if debug_recommendations_enabled():
        payload["debug_recommendations"] = rerank_result["debug_recommendations"]
    return payload


def get_allowed_origins() -> list[str]:
    raw_origins = os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin")
    allowed_origins = get_allowed_origins()
    if origin in allowed_origins or "*" in allowed_origins:
        response.headers["Access-Control-Allow-Origin"] = origin if origin else "*"
        response.headers["Vary"] = "Origin"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def parse_picks(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [pick for pick in raw_value.split(",") if pick]


def resolve_hero_row(code: str, rows_by_code: dict[str, dict[str, str]]) -> dict[str, str]:
    if code in rows_by_code:
        return rows_by_code[code]
    alias = HERO_DETAIL_ALIASES.get(code)
    if alias and alias in rows_by_code:
        return rows_by_code[alias]
    return {}


def hero_metadata_for_code(
    code: str,
    row: dict[str, str],
    rows_by_code: dict[str, dict[str, str]],
) -> tuple[str, str, int]:
    role = (row.get("Role") or "").strip()
    element = (row.get("Element") or "").strip()
    appearance_count = parse_non_negative_int(row.get("appearance_count"))

    alias_code = HERO_DETAIL_ALIASES.get(code)
    if alias_code and alias_code in rows_by_code:
        alias_row = rows_by_code[alias_code]
        if not role:
            role = (alias_row.get("Role") or "").strip()
        if not element:
            element = (alias_row.get("Element") or "").strip()
        if appearance_count <= 0:
            appearance_count = parse_non_negative_int(alias_row.get("appearance_count"))

    fallback = resolve_hero_row(code, rows_by_code)
    if not role:
        role = (fallback.get("Role") or "").strip()
    if not element:
        element = (fallback.get("Element") or "").strip()
    if appearance_count <= 0:
        appearance_count = parse_non_negative_int(fallback.get("appearance_count"))

    return role, element, appearance_count


def parse_non_negative_int(raw_value: str | None) -> int:
    if raw_value is None:
        return 0
    try:
        return max(int(float(raw_value)), 0)
    except (TypeError, ValueError):
        return 0


def load_hero_options() -> list[dict[str, object]]:
    if not HERO_DETAILS_PATH.exists():
        return []

    rows_by_code: dict[str, dict[str, str]] = {}
    with HERO_DETAILS_PATH.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code = (row.get("Hero") or "").strip()
            if code:
                rows_by_code[code] = row

    heroes: list[dict[str, object]] = []
    for code in sorted(rows_by_code):
        row = rows_by_code[code]
        english_name = (row.get("name") or "").strip()
        chinese_name = (row.get("name_zh") or "").strip()
        display_name = english_name or chinese_name
        if not display_name:
            continue
        role, element, appearance_count = hero_metadata_for_code(code, row, rows_by_code)
        heroes.append(
            {
                "code": code,
                "name": display_name,
                "name_en": english_name,
                "name_zh": chinese_name,
                "role": role,
                "element": element,
                "appearance_count": appearance_count,
                "avatar_url": f"/api/heroes/{code}/avatar"
                if (PORTRAIT_DIR / code / "c.png").exists()
                else "",
                "element_icon_url": f"/api/icons/elements/{element}.png"
                if element and (ELEMENT_ICON_DIR / f"{element}.png").exists()
                else "",
                "role_icon_url": f"/api/icons/roles/{role}.png"
                if role and (ROLE_ICON_DIR / f"{role}.png").exists()
                else "",
            }
        )
    return heroes


def ensure_recommender_loaded() -> None:
    if transformer_model is None or transformer_encoders is None or not available_heroes:
        load_recommender()


def build_transformer_model_kwargs(encoders: DraftEncoders) -> dict[str, int]:
    kwargs = {
        "num_heroes": encoders.num_heroes,
        "num_roles": encoders.num_roles,
        "num_elements": encoders.num_elements,
        "num_position_buckets": encoders.num_position_buckets,
        "num_warfare_rules": encoders.num_warfare_rules,
    }
    if TRANSFORMER_TRAINING_REPORT_PATH_WARFARE.exists():
        with TRANSFORMER_TRAINING_REPORT_PATH_WARFARE.open(encoding="utf-8") as f:
            config = json.load(f).get("config", {})
        if "warfare_rules" in config and config["warfare_rules"] != list(WARFARE_RULE_ORDER):
            raise RuntimeError("Load the training report, weights and encoders from the same season.")
        for key in (
            "d_model",
            "num_heads",
            "ff_dim",
            "num_layers",
            "num_roles",
            "num_elements",
            "num_position_buckets",
            "num_warfare_rules",
        ):
            if key in config:
                kwargs[key] = int(config[key])
    return kwargs


def load_transformer_weights(model: tf.keras.Model, weights_path: Path) -> None:
    """Load weights saved from Keras 3 training (layers/embedding...) on Linux and Windows."""
    errors: list[str] = []
    for by_name in (True, False):
        try:
            model.load_weights(str(weights_path), by_name=by_name)
            logging.info("Loaded transformer weights from %s (by_name=%s)", weights_path, by_name)
            return
        except (ValueError, KeyError) as exc:
            errors.append(f"by_name={by_name}: {exc}")

    try:
        assign_keras3_layer_weights(model, weights_path)
        logging.info("Loaded transformer weights from %s via Keras 3 h5 assignment", weights_path)
    except (OSError, RuntimeError) as exc:
        errors.append(f"keras3_assignment: {exc}")
        raise RuntimeError(
            f"Failed to load transformer weights from {weights_path}. "
            f"Attempts: {'; '.join(errors)}"
        ) from exc


def load_transformer_recommender() -> None:
    global transformer_model, transformer_encoders

    validate_transformer_artifact_paths(
        model_path=TRANSFORMER_MODEL_PATH,
        variables_path=TRANSFORMER_VARIABLES_PATH,
    )
    encoders = DraftEncoders.load(TRANSFORMER_VARIABLES_PATH)
    validate_loaded_encoders(encoders)
    model = build_transformer_draft_model(**build_transformer_model_kwargs(encoders))
    load_transformer_weights(model, TRANSFORMER_MODEL_PATH)
    transformer_encoders = encoders
    transformer_model = model
    logging.info("Loaded Transformer recommender from %s", TRANSFORMER_MODEL_PATH)


def load_recommender() -> None:
    global available_heroes
    global transformer_model, transformer_encoders

    clear_recommendation_cache()
    reset_reranker_stats()
    transformer_model = None
    transformer_encoders = None
    available_heroes = {}

    load_transformer_recommender()
    available_heroes = {
        code: None
        for code in transformer_encoders.hero_to_id
        if code not in {"<PAD>", "<UNK>"}
    }
    if not available_heroes:
        raise RuntimeError("Transformer encoders loaded zero playable heroes")
    # Warm up TensorFlow so the first real request is less likely to stutter.
    predict_next_hero(["unknown"], ["unknown"], "My Team")


def load_final_ban_valid_heroes() -> set[str]:
    """Hero codes eligible for final-ban scoring (full roster, not transformer vocab)."""
    if not HERO_DETAILS_PATH.exists():
        return set()

    valid_heroes: set[str] = set()
    with HERO_DETAILS_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("Hero") or "").strip()
            if code:
                valid_heroes.add(code)
    return valid_heroes


def normalize_picks(picks: list[str], roster: Container[str] | None = None) -> list[str]:
    if roster is None:
        roster = available_heroes
    return [pick if pick in roster else "unknown" for pick in picks]


def unavailable_heroes_from_draft(
    ally_picks: list[str],
    enemy_picks: list[str],
    ally_preban: list[str] | None = None,
    enemy_preban: list[str] | None = None,
) -> set[str]:
    return {
        code
        for code in [
            *ally_picks,
            *enemy_picks,
            *(ally_preban or []),
            *(enemy_preban or []),
        ]
        if code and code != "unknown"
    }


def final_ban_recommendation(
    *,
    user_team_picks: list[str],
    enemy_team_picks: list[str],
    first_pick_team: str,
    ally_preban: list[str] | None,
    enemy_preban: list[str] | None,
    warfare_rules: str = WARFARE_RULE_ANY,
    top_k: int = 4,
    planned_ban: str | None = None,
) -> dict[str, object]:
    return recommend_final_bans_from_lists(
        user_team_picks,
        enemy_team_picks,
        first_pick_team,
        ally_preban=ally_preban,
        enemy_preban=enemy_preban,
        valid_heroes=load_final_ban_valid_heroes(),
        planned_ban=planned_ban,
        warfare_rules=warfare_rules,
        top_k=top_k,
    )


def first_pick_recommendation(
    *,
    first_pick_team: str,
    user_team_picks: list[str],
    enemy_team_picks: list[str],
    ally_preban: list[str] | None,
    enemy_preban: list[str] | None,
    unavailable_heroes: set[str],
) -> dict[str, object]:
    first_pick_side = parse_first_pick_side(first_pick_team)
    if first_pick_side is None:
        return {
            "phase": "pick",
            "handled_by": "first_pick_stats",
            "first_pick_fallback_level": 4,
            "top_10_heroes": [],
            "top_10_rates": [],
        }
    return recommend_first_pick(
        ally_preban=ally_preban,
        enemy_preban=enemy_preban,
        first_pick_side=first_pick_side,
        excluded_heroes=unavailable_heroes,
        top_k=10,
    )


def rank_available_recommendations(
    scores: np.ndarray,
    *,
    id_to_hero: list[str],
    hero_to_id: dict[str, int],
    unavailable_heroes: set[str],
    candidate_mask: np.ndarray | None = None,
    k: int = 10,
) -> tuple[list[str], list[float]]:
    masked = scores.astype(np.float64).copy()
    if candidate_mask is not None:
        masked[candidate_mask <= 0] = 0.0

    for hero_code in unavailable_heroes:
        hero_id = hero_to_id.get(hero_code)
        if hero_id is not None and 0 <= hero_id < masked.shape[0]:
            masked[hero_id] = 0.0

    for hero_id, hero_code in enumerate(id_to_hero[: masked.shape[0]]):
        if hero_code in {"", "<PAD>", "<UNK>", "unknown"}:
            masked[hero_id] = 0.0

    total = float(masked.sum())
    if total <= 0.0:
        return [], []

    normalized = masked / total
    top_indices = [idx for idx in np.argsort(normalized)[::-1] if normalized[idx] > 0.0][:k]
    top_heroes = [id_to_hero[idx] for idx in top_indices]
    top_rates = (normalized[top_indices] * 100.0).tolist()
    return top_heroes, top_rates


def _predict_transformer_batch(
    arrays: dict[str, np.ndarray],
    warfare_rules: str,
    inference_debug: dict[str, object] | None,
) -> np.ndarray:
    """Blend rules separately for each draft before aggregating simulations."""
    normalized_rule = normalize_warfare_rules_param(warfare_rules)
    any_rule = normalized_rule == WARFARE_RULE_ANY
    rules = WARFARE_RULE_ORDER if any_rule else [normalized_rule]
    if inference_debug is not None:
        inference_debug.update(
            normalized_rule=normalized_rule,
            any_blending_used=any_rule,
            concrete_rule_inference_calls=list(rules),
        )

    masks = arrays["candidate_mask"]
    by_rule = {}
    for rule in rules:
        rule_arrays = clone_inference_arrays_with_rule(arrays, transformer_encoders, rule)
        raw = transformer_model(arrays_to_model_inputs(rule_arrays), training=False).numpy()
        by_rule[rule] = np.stack([mask_and_normalize_probs(row, mask) for row, mask in zip(raw, masks)])
    if not any_rule:
        return by_rule[normalized_rule]

    priors = transformer_encoders.warfare_rule_priors or compute_warfare_rule_priors(
        {rule: 1 for rule in WARFARE_RULE_ORDER}
    )
    if inference_debug is not None:
        inference_debug["warfare_rule_priors"] = dict(priors)
    return np.stack([
        mask_and_normalize_probs(
            blend_concrete_rule_probabilities({rule: values[i] for rule, values in by_rule.items()}, priors),
            mask,
        )
        for i, mask in enumerate(masks)
    ])


def eligible_replacements(arrays: dict[str, np.ndarray], encoders: DraftEncoders) -> list[str]:
    stats = load_hero_appearance_stats()
    return [
        hero for hero, stat in stats.items()
        if stat.appearance_count >= MIN_REPLACEMENT_APPEARANCES and hero in encoders.hero_to_id
        and arrays["candidate_mask"][0, encoders.hero_id(hero)] > 0
    ]


def select_replacements(eligible: list[str], encoders: DraftEncoders, scores: dict[str, float]) -> list[int]:
    stats = load_hero_appearance_stats()
    # Unscored heroes only fill gaps, e.g. during a model or roster update.
    ranked = sorted(eligible, key=lambda h: (scores.get(h, float("inf")), -stats[h].appearance_count, h))
    counts: dict[int, int] = {}
    selected = []
    for hero in ranked:
        hero_id = encoders.hero_id(hero)
        role = int(encoders.hero_role_ids[hero_id])
        if counts.get(role, 0) >= MAX_REPLACEMENTS_PER_ROLE:
            continue
        counts[role] = counts.get(role, 0) + 1
        selected.append(hero_id)
        if len(selected) == PLANNED_BAN_SIMULATIONS:
            break
    return selected


def _planned_ban_batch(
    arrays: dict[str, np.ndarray], encoders: DraftEncoders, slot: int, include_full: bool,
) -> tuple[dict[str, np.ndarray], list[int]]:
    scores = load_planned_ban_scores().get(int(arrays["current_order"][0]), {})
    replacements = select_replacements(eligible_replacements(arrays, encoders), encoders, scores)
    if len(replacements) < 2:
        return arrays, []
    return build_replacement_batch(arrays, encoders, slot, replacements, include_full), replacements


def build_replacement_batch(
    arrays: dict[str, np.ndarray], encoders: DraftEncoders, slot: int, replacements: list[int], include_full: bool,
) -> dict[str, np.ndarray]:
    # Keep the real exclusions in every row. Only the simulated rows also
    # exclude their stand-in. The optional last row is the original draft.
    n = len(replacements)
    batch = {key: np.repeat(value, n + int(include_full), axis=0) for key, value in arrays.items()}
    ids = np.asarray(replacements, dtype=np.int32)
    batch["draft_hero_ids"][:n, slot] = ids
    batch["draft_role_ids"][:n, slot] = encoders.role_ids_for_hero_ids(ids)
    batch["draft_element_ids"][:n, slot] = encoders.element_ids_for_hero_ids(ids)
    batch["candidate_mask"][np.arange(n), ids] = 0
    return batch


def predict_transformer_hero_probs(
    arrays: dict[str, np.ndarray],
    *,
    warfare_rules: str,
    inference_debug: dict[str, object] | None = None,
    planned_ban: str | None = None,
) -> np.ndarray:
    if transformer_model is None or transformer_encoders is None:
        raise RuntimeError("Transformer recommender is not loaded")

    order = int(arrays["current_order"][0])
    full_weight = PLANNED_BAN_FULL_WEIGHTS.get(order, 0.0)
    batch, replacements = arrays, []
    if planned_ban in transformer_encoders.hero_to_id and order in PLANNED_BAN_FULL_WEIGHTS:
        slots = np.flatnonzero(arrays["draft_hero_ids"][0] == transformer_encoders.hero_id(planned_ban))
        if len(slots) == 1:
            batch, replacements = _planned_ban_batch(arrays, transformer_encoders, int(slots[0]), full_weight > 0)

    probabilities = _predict_transformer_batch(batch, warfare_rules, inference_debug)
    if not replacements:
        return probabilities[0]

    n = len(replacements)
    if inference_debug is not None:
        inference_debug["full_draft_weight"] = full_weight
        inference_debug["simulation_count"] = n
        inference_debug["simulation_heroes"] = [transformer_encoders.id_to_hero[i] for i in replacements]
    median = _simulation_median(probabilities, replacements, arrays["candidate_mask"][0])
    if full_weight:
        return (1.0 - full_weight) * median + full_weight * probabilities[-1]
    return median


def _simulation_median(
    probabilities: np.ndarray, replacements: list[int], candidate_mask: np.ndarray,
) -> np.ndarray:
    # A stand-in cannot be picked in its own simulation. That missing score
    # is not a vote against it in the real draft.
    simulated = probabilities[:len(replacements)].copy()
    simulated[np.arange(len(replacements)), replacements] = np.nan
    return mask_and_normalize_probs(np.nanmedian(simulated, axis=0), candidate_mask)


def _joint_tenth_suggestion(
    draft: dict, arrays: dict[str, np.ndarray], unavailable: set[str], debug: dict | None,
) -> dict[str, str]:
    allies, enemies = draft["user_picks"], draft["enemy_picks"]
    if len(set(allies + enemies)) != 9 or "unknown" in allies + enemies:
        return {}
    base = recommend_final_bans_from_lists(
        allies, enemies, draft["first_pick_team"], ally_preban=draft["ally_preban"],
        enemy_preban=draft["enemy_preban"], warfare_rules=draft["warfare_rules"],
    )
    scores = {row["hero"]: bans._suggestion_score(row) for row in base["recommendations"]}
    if len(scores) < 2:
        return {}

    # The real draft and exclusions are identical for all hypothetical bans.
    # Run the simulations as one batch per rule, then take a separate median per target.
    batches = []
    enc = transformer_encoders
    for hero in scores:
        slots = np.flatnonzero(arrays["draft_hero_ids"][0] == enc.hero_id(hero))
        if len(slots) != 1:
            return {}
        batch, replacements = _planned_ban_batch(arrays, enc, int(slots[0]), include_full=False)
        if not replacements:
            return {}
        batches.append((hero, batch, replacements))

    combined = {key: np.concatenate([batch[key] for _, batch, _ in batches]) for key in arrays}
    predictions = _predict_transformer_batch(combined, draft["warfare_rules"], None)
    options = {}
    offset = 0
    for hero, _, replacements in batches:
        probs = _simulation_median(predictions[offset:offset + len(replacements)], replacements, arrays["candidate_mask"][0])
        offset += len(replacements)
        result = _rank_pick_payload(probs, arrays, allies, enemies, unavailable, draft["first_pick_team"], hero)
        options[hero] = {h: float(probs[enc.hero_id(h)]) for h in result["top_10_heroes"]}
        # Same key and payload as a manual plan, never overwrite the unplanned draft.
        store_cached_recommendation(recommendation_cache_key(**draft, planned_ban=hero), result)

    plans = joint_ban_pick.evaluate_plans(allies, enemies, draft["warfare_rules"], scores, options)
    if debug is not None:
        debug["joint_simulation_count"] = offset
        debug["joint_plans"] = [
            dict(ban=p.ban, base=p.base, recovery=p.recovery, score=p.score,
                 pick=p.best_pick.hero, against=p.best_pick.against)
            for p in plans
        ]
    winner = joint_ban_pick.suggested_plan(plans)
    if winner is None:
        return {}
    suggestion = {"suggested_ban": winner.ban, "suggested_pick": winner.best_pick.hero}
    if winner.best_pick.against:
        suggestion["suggested_against"] = winner.best_pick.against
    return suggestion


def predict_next_hero_transformer(
    enemy_team_picks: list[str],
    user_team_picks: list[str],
    first_pick_team: str,
    *,
    ally_preban: list[str] | None = None,
    enemy_preban: list[str] | None = None,
    warfare_rules: str = WARFARE_RULE_ANY,
    inference_debug: dict[str, object] | None = None,
    planned_ban: str | None = None,
):
    if len(user_team_picks) >= 5 and len(enemy_team_picks) >= 5:
        return final_ban_recommendation(
            user_team_picks=list(user_team_picks),
            enemy_team_picks=list(enemy_team_picks),
            first_pick_team=first_pick_team,
            ally_preban=ally_preban,
            enemy_preban=enemy_preban,
            warfare_rules=warfare_rules,
            top_k=4,
            planned_ban=planned_ban,
        )

    if transformer_model is None or transformer_encoders is None:
        raise RuntimeError("Transformer recommender is not loaded")

    user_team_picks = normalize_picks(user_team_picks)
    enemy_team_picks = normalize_picks(enemy_team_picks)
    ally_preban = normalize_picks(ally_preban or [])
    enemy_preban = normalize_picks(enemy_preban or [])
    unavailable_heroes = unavailable_heroes_from_draft(
        user_team_picks,
        enemy_team_picks,
        ally_preban,
        enemy_preban,
    )

    if is_first_pick_recommendation_turn(first_pick_team, user_team_picks, enemy_team_picks):
        return first_pick_recommendation(
            first_pick_team=first_pick_team,
            user_team_picks=user_team_picks,
            enemy_team_picks=enemy_team_picks,
            ally_preban=ally_preban,
            enemy_preban=enemy_preban,
            unavailable_heroes=unavailable_heroes,
        )

    draft = dict(
        user_picks=user_team_picks,
        enemy_picks=enemy_team_picks,
        first_pick_team=first_pick_team,
        ally_preban=ally_preban,
        enemy_preban=enemy_preban,
        warfare_rules=warfare_rules,
    )
    arrays = build_inference_arrays(transformer_encoders, **draft)
    hero_probs = predict_transformer_hero_probs(
        arrays,
        warfare_rules=warfare_rules,
        inference_debug=inference_debug,
        planned_ban=planned_ban if planned_ban in enemy_team_picks else None,
    )

    pick_payload = _rank_pick_payload(
        hero_probs, arrays, user_team_picks, enemy_team_picks, unavailable_heroes, first_pick_team, planned_ban,
    )
    if not planned_ban:
        if planning_pick_order(first_pick_team, len(user_team_picks), len(enemy_team_picks)) == 10:
            pick_payload.update(_joint_tenth_suggestion(draft, arrays, unavailable_heroes, inference_debug))
        else:
            suggestion = suggest_planned_ban(
                user_team_picks, enemy_team_picks, first_pick_team,
                ally_preban=ally_preban, enemy_preban=enemy_preban, warfare_rules=warfare_rules,
            )
            if suggestion:
                pick_payload["suggested_ban"] = suggestion
    return pick_payload


def _rank_pick_payload(
    hero_probs: np.ndarray, arrays: dict[str, np.ndarray],
    user_team_picks: list[str], enemy_team_picks: list[str], unavailable_heroes: set[str],
    first_pick_team: str, planned_ban: str | None,
) -> dict[str, object]:
    candidate_mask = arrays["candidate_mask"][0]
    top_10_heroes, top_10_rates = rank_available_recommendations(
        hero_probs,
        id_to_hero=transformer_encoders.id_to_hero,
        hero_to_id=transformer_encoders.hero_to_id,
        unavailable_heroes=unavailable_heroes,
        candidate_mask=candidate_mask,
        k=10,
    )
    reranked = maybe_rerank_transformer_recommendations(
        top_10_heroes=top_10_heroes,
        top_10_rates=top_10_rates,
        hero_probs=hero_probs,
        arrays=arrays,
        user_team_picks=user_team_picks,
        enemy_team_picks=enemy_team_picks,
        unavailable_heroes=unavailable_heroes,
        first_pick_team=first_pick_team,
        planned_ban=planned_ban,
    )
    top_10_heroes = reranked["top_10_heroes"]
    top_10_rates = reranked["top_10_rates"]

    pick_payload: dict[str, object] = {
        "top_10_heroes": top_10_heroes,
        "top_10_rates": top_10_rates,
        "phase": "pick",
    }
    if reranker_enabled():
        pick_payload["reranker_enabled"] = reranked.get("reranker_enabled", True)
        pick_payload["reranker_applied"] = reranked.get("reranker_applied", False)
    if planned_ban:
        pick_payload["planned_ban"] = planned_ban
    if debug_recommendations_enabled() and "debug_recommendations" in reranked:
        pick_payload["debug_recommendations"] = reranked["debug_recommendations"]
    return pick_payload


def predict_next_hero(
    enemy_team_picks: list[str],
    user_team_picks: list[str],
    first_pick_team: str,
    *,
    ally_preban: list[str] | None = None,
    enemy_preban: list[str] | None = None,
    warfare_rules: str = WARFARE_RULE_ANY,
    inference_debug: dict[str, object] | None = None,
    planned_ban: str | None = None,
):
    return predict_next_hero_transformer(
        enemy_team_picks,
        user_team_picks,
        first_pick_team,
        ally_preban=ally_preban,
        enemy_preban=enemy_preban,
        warfare_rules=warfare_rules,
        inference_debug=inference_debug,
        planned_ban=planned_ban,
    )


@app.get("/api/heroes")
def heroes():
    try:
        return jsonify({"heroes": load_hero_options(), "supports_planned_ban": True}), 200
    except Exception as e:
        logging.exception("Error loading heroes")
        return jsonify({"message": f"Error: {str(e)}"}), 500


@app.get("/api/heroes/<hero_code>/avatar")
def hero_avatar(hero_code: str):
    portrait_path = PORTRAIT_DIR / hero_code / "c.png"
    if not portrait_path.exists():
        abort(404)

    return send_from_directory(portrait_path.parent, portrait_path.name)


@app.get("/api/icons/elements/<icon_name>")
def element_icon(icon_name: str):
    icon_path = ELEMENT_ICON_DIR / icon_name
    if not icon_path.exists():
        abort(404)

    return send_from_directory(ELEMENT_ICON_DIR, icon_name)


@app.get("/api/icons/roles/<icon_name>")
def role_icon(icon_name: str):
    icon_path = ROLE_ICON_DIR / icon_name
    if not icon_path.exists():
        abort(404)

    return send_from_directory(ROLE_ICON_DIR, icon_name)


@app.get("/api/init_recommender")
@app.get("/init_recommender")
def init_recommender():
    try:
        load_recommender()
        return jsonify({"message": "Recommender model initialized successfully"}), 200
    except Exception as e:
        logging.exception("Error initializing recommender")
        return jsonify({"message": f"Error: {str(e)}"}), 500


def resolve_planned_ban(
    target: str | None,
    user_picks: list[str],
    enemy_picks: list[str],
    first_pick_team: str,
    prebans: list[str],
) -> str | None:
    if not target or target in user_picks or target in prebans or enemy_picks.count(target) != 1:
        return None
    counts = (len(user_picks), len(enemy_picks))
    ally_first = first_pick_team == "My Team"
    if counts != (5, 5) and planning_pick_order(first_pick_team, *counts) is None:
        return None
    slot = enemy_picks.index(target)
    if slot == 2 or (ally_first and slot == 4):
        return None
    return target if target in load_final_ban_valid_heroes() else None


@app.get("/api/recommend")
@app.get("/recommend")
def recommend_characters():
    try:
        ensure_recommender_loaded()
        enemy_picks = parse_picks(request.args.get("enemy_picks"))
        user_picks = parse_picks(request.args.get("user_picks"))
        ally_preban = parse_picks(request.args.get("ally_preban"))
        enemy_preban = parse_picks(request.args.get("enemy_preban"))
        first_pick_team = request.args.get("first_pick_team", "My Team")
        raw_warfare_rules = request.args.get("warfare_rules")

        if first_pick_team not in {"My Team", "Enemy Team"}:
            return jsonify({"message": "first_pick_team must be 'My Team' or 'Enemy Team'"}), 400

        try:
            warfare_rules = normalize_warfare_rules_param(raw_warfare_rules)
        except ValueError as exc:
            return jsonify({"message": str(exc)}), 400

        planned_ban = resolve_planned_ban(
            request.args.get("planned_ban"), user_picks, enemy_picks, first_pick_team, ally_preban + enemy_preban
        )
        # Final bans use the full roster, including heroes outside the model vocabulary.
        roster = load_final_ban_valid_heroes() if len(user_picks) == len(enemy_picks) == 5 else available_heroes
        normalized_user_picks = normalize_picks(user_picks, roster)
        normalized_enemy_picks = normalize_picks(enemy_picks, roster)
        normalized_ally_preban = normalize_picks(ally_preban, roster)
        normalized_enemy_preban = normalize_picks(enemy_preban, roster)

        cache_key = recommendation_cache_key(
            planned_ban=planned_ban,
            user_picks=normalized_user_picks,
            enemy_picks=normalized_enemy_picks,
            ally_preban=normalized_ally_preban,
            enemy_preban=normalized_enemy_preban,
            first_pick_team=first_pick_team,
            warfare_rules=warfare_rules,
        )
        cached_payload = get_cached_recommendation(cache_key)
        from_cache = cached_payload is not None
        inference_debug: dict[str, object] | None = {} if debug_recommendations_enabled() else None

        if from_cache:
            payload = dict(cached_payload)
        else:
            payload = dict(
                predict_next_hero(
                    normalized_enemy_picks,
                    normalized_user_picks,
                    first_pick_team,
                    ally_preban=normalized_ally_preban,
                    enemy_preban=normalized_enemy_preban,
                    warfare_rules=warfare_rules,
                    inference_debug=inference_debug,
                    planned_ban=planned_ban,
                )
            )
            store_cached_recommendation(cache_key, payload)

        if debug_recommendations_enabled():
            payload["debug"] = collect_recommend_debug(
                raw_warfare_rules=raw_warfare_rules,
                normalized_warfare_rules=warfare_rules,
                user_picks=normalized_user_picks,
                enemy_picks=normalized_enemy_picks,
                ally_preban=normalized_ally_preban,
                enemy_preban=normalized_enemy_preban,
                first_pick_team=first_pick_team,
                from_cache=from_cache,
                payload=payload,
                inference_debug=inference_debug,
                available_heroes=available_heroes,
                reranker_enabled=reranker_enabled(),
                model_path=TRANSFORMER_MODEL_PATH,
                variables_path=TRANSFORMER_VARIABLES_PATH,
            )
            payload["debug"]["cache_key"] = {
                "user_picks": list(cache_key[0]),
                "enemy_picks": list(cache_key[1]),
                "ally_preban": list(cache_key[2]),
                "enemy_preban": list(cache_key[3]),
                "first_pick_team": cache_key[4],
                "warfare_rules": cache_key[5],
                "planned_ban": planned_ban,
            }

        return jsonify(payload), 200
    except Exception as e:
        logging.exception("Error generating recommendation")
        return jsonify({"message": f"Error: {str(e)}"}), 500


@app.get("/api/preban_recommend")
@app.get("/preban_recommend")
def recommend_preban_characters():
    try:
        excluded_heroes = parse_picks(request.args.get("excluded_heroes"))
        top_k = parse_top_k(request.args.get("top_k"), default=10, maximum=50)
        raw_side = (request.args.get("preban_side") or "").strip().lower()
        if raw_side == "user":
            source = "ally"
        elif raw_side == "enemy":
            source = "enemy"
        else:
            source = "combined"
        first_pick_side = resolve_preban_first_pick_side(
            parse_first_pick_side(request.args.get("first_pick_team")),
            preban_source=source,
        )
        return jsonify(
            recommend_prebans(
                excluded_heroes,
                top_k,
                source=source,
                first_pick_side=first_pick_side,
            )
        ), 200
    except Exception as e:
        logging.exception("Error generating preban recommendation")
        return jsonify({"message": f"Error: {str(e)}"}), 500


@app.get("/api/debug/runtime")
def debug_runtime():
    try:
        ensure_recommender_loaded()
        return jsonify(
            build_runtime_debug_payload(
                recommender_service_file=str(Path(__file__).resolve()),
                transformer_model_path=TRANSFORMER_MODEL_PATH,
                transformer_variables_path=TRANSFORMER_VARIABLES_PATH,
                transformer_model_loaded=transformer_model is not None,
                transformer_encoders=transformer_encoders,
                available_heroes=available_heroes,
            )
        ), 200
    except Exception as exc:
        logging.exception("Error building runtime debug payload")
        return jsonify({"message": str(exc)}), 500


@app.get("/api/debug/hero/<hero_code>")
def debug_hero(hero_code: str):
    try:
        ensure_recommender_loaded()
        return jsonify(
            build_hero_debug_payload(
                hero_code,
                transformer_encoders=transformer_encoders,
                available_heroes=available_heroes,
            )
        ), 200
    except Exception as exc:
        logging.exception("Error building hero debug payload for %s", hero_code)
        return jsonify({"message": str(exc)}), 500


@app.get("/api/status")
@app.get("/status")
def status():
    return jsonify(
        {
            "message": "Server is running",
            "app": "e7_bp_helper",
            "frontend_enabled": frontend_enabled(),
            "reranker_enabled": reranker_enabled(),
            "debug_recommendations_enabled": debug_recommendations_enabled(),
            "windows_version": _windows_version(),
        }
    ), 200


def frontend_enabled() -> bool:
    return FRONTEND_DIST_DIR.is_dir() and (FRONTEND_DIST_DIR / "index.html").is_file()


def _windows_version() -> str | None:
    try:
        from .windows_patch import installed_version

        version = installed_version(APP_BASE_DIR)
    except Exception:
        logging.exception("Could not read the Windows app version")
        return None
    return None if version is None else version.version


@app.get("/")
def serve_frontend_index():
    if not frontend_enabled():
        abort(404)
    return send_from_directory(FRONTEND_DIST_DIR, "index.html")


@app.get("/<path:asset_path>")
def serve_frontend_asset(asset_path: str):
    if asset_path.startswith("api/"):
        abort(404)

    if not frontend_enabled():
        abort(404)

    requested = FRONTEND_DIST_DIR / asset_path
    if requested.is_file():
        return send_from_directory(FRONTEND_DIST_DIR, asset_path)

    return send_from_directory(FRONTEND_DIST_DIR, "index.html")


def run_server(*, host: str | None = None, port: int | None = None) -> None:
    selected_host = host or os.environ.get("HOST", "127.0.0.1")
    selected_port = port or int(os.environ.get("PORT") or 5000)
    (APP_BASE_DIR / "recommender_service_port.txt").write_text(str(selected_port), encoding="utf-8")
    print(f"Starting recommender service on port {selected_port}")
    print(f"RECOMMENDER_RERANKER={'enabled' if reranker_enabled() else 'disabled'}")
    print(f"RECOMMENDER_DEBUG={'enabled' if debug_recommendations_enabled() else 'disabled'}")
    if frontend_enabled():
        print(f"Serving frontend from {FRONTEND_DIST_DIR}")
    app.run(host=selected_host, port=selected_port, debug=False, use_reloader=False)


if __name__ == "__main__":
    run_server()
