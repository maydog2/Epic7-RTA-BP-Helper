"""Shared helpers for Epic Seven RTA match history (JSONL raw format)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dateutil.relativedelta import relativedelta

SIDES = frozenset({"ally", "enemy"})
RAW_JSONL_PATH = Path("data/epic7_match_history_raw.jsonl")
ALLY_FINAL_BAN_TARGET = "ally_final_ban_target"
ENEMY_FINAL_BAN_TARGET = "enemy_final_ban_target"
FINAL_BAN_TARGET_FIELDS = (ALLY_FINAL_BAN_TARGET, ENEMY_FINAL_BAN_TARGET)
INVALID_HERO_TOKENS = frozenset({"", "unknown", "<PAD>", "<UNK>"})
POSITION_BUCKETS = frozenset(
    {"1", "2_3", "4", "5_protected", "6_protected", "7", "8_9", "10"}
)


def match_signature(match: dict[str, Any]) -> tuple:
    """Identify a match by first/second pick, independent of whose page listed it."""
    first = match["first_pick_side"]
    second = "enemy" if first == "ally" else "ally"
    draft = tuple(
        (entry["order"], entry["side"] == first, entry["hero"])
        for entry in sorted(match["draft"], key=lambda entry: entry["order"])
    )
    # Final bans can be filled in by a later scrape. Preban order is immaterial.
    return (
        match["winner_side"] == first,
        tuple(sorted(match.get(f"{first}_preban", []))),
        tuple(sorted(match.get(f"{second}_preban", []))),
        draft,
        match.get("season"),
        match.get("patch"),
        match.get("warfare_rules"),
    )


def get_position_bucket(order: int) -> str:
    if order == 1:
        return "1"
    if order in (2, 3):
        return "2_3"
    if order == 4:
        return "4"
    if order == 5:
        return "5_protected"
    if order == 6:
        return "6_protected"
    if order == 7:
        return "7"
    if order in (8, 9):
        return "8_9"
    if order == 10:
        return "10"
    raise ValueError(f"Invalid draft order: {order}")


def make_draft_entry(*, order: int, side: str, hero: str) -> dict[str, Any]:
    return {
        "order": order,
        "side": side,
        "hero": hero,
        "position_bucket": get_position_bucket(order),
    }


def enrich_match_draft(match: dict[str, Any]) -> dict[str, Any]:
    enriched_draft: list[dict[str, Any]] = []
    for entry in match["draft"]:
        order = int(entry["order"])
        enriched = dict(entry)
        enriched["position_bucket"] = get_position_bucket(order)
        enriched_draft.append(enriched)
    return {**match, "draft": enriched_draft}


def hero_code_from_li(hero_li) -> str | None:
    hero_img = hero_li.find("img")
    if not hero_img:
        return None
    code = hero_img.get("alt")
    if not code or code == "Unknown":
        return None
    return code


def _li_class_names(hero_li) -> set[str]:
    classes = hero_li.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    return set(classes)


def is_final_banned_pick_li(hero_li) -> bool:
    classes = _li_class_names(hero_li)
    return "pick-hero" in classes and "ban" in classes


@dataclass(frozen=True)
class TeamDraftExtraction:
    prebans: list[str]
    picks: list[str]
    final_banned_pick: str | None
    error: str | None = None


def extract_team_draft(team_div) -> TeamDraftExtraction:
    """Stove RTA: prebans are li.preban-hero; final ban marks one li.pick-hero with ban."""
    if not team_div:
        return TeamDraftExtraction([], [], None, "missing team panel")

    prebans: list[str] = []
    for li in team_div.select("li.preban-hero"):
        code = hero_code_from_li(li)
        if code:
            prebans.append(code)

    picks: list[str] = []
    banned_picks: list[str] = []
    for li in team_div.select("li.pick-hero"):
        code = hero_code_from_li(li)
        if not code:
            continue
        picks.append(code)
        if is_final_banned_pick_li(li):
            banned_picks.append(code)

    if len(banned_picks) > 1:
        return TeamDraftExtraction(
            prebans,
            picks,
            None,
            f"multiple final ban markers: {banned_picks}",
        )

    return TeamDraftExtraction(prebans, picks, banned_picks[0] if banned_picks else None)


def extract_preban_and_picks(team_div) -> tuple[list[str], list[str]]:
    extraction = extract_team_draft(team_div)
    return extraction.prebans, extraction.picks


def enemy_protected_order_for_match(first_pick_side: str) -> int:
    return 6 if first_pick_side == "ally" else 5


def ally_protected_order_for_match(first_pick_side: str) -> int:
    return 5 if first_pick_side == "ally" else 6


def draft_heroes_by_side(draft: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    ally_heroes: set[str] = set()
    enemy_heroes: set[str] = set()
    for entry in draft:
        hero = entry.get("hero")
        side = entry.get("side")
        if not hero or side not in SIDES:
            continue
        if side == "ally":
            ally_heroes.add(hero)
        else:
            enemy_heroes.add(hero)
    return ally_heroes, enemy_heroes


def draft_order_for_hero(draft: list[dict[str, Any]], hero: str) -> int | None:
    for entry in draft:
        if entry.get("hero") == hero:
            order = entry.get("order")
            return int(order) if order is not None else None
    return None


def has_complete_final_ban_targets(match: dict[str, Any]) -> bool:
    return all(match.get(field) for field in FINAL_BAN_TARGET_FIELDS)


def merge_final_ban_targets(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    incoming_fields = FINAL_BAN_TARGET_FIELDS
    if existing["first_pick_side"] != incoming["first_pick_side"]:
        incoming_fields = incoming_fields[::-1]
    for field, incoming_field in zip(FINAL_BAN_TARGET_FIELDS, incoming_fields):
        if not merged.get(field) and incoming.get(incoming_field):
            merged[field] = incoming[incoming_field]
    return merged


def should_merge_final_ban_targets(existing: dict[str, Any], incoming: dict[str, Any]) -> bool:
    if not has_complete_final_ban_targets(incoming):
        return False
    return not has_complete_final_ban_targets(existing)


def detect_first_pick_side(ally_team_div, enemy_team_div) -> str | None:
    """Detect the visible FIRST PICK marker from Stove team panes.

    Stove renders `em.firstpick` on both panes in some layouts, but only the
    active first-pick side carries the `show` class.
    """
    ally_visible = bool(ally_team_div and ally_team_div.select_one("em.firstpick.show"))
    enemy_visible = bool(enemy_team_div and enemy_team_div.select_one("em.firstpick.show"))
    if ally_visible != enemy_visible:
        return "ally" if ally_visible else "enemy"

    # Fallback for older markup where only one side contains the marker.
    ally_marker = bool(ally_team_div and ally_team_div.select_one("em.firstpick"))
    enemy_marker = bool(enemy_team_div and enemy_team_div.select_one("em.firstpick"))
    if ally_marker != enemy_marker:
        return "ally" if ally_marker else "enemy"

    return None


def detect_first_pick_side_from_battle(battle) -> str | None:
    """Detect first-pick side from both summary and expanded detail markup."""
    for ally_selector, enemy_selector in (
        ("div.my-team.w-100", "div.enemy-team.w-100"),
        ("div.my-team-detail", "div.enemy-team-detail"),
    ):
        first_pick_side = detect_first_pick_side(
            battle.select_one(ally_selector),
            battle.select_one(enemy_selector),
        )
        if first_pick_side is not None:
            return first_pick_side
    return None


def extract_season_patch(battle) -> dict[str, str]:
    """Return season/patch when present on the battle card."""
    extra: dict[str, str] = {}
    season_el = battle.select_one("p.season-name")
    if season_el and season_el.get_text(strip=True):
        extra["season"] = season_el.get_text(strip=True)
    patch_el = battle.select_one("span.patch-version")
    if patch_el and patch_el.get_text(strip=True):
        extra["patch"] = patch_el.get_text(strip=True)
    return extra


def extract_warfare_rules(battle) -> dict[str, str]:
    """Return warfare_rules from Stove battle summary when present."""
    rule_el = battle.select_one("p.opening-rule-block")
    if rule_el is None:
        return {}

    raw_text = rule_el.get_text(" ", strip=True)
    if not raw_text:
        return {}

    if raw_text.lower().startswith("warfare rules"):
        _, _, value = raw_text.partition(":")
        rule = value.strip()
    else:
        rule = raw_text

    if not rule:
        return {}
    return {"warfare_rules": rule}


_RELATIVE_TIME_RE = re.compile(
    r"^(?:(?P<just>just now)|(?:(?P<a_an>a|an)\s+)?(?P<num>\d+)?\s*"
    r"(?P<unit>second|minute|hour|day|week|month|year)s?\s+ago)$",
    re.IGNORECASE,
)


def parse_relative_time_text(text: str, *, now: datetime | None = None) -> datetime | None:
    """Parse Stove relative timestamps such as 'a day ago' or '3 hours ago'."""
    normalized = text.strip()
    if not normalized:
        return None

    match = _RELATIVE_TIME_RE.match(normalized)
    if not match:
        return None

    reference = now or datetime.now()
    if match.group("just"):
        return reference

    amount = int(match.group("num") or 1)
    unit = match.group("unit").lower()
    if unit in {"second", "minute", "hour", "day", "week"}:
        delta = timedelta(**{f"{unit}s": amount})
        return reference - delta
    if unit == "month":
        return reference - relativedelta(months=amount)
    if unit == "year":
        return reference - relativedelta(years=amount)
    return None


def extract_played_at(battle, *, now: datetime | None = None) -> tuple[datetime | None, str | None]:
    """Return parsed played-at time and the raw relative text from a battle card."""
    info = battle.select_one("div.battle-result-info")
    if not info:
        return None, None

    for paragraph in info.find_all("p", recursive=False):
        if paragraph.get("class"):
            continue
        raw_text = paragraph.get_text(" ", strip=True)
        played_at = parse_relative_time_text(raw_text, now=now)
        if played_at is not None:
            return played_at, raw_text
    return None, None


def is_match_within_days(
    played_at: datetime,
    max_days: int,
    *,
    now: datetime | None = None,
) -> bool:
    cutoff = (now or datetime.now()) - timedelta(days=max_days)
    return played_at >= cutoff


def validate_match_record(match: dict[str, Any]) -> list[str]:
    """Return a list of validation error messages (empty if valid)."""
    errors: list[str] = []
    required = (
        "match_id",
        "first_pick_side",
        "winner_side",
        "ally_preban",
        "enemy_preban",
        "draft",
    )
    for key in required:
        if key not in match:
            errors.append(f"match {match.get('match_id', '?')}: missing field '{key}'")
            return errors

    fps = match["first_pick_side"]
    ws = match["winner_side"]
    if fps not in SIDES:
        errors.append(f"match {match['match_id']}: invalid first_pick_side '{fps}'")
    if ws not in SIDES:
        errors.append(f"match {match['match_id']}: invalid winner_side '{ws}'")

    for field in ("ally_preban", "enemy_preban"):
        bans = match[field]
        if not isinstance(bans, list):
            errors.append(f"match {match['match_id']}: {field} must be a list")
            continue
        if len(bans) != len(set(bans)):
            errors.append(f"match {match['match_id']}: duplicate heroes in {field}")

    draft = match.get("draft")
    if not isinstance(draft, list):
        errors.append(f"match {match['match_id']}: draft must be a list")
        return errors

    orders: list[int] = []
    ally_picks = 0
    enemy_picks = 0
    drafted_heroes: list[str] = []

    for entry in draft:
        if not isinstance(entry, dict):
            errors.append(f"match {match['match_id']}: draft entry must be an object")
            continue
        side = entry.get("side")
        hero = entry.get("hero")
        order = entry.get("order")
        position_bucket = entry.get("position_bucket")
        if side not in SIDES:
            errors.append(f"match {match['match_id']}: invalid draft side '{side}'")
        if not hero:
            errors.append(f"match {match['match_id']}: draft entry missing hero")
        else:
            drafted_heroes.append(hero)
        if order is not None:
            order_int = int(order)
            orders.append(order_int)
            expected_bucket = get_position_bucket(order_int)
            if position_bucket is None:
                errors.append(
                    f"match {match['match_id']}: draft order {order_int} missing position_bucket"
                )
            elif position_bucket != expected_bucket:
                errors.append(
                    f"match {match['match_id']}: draft order {order_int} has "
                    f"position_bucket '{position_bucket}', expected '{expected_bucket}'"
                )
            elif position_bucket not in POSITION_BUCKETS:
                errors.append(
                    f"match {match['match_id']}: invalid position_bucket '{position_bucket}'"
                )
        if side == "ally":
            ally_picks += 1
        elif side == "enemy":
            enemy_picks += 1

    if len(orders) != len(set(orders)):
        errors.append(f"match {match['match_id']}: duplicate draft order values")
    if len(orders) != 10 or sorted(orders) != list(range(1, 11)):
        errors.append(f"match {match['match_id']}: draft orders must be 1..10")
    if ally_picks != 5 or enemy_picks != 5:
        errors.append(
            f"match {match['match_id']}: expected 5 ally and 5 enemy picks, "
            f"got {ally_picks}/{enemy_picks}"
        )
    if len(drafted_heroes) != len(set(drafted_heroes)):
        errors.append(f"match {match['match_id']}: duplicate heroes in draft")

    order_one = next((e for e in draft if e.get("order") == 1), None)
    if order_one and fps in SIDES and order_one.get("side") != fps:
        errors.append(
            f"match {match['match_id']}: first_pick_side '{fps}' "
            f"does not match draft order 1 side '{order_one.get('side')}'"
        )

    ban_set = set(match.get("ally_preban") or []) | set(match.get("enemy_preban") or [])
    overlap = ban_set & set(drafted_heroes)
    if overlap:
        errors.append(
            f"match {match['match_id']}: prebanned heroes appear in draft: {sorted(overlap)}"
        )

    present_final_ban_fields = [
        field for field in FINAL_BAN_TARGET_FIELDS if match.get(field) is not None
    ]
    if len(present_final_ban_fields) == 1:
        missing = next(field for field in FINAL_BAN_TARGET_FIELDS if field not in present_final_ban_fields)
        errors.append(
            f"match {match['match_id']}: final ban fields must both be present or absent; "
            f"missing '{missing}'"
        )
    elif len(present_final_ban_fields) == 2:
        ally_heroes, enemy_heroes = draft_heroes_by_side(draft)
        ally_target = match.get(ALLY_FINAL_BAN_TARGET)
        enemy_target = match.get(ENEMY_FINAL_BAN_TARGET)
        for field_name, target in (
            (ALLY_FINAL_BAN_TARGET, ally_target),
            (ENEMY_FINAL_BAN_TARGET, enemy_target),
        ):
            if not isinstance(target, str) or not target.strip():
                errors.append(f"match {match['match_id']}: {field_name} must be a non-empty string")
                continue
            if target in INVALID_HERO_TOKENS:
                errors.append(f"match {match['match_id']}: invalid {field_name} '{target}'")

        if isinstance(ally_target, str) and ally_target:
            if ally_target not in enemy_heroes:
                errors.append(
                    f"match {match['match_id']}: {ALLY_FINAL_BAN_TARGET} '{ally_target}' "
                    "is not in enemy draft picks"
                )
            if ally_target in ban_set:
                errors.append(
                    f"match {match['match_id']}: {ALLY_FINAL_BAN_TARGET} '{ally_target}' "
                    "appears in preban"
                )
            ally_target_order = draft_order_for_hero(draft, ally_target)
            if (
                fps in SIDES
                and ally_target_order is not None
                and ally_target_order == enemy_protected_order_for_match(fps)
            ):
                errors.append(
                    f"match {match['match_id']}: {ALLY_FINAL_BAN_TARGET} '{ally_target}' "
                    "targets a protected enemy pick"
                )

        if isinstance(enemy_target, str) and enemy_target:
            if enemy_target not in ally_heroes:
                errors.append(
                    f"match {match['match_id']}: {ENEMY_FINAL_BAN_TARGET} '{enemy_target}' "
                    "is not in ally draft picks"
                )
            if enemy_target in ban_set:
                errors.append(
                    f"match {match['match_id']}: {ENEMY_FINAL_BAN_TARGET} '{enemy_target}' "
                    "appears in preban"
                )
            enemy_target_order = draft_order_for_hero(draft, enemy_target)
            if (
                fps in SIDES
                and enemy_target_order is not None
                and enemy_target_order == ally_protected_order_for_match(fps)
            ):
                errors.append(
                    f"match {match['match_id']}: {ENEMY_FINAL_BAN_TARGET} '{enemy_target}' "
                    "targets a protected ally pick"
                )

    return errors
