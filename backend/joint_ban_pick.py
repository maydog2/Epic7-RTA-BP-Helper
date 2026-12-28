"""Compare legal ban plans against the actual four allies at pick ten."""

from __future__ import annotations

from dataclasses import dataclass

from . import final_ban_recommender as bans
from . import recommendation_reranker as picks


@dataclass(frozen=True)
class FollowUp:
    hero: str
    against: str | None
    score: float


@dataclass(frozen=True)
class Plan:
    ban: str
    base: float
    recovery: float
    best_pick: FollowUp

    @property
    def score(self) -> float:
        return 0.5 * self.base + 0.5 * self.recovery


def _strength(value: float) -> float:
    # A 10% share of the top ten, or a 0.10 association, maps to the midpoint.
    return value / (value + 0.10)


def _follow_up(
    hero: str, model_share: float, allies: list[str], gaps: dict[str, float],
    backup: float, warfare_rules: str,
) -> FollowUp:
    responses = picks.load_response_lookup()
    impact = 0.0
    against = None
    for enemy, gap in gaps.items():
        entry = responses.get(("10", hero, enemy))
        if entry and entry.score * gap > impact:
            impact = entry.score * gap
            # Sparse co-occurrences should not become a specific counter claim.
            against = enemy if entry.response_count >= 10 and entry.score >= 0.10 else None

    synergy, _ = picks._lookup_synergy(hero, allies)
    # The opposing first picker can ban our tenth pick. If it happens, all
    # four prior allies survive, including otherwise bannable counters.
    history = bans.lookup_historical_ban_rate(
        bans.load_final_ban_stats_artifact(), actor_pick_order="first",
        warfare_rule=warfare_rules, position_bucket="10", hero=hero,
    )
    risk = history.historical_score if history.eligible_count else history.parent_rate
    safety = 1.0 - risk * (1.0 - backup)
    score = (
        0.40 * _strength(impact)
        + 0.25 * _strength(synergy)
        + 0.20 * _strength(model_share)
        + 0.15 * safety
    )
    return FollowUp(hero, against, score)


def evaluate_plans(
    allies: list[str], enemies: list[str], warfare_rules: str,
    base_scores: dict[str, float], model_scores: dict[str, dict[str, float]],
) -> list[Plan]:
    """Each model_scores entry contains that plan's legal Transformer top ten."""
    ally_picks = bans.derive_ordered_picks(allies, first_pick_team="Enemy Team", side="ally")
    gaps, coverage = {}, {}
    # Include the protected enemy as a threat even though they cannot be banned.
    for pick in bans.derive_ordered_picks(enemies, first_pick_team="Enemy Team", side="enemy"):
        enemy = str(pick["hero"])
        lack, _, _, _, details = bans.ally_lack_response_score(
            enemy, ally_picks, first_pick_team="Enemy Team", position_bucket=str(pick["position_bucket"]),
        )
        gaps[enemy] = 1.0 - _strength(1.0 - lack) if enemy in bans.candidates_with_response_evidence() else 0.5
        coverage[enemy] = _strength(float(details["original_team_response_coverage"]))

    plans = []
    for target, base in base_scores.items():
        candidates = model_scores[target]
        total = sum(candidates.values())
        if total <= 0 or len(candidates) < 3:
            return []
        remaining = {enemy: gap for enemy, gap in gaps.items() if enemy != target}
        backup = sum(coverage[enemy] for enemy in remaining) / len(remaining)
        options = [
            _follow_up(hero, probability / total, allies, remaining, backup, warfare_rules)
            for hero, probability in candidates.items()
        ]
        options.sort(key=lambda pick: (-pick.score, pick.hero))
        recovery = sum(weight * pick.score for weight, pick in zip((0.60, 0.25, 0.15), options))
        plans.append(Plan(target, base, recovery, options[0]))
    return sorted(plans, key=lambda plan: (-plan.score, plan.ban))


def suggested_plan(plans: list[Plan]) -> Plan | None:
    if len(plans) < 2 or plans[0].score < bans.SUGGESTION_MIN_SCORE:
        return None
    if round(plans[0].score - plans[1].score, 8) < bans.SUGGESTION_MIN_LEAD[10]:
        return None
    return plans[0]
