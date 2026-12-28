import unittest
from unittest.mock import patch

from backend import recommender_service as service
from backend.final_ban_recommender import build_ban_candidates, derive_ordered_picks
from backend.recommender_service import load_final_ban_valid_heroes, resolve_planned_ban


class FinalBanValidHeroesTests(unittest.TestCase):
    def test_api_plan_cache_and_out_of_vocab_ban_target(self) -> None:
        client = service.app.test_client()
        params = {
            "user_picks": "c1001,c1002,c1003,c1004,c1006",
            "enemy_picks": "c2001,c2002,c2003,c2004,c5069",
            "first_pick_team": "Enemy Team",
        }
        service.clear_recommendation_cache()
        self.addCleanup(service.clear_recommendation_cache)
        with patch.object(service, "ensure_recommender_loaded"), patch.object(service, "available_heroes", {}):
            baseline = client.get("/api/recommend", query_string=params).get_json()
            for code in ("c5069", "c2001", "c5069"):
                result = client.get("/api/recommend", query_string=dict(params, planned_ban=code)).get_json()
                self.assertEqual(result["top_10_heroes"][0], code)
                self.assertEqual(result["top_10_rates"][0], 99.0)
            self.assertEqual(client.get("/api/recommend", query_string=params).get_json(), baseline)
            self.assertNotIn("planned_ban", baseline)

    def test_plan_only_on_ally_late_picks_and_final_ban(self) -> None:
        ally = ["c1001", "c1002", "c1003", "c1004", "c1005"]
        enemy = ["c2001", "c2002", "c2003", "c2004", "c5069"]
        for first, turns in [
            ("My Team", {(3, 4), (4, 4), (5, 5)}),
            ("Enemy Team", {(4, 5), (5, 5)}),
        ]:
            for a in range(6):
                for b in range(6):
                    plan = resolve_planned_ban("c2001", ally[:a], enemy[:b], first, [])
                    self.assertEqual(plan, "c2001" if (a, b) in turns else None)
            self.assertIsNone(resolve_planned_ban("c2003", ally, enemy, first, []))
            self.assertIsNone(resolve_planned_ban("c2001", ally, enemy, first, ["c2001"]))
        self.assertIsNone(resolve_planned_ban("c5069", ally, enemy, "My Team", []))
        self.assertEqual(resolve_planned_ban("c5069", ally, enemy, "Enemy Team", []), "c5069")

    def test_c5069_in_hero_details_valid_set(self) -> None:
        valid_heroes = load_final_ban_valid_heroes()
        self.assertIn("c5069", valid_heroes)

    def test_new_hero_not_filtered_from_ban_candidates(self) -> None:
        valid_heroes = load_final_ban_valid_heroes()
        ally = derive_ordered_picks(
            ["c1001", "c1002", "c1003", "c1004", "c1005"],
            first_pick_team="My Team",
            side="ally",
        )
        enemy = derive_ordered_picks(
            ["c2001", "c2002", "c2003", "c2004", "c5069"],
            first_pick_team="My Team",
            side="enemy",
        )

        candidates, filtered_out = build_ban_candidates(
            ally_picks=ally,
            enemy_picks=enemy,
            first_pick_team="My Team",
            valid_heroes=valid_heroes,
        )

        candidate_heroes = {str(pick["hero"]) for pick in candidates}
        self.assertIn("c5069", candidate_heroes)
        self.assertFalse(
            any(item["hero"] == "c5069" and item["reason"] == "invalid_hero" for item in filtered_out),
        )


if __name__ == "__main__":
    unittest.main()
