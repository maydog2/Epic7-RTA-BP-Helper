import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from backend import recommender_service as service
from backend.recommendation_reranker import HeroAppearanceStat, load_planned_ban_scores
from backend.recommender_service import rank_available_recommendations
from transformer_draft_data import DraftEncoders, TRANSFORMER_ENCODERS_PATH, build_inference_arrays


class RecommendationMaskingTests(unittest.TestCase):
    def test_early_suggestion_never_simulates_a_plan_before_acceptance(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        allies = ["c7016", "c2131", "c2049", "c2076"]
        enemies = ["c6005", "c5112", "c5147", "c2181"]

        def predict(arrays, *args):
            masks = arrays["candidate_mask"]
            return masks / masks.sum(axis=1, keepdims=True)

        with (
            patch.object(service, "transformer_model", object()),
            patch.object(service, "transformer_encoders", encoders),
            patch.object(service, "available_heroes", encoders.hero_to_id),
            patch.object(service, "reranker_enabled", return_value=False),
            patch.object(service, "_predict_transformer_batch", side_effect=predict) as inference,
            patch.object(service, "suggest_planned_ban", side_effect=["c2181", None] * 2) as suggest,
        ):
            for team in (allies[:3], allies):
                shown = service.predict_next_hero(enemies, team, "My Team")
                self.assertEqual(shown.pop("suggested_ban"), "c2181")
                self.assertNotIn("planned_ban", shown)
                self.assertEqual(shown, service.predict_next_hero(enemies, team, "My Team"))
                accepted = service.predict_next_hero(enemies, team, "My Team", planned_ban="c2181")
                self.assertEqual(accepted["planned_ban"], "c2181")
                self.assertNotIn("suggested_ban", accepted)
            self.assertEqual(suggest.call_count, 4)
            self.assertEqual([len(c.args[0]["current_order"]) for c in inference.call_args_list], [1, 1, 9] * 2)

    def test_replacement_priority_and_role_limit(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        # Three knights, a mage and an unscored fallback. The most popular
        # knight loses to two lower-interference knights.
        pool = ["c6024", "c1104", "c2124", "c2076", "c6005"]
        scores = {"c6024": 0.3, "c1104": 0.2, "c2124": 0.1, "c2076": 0.4}
        result = service.select_replacements(pool, encoders, scores)
        self.assertEqual([encoders.id_to_hero[i] for i in result], ["c2124", "c1104", "c2076", "c6005"])
        self.assertEqual(service.select_replacements(pool[::-1], encoders, scores), result)

    def test_replacement_pool_respects_appearance_threshold_and_exclusions(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        arrays = build_inference_arrays(
            encoders, user_picks=["c6005"], enemy_picks=["c7016", "c5112"],
            first_pick_team="My Team", ally_preban=["c2186"], enemy_preban=["c2188"],
        )
        counts = {h: HeroAppearanceStat(500, 0) for h in ["c6005", "c7016", "c2186", "c2188", "c1104"]}
        counts["c2124"] = HeroAppearanceStat(499, 0)
        with patch.object(service, "load_hero_appearance_stats", return_value=counts):
            self.assertEqual(service.eligible_replacements(arrays, encoders), ["c1104"])

    def test_replacement_scores_are_specific_to_pick_order(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        scores = load_planned_ban_scores()
        self.assertEqual(set(scores), {8, 9, 10})
        for order in (8, 9, 10):
            arrays = build_inference_arrays(
                encoders,
                user_picks=["c6005", "c5154", "c2148", "c2076"][:3 if order == 8 else 4],
                enemy_picks=["c7016", "c5112", "c5147", "c2124", "c6024"][:5 if order == 10 else 4],
                first_pick_team="Enemy Team" if order == 10 else "My Team",
            )
            slot = int(np.flatnonzero(arrays["draft_hero_ids"][0] == encoders.hero_id("c2124"))[0])
            _, ids = service._planned_ban_batch(arrays, encoders, slot, include_full=order != 10)
            self.assertEqual(len(ids), 8)
            self.assertLessEqual(max(Counter(encoders.hero_role_ids[ids]).values()), 2)
            selected_scores = [scores[order][encoders.id_to_hero[i]] for i in ids]
            self.assertEqual(selected_scores, sorted(selected_scores))
            available = service.eligible_replacements(arrays, encoders)
            self.assertEqual(selected_scores[0], min(scores[order][h] for h in available if h in scores[order]))

    def test_plan_blends_probabilities_before_top_ten_only_for_orders_eight_and_nine(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        allies = ["c7016", "c2131", "c2049", "c2076"]
        enemies = ["c6005", "c5112", "c5147", "c2181", "c6024"]
        target = enemies[0]
        available = [code for code in encoders.id_to_hero[2:] if code not in allies + enemies]

        def predict(arrays, *args):
            masks = arrays["candidate_mask"]
            self.assertTrue(np.all(masks[:, encoders.hero_id(target)] == 0))
            self.assertEqual(len(masks), 9 if weight else 8)
            scores = np.zeros_like(masks, dtype=float)
            scores[:8, [encoders.hero_id(hero) for hero in available[:10]]] = 0.1
            # A single extreme simulation must not push a candidate into the top ten.
            scores[0] = 0
            scores[0, encoders.hero_id(available[11])] = 1.0
            if weight:
                self.assertIn(encoders.hero_id(target), arrays["draft_hero_ids"][-1])
                scores[-1, encoders.hero_id(available[10])] = 1.0
            return scores * masks

        with (
            patch.object(service, "transformer_model", object()),
            patch.object(service, "transformer_encoders", encoders),
            patch.object(service, "available_heroes", encoders.hero_to_id),
            patch.object(service, "reranker_enabled", return_value=False),
            patch.object(service, "_predict_transformer_batch", side_effect=predict) as inference,
        ):
            for order, weight in [(8, 0.2), (9, 0.3), (10, 0.0)]:
                with self.subTest(order=order):
                    inference.reset_mock()
                    result = service.predict_next_hero_transformer(
                        enemies[:5 if order == 10 else 4],
                        allies[:3 if order == 8 else 4],
                        "Enemy Team" if order == 10 else "My Team",
                        planned_ban=target,
                    )
                    inference.assert_called_once()
                    self.assertNotIn(available[11], result["top_10_heroes"])
                    self.assertEqual(len(result["top_10_heroes"]), 10)
                    if weight:
                        self.assertEqual(result["top_10_heroes"][0], available[10])
                        self.assertAlmostEqual(result["top_10_rates"][0], 100 * weight)
                        self.assertAlmostEqual(result["top_10_rates"][1], 10 * (1 - weight))
                    else:
                        self.assertNotIn(available[10], result["top_10_heroes"])

    def test_planned_ban_simulations_keep_positions_and_real_exclusions(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        # Mort was still the top recommendation when Monarch of the Sword Iseria
        # was removed only from the response statistics after inference.
        draft = dict(
            user_picks=["c7016", "c2131", "c2049", "c2076"],
            enemy_picks=["c6005", "c5112", "c5147", "c2181", "c6024"],
            first_pick_team="Enemy Team",
            ally_preban=["c2185", "c1153"],
            enemy_preban=["c2186", "c2188"],
        )
        baseline = build_inference_arrays(encoders, **draft)
        for target, slot in [("c6024", 8), ("c6005", 0)]:
            batch, ids = service._planned_ban_batch(baseline, encoders, slot, include_full=True)
            self.assertEqual(len(set(ids)), 8)
            self.assertEqual(ids, service._planned_ban_batch(baseline, encoders, slot, False)[1])
            self.assertTrue(np.all(baseline["candidate_mask"][0, ids] == 1))
            for key in baseline:
                np.testing.assert_array_equal(batch[key][-1], baseline[key][0])
            for row, replacement in enumerate(ids):
                expected = {key: values[0].copy() for key, values in baseline.items()}
                expected["draft_hero_ids"][slot] = replacement
                expected["draft_role_ids"][slot] = encoders.hero_role_ids[replacement]
                expected["draft_element_ids"][slot] = encoders.hero_element_ids[replacement]
                expected["candidate_mask"][replacement] = 0
                self.assertEqual(batch["candidate_mask"][row, encoders.hero_id(target)], 0)
                for key in expected:
                    np.testing.assert_array_equal(batch[key][row], expected[key], err_msg=key)

    def test_stand_in_is_eligible_using_its_seven_other_scores(self) -> None:
        encoders = DraftEncoders.load(TRANSFORMER_ENCODERS_PATH)
        arrays = build_inference_arrays(
            encoders,
            user_picks=["c7016", "c2131", "c2049", "c2076"],
            enemy_picks=["c6005", "c5112", "c5147", "c2181", "c6024"],
            first_pick_team="Enemy Team",
        )
        batch, ids = service._planned_ban_batch(arrays, encoders, 8, False)
        scores = np.zeros_like(batch["candidate_mask"])
        other = next(i for i in range(2, encoders.num_heroes) if np.all(batch["candidate_mask"][:, i]))
        scores[:, ids[0]] = np.arange(8) / 10
        scores[:, other] = 1 - scores[:, ids[0]]
        with (
            patch.object(service, "transformer_model", object()),
            patch.object(service, "transformer_encoders", encoders),
            patch.object(service, "_predict_transformer_batch", return_value=scores),
        ):
            probs = service.predict_transformer_hero_probs(arrays, warfare_rules="ANY", planned_ban="c6024")
        # Median over 7 is .4, median over 8 is .65. Normalize before blending.
        self.assertAlmostEqual(probs[ids[0]], 0.4 / 1.05)
        self.assertAlmostEqual(probs[other], 0.65 / 1.05)

    def test_preban_high_probability_is_masked_and_probabilities_renormalize(self) -> None:
        scores = np.array([0.0, 0.90, 0.05, 0.05], dtype=np.float64)
        id_to_hero = ["<PAD>", "c_preban", "c_available_a", "c_available_b"]
        hero_to_id = {code: idx for idx, code in enumerate(id_to_hero)}

        heroes, rates = rank_available_recommendations(
            scores,
            id_to_hero=id_to_hero,
            hero_to_id=hero_to_id,
            unavailable_heroes={"c_preban"},
            k=3,
        )

        self.assertEqual(heroes, ["c_available_b", "c_available_a"])
        self.assertNotIn("c_preban", heroes)
        self.assertEqual(rates, [50.0, 50.0])

    def test_candidate_mask_removes_hero_before_rate_normalization(self) -> None:
        scores = np.array([0.0, 0.30, 0.30, 0.40], dtype=np.float64)
        candidate_mask = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        id_to_hero = ["<PAD>", "c_available_a", "c_masked", "c_available_b"]
        hero_to_id = {code: idx for idx, code in enumerate(id_to_hero)}

        heroes, rates = rank_available_recommendations(
            scores,
            id_to_hero=id_to_hero,
            hero_to_id=hero_to_id,
            unavailable_heroes=set(),
            candidate_mask=candidate_mask,
            k=3,
        )

        self.assertEqual(heroes, ["c_available_b", "c_available_a"])
        self.assertNotIn("c_masked", heroes)
        np.testing.assert_allclose(rates, [40.0 / 70.0 * 100.0, 30.0 / 70.0 * 100.0])


if __name__ == "__main__":
    unittest.main()
