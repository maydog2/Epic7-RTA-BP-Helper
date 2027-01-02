import unittest
from unittest.mock import patch

import numpy as np

from backend import recommender_service as service
from backend.recommender_service import rank_available_recommendations
from transformer_draft_data import build_hero_vocab


class RecommendationMaskingTests(unittest.TestCase):
    def test_planned_ban_caps_each_simulated_score_before_blending(self) -> None:
        full = np.array([0.95, 0.05, 0.0])
        simulated = np.array([0.10, 0.80, 0.10])
        result = service.blend_planned_ban_probs(full, simulated, np.ones(3))
        # Simulated scores become [0.10, 0.50, 0.0] before the 70/30 blend.
        np.testing.assert_allclose(result, np.array([0.695, 0.185, 0.0]) / 0.88)

    def test_enemy_pick_uses_enemy_teammates_and_user_as_opponents(self) -> None:
        heroes = ["c2185", "c2076", "c1182"]
        encoders = build_hero_vocab([{"draft": [{"hero": code} for code in heroes]}])
        scores = np.zeros(len(encoders.id_to_hero))
        scores[encoders.hero_id("c1182")] = 1.0
        with (
            patch.multiple(service, transformer_model=object(), transformer_encoders=encoders,
                           available_heroes=set(heroes)),
            patch.object(service, "predict_transformer_hero_probs", return_value=scores),
            patch.object(service, "reranker_enabled", return_value=True),
            patch.object(service, "rerank_candidates", return_value={
                "top_10_heroes": ["c1182"], "top_10_rates": [100.0],
                "used_reranker": True, "debug_recommendations": [],
            }) as rerank,
        ):
            service.predict_next_hero(["c2076"], ["c2185"], "My Team")
            self.assertEqual(rerank.call_args.kwargs["position_bucket"], "2_3")
            self.assertEqual(rerank.call_args.kwargs["ally_picks"], ["c2076"])
            self.assertEqual(rerank.call_args.kwargs["enemy_picks"], ["c2185"])

    def test_planned_ban_changes_context_but_preserves_pick_order_and_availability(self) -> None:
        ally = ["c6005", "c5112", "c1153"]
        enemy = ["c2185", "c7016", "c2131", "c2076"]
        heroes = ally + enemy + ["c2181", "c1182"]
        encoders = build_hero_vocab([{"draft": [{"hero": code} for code in heroes]}])
        full = np.zeros(len(encoders.id_to_hero))
        full[encoders.hero_id("c2181")] = 0.8
        full[encoders.hero_id("c1182")] = 0.2
        simulated = np.zeros_like(full)
        simulated[encoders.hero_id("c2181")] = 0.4
        simulated[encoders.hero_id("c1182")] = 0.6
        with (
            patch.multiple(service, transformer_model=object(), transformer_encoders=encoders,
                           available_heroes=set(heroes)),
            patch.object(service, "predict_transformer_hero_probs", side_effect=[full, simulated]) as predict,
            patch.object(service, "maybe_rerank_transformer_recommendations", return_value={
                "top_10_heroes": ["c2181"], "top_10_rates": [100.0],
            }) as rerank,
        ):
            service.predict_next_hero(enemy, ally, "My Team", planned_ban="c2185")
            self.assertEqual(predict.call_count, 2)
            original, arrays = [call.args[0] for call in predict.call_args_list]
            self.assertEqual(original["draft_hero_ids"][0, 1], encoders.hero_id("c2185"))
            np.testing.assert_array_equal(original["candidate_mask"], arrays["candidate_mask"])
            self.assertEqual(arrays["current_order"].item(), 8)
            self.assertEqual(arrays["draft_hero_ids"][0, 1], 0)
            self.assertEqual(arrays["draft_hero_ids"][0, 2], encoders.hero_id("c7016"))
            self.assertEqual(arrays["candidate_mask"][0, encoders.hero_id("c2185")], 0)
            rerank.assert_called_once()
            np.testing.assert_allclose(rerank.call_args.kwargs["hero_probs"], 0.7 * full + 0.3 * simulated)
            self.assertEqual(rerank.call_args.kwargs["top_10_heroes"], ["c2181", "c1182"])
            np.testing.assert_allclose(rerank.call_args.kwargs["top_10_rates"], [68.0, 32.0])
            self.assertEqual(rerank.call_args.kwargs["enemy_team_picks"], enemy[1:])
            self.assertIn("c2185", rerank.call_args.kwargs["unavailable_heroes"])

            predict.side_effect = None
            predict.return_value = full
            for target in (None, "c2131", "c6005"):
                with self.subTest(target=target):
                    predict.reset_mock()
                    service.predict_next_hero(enemy, ally, "My Team", planned_ban=target)
                    predict.assert_called_once()
                    np.testing.assert_array_equal(rerank.call_args.kwargs["hero_probs"], full)
                    self.assertEqual(rerank.call_args.kwargs["enemy_team_picks"], enemy)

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
