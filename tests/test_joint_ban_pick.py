import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend import final_ban_recommender as bans
from backend import joint_ban_pick as joint
from backend import recommendation_reranker as picks
from backend import recommender_service as service


class JointBanPickTests(unittest.TestCase):
    def test_weighted_recovery_can_reverse_the_original_ban_lead(self):
        # Ban A has three strong options, B has only one.
        values = {"X": 0.80, "Y": 0.75, "Z": 0.70, "M": 0.90, "N": 0.20, "P": 0.10}
        options = {"A": dict.fromkeys("XYZ", 1.0), "B": dict.fromkeys("MNP", 1.0)}
        with patch.object(joint, "_follow_up", side_effect=lambda hero, *args: joint.FollowUp(hero, None, values[hero])):
            plans = joint.evaluate_plans(list("abcd"), list("ABCDE"), "ANY", {"A": 0.56, "B": 0.60}, options)
        winner = joint.suggested_plan(plans)
        self.assertEqual((winner.ban, winner.best_pick.hero), ("A", "X"))
        self.assertAlmostEqual(winner.recovery, 0.60 * 0.8 + 0.25 * 0.75 + 0.15 * 0.7)
        self.assertAlmostEqual(winner.score, (0.56 + winner.recovery) / 2)
        self.assertIsNone(joint.suggested_plan([winner, winner]))
        self.assertIsNone(joint.suggested_plan([winner]))

    def test_gap_weighting_and_insurance_when_the_tenth_pick_is_banned(self):
        responses = {
            ("10", "X", "covered"): picks.ResponseEntry(score=0.45, response_count=80),
            ("10", "X", "open"): picks.ResponseEntry(score=0.30, response_count=50),
        }
        with (
            patch.object(picks, "load_response_lookup", return_value=responses),
            patch.object(picks, "_lookup_synergy", return_value=(0.10, [])),
            patch.object(bans, "lookup_historical_ban_rate", return_value=SimpleNamespace(
                historical_score=0.8, eligible_count=200,
            )),
        ):
            gaps = {"covered": 0.1, "open": 1.0}
            weak = joint._follow_up("X", 0.1, [], gaps, 0.0, "ANY")
            strong = joint._follow_up("X", 0.1, [], gaps, 1.0, "ANY")
            self.assertEqual(weak.against, "open")
            self.assertAlmostEqual(weak.score, 0.40 * 0.75 + 0.25 * 0.5 + 0.20 * 0.5 + 0.15 * 0.2)
            self.assertAlmostEqual(strong.score - weak.score, 0.15 * 0.8)
            self.assertIsNone(joint._follow_up("Y", 0.1, [], gaps, 0.5, "ANY").against)

    def test_four_plans_in_one_batch_and_cached_acceptance(self):
        enc = service.DraftEncoders.load(service.TRANSFORMER_ENCODERS_PATH)
        params = dict(user_picks="c7016,c2131,c2049,c2076", enemy_picks="c6005,c5112,c5147,c2181,c6024",
                      ally_preban="c2185,c1153", enemy_preban="c2186,c2188", first_pick_team="Enemy Team")
        service.clear_recommendation_cache()
        self.addCleanup(service.clear_recommendation_cache)
        client = service.app.test_client()

        def predict(arrays, *args):
            scores = arrays["candidate_mask"].astype(float)
            scores[:, enc.hero_id("c1104")] = 100
            return scores / scores.sum(axis=1, keepdims=True)

        def evaluate(allies, enemies, rule, base, options):
            self.assertEqual(set(options), {"c6005", "c5112", "c2181", "c6024"})
            for target, pool in options.items():
                self.assertEqual(len(pool), 10)
                self.assertFalse(set(pool) & set(allies + enemies + ["c2185", "c1153", "c2186", "c2188"]))
                self.assertNotIn(target, pool)
            return [
                joint.Plan("c2181", 0.60, 0.80, joint.FollowUp("c1104", "c6024", 0.9)),
                joint.Plan("c6024", 0.55, 0.55, joint.FollowUp("c1104", None, 0.5)),
            ]

        with (
            patch.object(service, "transformer_model", object()),
            patch.object(service, "transformer_encoders", enc),
            patch.object(service, "available_heroes", enc.hero_to_id),
            patch.object(service, "reranker_enabled", return_value=False),
            patch.object(service, "_predict_transformer_batch", side_effect=predict) as inference,
            patch.object(joint, "evaluate_plans", side_effect=evaluate) as evaluate_mock,
        ):
            def request(**changes):
                response = client.get("/api/recommend", query_string=dict(params, **changes))
                self.assertEqual(response.status_code, 200)
                return response.get_json()

            shown = request()
            self.assertNotIn("planned_ban", shown)
            self.assertEqual(shown["suggested_pick"], "c1104")
            self.assertEqual(shown["suggested_against"], "c6024")
            self.assertEqual(shown["suggested_ban"], "c2181")
            accepted = request(planned_ban="c2181")
            self.assertIn(shown["suggested_pick"], accepted["top_10_heroes"])
            self.assertEqual(accepted["planned_ban"], "c2181")
            self.assertNotIn("suggested_ban", accepted)
            self.assertEqual(request(planned_ban="c6024")["planned_ban"], "c6024")
            self.assertEqual(request()["top_10_rates"], shown["top_10_rates"])
            self.assertEqual([len(c.args[0]["current_order"]) for c in inference.call_args_list], [1, 32])
            evaluate_mock.assert_called_once()
            service.clear_recommendation_cache()
            direct = request(planned_ban="c2181")
            self.assertEqual(len(inference.call_args.args[0]["current_order"]), 8)
            self.assertEqual(accepted["top_10_rates"], direct["top_10_rates"])
            self.assertEqual(accepted["top_10_heroes"], direct["top_10_heroes"])
