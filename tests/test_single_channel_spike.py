from __future__ import annotations

import math
import tempfile
import threading
import unittest
from pathlib import Path

from fitness_plan_feats import FitnessFeatureOrchestrator, read_sample_fixture
from fitness_plan_feats.cardio_zscore_norm import CardioZscoreNormService
from fitness_plan_feats.cardio_zscore_norm.contracts import CardioNormBundle, NormalizedWorkoutStep
from fitness_plan_feats.cardio_zscore_norm.welford_scaler import detect_single_channel_spikes
from fitness_plan_feats.plan_vector_compiler import PlanVectorCompilerService
from fitness_plan_feats.pulse_schema_vault import PulseSchemaVaultService
from fitness_plan_feats.rookie_tier_fallback import RookieTierFallbackService
from fitness_plan_feats.rookie_tier_fallback.contracts import RookieFallbackDecision
from fitness_plan_feats.sensor_null_imputer.contracts import ImputationResult, ImputedWorkoutPoint


def _l2(vec: list[float]) -> float:
    return math.sqrt(math.fsum(v * v for v in vec))


class TestSingleChannelSpikeGuard(unittest.TestCase):
    """Single-channel sensor spike adjudication across norm, tiering and compiler."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "spike.db"
        self.orch = FitnessFeatureOrchestrator(self.db_path)
        self.vault = PulseSchemaVaultService(Path(self._tmp.name) / "unit.db")
        self.profile = self.vault.bootstrap_defaults()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_isolated_spike_quarantined_mature_member_keeps_tier0(self) -> None:
        """One loose-band rhr surge is quarantined; the seasoned member is NOT hard-degraded."""
        member = read_sample_fixture("corrupted_sensor_cases.json")["single_channel_rhr_spike"]
        res = self.orch.compile_member_features(member, batch_width=1)

        norm = res["cardio_norm"]
        self.assertEqual(norm["spike_step_count"], 1)
        self.assertEqual(norm["channel_spike_counts"], {"resting_hr_bpm": 1})
        spike_steps = [s for s in norm["steps"] if s["spike_channels"]]
        self.assertEqual([s["workout_id"] for s in spike_steps], ["w_rhr_spike"])
        self.assertEqual(spike_steps[0]["spike_channels"], ["resting_hr_bpm"])

        fb = res["rookie_fallback"]
        self.assertEqual(fb["fallback_tier"], "TIER_0_MATURE_LIVE")
        self.assertFalse(fb["ood_flagged"])
        self.assertFalse(fb["degraded_flag"])
        self.assertEqual(fb["spike_step_count"], 1)
        self.assertEqual(fb["quarantined_workout_ids"], ["w_rhr_spike"])
        self.assertTrue(any(c.startswith("SINGLE_CHANNEL_SPIKE_QUARANTINED") for c in fb["trigger_codes"]))
        self.assertFalse(any(c.startswith("OOD_DRIFT") for c in fb["trigger_codes"]))

        row = res["compiled_packet"]["rows"][0]
        self.assertEqual(row["workout_mask"], [1, 1, 0, 1, 0, 0, 0, 0])
        self.assertEqual(row["quarantined_workout_ids"], ["w_rhr_spike"])
        steps = norm["steps"]
        for dim, key in enumerate(("rhr_z", "rmssd_z", "vo2_z", "session_hr_z", "intensity_index")):
            expected = round((steps[0][key] + steps[1][key] + steps[3][key]) / 3.0, 8)
            self.assertAlmostEqual(row["pooled_workout_mean"][dim], expected, places=8)
        self.assertAlmostEqual(_l2(row["plan_input_vector"]), 1.0, places=6)

    def test_persistent_spike_trips_ood_despite_clipped_composite_radius(self) -> None:
        """Sustained single-channel surge stays under the clamped 4-dim z-radius yet still trips OOD."""
        member = read_sample_fixture("corrupted_sensor_cases.json")["single_channel_rhr_spike_persistent"]
        res = self.orch.compile_member_features(member, batch_width=1)

        fb = res["rookie_fallback"]
        self.assertLess(fb["z_radius"], 3.2, "composite radius alone would miss this drift")
        self.assertTrue(fb["ood_flagged"])
        self.assertEqual(fb["fallback_tier"], "TIER_3_OOD_SAFE_FALLBACK")
        self.assertTrue(any(c.startswith("SINGLE_CHANNEL_SPIKE_PERSISTENT") for c in fb["trigger_codes"]))
        self.assertEqual(fb["quarantined_workout_ids"], ["w_s1", "w_s2", "w_s3"])

        row = res["compiled_packet"]["rows"][0]
        self.assertEqual(row["workout_mask"], [0] * 8)
        self.assertEqual(row["pooled_workout_mean"], [0.0] * 5)
        self.assertTrue(all(math.isfinite(v) for v in row["plan_input_vector"]))

    def test_all_missing_guard_quarantines_every_step_from_plan_features(self) -> None:
        """All-missing fallback compile: fully imputed samples never leak into course features."""
        member = read_sample_fixture("corrupted_sensor_cases.json")["sensor_dropout_all_missing"]
        res = self.orch.compile_member_features(member, batch_width=1)

        fb = res["rookie_fallback"]
        self.assertEqual(fb["fallback_tier"], "TIER_2_AGE_BRACKET_PRIOR")
        self.assertIn("SENSOR_ALL_MISSING_GUARDED", fb["trigger_codes"])
        self.assertEqual(sorted(fb["quarantined_workout_ids"]), ["w_nan1", "w_nan2"])

        row = res["compiled_packet"]["rows"][0]
        self.assertEqual(row["workout_mask"], [0] * 8)
        self.assertEqual(row["pooled_workout_mean"], [0.0] * 5)
        self.assertEqual(sorted(row["quarantined_workout_ids"]), ["w_nan1", "w_nan2"])

    def test_mild_loose_band_elevation_not_flagged(self) -> None:
        """A moderate rhr wobble inside the spike threshold leaves the member untouched."""
        member = {
            "member_id": "mem_mild_1",
            "age_bracket": "30-44",
            "tenure_days": 120,
            "session_anchor_ts": 1733371200,
            "target_fold": 0,
            "workouts": [
                {"workout_id": "w_a", "recorded_ts": 1733100000, "fold_id": 1, "resting_hr_bpm": 63.0, "rmssd_ms": 50.0, "vo2_max_mlkg": 44.0, "session_hr_bpm": 139.0, "zone": "z2_endurance"},
                {"workout_id": "w_b", "recorded_ts": 1733180000, "fold_id": 2, "resting_hr_bpm": 88.0, "rmssd_ms": 49.0, "vo2_max_mlkg": 44.5, "session_hr_bpm": 141.0, "zone": "z2_endurance"},
                {"workout_id": "w_c", "recorded_ts": 1733260000, "fold_id": 3, "resting_hr_bpm": 64.0, "rmssd_ms": 51.0, "vo2_max_mlkg": 43.8, "session_hr_bpm": 137.0, "zone": "z3_tempo"},
            ],
        }
        res = self.orch.compile_member_features(member, batch_width=1)
        fb = res["rookie_fallback"]
        self.assertEqual(res["cardio_norm"]["spike_step_count"], 0)
        self.assertEqual(fb["fallback_tier"], "TIER_0_MATURE_LIVE")
        self.assertEqual(fb["quarantined_workout_ids"], [])
        self.assertEqual(res["compiled_packet"]["rows"][0]["workout_mask"], [1, 1, 1, 0, 0, 0, 0, 0])

    def test_quarantine_emptied_stream_routes_to_age_prior(self) -> None:
        """A lone session that is itself a spike leaves no trustworthy sample -> TIER_2 prior."""
        member = {
            "member_id": "mem_lone_spike",
            "age_bracket": "45-59",
            "tenure_days": 300,
            "session_anchor_ts": 1733371200,
            "workouts": [
                {"workout_id": "w_only", "recorded_ts": 1733100000, "fold_id": 0, "resting_hr_bpm": 132.0, "rmssd_ms": 47.0, "vo2_max_mlkg": 43.0, "session_hr_bpm": 140.0, "zone": "z2_endurance"},
            ],
        }
        res = self.orch.compile_member_features(member, batch_width=1)
        fb = res["rookie_fallback"]
        self.assertEqual(fb["fallback_tier"], "TIER_2_AGE_BRACKET_PRIOR")
        self.assertIn("ALL_STEPS_QUARANTINED", fb["trigger_codes"])
        self.assertEqual(fb["quarantined_workout_ids"], ["w_only"])
        row = res["compiled_packet"]["rows"][0]
        self.assertEqual(row["workout_mask"], [0] * 8)
        self.assertEqual(row["pooled_workout_mean"], [0.0] * 5)

    def test_spike_detection_unit_thresholds(self) -> None:
        pts = [
            ImputedWorkoutPoint("w1", 1733100000, 64.0, 50.0, 44.0, 140.0, "z2_endurance"),
            ImputedWorkoutPoint("w2", 1733200000, 130.0, 50.0, 44.0, 140.0, "z2_endurance"),
            ImputedWorkoutPoint("w3", 1733300000, 130.0, 90.0, 44.0, 140.0, "z2_endurance"),
        ]
        flags = detect_single_channel_spikes(pts, self.profile, spike_z_threshold=4.0, spike_normal_band=3.0)
        self.assertEqual(flags[0], [])
        self.assertEqual(flags[1], ["resting_hr_bpm"])
        self.assertEqual(flags[2], [], "multi-channel blowout stays on the composite OOD path")

    def test_router_recomputes_live_vec_without_spike_step(self) -> None:
        router = RookieTierFallbackService()
        steps = [
            NormalizedWorkoutStep("w1", 0.1, 0.2, 0.0, 0.1, 0.5),
            NormalizedWorkoutStep("w2", 0.3, 0.0, 0.1, 0.0, 0.6),
            NormalizedWorkoutStep("w3", 0.0, 0.1, 0.2, 0.1, 0.5),
            NormalizedWorkoutStep("w_spk", 6.0, 0.0, 0.0, 0.0, 0.1, spike_channels=["resting_hr_bpm"]),
        ]
        bundle = CardioNormBundle(
            member_id="m_router",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=steps,
            member_profile_vec=[1.6, 0.075, 0.075, 0.05, 0.425],
            flatline_channels=[],
            cache_generation=1,
            served_from_cache=False,
            spike_step_count=1,
            channel_spike_counts={"resting_hr_bpm": 1},
        )
        dec = router.evaluate_member("m_router", "30-44", 200, bundle, self.profile.zone_priors, False, self.profile)
        self.assertEqual(dec.fallback_tier, "TIER_0_MATURE_LIVE")
        self.assertFalse(dec.ood_flagged)
        self.assertEqual(dec.quarantined_workout_ids, ["w_spk"])
        self.assertAlmostEqual(dec.blended_profile_vec[0], round((0.1 + 0.3 + 0.0) / 3.0, 8), places=8)
        self.assertLess(dec.z_radius, 3.2, "quarantined spike must not inflate the composite radius")

    def test_quarantined_steps_masked_from_pooling_and_parity_holds(self) -> None:
        compiler = PlanVectorCompilerService(max_steps=8)
        bundle = CardioNormBundle(
            member_id="mem_q",
            view_name=self.profile.view_name,
            view_config_hash=self.profile.view_config_hash,
            steps=[
                NormalizedWorkoutStep("w1", 0.5, 0.1, 0.2, 0.3, 0.6),
                NormalizedWorkoutStep("w2", 9.9, 9.9, 9.9, 9.9, 1.5, spike_channels=["resting_hr_bpm"]),
            ],
            member_profile_vec=[5.2, 5.0, 5.05, 5.1, 1.05],
            flatline_channels=[],
            cache_generation=1,
            served_from_cache=False,
            spike_step_count=1,
            channel_spike_counts={"resting_hr_bpm": 1},
        )
        dec = RookieFallbackDecision(
            member_id="mem_q",
            view_config_hash=self.profile.view_config_hash,
            fallback_tier="TIER_0_MATURE_LIVE",
            is_rookie=False,
            ood_flagged=False,
            js_drift_score=0.01,
            z_radius=0.5,
            degraded_flag=False,
            blended_profile_vec=[0.5, 0.1, 0.2, 0.3, 0.6],
            cache_generation=1,
            quarantined_workout_ids=["w2"],
            spike_step_count=1,
        )
        pkt = compiler.compile_packet("pq", self.profile, [bundle], [dec], target_batch_width=1)
        row = pkt.rows[0]
        self.assertEqual(row.workout_mask, [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(row.pooled_workout_mean, [0.5, 0.1, 0.2, 0.3, 0.6])
        self.assertEqual(row.quarantined_workout_ids, ["w2"])
        parity = compiler.verify_parity(self.profile, bundle, dec)
        self.assertTrue(parity.passed)
        self.assertLessEqual(parity.max_delta, 1e-9)

    def test_norm_cache_key_includes_training_heart_rate(self) -> None:
        """Changing only session_hr_bpm must miss the cache instead of replaying a stale bundle."""
        scaler = CardioZscoreNormService(variance_floor=1e-8)

        def _imp(session_hr_w3: float) -> ImputationResult:
            return ImputationResult(
                member_id="m_hr",
                age_bracket="30-44",
                points=[
                    ImputedWorkoutPoint("w1", 1733100000, 62.0, 50.0, 44.0, 140.0, "z2_endurance"),
                    ImputedWorkoutPoint("w2", 1733200000, 64.0, 48.0, 43.0, 150.0, "z3_tempo"),
                    ImputedWorkoutPoint("w3", 1733300000, 63.0, 49.0, 43.5, session_hr_w3, "z2_endurance"),
                ],
                zone_distribution={"z2_endurance": 2 / 3, "z3_tempo": 1 / 3},
                zone_bucket_status="OK",
                all_missing_guarded=False,
                imputed_field_count=0,
                valid_zone_count=3,
            )

        b1 = scaler.normalize(_imp(160.0), self.profile)
        self.assertFalse(b1.served_from_cache)
        b2 = scaler.normalize(_imp(190.0), self.profile)
        self.assertFalse(b2.served_from_cache, "training heart rate must participate in the cache key")
        self.assertNotEqual(b1.steps[2].session_hr_z, b2.steps[2].session_hr_z)
        self.assertTrue(scaler.normalize(_imp(190.0), self.profile).served_from_cache)
        self.assertTrue(scaler.normalize(_imp(160.0), self.profile).served_from_cache)

    def test_concurrent_view_switch_invalidates_stale_caches(self) -> None:
        """Old caches are synchronously flushed while compiles race a view activation."""
        member = read_sample_fixture("member_wearable_streams.json")[0]
        self.orch.compile_member_features(member)
        gen0 = (
            self.orch.scaler.cache_generation,
            self.orch.rookie_router.cache_generation,
            self.orch.compiler.cache_generation,
        )

        errors: list[BaseException] = []
        stop = threading.Event()

        def _worker() -> None:
            while not stop.is_set():
                try:
                    self.orch.compile_member_features(member)
                except BaseException as err:  # noqa: BLE001
                    errors.append(err)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        act = self.orch.activate_profile_view(
            {
                "view_name": "pulse_view_v3",
                "valid_from_ts": 1910000000,
                "valid_to_ts": 2000000000,
                "field_remaps": {"bpm_rest": "resting_hr_bpm"},
                "zone_priors": {"z1_recovery": 0.2, "z2_endurance": 0.4, "z3_tempo": 0.2, "z4_threshold": 0.15, "z5_peak": 0.05},
                "cardio_moments": {
                    "resting_hr": {"mu": 64.0, "sigma": 8.0},
                    "rmssd": {"mu": 49.0, "sigma": 13.5},
                    "vo2": {"mu": 44.0, "sigma": 6.8},
                },
            },
            expected_cas_token=0,
            activate=True,
        )
        stop.set()
        for t in threads:
            t.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertTrue(all(act["cache_invalidations"].values()))
        new_hash = act["profile"]["view_config_hash"]
        gen1 = (
            self.orch.scaler.cache_generation,
            self.orch.rookie_router.cache_generation,
            self.orch.compiler.cache_generation,
        )
        self.assertTrue(all(a > b for a, b in zip(gen1, gen0)))

        fresh = dict(member)
        fresh["member_id"] = "mem_post_switch"
        res1 = self.orch.compile_member_features(fresh)
        self.assertEqual(res1["view_config_hash"], new_hash)
        self.assertFalse(res1["cardio_norm"]["served_from_cache"])
        res2 = self.orch.compile_member_features(fresh)
        self.assertTrue(res2["cardio_norm"]["served_from_cache"])
        self.assertEqual(res2["view_config_hash"], new_hash)


if __name__ == "__main__":
    unittest.main()
