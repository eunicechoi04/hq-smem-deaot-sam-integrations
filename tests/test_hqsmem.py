import unittest
import numpy as np

from hqsmem.config import HQSMemConfig
from hqsmem.kv import apply_memory_decision
from hqsmem.memory import MemoryBank, cosine_similarity
from hqsmem.pipeline import HQSMemPipeline
from hqsmem.scheduler import FrameScheduler
from hqsmem.selection import mask_iou, select_candidate, select_iou_candidate


class MemoryTests(unittest.TestCase):
    def test_replace_threshold_equality(self):
        bank = MemoryBank(capacity=10, similarity_threshold=0.50)
        bank.protect_initial(0, np.array([1.0, 0.0]))
        action, entry_id = bank.update(1, np.array([1.0, 0.0]))
        self.assertEqual(action, "append")

    def test_invalid_descriptor_retains_existing_entries(self):
        bank = MemoryBank(capacity=5)
        bank.protect_initial(0, np.array([1.0, 0.0]))
        before = len(bank.entries)
        action, entry_id = bank.update(1, np.zeros(2))
        self.assertEqual(action, "invalid_descriptor")
        self.assertIsNone(entry_id)
        self.assertEqual(len(bank.entries), before)

    def test_smem_requires_dino_descriptors(self):
        config = HQSMemConfig(enable_dino=False, enable_smem=True)
        with self.assertRaisesRegex(ValueError, "requires enable_dino"):
            config.validate()

    def test_pipeline_can_disable_dino_and_smem(self):
        config = HQSMemConfig(enable_dino=False, enable_smem=False)
        pipeline = HQSMemPipeline(config)
        labels = np.array([[0, 1]], dtype=np.uint8)
        pipeline.initialize(labels)
        predicted, committed, diagnostics = pipeline.process_frame(
            {"labels": labels},
            image=np.zeros((1, 2, 3), dtype=np.uint8),
        )

        np.testing.assert_array_equal(predicted, labels)
        np.testing.assert_array_equal(committed, labels)
        self.assertEqual(diagnostics.dino_calls, 0)
        self.assertEqual(diagnostics.memory_writes, 0)
        self.assertEqual(diagnostics.memory_decisions, {})

    def test_capacity_is_bounded_and_reference_protected(self):
        bank = MemoryBank(capacity=3)
        bank.protect_initial(0, np.array([1.0, 0.0]))
        bank.update(1, np.array([0.0, 1.0]))
        bank.update(2, np.array([-1.0, 0.0]))
        bank.update(3, np.array([0.0, -1.0]))
        self.assertLessEqual(len(bank.entries), 3)
        self.assertTrue(any(entry.protected for entry in bank.entries))

    def test_tracker_memory_actions_keep_feature_ids_aligned(self):
        entries = ["reference"]
        entry_ids = [1]
        protected = {1}

        self.assertTrue(apply_memory_decision(
            entries,
            entry_ids,
            "first",
            {"action": "append", "entry_id": 2},
            protected,
        ))
        self.assertEqual(entries, ["first", "reference"])
        self.assertEqual(entry_ids, [2, 1])

        self.assertTrue(apply_memory_decision(
            entries,
            entry_ids,
            "replacement",
            {"action": "replace", "entry_id": 2},
            protected,
        ))
        self.assertEqual(entries, ["replacement", "reference"])
        self.assertEqual(entry_ids, [2, 1])

        self.assertTrue(apply_memory_decision(
            entries,
            entry_ids,
            "second",
            {
                "action": "evict_append",
                "entry_id": 3,
                "evicted_entry_id": 2,
            },
            protected,
        ))
        self.assertEqual(entries, ["second", "reference"])
        self.assertEqual(entry_ids, [3, 1])

    def test_tracker_memory_rejects_reference_eviction(self):
        with self.assertRaises(RuntimeError):
            apply_memory_decision(
                ["reference"],
                [1],
                "new",
                {
                    "action": "evict_append",
                    "entry_id": 2,
                    "evicted_entry_id": 1,
                },
                {1},
            )

    def test_pipeline_evicts_the_same_entry_selected_for_tracker_memory(self):
        class Encoder:
            frame = 0

            def encode(self, image):
                self.frame += 1

            def pool(self, mask):
                return (
                    np.array([0.0, 1.0], dtype=np.float32)
                    if self.frame == 1
                    else np.array([-1.0, 0.0], dtype=np.float32)
                )

        config = HQSMemConfig()
        config.memory.capacity = 2
        config.memory.similarity_threshold = 0.9
        config.memory.long_term_interval = 1
        pipeline = HQSMemPipeline(config)
        labels = np.array([[0, 1]], dtype=np.uint8)
        pipeline.initialize(
            labels,
            {
                0: np.array([1.0, 0.0], dtype=np.float32),
                1: np.array([1.0, 0.0], dtype=np.float32),
            },
        )
        encoder = Encoder()
        for _ in range(2):
            _, _, diagnostics = pipeline.process_frame(
                {"labels": labels},
                appearance_encoder=encoder,
                image=np.zeros((1, 2, 3), dtype=np.uint8),
            )

        self.assertEqual(
            diagnostics.memory_decisions[1],
            {
                "action": "evict_append",
                "entry_id": 3,
                "evicted_entry_id": 2,
            },
        )

    def test_cosine_is_zero_for_zero_norm(self):
        self.assertEqual(cosine_similarity(np.zeros(3), np.ones(3)), 0.0)


class SchedulerTests(unittest.TestCase):
    def test_dino_starts_at_zero_then_every_n_from_one(self):
        scheduler = FrameScheduler(dino_interval=5)
        self.assertTrue(scheduler.dino_due(0))
        self.assertTrue(scheduler.dino_due(1))
        self.assertFalse(scheduler.dino_due(2))
        self.assertTrue(scheduler.dino_due(6))

    def test_pending_memory_survives_nonmatching_dino_frame(self):
        scheduler = FrameScheduler(dino_interval=5, long_term_interval=2)
        due = scheduler.schedule(2)
        self.assertTrue(due["memory_due"])
        self.assertFalse(due["memory_allowed"])
        due = scheduler.schedule(3)
        self.assertFalse(due["memory_allowed"])
        due = scheduler.schedule(6)
        self.assertTrue(due["dino_due"])
        self.assertTrue(due["memory_allowed"])


class SelectionTests(unittest.TestCase):
    def test_candidate_similarity_not_quality_score(self):
        coarse = np.array([1.0, 0.0])
        candidates = [np.array([[1, 0]]), np.array([[0, 1]])]
        selected, score, reason = select_candidate(
            np.zeros((1, 2)),
            candidates,
            coarse,
            [np.array([0.9, 0.1]), np.array([0.1, 0.9])],
            threshold=0.80,
        )
        self.assertIs(selected, candidates[0])
        self.assertEqual(reason, "accepted")
        self.assertGreater(score, 0.80)

    def test_threshold_equality_accepts(self):
        candidate = np.array([1.0, 0.0])
        selected, score, reason = select_candidate(
            np.array([1.0, 0.0]),
            [candidate],
            np.array([1.0, 0.0]),
            [np.array([0.8, 0.6])],
            threshold=0.8,
        )
        self.assertGreaterEqual(score, 0.8)
        self.assertEqual(reason, "accepted")

    def test_iou_threshold_equality_accepts(self):
        coarse = np.ones((2, 2), dtype=bool)
        candidate = np.ones((2, 2), dtype=bool)
        selected, iou, reason = select_iou_candidate(coarse, [candidate], threshold=1.0)
        self.assertIs(selected, candidate)
        self.assertEqual(iou, 1.0)
        self.assertEqual(reason, "accepted")

    def test_empty_masks_have_zero_iou(self):
        self.assertEqual(mask_iou(np.zeros((2, 2), dtype=bool),
                                  np.zeros((2, 2), dtype=bool)), 0.0)

    def test_config_rejects_unknown_policy(self):
        config = HQSMemConfig()
        config.scheduler.skipped_frame_policy = "unknown"
        with self.assertRaises(ValueError):
            config.validate()


if __name__ == "__main__":
    unittest.main()
