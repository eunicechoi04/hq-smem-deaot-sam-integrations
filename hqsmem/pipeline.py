from dataclasses import dataclass
import numpy as np

from .memory import SmartMemory
from .scheduler import FrameScheduler
from .selection import resolve_overlaps, select_candidate, select_iou_candidate, tight_bounding_box


@dataclass
class FrameDiagnostics:
    frame_index: int
    dino_calls: int
    memory_writes: int
    refinement_acceptances: int
    reasons: dict
    memory_decisions: dict


class HQSMemPipeline:
    """Framework-neutral frame lifecycle with exactly one commit per frame."""

    def __init__(self, config):
        self.config = config.validate()
        self.scheduler = FrameScheduler(
            dino_interval=config.dino.every_n_frames,
            long_term_interval=config.memory.long_term_interval,
            skipped_frame_policy=config.scheduler.skipped_frame_policy,
            iou_threshold=config.scheduler.iou_threshold,
        )
        self.memory = SmartMemory(
            capacity=config.memory.capacity,
            similarity_threshold=config.memory.similarity_threshold,
            freshness_weight=config.memory.freshness_weight,
        )
        self.frame_index = -1
        self.dino_calls = 0
        self.memory_writes = 0
        self.refinement_acceptances = 0

    def reset(self):
        self.frame_index = -1
        self.dino_calls = 0
        self.memory_writes = 0
        self.refinement_acceptances = 0
        self.memory.reset()

    def initialize(self, labels, descriptors=None):
        labels = np.asarray(labels)
        object_ids = sorted(set(np.unique(labels)))
        self.frame_index = 0
        if self.config.enable_dino and descriptors is not None:
            self.dino_calls += 1
        for object_id in object_ids:
            mask = labels == object_id
            descriptor = None if descriptors is None else descriptors.get(int(object_id))
            if descriptor is None:
                continue
            bank = self.memory.bank(int(object_id))
            bank.protect_initial(0, descriptor, mask)

    def process_frame(self, tracker_prediction, segmenter=None, appearance_encoder=None,
                      coarse_descriptors=None, sequence_length=None, image=None):
        self.frame_index += 1
        coarse_labels = np.asarray(tracker_prediction["labels"])
        coarse_probabilities = tracker_prediction.get("probabilities")
        schedule = self.scheduler.schedule(self.frame_index, sequence_length)

        refined_masks = {}
        reasons = {}
        if (
            self.config.enable_dino
            and schedule["dino_due"]
            and appearance_encoder is not None
            and image is not None
        ):
            appearance_encoder.encode(image)
            self.dino_calls += 1

        run_refinement = self.config.enable_dino and schedule["run_segmenter"]
        if run_refinement and segmenter is not None and image is not None:
            segmenter.set_image(image)

        if run_refinement and segmenter is not None:
            for object_id in sorted(set(np.unique(coarse_labels)) - {0}):
                coarse_mask = coarse_labels == object_id
                refined_masks[int(object_id)] = coarse_mask
                box = tight_bounding_box(coarse_mask)
                if box is None:
                    continue
                candidates = segmenter.predict_candidates(coarse_mask, box)
                if not candidates:
                    continue
                if schedule["dino_due"] and appearance_encoder is not None:
                    coarse_descriptor = appearance_encoder.pool(coarse_mask)
                    candidate_descriptors = appearance_encoder.pool_candidates(candidates)
                    mask, score, reason = select_candidate(
                        coarse_mask,
                        candidates,
                        coarse_descriptor if coarse_descriptor is not None else np.zeros(1),
                        candidate_descriptors,
                        threshold=self.config.dino.mask_similarity_threshold,
                    )
                else:
                    if self.config.scheduler.skipped_frame_policy == "iou_sam":
                        mask, score, reason = select_iou_candidate(
                            coarse_mask,
                            candidates,
                            threshold=self.config.scheduler.iou_threshold,
                        )
                    else:
                        mask, score, reason = coarse_mask, 0.0, "no_appearance_encoder"
                refined_masks[int(object_id)] = mask
                reasons[int(object_id)] = reason
                if reason == "accepted":
                    self.refinement_acceptances += 1

        if refined_masks:
            resolved_labels = resolve_overlaps(
                coarse_labels,
                refined_masks,
                coarse_probabilities,
            )
        else:
            resolved_labels = coarse_labels

        commit_labels = resolved_labels if self.config.teacher_forcing else coarse_labels
        memory_decisions = {}

        if (
            self.config.enable_smem
            and schedule["memory_allowed"]
            and appearance_encoder is not None
        ):
            for object_id in sorted(set(np.unique(commit_labels))):
                descriptor = appearance_encoder.pool(commit_labels == object_id)
                if descriptor is None:
                    continue
                bank = self.memory.bank(int(object_id))
                previous_entry_ids = {entry.entry_id for entry in bank.entries}
                action, _ = bank.update(
                    self.frame_index,
                    descriptor,
                    mask=commit_labels == object_id,
                )
                if action not in ("invalid_descriptor", "protected_capacity"):
                    self.memory_writes += 1
                    current_entry_ids = {entry.entry_id for entry in bank.entries}
                    evicted_entry_ids = previous_entry_ids - current_entry_ids
                    memory_decisions[int(object_id)] = {
                        "action": action,
                        "entry_id": next(
                            entry.entry_id
                            for entry in bank.entries
                            if entry.source_frame == self.frame_index
                        ),
                        "evicted_entry_id": (
                            next(iter(evicted_entry_ids))
                            if evicted_entry_ids
                            else None
                        ),
                    }

        diagnostics = FrameDiagnostics(
            frame_index=self.frame_index,
            dino_calls=self.dino_calls,
            memory_writes=self.memory_writes,
            refinement_acceptances=self.refinement_acceptances,
            reasons=reasons,
            memory_decisions=memory_decisions,
        )
        return resolved_labels, commit_labels, diagnostics
