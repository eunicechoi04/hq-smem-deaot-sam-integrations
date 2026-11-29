import numpy as np
from dataclasses import dataclass


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if a.size != b.size:
        raise ValueError("memory descriptors must have the same dimensions")
    return float(np.dot(a, b) / (norm_a * norm_b))


@dataclass
class MemoryEntry:
    entry_id: int
    source_frame: int
    descriptor: np.ndarray
    protected: bool = False
    mask: np.ndarray = None


class MemoryBank:
    """Per-object appearance-memory bank implementing corrected simple SMem."""

    def __init__(self, capacity=10, similarity_threshold=0.50, freshness_weight=0.20):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = int(capacity)
        self.similarity_threshold = float(similarity_threshold)
        self.freshness_weight = float(freshness_weight)
        self.entries = []
        self.next_entry_id = 1

    def protect_initial(self, frame_index, descriptor, mask=None):
        self.entries = []
        self.entries.append(MemoryEntry(
            entry_id=self.next_entry_id,
            source_frame=frame_index,
            descriptor=self._normalized(descriptor),
            protected=True,
            mask=None if mask is None else np.array(mask, copy=True),
        ))
        self.next_entry_id += 1

    def reset(self):
        self.entries = []
        self.next_entry_id = 1

    @staticmethod
    def _normalized(descriptor):
        descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(descriptor))
        if norm == 0.0:
            return descriptor
        return descriptor / norm

    def removal_scores(self, frame_index):
        scores = []
        for entry in self.entries:
            if entry.protected:
                continue
            relevance = cosine_similarity(entry.descriptor, entry.descriptor)
            # A new descriptor is supplied to update() rather than this helper.
            freshness = 1.0 / max(1, frame_index - entry.source_frame)
            removal = relevance * (1.0 - self.freshness_weight * freshness)
            scores.append((removal, entry.source_frame, entry.entry_id, entry))
        return sorted(scores, key=lambda item: (-item[0], item[1], item[2]))

    def update(self, frame_index, descriptor, mask=None):
        descriptor = self._normalized(descriptor)
        norm = float(np.linalg.norm(descriptor))
        if norm == 0.0:
            return "invalid_descriptor", None

        candidates = []
        for entry in self.entries:
            if entry.protected:
                continue
            relevance = cosine_similarity(entry.descriptor, descriptor)
            freshness = 1.0 / max(1, frame_index - entry.source_frame)
            removal_score = relevance * (1.0 - self.freshness_weight * freshness)
            candidates.append((removal_score, entry.source_frame, entry.entry_id, entry, relevance))

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        if candidates:
            _, _, _, candidate, relevance = candidates[0]
            if relevance >= self.similarity_threshold:
                candidate.source_frame = frame_index
                candidate.descriptor = descriptor
                candidate.mask = None if mask is None else np.array(mask, copy=True)
                return "replace", candidate.entry_id

        if len(self.entries) >= self.capacity:
            if not candidates:
                return "protected_capacity", None
            _, _, _, candidate, _ = candidates[0]
            evicted_entry_id = candidate.entry_id
            self.entries.remove(candidate)
            entry_id = self.next_entry_id
            self.next_entry_id += 1
            self.entries.append(MemoryEntry(
                entry_id=entry_id,
                source_frame=frame_index,
                descriptor=descriptor,
                protected=False,
                mask=None if mask is None else np.array(mask, copy=True),
            ))
            return "evict_append", entry_id

        entry_id = self.next_entry_id
        self.next_entry_id += 1
        self.entries.append(MemoryEntry(
            entry_id=entry_id,
            source_frame=frame_index,
            descriptor=descriptor,
            protected=False,
            mask=None if mask is None else np.array(mask, copy=True),
        ))
        return "append", entry_id


class SmartMemory:
    def __init__(self, capacity=10, similarity_threshold=0.50, freshness_weight=0.20):
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        self.freshness_weight = freshness_weight
        self.banks = {}

    def reset(self):
        self.banks = {}

    def bank(self, object_id):
        if object_id not in self.banks:
            self.banks[object_id] = MemoryBank(
                capacity=self.capacity,
                similarity_threshold=self.similarity_threshold,
                freshness_weight=self.freshness_weight,
            )
        return self.banks[object_id]
