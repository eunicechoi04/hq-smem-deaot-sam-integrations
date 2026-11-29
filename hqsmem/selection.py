import numpy as np


def mask_iou(mask_a, mask_b):
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("IoU masks must have the same spatial shape")
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return intersection / union if union else 0.0


def tight_bounding_box(mask):
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def select_candidate(coarse_mask, candidates, coarse_descriptor, candidate_descriptors,
                     threshold=0.80, invalid_descriptor_reason="invalid_descriptor"):
    """Choose the candidate nearest to the current-frame coarse descriptor."""
    coarse_descriptor = np.asarray(coarse_descriptor, dtype=np.float32).reshape(-1)
    coarse_norm = float(np.linalg.norm(coarse_descriptor))
    if coarse_norm == 0.0:
        return coarse_mask, 0.0, "invalid_descriptor"

    best_index = None
    best_similarity = -1.0
    for index, descriptor in enumerate(candidate_descriptors):
        descriptor = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(descriptor))
        if descriptor.size != coarse_descriptor.size or norm == 0.0:
            continue
        similarity = float(
            np.dot(coarse_descriptor, descriptor) /
            (coarse_norm * norm)
        )
        if similarity > best_similarity:
            best_similarity = similarity
            best_index = index

    if best_index is None:
        return coarse_mask, 0.0, invalid_descriptor_reason
    if best_similarity < threshold:
        return coarse_mask, best_similarity, "below_threshold"
    return candidates[best_index], best_similarity, "accepted"


def select_iou_candidate(coarse_mask, candidates, threshold=0.59):
    best_index = None
    best_iou = -1.0
    for index, candidate in enumerate(candidates):
        iou = mask_iou(coarse_mask, candidate)
        if iou > best_iou:
            best_iou = iou
            best_index = index
    if best_index is None or best_iou < threshold:
        return coarse_mask, best_iou, "below_iou_threshold"
    return candidates[best_index], best_iou, "accepted"


def resolve_overlaps(coarse_labels, refined_masks, probabilities=None):
    """Resolve object masks with coarse-label ownership, then probability tie-breaking."""
    coarse_labels = np.asarray(coarse_labels)
    resolved = np.zeros(coarse_labels.shape, dtype=coarse_labels.dtype)
    if len(refined_masks) == 0:
        return resolved

    object_ids = sorted(refined_masks)
    masks = {
        object_id: np.asarray(refined_masks[object_id], dtype=bool)
        for object_id in object_ids
    }
    if any(mask.shape != coarse_labels.shape for mask in masks.values()):
        raise ValueError("refined masks must match the coarse label-map shape")

    stacked_masks = np.stack([masks[object_id] for object_id in object_ids])
    contested = stacked_masks.sum(axis=0) > 1
    for object_id in object_ids:
        own_pixels = masks[object_id] & ~contested
        resolved[own_pixels] = object_id

    probabilities = None if probabilities is None else np.asarray(probabilities)
    if probabilities is not None:
        if probabilities.ndim == 4:
            probabilities = probabilities[0]
        if probabilities.ndim != 3 or probabilities.shape[1:] != coarse_labels.shape:
            probabilities = None

    for y, x in zip(*np.where(contested)):
        competing = [
            object_id for object_id in object_ids
            if masks[object_id][y, x]
        ]
        coarse_owner = int(coarse_labels[y, x])
        if coarse_owner in competing:
            resolved[y, x] = coarse_owner
        elif probabilities is not None:
            resolved[y, x] = max(
                competing,
                key=lambda object_id: (
                    probabilities[object_id, y, x]
                    if object_id < probabilities.shape[0] else -np.inf,
                    -object_id,
                ),
            )
        else:
            resolved[y, x] = min(competing)
    return resolved
