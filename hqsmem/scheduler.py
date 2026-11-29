class FrameScheduler:
    def __init__(self, dino_interval=1, long_term_interval=30,
                 skipped_frame_policy="tracker_only", iou_threshold=0.59):
        if dino_interval < 1:
            raise ValueError("dino_interval must be at least 1")
        if long_term_interval < 1:
            raise ValueError("long_term_interval must be at least 1")
        if skipped_frame_policy not in ("tracker_only", "iou_sam"):
            raise ValueError("unsupported skipped-frame policy")
        self.dino_interval = int(dino_interval)
        self.long_term_interval = int(long_term_interval)
        self.skipped_frame_policy = skipped_frame_policy
        self.iou_threshold = float(iou_threshold)
        self.pending_memory_update = False
        self.last_dino_frame = None
        self.last_memory_frame = None

    def dino_due(self, frame_index):
        if frame_index == 0:
            return True
        return frame_index >= 1 and (frame_index - 1) % self.dino_interval == 0

    def memory_due(self, frame_index, sequence_length=None):
        if sequence_length is not None:
            interval = max(1, (int(sequence_length) + 29) // 30)
        else:
            interval = self.long_term_interval
        if frame_index == 0:
            return True
        return frame_index % interval == 0

    def mark_dino_complete(self, frame_index):
        self.last_dino_frame = frame_index
        if self.pending_memory_update:
            return True
        return False

    def schedule(self, frame_index, sequence_length=None):
        dino_due = self.dino_due(frame_index)
        memory_due = self.memory_due(frame_index, sequence_length)
        if memory_due:
            self.pending_memory_update = True
        if dino_due:
            dino_complete = True
            self.last_dino_frame = frame_index
        else:
            dino_complete = False

        memory_allowed = dino_complete and self.pending_memory_update
        if memory_allowed:
            self.pending_memory_update = False
            self.last_memory_frame = frame_index

        return {
            "dino_due": dino_due,
            "memory_due": memory_due,
            "memory_allowed": memory_allowed,
            "run_segmenter": dino_due or self.skipped_frame_policy == "iou_sam",
            "pending_memory_update": self.pending_memory_update,
        }
