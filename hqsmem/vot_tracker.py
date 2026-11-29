import importlib
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DMAOT = os.path.join(ROOT, "dmaot")
sys.path.insert(0, ROOT)
sys.path.insert(0, DMAOT)

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from hqsmem.adapters import DinoV2AppearanceEncoder, HQSamSegmenter
from hqsmem.config import HQSMemConfig
from hqsmem.pipeline import HQSMemPipeline

import vot_utils
import dmaot.dataloaders.video_transforms as tr
from dmaot.networks.engines import build_engine
from dmaot.networks.models import build_vos_model


def resolve_device(requested="auto"):
    if requested == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def environment_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}")


def make_full_size(mask, output_size):
    height, width = output_size
    mask = np.asarray(mask)
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    pad_x = width - mask.shape[1]
    pad_y = height - mask.shape[0]
    pad_x = max(pad_x, 0)
    pad_y = max(pad_y, 0)
    mask = np.pad(mask, ((0, pad_y), (0, pad_x)), mode="constant")
    return mask[:height, :width]


class DeAOTTracker:
    def __init__(self, cfg, checkpoint, device):
        self.device = device
        self.model = build_vos_model(cfg.MODEL_VOS, cfg)
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint_data.get("state_dict", checkpoint_data)
        state_dict = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state_dict.items()
        }
        result = self.model.load_state_dict(state_dict, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                f"Incompatible checkpoint {checkpoint}: "
                f"{len(result.missing_keys)} missing, "
                f"{len(result.unexpected_keys)} unexpected"
            )
        self.model = self.model.to(device).eval()
        self.engine = build_engine(
            cfg.MODEL_ENGINE,
            phase="eval",
            aot_model=self.model,
            gpu_id=0,
            short_term_mem_skip=cfg.TEST_SHORT_TERM_MEM_GAP,
            long_term_mem_gap=cfg.TEST_LONG_TERM_MEM_GAP,
            max_len_long_term=cfg.TEST_LONG_TERM_MEM_MAX,
        )
        self.transform = transforms.Compose([
            tr.MultiRestrictSize(
                cfg.TEST_MAX_SHORT_EDGE,
                cfg.TEST_MAX_LONG_EDGE,
                cfg.TEST_FLIP,
                cfg.TEST_MULTISCALE,
                cfg.MODEL_ALIGN_CORNERS,
            ),
            tr.MultiToTensor(),
        ])
        self.pending_tracker_labels = None

    def initialize(self, frame, mask, object_num):
        sample = {
            "current_img": frame,
            "current_label": mask,
            "meta": {
                "obj_num": object_num,
                "height": frame.shape[0],
                "width": frame.shape[1],
            },
        }
        sample = self.transform(sample)
        frame_tensor = sample[0]["current_img"].unsqueeze(0).to(self.device, dtype=torch.float32)
        mask_tensor = sample[0]["current_label"].unsqueeze(0).to(self.device, dtype=torch.float32)
        mask_tensor = F.interpolate(
            mask_tensor,
            size=frame_tensor.shape[-2:],
            mode="nearest",
        )
        self.engine.add_reference_frame(
            frame_tensor,
            mask_tensor,
            frame_step=0,
            obj_nums=object_num,
        )

    def predict(self, frame):
        height, width = frame.shape[:2]
        sample = {
            "current_img": frame,
            "meta": {"height": height, "width": width},
        }
        sample = self.transform(sample)
        frame_tensor = sample[0]["current_img"].unsqueeze(0).to(self.device, dtype=torch.float32)
        self.engine.match_propogate_one_frame(frame_tensor)
        output_height = sample[0]["meta"]["height"]
        output_width = sample[0]["meta"]["width"]
        logits = self.engine.decode_current_logits((output_height, output_width))
        probabilities = torch.softmax(logits, dim=1)
        output_labels = torch.argmax(probabilities, dim=1, keepdim=True).float()
        tracker_labels = F.interpolate(
            output_labels,
            size=self.engine.input_size_2d,
            mode="nearest",
        )
        probabilities = F.interpolate(
            probabilities,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        labels = F.interpolate(
            output_labels,
            size=(height, width),
            mode="nearest",
        )
        self.pending_tracker_labels = tracker_labels
        return {
            "labels": labels.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.uint8),
            "probabilities": probabilities.squeeze(0).detach().cpu().numpy(),
        }

    def commit(self, labels, memory_decisions=None):
        if self.pending_tracker_labels is None:
            raise RuntimeError("predict() must be called before commit()")
        committed = F.interpolate(
            torch.as_tensor(labels, device=self.device, dtype=torch.float32)[None, None],
            size=self.engine.input_size_2d,
            mode="nearest",
        )
        if memory_decisions is None:
            applied_decisions = self.engine.update_memory(committed)
        else:
            applied_decisions = self.engine.update_memory(
                committed,
                memory_decisions=memory_decisions,
            )
        self.pending_tracker_labels = None
        return applied_decisions or 0


def transfer_mask(label_map, object_num):
    masks = []
    for object_id in range(1, object_num + 1):
        masks.append((label_map == object_id).astype(np.uint8))
    return masks


def main():
    torch.autograd.set_grad_enabled(False)
    torch.manual_seed(1000000007)
    np.random.seed(1000000007)

    device = resolve_device(os.environ.get("HQSMEM_DEVICE", "auto"))
    print(f"HQSMEM device={device}")

    handle = vot_utils.VOT("mask", multiobject=True)
    objects = handle.objects()
    first_path = handle.frame()
    if not first_path:
        return

    image = cv2.cvtColor(cv2.imread(first_path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    merged_mask = np.zeros(image.shape[:2], dtype=np.float32)
    object_num = len(objects)
    for object_id, region in enumerate(objects, start=1):
        mask = make_full_size(region, image.shape[:2])
        merged_mask[mask > 0] = object_id

    hq_config = HQSMemConfig.from_file(
        os.path.join(ROOT, "hqsmem", "local.json")
    )
    hq_config.device = str(device)
    hq_config.enable_dino = environment_bool(
        "HQSMEM_ENABLE_DINO", hq_config.enable_dino
    )
    hq_config.enable_smem = environment_bool(
        "HQSMEM_ENABLE_SMEM", hq_config.enable_smem
    )
    hq_config.validate()

    engine_config = importlib.import_module("configs.pre_ytb_dav")
    cfg = engine_config.EngineConfig("vots", hq_config.model.tracker)
    cfg.MODEL_ENGINE = (
        "dmdeaotengine" if hq_config.enable_smem else "deaotengine"
    )
    checkpoint = (
        os.environ.get("HQSMEM_TRACKER_CHECKPOINT")
        or hq_config.model.tracker_checkpoint
    )
    if not checkpoint:
        if hq_config.model.tracker != "deaott":
            raise ValueError(
                "Set model.tracker_checkpoint or HQSMEM_TRACKER_CHECKPOINT "
                f"for the {hq_config.model.tracker} variant"
            )
        checkpoint = os.path.join(
            ROOT,
            "checkpoints",
            "trackers",
            "DeAOTT_PRE_YTB_DAV.pth",
        )
    if not os.path.isabs(checkpoint):
        checkpoint = os.path.join(ROOT, checkpoint)
    cfg.TEST_CKPT_PATH = checkpoint
    cfg.TEST_LONG_TERM_MEM_MAX = hq_config.memory.capacity
    cfg.TEST_LONG_TERM_MEM_GAP = 30
    cfg.TEST_SHORT_TERM_MEM_GAP = 2
    cfg.PATCH_TEST_LONG_TERM_MEM_MAX = 999999
    cfg.PATCH_WISED_DROP_MEMORIES = False

    tracker = DeAOTTracker(cfg, cfg.TEST_CKPT_PATH, device)
    tracker.initialize(image, merged_mask, object_num)
    print("HQSMEM_STAGE tracker_initialized", file=sys.stderr, flush=True)
    pipeline = HQSMemPipeline(hq_config)
    appearance_encoder = None
    initial_descriptors = None
    segmenter = None
    if hq_config.enable_dino:
        appearance_encoder = DinoV2AppearanceEncoder(
            device,
            model_name=hq_config.dino.model,
            longest_edge=hq_config.dino.longest_edge,
            patch_size=hq_config.dino.patch_size,
        )
        appearance_encoder.encode(image)
        initial_descriptors = {
            object_id: appearance_encoder.pool(merged_mask == object_id)
            for object_id in range(object_num + 1)
        }
        segmenter = HQSamSegmenter(
            checkpoint=os.path.join(
                ROOT,
                "checkpoints",
                "segmenters",
                "sam_hq_vit_tiny.pth",
            ),
            device=device,
            model_type=hq_config.model.segmenter_model_type,
        )
    pipeline.initialize(merged_mask, initial_descriptors)
    print("HQSMEM_STAGE adapters_initialized", file=sys.stderr, flush=True)

    memory_write_frames = []
    dino_call_count = 1
    previous_memory_writes = pipeline.memory_writes
    kv_memory_updates = 0
    while True:
        frame_path = handle.frame()
        if not frame_path:
            break
        frame = cv2.cvtColor(cv2.imread(frame_path, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        frame_started = time.monotonic()
        prediction = tracker.predict(frame)
        print(
            f"HQSMEM_STAGE tracker_predicted frame={pipeline.frame_index + 1} "
            f"seconds={time.monotonic() - frame_started:.3f}",
            file=sys.stderr,
            flush=True,
        )
        labels, commit_labels, diagnostics = pipeline.process_frame(
            prediction,
            segmenter=segmenter,
            appearance_encoder=appearance_encoder,
            image=frame,
        )
        print(
            f"HQSMEM_STAGE pipeline_processed frame={diagnostics.frame_index} "
            f"seconds={time.monotonic() - frame_started:.3f}",
            file=sys.stderr,
            flush=True,
        )
        kv_memory_updates += tracker.commit(
            commit_labels,
            memory_decisions=(
                diagnostics.memory_decisions if hq_config.enable_smem else None
            ),
        )
        dino_call_count = diagnostics.dino_calls
        if diagnostics.memory_writes > previous_memory_writes:
            memory_write_frames.append(diagnostics.frame_index)
            previous_memory_writes = diagnostics.memory_writes
        print(
            "HQSMEM_FRAME_DIAGNOSTICS "
            + json.dumps({
                "frame": diagnostics.frame_index,
                "dino_calls": diagnostics.dino_calls,
                "memory_writes": diagnostics.memory_writes,
                "memory_write_frames": memory_write_frames,
                "memory_decisions": diagnostics.memory_decisions,
                "kv_memory_updates": kv_memory_updates,
                "refinement_acceptances": diagnostics.refinement_acceptances,
                "reasons": diagnostics.reasons,
            }),
            file=sys.stderr,
            flush=True,
        )
        handle.report(transfer_mask(labels, object_num))
    print(
        "HQSMEM_DIAGNOSTICS "
        + json.dumps({
            "dino_calls": dino_call_count,
            "memory_writes": pipeline.memory_writes,
            "memory_write_frames": memory_write_frames,
            "kv_memory_updates": kv_memory_updates,
            "refinement_acceptances": pipeline.refinement_acceptances,
        }),
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
