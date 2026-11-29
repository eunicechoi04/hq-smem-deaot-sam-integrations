from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


@dataclass
class DINOConfig:
    model: str = "dinov2_vits14"
    dimensions: int = 384
    longest_edge: int = 518
    patch_size: int = 14
    every_n_frames: int = 1
    mask_similarity_threshold: float = 0.80
    checkpoint: str = ""


@dataclass
class MemoryConfig:
    policy: str = "smem"
    capacity: int = 10
    similarity_threshold: float = 0.50
    freshness_weight: float = 0.20
    long_term_interval: int = 30
    short_term_gap: int = 2


@dataclass
class SchedulerConfig:
    skipped_frame_policy: str = "tracker_only"
    iou_threshold: float = 0.59


@dataclass
class ModelConfig:
    tracker: str = "deaott"
    segmenter: str = "light_hq_sam"
    tracker_checkpoint: str = ""
    segmenter_checkpoint: str = ""
    segmenter_model_type: str = "vit_tiny"
    tracker_longest_edge: int = 640


@dataclass
class HQSMemConfig:
    device: str = "auto"
    float32: bool = True
    seed: int = 1000000007
    teacher_forcing: bool = True
    enable_dino: bool = True
    enable_smem: bool = True
    dino: DINOConfig = field(default_factory=DINOConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        data = json.loads(path.read_text()) if path.suffix.lower() == ".json" else {}
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to load YAML configuration") from exc
            data = yaml.safe_load(path.read_text()) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        return cls(
            device=data.get("device", "auto"),
            float32=data.get("float32", True),
            seed=data.get("seed", 1000000007),
            teacher_forcing=data.get("teacher_forcing", True),
            enable_dino=data.get("enable_dino", True),
            enable_smem=data.get("enable_smem", True),
            dino=DINOConfig(**data.get("dino", {})),
            memory=MemoryConfig(**data.get("memory", {})),
            scheduler=SchedulerConfig(**data.get("scheduler", {})),
            model=ModelConfig(**data.get("model", {})),
        )

    def to_dict(self):
        return asdict(self)

    def validate(self):
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be one of: auto, cpu, mps, cuda")
        if self.memory.capacity < 1:
            raise ValueError("memory.capacity must be at least 1")
        if self.dino.every_n_frames < 1:
            raise ValueError("dino.every_n_frames must be at least 1")
        if self.scheduler.skipped_frame_policy not in ("tracker_only", "iou_sam"):
            raise ValueError("unsupported skipped-frame policy")
        if not self.float32:
            raise ValueError("only float32 is currently supported")
        if self.enable_smem and not self.enable_dino:
            raise ValueError("enable_smem requires enable_dino descriptors")
        supported_trackers = {
            "deaots",
            "deaott",
            "deaotb",
            "deaotl",
            "r50_deaotl",
            "swinb_deaotl",
        }
        if self.model.tracker not in supported_trackers:
            raise ValueError(
                "model.tracker must be one of: "
                + ", ".join(sorted(supported_trackers))
            )
        return self
