import argparse
import json

from .config import HQSMemConfig


def main():
    parser = argparse.ArgumentParser(description="Validate and resolve an HQ-SMem configuration")
    parser.add_argument("config", nargs="?", default="hqsmem/local.json")
    parser.add_argument("--dump-json", action="store_true")
    args = parser.parse_args()

    config = HQSMemConfig.from_file(args.config).validate()
    if args.dump_json:
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True))
    else:
        print(json.dumps({
            "device": config.device,
            "tracker": config.model.tracker,
            "segmenter": config.model.segmenter,
            "memory_policy": config.memory.policy,
            "dino_interval": config.dino.every_n_frames,
            "skipped_frame_policy": config.scheduler.skipped_frame_policy,
            "teacher_forcing": config.teacher_forcing,
        }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
