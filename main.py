from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from augmentation.util.pipeline import AugmentationPipeline


# =========================
# Configuration
# Edit these values before running the pipeline.
# =========================
EVENT_LOG_FOLDERS: list[str] = ["FormProcess"]
AUGMENTER_TYPE = "llm"
TRAINING_SIZE = 0.01
SHOW_PROGRESS = True
OUTPUT_FILE_PREFIX = "augmented_"


# =========================
# Static part of the pipeline implementation. 
# No need to edit below this line.
# =========================
INPUT_ROOT = PROJECT_ROOT / "data" / "input"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "output"


def run_pipeline_for_folder(folder_name: str) -> None:
    input_folder = INPUT_ROOT / folder_name
    output_folder = OUTPUT_ROOT / folder_name
    output_folder.mkdir(parents=True, exist_ok=True)

    if not input_folder.exists():
        print(f"Skip '{folder_name}': input folder does not exist at {input_folder}")
        return

    xes_files = sorted(input_folder.glob("*.xes"))
    if not xes_files:
        print(f"Skip '{folder_name}': no .xes files found in {input_folder}")
        return

    print(f"Processing folder '{folder_name}' with {len(xes_files)} log(s)")
    for file_path in xes_files:
        output_path = output_folder / f"{OUTPUT_FILE_PREFIX}{file_path.name}"
        print(f"\nRunning pipeline for {file_path.name}")

        pipeline = AugmentationPipeline(
            file_path=str(file_path),
            output_path=str(output_path),
            show_progress=SHOW_PROGRESS,
            augmenter_type=AUGMENTER_TYPE,
            training_size=TRAINING_SIZE,
        )
        pipeline.run()

        print(f"Saved output to {output_path}")


def main() -> None:
    for folder_name in EVENT_LOG_FOLDERS:
        run_pipeline_for_folder(folder_name)


if __name__ == "__main__":
    main()
