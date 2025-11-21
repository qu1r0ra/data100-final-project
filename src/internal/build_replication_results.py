import os
import re
from pathlib import Path

import pandas as pd

from src.internal.config import (
    RESULTS_DIR,
    SRC_DIR,
    STUDY_DATA_DENSITIES,
)

EXTERNAL_SCRIPTS_DIR = SRC_DIR / "external"

OUTPUT_PATH = RESULTS_DIR / "replication_results.parquet"

# Regex patterns for parsing the .txt file contents
PATTERN_AVG_TURNS = re.compile(r"average_turn\s*=\s*([0-9.+-eE]+)")
PATTERN_SR15 = re.compile(r"SR@15\s*=\s*([0-9.+-eE]+)")
PATTERN_SR10 = re.compile(r"SR@10\s*=\s*([0-9.+-eE]+)")
PATTERN_SR5 = re.compile(r"SR@5\s*=\s*([0-9.+-eE]+)")


def parse_results_file(path: Path) -> dict[str, float | None] | None:
    """Extract metrics from a final_results_x.txt file."""
    if not path.exists():
        return None

    text = path.read_text()

    avg_turns = PATTERN_AVG_TURNS.search(text)
    sr15 = PATTERN_SR15.search(text)
    sr10 = PATTERN_SR10.search(text)
    sr5 = PATTERN_SR5.search(text)

    print(f"{avg_turns=}{sr15=}{sr10=}{sr5=}")

    return {
        "average_turns": float(avg_turns.group(1)) if avg_turns else None,
        "sr15": float(sr15.group(1)) if sr15 else None,
        "sr10": float(sr10.group(1)) if sr10 else None,
        "sr5": float(sr5.group(1)) if sr5 else None,
    }


results = []

for setting_dir in ["Multi_target", "Single_target"]:
    setting_path = EXTERNAL_SCRIPTS_DIR / setting_dir

    for folder in setting_path.iterdir():
        if not folder.is_dir():
            continue

        # Folder name format: <reco_strat>_<sampling_strat>_<setting>
        try:
            reco_strat, sampling_strat, setting = folder.name.split("_")
        except ValueError:
            print(f"Skipping malformed dir: {folder}")
            continue

        for density in STUDY_DATA_DENSITIES:
            filename = f"final_results_{density}.txt"
            filepath = folder / filename
            print(filepath)

            parsed = parse_results_file(filepath)

            results.append(
                {
                    "setting": setting,
                    "recommender_strategy": reco_strat.lower(),
                    "sampling_strategy": sampling_strat.lower(),
                    "data_density": round(density, 1),
                    "average_turns": parsed["average_turns"] if parsed else None,
                    "sr@15": parsed["sr15"] if parsed else None,
                    "sr@10": parsed["sr10"] if parsed else None,
                    "sr@5": parsed["sr5"] if parsed else None,
                }
            )

results_df = pd.DataFrame(results)
results_df.to_parquet(OUTPUT_PATH, index=False)

print(f"Built and saved replication results: {OUTPUT_PATH}")
