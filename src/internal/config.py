"""
Global configuration file for the DATA100 Final Project.
Defines shared paths, constants, and helper functions for
all notebooks and modules made by the authors.
"""

import random
from pathlib import Path

import numpy as np

from src.internal.utils import safe_mode

# ============================================================
# Project directories
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"

# ============================================================
# Reproducibility
# ============================================================

RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED):
    """Ensure reproducibility across modules."""
    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# Cleaning and preprocessing
# ============================================================

interactions_df_cols_to_drop = ["date", "timestamp"]

users_df_cols_to_drop = [
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
]

items_df_cols_to_drop = [
    "date",
    "author_id",
    "upload_type",
    "video_width",
    "video_height",
    "music_id",
    "video_tag_id",
    "video_tag_name",
    "play_duration",
    "complete_play_cnt",
    "valid_play_cnt",
    "long_time_play_cnt",
    "short_time_play_cnt",
    "like_cnt",
    "click_like_cnt",
    "cancel_like_cnt",
    "comment_cnt",
    "direct_comment_cnt",
    "delete_comment_cnt",
    "comment_like_cnt",
    "follow_cnt",
    "cancel_follow_cnt",
    "share_cnt",
    "download_cnt",
    "report_cnt",
    "reduce_similar_cnt",
    "collect_cnt",
    "cancel_collect_cnt",
]

items_agg_dict = {
    # Metadata (constant per video)
    "video_type": safe_mode,
    "upload_dt": safe_mode,
    "visible_status": safe_mode,
    "video_duration": "mean",
    # Exposure counts
    "show_cnt": "sum",
    "play_cnt": "sum",
    # Continuous / engagement quality
    "play_progress": "mean",
    "comment_stay_duration": "mean",
    # Daily user metrics — averaged
    "show_user_num": "mean",
    "play_user_num": "mean",
    "like_user_num": "mean",
    "cancel_like_user_num": "mean",
    "comment_user_num": "mean",
    "comment_like_user_num": "mean",
    "follow_user_num": "mean",
    "cancel_follow_user_num": "mean",
    "share_user_num": "mean",
    "download_user_num": "mean",
    "report_user_num": "mean",
    "reduce_similar_user_num": "mean",
    "collect_user_num": "mean",
    "cancel_collect_user_num": "mean",
}

# ============================================================
# Modeling
# ============================================================

# TODO: Complete list
# NOTE: Currently at booleans (e.g., is_live_streamer)
items_numerical_features = [
    "play_duration",
    "video_duration_x",
    "is_lowactive_period",
]

items_categorical_features = [
    "user_active_degree",
]

set_seed()

print("[CONFIG] Random seed set.")
