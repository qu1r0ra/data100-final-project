"""
Global configuration file for the DATA100 Final Project.
Defines shared paths, constants, and helper functions for
all notebooks and modules made by the authors.
"""

import os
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

MASKED_DIR = DATA_DIR / "masked"
IMPUTED_DIR = DATA_DIR / "imputed"
RESULTS_DIR = DATA_DIR / "results"

REPRODUCTION_DIR = RESULTS_DIR / "reproduction"
FIT_TRANSFORM_DIR = RESULTS_DIR / "fit_transform_times"
METRIC_VS_DENSITY_DIR = RESULTS_DIR / "metric_vs_density"
METRIC_HEATMAP_DIR = RESULTS_DIR / "metric_heatmaps"

DATA_DIRS = [
    MASKED_DIR,
    IMPUTED_DIR,
    RESULTS_DIR,
    FIT_TRANSFORM_DIR,
    METRIC_VS_DENSITY_DIR,
    REPRODUCTION_DIR,
    METRIC_HEATMAP_DIR,
]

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

# Describing

INTERACTIONS_DF_COLS_TO_DESCRIBE = [
    "play_duration",
    "video_duration",
]

USERS_DF_COLS_TO_DESCRIBE = [
    "is_lowactive_period",
    "follow_user_num",
    "fans_user_num",
    "friend_user_num",
    "register_days",
]

ITEMS_DF_COLS_TO_DESCRIBE = [
    "video_duration",
    "show_cnt",
    "show_user_num",
    "play_cnt",
    "play_user_num",
    "complete_play_user_num",
    "valid_play_user_num",
    "long_time_play_user_num",
    "short_time_play_user_num",
    "play_progress",
    "comment_stay_duration",
    "like_user_num",
    "double_click_cnt",
    "cancel_like_user_num",
    "comment_user_num",
    "reply_comment_cnt",
    "delete_comment_user_num",
    "comment_like_user_num",
    "follow_user_num",
    "cancel_follow_user_num",
    "share_user_num",
    "download_user_num",
    "report_user_num",
    "reduce_similar_user_num",
    "cancel_collect_user_num",
]

# Dropping

INTERACTIONS_DF_COLS_TO_DROP = ["date", "timestamp"]

USERS_DF_COLS_TO_DROP = [
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
]

ITEMS_DF_COLS_TO_DROP = [
    "date",
    "author_id",
    "upload_type",
    "video_duration",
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

ITEMS_AGG_DICT = {
    # Metadata (constant per video)
    "video_type": safe_mode,
    "visible_status": safe_mode,
    "upload_dt": safe_mode,
    # Exposure counts
    "show_cnt": "sum",
    "play_cnt": "sum",
    "double_click_cnt": "sum",
    # Continuous / engagement quality
    "play_progress": "mean",
    "comment_stay_duration": "mean",
    # Daily user metrics — averaged
    "show_user_num": "mean",
    "play_user_num": "mean",
    "complete_play_user_num": "mean",
    "valid_play_user_num": "mean",
    "long_time_play_user_num": "mean",
    "short_time_play_user_num": "mean",
    "like_user_num": "mean",
    "cancel_like_user_num": "mean",
    "comment_user_num": "mean",
    "reply_comment_cnt": "mean",
    "delete_comment_user_num": "mean",
    "comment_like_user_num": "mean",
    "follow_user_num_item": "mean",
    "cancel_follow_user_num": "mean",
    "share_user_num": "mean",
    "download_user_num": "mean",
    "report_user_num": "mean",
    "reduce_similar_user_num": "mean",
    "collect_user_num": "mean",
    "cancel_collect_user_num": "mean",
}

IRRELEVANT_COLS = [
    "datetime",
    "user_id",
    "video_id",
    "video_type",
    "upload_dt",
    "visible_status",
]

LEAKAGE_COLS = [
    "play_duration",
    # "watch_ratio",
    "like",
]

# ============================================================
# Imputation and Modeling
# ============================================================

STUDY_DATA_DENSITIES = np.arange(0.1, 1.1, 0.1).round(1)

DATA_DENSITIES = [0.9, 0.7, 0.5, 0.3, 0.1]

MODELING_NOMINAL_COLS = []

MODELING_ORDINAL_COLS = {
    "user_active_degree": ["UNKNOWN", "middle_active", "high_active", "full_active"],
}

MODELING_NUMERICAL_COLS = [
    "video_duration_interaction",
    "follow_user_num_user",
    "fans_user_num",
    "friend_user_num",
    "register_days",
    "show_cnt",
    "play_cnt",
    "double_click_cnt",
    "play_progress",
    "comment_stay_duration",
    "show_user_num",
    "play_user_num",
    "complete_play_user_num",
    "valid_play_user_num",
    "long_time_play_user_num",
    "short_time_play_user_num",
    "like_user_num",
    "cancel_like_user_num",
    "comment_user_num",
    "reply_comment_cnt",
    "delete_comment_user_num",
    "comment_like_user_num",
    "follow_user_num_item",
    "cancel_follow_user_num",
    "share_user_num",
    "download_user_num",
    "report_user_num",
    "reduce_similar_user_num",
    "collect_user_num",
    "cancel_collect_user_num",
    "days_since_upload",
    "play_rate",
    "share_rate",
    "download_rate",
    "report_rate",
    "reduce_similar_rate",
]

MODELING_BOOL_COLS = [
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
]

MODELING_ENCRYPTED_COLS = [
    "onehot_feat0",
    "onehot_feat1",
    "onehot_feat2",
    "onehot_feat3",
    "onehot_feat4",
    "onehot_feat5",
    "onehot_feat6",
    "onehot_feat7",
    "onehot_feat8",
    "onehot_feat9",
    "onehot_feat10",
    "onehot_feat11",
    "onehot_feat12",
    "onehot_feat13",
    "onehot_feat14",
    "onehot_feat15",
    "onehot_feat16",
    "onehot_feat17",
]

TARGET_COL = "watch_ratio"

# ============================================================
# Experiment conditions
# ============================================================

CONDITIONS = {
    "baseline": {"mask_frac": 0.0, "noise_sigma": 0.0},
    "m10": {"mask_frac": 0.10, "noise_sigma": 0.0},
    "n05": {"mask_frac": 0.0, "noise_sigma": 0.05},
    "m10n05": {"mask_frac": 0.10, "noise_sigma": 0.05},
}

USER_BEHAVIOR_COLS = [
    "numerical__follow_user_num_user",
    "numerical__fans_user_num",
    "numerical__friend_user_num",
    "numerical__register_days",
    "numerical__show_cnt",
    "numerical__play_cnt",
    "numerical__double_click_cnt",
    "numerical__play_progress",
    "numerical__comment_stay_duration",
]

VIDEO_AGG_STAT_COLS = [
    "numerical__show_user_num",
    "numerical__play_user_num",
    "numerical__complete_play_user_num",
    "numerical__valid_play_user_num",
    "numerical__long_time_play_user_num",
    "numerical__short_time_play_user_num",
    "numerical__like_user_num",
    "numerical__cancel_like_user_num",
    "numerical__comment_user_num",
    "numerical__reply_comment_cnt",
    "numerical__delete_comment_user_num",
    "numerical__comment_like_user_num",
    "numerical__follow_user_num_item",
    "numerical__cancel_follow_user_num",
    "numerical__share_user_num",
    "numerical__download_user_num",
    "numerical__report_user_num",
    "numerical__reduce_similar_user_num",
    "numerical__collect_user_num",
    "numerical__cancel_collect_user_num",
]

ITEM_TIMING_COLS = [
    "numerical__days_since_upload",
    "numerical__play_rate",
    "numerical__share_rate",
    "numerical__download_rate",
    "numerical__report_rate",
    "numerical__reduce_similar_rate",
]

COVARIATE_COLS = USER_BEHAVIOR_COLS + VIDEO_AGG_STAT_COLS + ITEM_TIMING_COLS

# ============================================================
# Initialization
# ============================================================

set_seed()

print("[CONFIG] Random seed initialized.")

for data_dir in DATA_DIRS:
    os.makedirs(data_dir, exist_ok=True)

print("[CONFIG] Data directories initialized.")
