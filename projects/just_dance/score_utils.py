import numpy as np

# COCO-17 keypoint indices
# 0: nose
# 5/6: left/right shoulder
# 7/8: left/right elbow
# 9/10: left/right wrist
# 11/12: left/right hip
# 13/14: left/right knee
# 15/16: left/right ankle

UPPER_BODY_IDXS = np.array([5, 6, 7, 8, 9, 10], dtype=np.int64)
LOWER_BODY_IDXS = np.array([11, 12, 13, 14, 15, 16], dtype=np.int64)
TORSO_IDXS = np.array([5, 6, 11, 12], dtype=np.int64)


def _part_score_from_kpts(tch_kpt: np.ndarray,
                          stu_kpt: np.ndarray,
                          part_indices: np.ndarray,
                          conf_thr: float = 0.3) -> float:
    """Compute a 0-100 score for a body part using normalized keypoint distance.

    Args:
        tch_kpt (np.ndarray): Teacher keypoints of shape (17, 3) as (x, y, conf).
        stu_kpt (np.ndarray): Student keypoints of shape (17, 3) as (x, y, conf).
        part_indices (np.ndarray): Indices of keypoints used by this part.
        conf_thr (float): Confidence threshold. Keypoints below it are ignored.

    Returns:
        float: Part score in [0, 100].
    """
    tch_part = tch_kpt[part_indices]
    stu_part = stu_kpt[part_indices]

    visible = (tch_part[:, 2] >= conf_thr) & (stu_part[:, 2] >= conf_thr)
    if not np.any(visible):
        return 0.0

    tch_xy = tch_part[visible, :2].astype(np.float32)
    stu_xy = stu_part[visible, :2].astype(np.float32)

    # Normalize each dancer's part into its own [0, 1] box for scale invariance
    tch_min = tch_xy.min(axis=0)
    tch_max = tch_xy.max(axis=0)
    stu_min = stu_xy.min(axis=0)
    stu_max = stu_xy.max(axis=0)

    tch_den = (tch_max - tch_min)
    stu_den = (stu_max - stu_min)
    tch_den = np.maximum(tch_den, 1e-4)
    stu_den = np.maximum(stu_den, 1e-4)

    tch_xy_n = (tch_xy - tch_min) / tch_den
    stu_xy_n = (stu_xy - stu_min) / stu_den

    # Mean normalized Euclidean distance in unit square
    dist = np.linalg.norm(tch_xy_n - stu_xy_n, axis=1).mean()

    # Map distance to score: 0 at sqrt(2), 100 at 0
    score = (1.0 - dist / np.sqrt(2.0)) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def compute_part_scores(tch_kpt: np.ndarray,
                        stu_kpt: np.ndarray,
                        conf_thr: float = 0.3):
    """Compute total and part scores (0-100) based on COCO-17 keypoints.

    Returns:
        (total_score, upper_body_score, lower_body_score, torso_score)
    """
    upper = _part_score_from_kpts(
        tch_kpt, stu_kpt, UPPER_BODY_IDXS, conf_thr=conf_thr)
    lower = _part_score_from_kpts(
        tch_kpt, stu_kpt, LOWER_BODY_IDXS, conf_thr=conf_thr)
    torso = _part_score_from_kpts(
        tch_kpt, stu_kpt, TORSO_IDXS, conf_thr=conf_thr)

    # Total score: mean of available part scores (0s naturally penalize invisibility)
    total = float(np.clip((upper + lower + torso) / 3.0, 0.0, 100.0))
    return total, upper, lower, torso

