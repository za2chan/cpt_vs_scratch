"""
MFM Evaluation Module

Comprehensive evaluation utilities for time series forecasting.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_metrics(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    per_sample: bool = False,
) -> Dict[str, float]:
    """
    Compute standard forecasting metrics.

    Args:
        predictions: Predicted values [n_samples, pred_len] or [n_samples,]
        ground_truth: True values [n_samples, pred_len] or [n_samples,]
        per_sample: Whether to return per-sample metrics

    Returns:
        Dictionary of metrics
    """
    predictions = np.asarray(predictions)
    ground_truth = np.asarray(ground_truth)

    error = predictions - ground_truth

    mse = np.mean(error ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(error))

    # MAPE (avoid division by zero)
    mask = ground_truth != 0
    if mask.any():
        mape = np.mean(np.abs(error[mask] / ground_truth[mask])) * 100
    else:
        mape = np.nan

    # SMAPE (Symmetric MAPE)
    denominator = (np.abs(predictions) + np.abs(ground_truth)) / 2
    mask = denominator != 0
    if mask.any():
        smape = np.mean(np.abs(error[mask]) / denominator[mask]) * 100
    else:
        smape = np.nan

    metrics = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "smape": float(smape),
    }

    if per_sample:
        metrics["per_sample_mse"] = np.mean(error ** 2, axis=-1).tolist()
        metrics["per_sample_mae"] = np.mean(np.abs(error), axis=-1).tolist()

    return metrics


def compute_horizon_metrics(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
) -> pd.DataFrame:
    """
    Compute metrics per prediction horizon step.

    Args:
        predictions: Predicted values [n_samples, pred_len]
        ground_truth: True values [n_samples, pred_len]

    Returns:
        DataFrame with metrics for each horizon step
    """
    predictions = np.asarray(predictions)
    ground_truth = np.asarray(ground_truth)

    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
        ground_truth = ground_truth.reshape(-1, 1)

    pred_len = predictions.shape[1]

    results = []
    for h in range(pred_len):
        error = predictions[:, h] - ground_truth[:, h]

        results.append({
            "horizon": h + 1,
            "mse": float(np.mean(error ** 2)),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
        })

    return pd.DataFrame(results)


def compute_quantile_metrics(
    lower: np.ndarray,
    median: np.ndarray,
    upper: np.ndarray,
    ground_truth: np.ndarray,
    lower_q: float = 0.1,
    upper_q: float = 0.9,
) -> Dict[str, float]:
    """
    Compute metrics for quantile predictions.

    Args:
        lower: Lower quantile predictions
        median: Median predictions
        upper: Upper quantile predictions
        ground_truth: True values
        lower_q: Lower quantile level
        upper_q: Upper quantile level

    Returns:
        Dictionary of quantile metrics
    """
    # Coverage: fraction of true values within prediction interval
    coverage = np.mean((ground_truth >= lower) & (ground_truth <= upper))

    # Interval width
    interval_width = np.mean(upper - lower)

    # Winkler score (penalizes both poor coverage and wide intervals)
    alpha = upper_q - lower_q
    penalties = np.zeros_like(ground_truth)

    below_lower = ground_truth < lower
    above_upper = ground_truth > upper

    penalties[below_lower] = (2 / alpha) * (lower[below_lower] - ground_truth[below_lower])
    penalties[above_upper] = (2 / alpha) * (ground_truth[above_upper] - upper[above_upper])

    winkler_score = np.mean(interval_width + penalties)

    # Pinball loss for each quantile
    def pinball_loss(predictions, targets, tau):
        error = targets - predictions
        return np.mean(np.maximum(tau * error, (tau - 1) * error))

    pinball_lower = pinball_loss(lower, ground_truth, lower_q)
    pinball_upper = pinball_loss(upper, ground_truth, upper_q)
    pinball_median = pinball_loss(median, ground_truth, 0.5)

    return {
        "coverage": float(coverage),
        "interval_width": float(interval_width),
        "winkler_score": float(winkler_score),
        "pinball_lower": float(pinball_lower),
        "pinball_upper": float(pinball_upper),
        "pinball_median": float(pinball_median),
        "crps_approx": float((pinball_lower + pinball_upper + pinball_median) / 3),
    }


class ContinualLearningMetrics:
    """
    Metrics for evaluating continual learning performance.

    Tracks forgetting, forward transfer, and backward transfer.
    """

    def __init__(self, n_domains: int):
        self.n_domains = n_domains
        self.performance_matrix = np.zeros((n_domains, n_domains))
        self.performance_matrix[:] = np.nan

    def add_performance(
        self,
        train_domain: int,
        eval_domain: int,
        performance: float,
    ) -> None:
        """
        Record performance on eval_domain after training on train_domain.

        Args:
            train_domain: Index of domain just trained on
            eval_domain: Index of domain being evaluated
            performance: Performance metric (lower is better, e.g., MSE)
        """
        self.performance_matrix[train_domain, eval_domain] = performance

    def compute_backward_transfer(self) -> float:
        """
        Compute Backward Transfer (BWT).

        Measures forgetting: negative BWT indicates catastrophic forgetting.

        BWT = (1/(n-1)) * sum_{i=0}^{n-2} (R[n-1,i] - R[i,i])
        """
        n = self.n_domains
        if n < 2:
            return 0.0

        bwt_sum = 0.0
        count = 0

        for i in range(n - 1):
            initial = self.performance_matrix[i, i]
            final = self.performance_matrix[n - 1, i]

            if not np.isnan(initial) and not np.isnan(final):
                # For loss metrics, negative difference means forgetting
                bwt_sum += (initial - final)
                count += 1

        return bwt_sum / count if count > 0 else 0.0

    def compute_forgetting(self) -> float:
        """
        Compute average forgetting.

        Forgetting = max degradation from best performance.
        """
        n = self.n_domains
        if n < 2:
            return 0.0

        forgetting_sum = 0.0
        count = 0

        for i in range(n - 1):
            # Find best performance on domain i
            best_perf = np.nanmin(self.performance_matrix[i:, i])
            final_perf = self.performance_matrix[n - 1, i]

            if not np.isnan(best_perf) and not np.isnan(final_perf):
                # For loss, positive difference means forgetting
                forgetting = max(0, final_perf - best_perf)
                forgetting_sum += forgetting
                count += 1

        return forgetting_sum / count if count > 0 else 0.0

    def compute_average_performance(self) -> float:
        """Compute average final performance across all domains."""
        n = self.n_domains
        final_perfs = self.performance_matrix[n - 1, :]
        valid = ~np.isnan(final_perfs)

        return float(np.mean(final_perfs[valid])) if valid.any() else float('inf')

    def get_summary(self) -> Dict[str, float]:
        """Get summary of all continual learning metrics."""
        return {
            "backward_transfer": self.compute_backward_transfer(),
            "forgetting": self.compute_forgetting(),
            "average_performance": self.compute_average_performance(),
        }

    def to_dataframe(self, domain_names: Optional[List[str]] = None) -> pd.DataFrame:
        """Convert performance matrix to DataFrame."""
        if domain_names is None:
            domain_names = [f"Domain_{i}" for i in range(self.n_domains)]

        return pd.DataFrame(
            self.performance_matrix,
            index=[f"After_{name}" for name in domain_names],
            columns=domain_names,
        )


def adjust_predictions(
    labels: np.ndarray,
    pred_labels: np.ndarray,
) -> np.ndarray:
    """
    Apply point-adjust strategy for time series anomaly detection.

    For each contiguous anomaly segment in the ground truth, if at least one
    point within that segment is correctly predicted as anomalous, all points
    in the segment are treated as correctly predicted. This reflects the
    practical scenario where detecting an anomaly *anywhere* within a
    contiguous event is sufficient to trigger an alert.

    Args:
        labels: Ground truth binary labels (1 = anomaly).
        pred_labels: Predicted binary labels (1 = anomaly).

    Returns:
        Adjusted prediction array with point-adjust applied.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    pred_labels = np.asarray(pred_labels, dtype=int).ravel()
    adjusted = pred_labels.copy()

    # Walk through the label array and find contiguous anomaly segments.
    i = 0
    n = len(labels)
    while i < n:
        if labels[i] == 1:
            # Start of an anomaly segment.
            j = i
            while j < n and labels[j] == 1:
                j += 1
            # Segment spans [i, j).
            # If any point in the segment was predicted as anomalous,
            # mark the entire segment as correctly predicted.
            if pred_labels[i:j].any():
                adjusted[i:j] = 1
            i = j
        else:
            i += 1

    return adjusted


def compute_adjusted_f1(
    labels: np.ndarray,
    pred_labels: np.ndarray,
) -> Dict[str, float]:
    """
    Compute point-adjusted precision, recall, and F1 for anomaly detection.

    Args:
        labels: Ground truth binary labels (1 = anomaly).
        pred_labels: Predicted binary labels (1 = anomaly).

    Returns:
        Dictionary with adjusted_precision, adjusted_recall, adjusted_f1,
        and the original (unadjusted) f1 for comparison.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    pred_labels = np.asarray(pred_labels, dtype=int).ravel()

    adjusted = adjust_predictions(labels, pred_labels)

    # Compute metrics on the adjusted predictions.
    tp = int(np.sum((adjusted == 1) & (labels == 1)))
    fp = int(np.sum((adjusted == 1) & (labels == 0)))
    fn = int(np.sum((adjusted == 0) & (labels == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Also compute unadjusted F1 for reference.
    tp_raw = int(np.sum((pred_labels == 1) & (labels == 1)))
    fp_raw = int(np.sum((pred_labels == 1) & (labels == 0)))
    fn_raw = int(np.sum((pred_labels == 0) & (labels == 1)))

    prec_raw = tp_raw / (tp_raw + fp_raw) if (tp_raw + fp_raw) > 0 else 0.0
    rec_raw = tp_raw / (tp_raw + fn_raw) if (tp_raw + fn_raw) > 0 else 0.0
    f1_raw = (2 * prec_raw * rec_raw / (prec_raw + rec_raw)) if (prec_raw + rec_raw) > 0 else 0.0

    return {
        "adjusted_precision": float(precision),
        "adjusted_recall": float(recall),
        "adjusted_f1": float(f1),
        "precision": float(prec_raw),
        "recall": float(rec_raw),
        "f1": float(f1_raw),
    }


def compute_best_f1(
    labels: np.ndarray,
    scores: np.ndarray,
    n_candidates: int = 200,
) -> Dict[str, float]:
    """
    Find the threshold that maximizes point-adjusted F1.

    Sweeps candidate thresholds (evenly-spaced percentiles of the score
    distribution) and returns the best adjusted F1 with its threshold.

    Args:
        labels: Ground truth binary labels (1 = anomaly).
        scores: Continuous anomaly scores (higher = more anomalous).
        n_candidates: Number of percentile candidates to evaluate.

    Returns:
        Dictionary with best_adjusted_f1, best_adjusted_precision,
        best_adjusted_recall, and best_threshold.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()

    percentiles = np.linspace(0, 100, n_candidates + 1)[:-1]
    candidates = np.unique(np.percentile(scores, percentiles))

    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_thr = float(candidates[0]) if len(candidates) > 0 else 0.0

    for thr in candidates:
        pred_labels = (scores >= thr).astype(int)
        adjusted = adjust_predictions(labels, pred_labels)

        tp = int(np.sum((adjusted == 1) & (labels == 1)))
        fp = int(np.sum((adjusted == 1) & (labels == 0)))
        fn = int(np.sum((adjusted == 0) & (labels == 1)))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_precision = prec
            best_recall = rec
            best_thr = float(thr)

    # Compute the quantile (percentile rank) of the best threshold in the score distribution.
    best_quantile = float(np.mean(scores < best_thr))

    # Also compute unadjusted (point-wise) best F1 for stricter comparison.
    best_pw_f1 = 0.0
    best_pw_thr = best_thr
    for thr in candidates:
        pl = (scores >= thr).astype(int)
        tp_r = int(np.sum((pl == 1) & (labels == 1)))
        fp_r = int(np.sum((pl == 1) & (labels == 0)))
        fn_r = int(np.sum((pl == 0) & (labels == 1)))
        p_r = tp_r / (tp_r + fp_r) if (tp_r + fp_r) > 0 else 0.0
        r_r = tp_r / (tp_r + fn_r) if (tp_r + fn_r) > 0 else 0.0
        f1_r = (2 * p_r * r_r / (p_r + r_r)) if (p_r + r_r) > 0 else 0.0
        if f1_r > best_pw_f1:
            best_pw_f1 = f1_r
            best_pw_thr = float(thr)

    return {
        "best_adjusted_f1": float(best_f1),
        "best_adjusted_precision": float(best_precision),
        "best_adjusted_recall": float(best_recall),
        "best_threshold": float(best_thr),
        "best_threshold_quantile": best_quantile,
        "best_pointwise_f1": float(best_pw_f1),
    }


def _dilate_labels(labels: np.ndarray, buffer: int) -> np.ndarray:
    """Dilate binary labels by a buffer: label[i]=1 if any label[j]=1 for j in [i-buffer, i+buffer]."""
    if buffer == 0:
        return labels
    kernel = np.ones(2 * buffer + 1, dtype=float)
    dilated = (np.convolve(labels.astype(float), kernel, mode="same") > 0).astype(int)
    return dilated


def _rank_auc_roc(labels: np.ndarray, ranks: np.ndarray) -> float:
    """O(n) ROC-AUC from pre-computed ranks using the Mann-Whitney U statistic."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(ranks[labels == 1].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _rank_auc_pr(labels: np.ndarray, order: np.ndarray) -> float:
    """O(n) average-precision (area under precision-recall curve) from sorted order."""
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    sorted_labels = labels[order]
    tp_cumsum = np.cumsum(sorted_labels)
    precisions = tp_cumsum / np.arange(1, len(sorted_labels) + 1)
    return float(np.sum(precisions * sorted_labels) / n_pos)


def _longest_anomaly_run(labels: np.ndarray) -> int:
    """Length of the longest contiguous segment of 1s."""
    max_run = 0
    run = 0
    for v in labels:
        if v == 1:
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 0
    return max(1, max_run)


def compute_vus_roc(
    labels: np.ndarray,
    scores: np.ndarray,
    max_buffer: Optional[int] = None,
) -> float:
    """
    Compute VUS-ROC (Volume Under the Surface of ROC).

    Paparrizos et al., "Volume Under the Surface: A New Accuracy Evaluation
    Measure for Time-Series Anomaly Detection" (VLDB 2022).

    Fast implementation: scores are sorted once and ranks are reused for
    every buffer level.  Each AUC is computed via the Mann-Whitney U
    statistic in O(n) instead of O(n log n).

    Args:
        labels: Ground truth binary labels (1 = anomaly).
        scores: Continuous anomaly scores (higher = more anomalous).
        max_buffer: Maximum dilation buffer.  Defaults to the length of the
            longest contiguous anomaly segment in the ground truth.

    Returns:
        VUS-ROC value in [0, 1].
    """
    labels = np.asarray(labels, dtype=int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()

    if max_buffer is None:
        max_buffer = _longest_anomaly_run(labels)

    max_buffer = min(max_buffer, 200)

    # Sort scores once → reuse ranks for all buffer levels.
    from scipy.stats import rankdata
    ranks = rankdata(scores, method="average")

    max_eval = 50
    if max_buffer + 1 <= max_eval:
        buffer_values = np.arange(max_buffer + 1)
    else:
        buffer_values = np.unique(np.linspace(0, max_buffer, max_eval).astype(int))

    auc_values = []
    for t in buffer_values:
        dilated = _dilate_labels(labels, int(t))
        n_pos = dilated.sum()
        if n_pos == len(dilated):
            break
        if n_pos == 0:
            continue
        auc = _rank_auc_roc(dilated, ranks)
        if not np.isnan(auc):
            auc_values.append(auc)

    if not auc_values:
        return float("nan")
    return float(np.mean(auc_values))


def compute_vus_pr(
    labels: np.ndarray,
    scores: np.ndarray,
    max_buffer: Optional[int] = None,
) -> float:
    """
    Compute VUS-PR (Volume Under the Surface of Precision-Recall).

    Same multi-buffer approach as VUS-ROC but computes average-precision
    (area under the PR curve) at each buffer level.  More informative than
    VUS-ROC when the anomaly ratio is low.

    Args:
        labels: Ground truth binary labels (1 = anomaly).
        scores: Continuous anomaly scores (higher = more anomalous).
        max_buffer: Maximum dilation buffer.

    Returns:
        VUS-PR value in [0, 1].
    """
    labels = np.asarray(labels, dtype=int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()

    if max_buffer is None:
        max_buffer = _longest_anomaly_run(labels)

    max_buffer = min(max_buffer, 200)

    # Sort once: descending score order (highest score = most anomalous first).
    order = np.argsort(-scores)

    max_eval = 50
    if max_buffer + 1 <= max_eval:
        buffer_values = np.arange(max_buffer + 1)
    else:
        buffer_values = np.unique(np.linspace(0, max_buffer, max_eval).astype(int))

    ap_values = []
    for t in buffer_values:
        dilated = _dilate_labels(labels, int(t))
        n_pos = dilated.sum()
        if n_pos == len(dilated):
            break
        if n_pos == 0:
            continue
        ap = _rank_auc_pr(dilated, order)
        if not np.isnan(ap):
            ap_values.append(ap)

    if not ap_values:
        return float("nan")
    return float(np.mean(ap_values))


def compare_models(
    results: Dict[str, Dict[str, float]],
    baseline_name: str = "naive",
) -> pd.DataFrame:
    """
    Compare multiple models' performance.

    Args:
        results: Dictionary mapping model name to metrics dict
        baseline_name: Name of baseline model for computing improvement

    Returns:
        DataFrame with comparison
    """
    rows = []

    baseline_mse = results.get(baseline_name, {}).get("mse", None)

    for model_name, metrics in results.items():
        row = {"model": model_name}
        row.update(metrics)

        # Compute improvement over baseline
        if baseline_mse is not None and baseline_name != model_name:
            improvement = (baseline_mse - metrics.get("mse", 0)) / baseline_mse * 100
            row["improvement_pct"] = improvement

        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by MSE
    if "mse" in df.columns:
        df = df.sort_values("mse")

    return df


def statistical_significance_test(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    ground_truth: np.ndarray,
    test: str = "dm",
) -> Dict[str, float]:
    """
    Test statistical significance between two models.

    Args:
        predictions_a: Predictions from model A
        predictions_b: Predictions from model B
        ground_truth: True values
        test: Test type ('dm' for Diebold-Mariano)

    Returns:
        Dictionary with test statistic and p-value
    """
    from scipy import stats

    error_a = (predictions_a - ground_truth) ** 2
    error_b = (predictions_b - ground_truth) ** 2

    # Loss differential
    d = error_a.flatten() - error_b.flatten()

    if test == "dm":
        # Diebold-Mariano test
        n = len(d)
        d_mean = np.mean(d)
        d_var = np.var(d, ddof=1)

        # Newey-West variance adjustment (simplified)
        dm_stat = d_mean / np.sqrt(d_var / n)
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

        return {
            "dm_statistic": float(dm_stat),
            "p_value": float(p_value),
            "significant_05": p_value < 0.05,
            "significant_01": p_value < 0.01,
            "better_model": "A" if d_mean < 0 else "B",
        }

    else:
        # Paired t-test fallback
        t_stat, p_value = stats.ttest_rel(error_a.flatten(), error_b.flatten())

        return {
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "significant_05": p_value < 0.05,
            "better_model": "A" if t_stat < 0 else "B",
        }
