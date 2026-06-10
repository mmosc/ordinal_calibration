"""Divergence metrics comparing target and recommendation bucket distributions."""
import numpy as np
from scipy.spatial.distance import jensenshannon


def kl_divergence(p, q, epsilon=1e-10):
    p = np.array(p) + epsilon
    q = np.array(q) + epsilon
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(p * np.log(p / q))


def js_divergence(p, q, epsilon=1e-10):
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    if p.sum() == 0 and q.sum() == 0:
        return 0.0
    if p.sum() > 0:
        p = p / p.sum()
    else:
        p = np.ones_like(p) / len(p)
    if q.sum() > 0:
        q = q / q.sum()
    else:
        q = np.ones_like(q) / len(q)
    p = (p + epsilon) / (p + epsilon).sum()
    q = (q + epsilon) / (q + epsilon).sum()
    js_value = jensenshannon(p, q) ** 2
    if np.isnan(js_value) or np.isinf(js_value):
        return 1.0
    return js_value


def cumulative_js_divergence(p, q, epsilon=1e-10):
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    if p.sum() == 0 and q.sum() == 0:
        return 0.0
    if p.sum() > 0:
        p = p / p.sum()
    else:
        p = np.ones_like(p) / len(p)
    if q.sum() > 0:
        q = q / q.sum()
    else:
        q = np.ones_like(q) / len(q)
    p_cdf_norm = (np.cumsum(p) + epsilon)
    q_cdf_norm = (np.cumsum(q) + epsilon)
    p_cdf_norm = p_cdf_norm / p_cdf_norm.sum()
    q_cdf_norm = q_cdf_norm / q_cdf_norm.sum()
    m_cdf = 0.5 * (p_cdf_norm + q_cdf_norm) + epsilon
    js_cum = 0.5 * (
        np.sum(p_cdf_norm * np.log(p_cdf_norm / m_cdf))
        + np.sum(q_cdf_norm * np.log(q_cdf_norm / m_cdf))
    )
    if np.isnan(js_cum) or np.isinf(js_cum):
        return 1.0
    return js_cum


def hellinger_distance(p, q):
    p = np.array(p) / np.array(p).sum()
    q = np.array(q) / np.array(q).sum()
    return np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))


def earth_movers_distance(p, q):
    p = np.array(p) / np.array(p).sum()
    q = np.array(q) / np.array(q).sum()
    return np.sum(np.abs(np.cumsum(p) - np.cumsum(q))) / len(p)


def ordinal_calibration_error(p, q, target_mode_idx=None):
    p = np.array(p) / np.array(p).sum()
    q = np.array(q) / np.array(q).sum()
    if target_mode_idx is None:
        target_mode_idx = np.argmax(p)
    distances = np.abs(np.arange(len(p)) - target_mode_idx)
    return np.sum((distances + 1) * np.abs(p - q))


METRICS = {
    "kl": kl_divergence,
    "js": js_divergence,
    "hellinger": hellinger_distance,
    "w1": earth_movers_distance,
    "mw_l1": ordinal_calibration_error,
    "cumulative_js": cumulative_js_divergence,
}

ORDER_INSENSITIVE = ["kl", "js", "hellinger"]
ORDER_SENSITIVE = ["w1", "mw_l1", "cumulative_js"]
