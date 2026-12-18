from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


def saturation_model(p_in: np.ndarray, T0: float, delta_T: float, P_sat: float) -> np.ndarray:
    return p_in * (T0 + delta_T * (p_in / (p_in + P_sat)))


def fit_perovskite_curve(csv_path: Path) -> tuple[float, float, float]:
    """Ожидает CSV с двумя столбцами: P_in, P_out (без заголовка или с 1 строкой заголовка)."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    p_in = data[:, 0]
    p_out = data[:, 1]
    popt, _ = curve_fit(
        saturation_model,
        p_in,
        p_out,
        p0=[0.15, 0.75, float(np.median(p_in))],
        bounds=([0.0, 0.0, 1e-4], [2.0, 5.0, 1000.0]),
    )
    return float(popt[0]), float(popt[1]), float(popt[2])