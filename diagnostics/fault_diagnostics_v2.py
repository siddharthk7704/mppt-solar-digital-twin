"""
Baseline-calibrated residual detector for the PV Digital Twin example.

Channel mapping:
  vpv_residual -> input-capacitor signature (Cin)
  il_residual  -> inductor signature (L)
  vout_residual-> output-capacitor signature (Cout)

The detector supports simultaneous faults, consecutive-window confirmation,
and explicit clearing. Thresholds must be calibrated using healthy data from
the same operating envelope. This module is independently testable and is
not silently substituted into the legacy converter script.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Iterable
import math, statistics

@dataclass
class ChannelThreshold:
    baseline_median: float
    robust_sigma: float
    threshold: float
    clear_threshold: float

class BaselineCalibratedFaultDetector:
    def __init__(self, persistence_windows=3, clear_windows=5,
                 sigma_multiplier=6.0,
                 minimum_excess=None):
        self.persistence_windows = int(persistence_windows)
        self.clear_windows = int(clear_windows)
        self.sigma_multiplier = float(sigma_multiplier)
        self.minimum_excess = minimum_excess or {
            "Cin_fault": 5e-4,
            "L_degradation": 2e-2,
            "Cout_fault": 2e-3,
        }
        self.channel_map = {
            "Cin_fault": "vpv",
            "L_degradation": "il",
            "Cout_fault": "vout",
        }
        self.thresholds: dict[str, ChannelThreshold] = {}
        self._above = {k: 0 for k in self.channel_map}
        self._below = {k: 0 for k in self.channel_map}
        self.active_faults: set[str] = set()

    @staticmethod
    def _median_mad(values):
        med = statistics.median(values)
        mad = statistics.median(abs(x-med) for x in values)
        robust_sigma = 1.4826 * mad
        return med, robust_sigma

    def calibrate(self, healthy_windows: Iterable[dict[str, float]]):
        rows = list(healthy_windows)
        if len(rows) < 30:
            raise ValueError("At least 30 healthy windows are required for calibration.")
        for fault, channel in self.channel_map.items():
            vals = [abs(float(r[channel])) for r in rows]
            med, sigma = self._median_mad(vals)
            excess = self.minimum_excess[fault]
            # Detect departures in either direction from the healthy residual
            # envelope; some component changes reduce a residual magnitude.
            threshold = max(self.sigma_multiplier*sigma, excess)
            self.thresholds[fault] = ChannelThreshold(
                baseline_median=med,
                robust_sigma=sigma,
                threshold=threshold,
                clear_threshold=0.5*threshold
            )
        return self.thresholds

    def update(self, residuals: dict[str, float], timestamp_s: float):
        if not self.thresholds:
            raise RuntimeError("Call calibrate() with healthy baseline windows before update().")
        newly_active, cleared = [], []
        magnitudes = {
            "vpv": abs(float(residuals["vpv"])),
            "il": abs(float(residuals["il"])),
            "vout": abs(float(residuals["vout"])),
        }
        for fault, channel in self.channel_map.items():
            th = self.thresholds[fault]
            deviation = abs(magnitudes[channel] - th.baseline_median)
            if deviation > th.threshold:
                self._above[fault] += 1
                self._below[fault] = 0
                if self._above[fault] >= self.persistence_windows and fault not in self.active_faults:
                    self.active_faults.add(fault)
                    newly_active.append(fault)
            elif deviation < th.clear_threshold:
                self._below[fault] += 1
                self._above[fault] = 0
                if self._below[fault] >= self.clear_windows and fault in self.active_faults:
                    self.active_faults.remove(fault)
                    cleared.append(fault)
            else:
                self._above[fault] = 0
                self._below[fault] = 0
        return {
            "timestamp_s": float(timestamp_s),
            "active_faults": sorted(self.active_faults),
            "newly_active": newly_active,
            "cleared": cleared,
            "severity": {
                f: min(1.0, max(0.0, abs(magnitudes[self.channel_map[f]] -
                       self.thresholds[f].baseline_median) /
                       self.thresholds[f].threshold - 1.0))
                for f in self.active_faults
            }
        }
