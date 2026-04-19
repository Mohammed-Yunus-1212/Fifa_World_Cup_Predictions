from __future__ import annotations

import numpy as np
import pandas as pd


class WeightedFootballModel:
    """Small probability model that works without external ML libraries."""

    classes_ = np.array(["away_win", "draw", "home_win"])

    def __init__(self) -> None:
        self.home_advantage = 0.12

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "WeightedFootballModel":
        home_win_rate = (y == "home_win").mean()
        away_win_rate = (y == "away_win").mean()
        self.home_advantage = float(np.clip(home_win_rate - away_win_rate, -0.2, 0.2))
        return self

    def _score(self, x: pd.DataFrame) -> pd.Series:
        return (
            (-0.018 * x["rank_diff"])
            + (0.004 * x["points_diff"])
            + (1.35 * x["recent_points_per_match_diff"])
            + (1.15 * x["goal_diff_avg_diff"])
            + (0.90 * x["win_rate_diff"])
            + (0.75 * x["wc_win_rate_diff"])
            + self.home_advantage
            - (0.06 * x["neutral"])
        )

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        score = self._score(x)
        home = 1 / (1 + np.exp(-score))
        away = 1 - home
        draw = np.clip(0.30 - 0.10 * np.abs(score), 0.08, 0.32)
        home = home * (1 - draw)
        away = away * (1 - draw)
        return np.column_stack([away, draw, home])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(x)
        return self.classes_[np.argmax(probabilities, axis=1)]
