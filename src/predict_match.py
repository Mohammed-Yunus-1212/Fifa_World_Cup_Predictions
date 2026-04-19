from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from src.data_preprocessing import PROJECT_ROOT
from src.feature_engineering import FEATURE_COLUMNS, make_feature_row


MODEL_PATH = PROJECT_ROOT / "models" / "world_cup_model.pkl"


class MatchPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError("Model not found. Run `python -m src.train_model` first.")
        with model_path.open("rb") as file:
            bundle = pickle.load(file)
        self.pipeline = bundle["pipeline"]
        self.feature_columns = bundle["feature_columns"]
        self.rankings = bundle["rankings"]
        self.world_cup_history = bundle["world_cup_history"]
        self.training_dataset = bundle["training_dataset"]
        self.ranking_map = self.rankings.set_index("team")[["rank", "points"]].to_dict("index")
        self.wc_map = self.world_cup_history.set_index("team").to_dict("index")
        self.team_state_map = self._latest_team_states()

    def _latest_team_states(self) -> dict:
        teams = sorted(set(self.training_dataset["home_team"]).union(set(self.training_dataset["away_team"])))
        states = {}
        for team in teams:
            home_rows = self.training_dataset[self.training_dataset["home_team"] == team].tail(1)
            away_rows = self.training_dataset[self.training_dataset["away_team"] == team].tail(1)
            latest = pd.concat([home_rows, away_rows]).sort_values("date").tail(1)
            if latest.empty:
                continue
            row = latest.iloc[0]
            if row["home_team"] == team:
                prefix = "home"
            else:
                prefix = "away"
            states[team] = {
                "matches_played": row[f"{prefix}_matches_played"],
                "win_rate": row[f"{prefix}_win_rate"],
                "draw_rate": row[f"{prefix}_draw_rate"],
                "loss_rate": row[f"{prefix}_loss_rate"],
                "goals_for_avg": row[f"{prefix}_goals_for_avg"],
                "goals_against_avg": row[f"{prefix}_goals_against_avg"],
                "goal_diff_avg": row[f"{prefix}_goal_diff_avg"],
                "recent_points_per_match": row[f"{prefix}_recent_points_per_match"],
            }
        return states

    def teams(self) -> list[str]:
        ranked = set(self.rankings["team"].dropna().astype(str))
        historical = set(self.team_state_map.keys())
        return sorted(ranked.union(historical))

    def predict(self, home_team: str, away_team: str, neutral: bool = True) -> dict:
        row = make_feature_row(
            home_team=home_team,
            away_team=away_team,
            neutral=neutral,
            ranking_map=self.ranking_map,
            wc_map=self.wc_map,
            home_state=self.team_state_map.get(home_team, {}),
            away_state=self.team_state_map.get(away_team, {}),
        )
        frame = pd.DataFrame([row])[FEATURE_COLUMNS]
        probabilities = self.pipeline.predict_proba(frame)[0]
        class_probabilities = dict(zip(self.pipeline.classes_, probabilities))
        predicted_class = self.pipeline.predict(frame)[0]

        home_prob = class_probabilities.get("home_win", 0.0)
        away_prob = class_probabilities.get("away_win", 0.0)
        draw_prob = class_probabilities.get("draw", 0.0)
        winner = home_team if predicted_class == "home_win" else away_team if predicted_class == "away_win" else "Draw"

        return {
            "home_team": home_team,
            "away_team": away_team,
            "winner": winner,
            "predicted_result": predicted_class,
            "home_win_probability": home_prob,
            "draw_probability": draw_prob,
            "away_win_probability": away_prob,
            "home_rank": row["home_rank"],
            "away_rank": row["away_rank"],
            "rank_diff": row["rank_diff"],
            "points_diff": row["points_diff"],
            "recent_form_diff": row["recent_points_per_match_diff"],
            "goal_diff_strength": row["goal_diff_avg_diff"],
        }

    def knockout_winner(self, team_a: str, team_b: str) -> str:
        prediction = self.predict(team_a, team_b, neutral=True)
        if prediction["winner"] != "Draw":
            return prediction["winner"]
        return team_a if prediction["home_win_probability"] >= prediction["away_win_probability"] else team_b
