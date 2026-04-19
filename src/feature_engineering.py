from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd


DEFAULT_RANK = 211
DEFAULT_POINTS = 1000.0


def build_world_cup_history(world_cup_matches: pd.DataFrame) -> pd.DataFrame:
    if world_cup_matches.empty:
        return pd.DataFrame(columns=["team", "wc_matches", "wc_wins", "wc_draws", "wc_losses", "wc_win_rate"])

    rows = []
    for _, match in world_cup_matches.iterrows():
        home_goals = match["home_score"]
        away_goals = match["away_score"]
        if home_goals > away_goals:
            home_result, away_result = "win", "loss"
        elif home_goals < away_goals:
            home_result, away_result = "loss", "win"
        else:
            home_result, away_result = "draw", "draw"
        rows.append({"team": match["home_team"], "result": home_result})
        rows.append({"team": match["away_team"], "result": away_result})

    history = pd.DataFrame(rows)
    summary = history.groupby("team")["result"].value_counts().unstack(fill_value=0).reset_index()
    for column in ["win", "draw", "loss"]:
        if column not in summary:
            summary[column] = 0
    summary = summary.rename(columns={"win": "wc_wins", "draw": "wc_draws", "loss": "wc_losses"})
    summary["wc_matches"] = summary[["wc_wins", "wc_draws", "wc_losses"]].sum(axis=1)
    summary["wc_win_rate"] = summary["wc_wins"] / summary["wc_matches"].replace(0, np.nan)
    return summary[["team", "wc_matches", "wc_wins", "wc_draws", "wc_losses", "wc_win_rate"]].fillna(0)


def _empty_team_state() -> dict:
    return {
        "played": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "goals_for": 0,
        "goals_against": 0,
        "recent": deque(maxlen=10),
    }


def _team_snapshot(state: dict) -> dict:
    played = max(state["played"], 1)
    recent = list(state["recent"])
    recent_points = sum(recent)
    recent_matches = max(len(recent), 1)
    return {
        "matches_played": state["played"],
        "win_rate": state["wins"] / played,
        "draw_rate": state["draws"] / played,
        "loss_rate": state["losses"] / played,
        "goals_for_avg": state["goals_for"] / played,
        "goals_against_avg": state["goals_against"] / played,
        "goal_diff_avg": (state["goals_for"] - state["goals_against"]) / played,
        "recent_points_per_match": recent_points / recent_matches,
    }


def _update_team_state(state: dict, goals_for: int, goals_against: int) -> None:
    state["played"] += 1
    state["goals_for"] += goals_for
    state["goals_against"] += goals_against
    if goals_for > goals_against:
        state["wins"] += 1
        state["recent"].append(3)
    elif goals_for < goals_against:
        state["losses"] += 1
        state["recent"].append(0)
    else:
        state["draws"] += 1
        state["recent"].append(1)


def build_match_features(
    matches: pd.DataFrame,
    rankings: pd.DataFrame,
    world_cup_history: pd.DataFrame,
    min_year: int = 1994,
) -> pd.DataFrame:
    ranking_map = rankings.set_index("team")[["rank", "points"]].to_dict("index") if not rankings.empty else {}
    wc_map = world_cup_history.set_index("team").to_dict("index") if not world_cup_history.empty else {}
    team_states = defaultdict(_empty_team_state)
    rows = []

    for _, match in matches.sort_values("date").iterrows():
        home = match["home_team"]
        away = match["away_team"]
        home_state = _team_snapshot(team_states[home])
        away_state = _team_snapshot(team_states[away])

        if match["date"].year >= min_year:
            rows.append(
                make_feature_row(
                    home,
                    away,
                    bool(match["neutral"]),
                    ranking_map,
                    wc_map,
                    home_state,
                    away_state,
                    result=match["result"],
                    match_date=match["date"],
                    tournament=match.get("tournament", ""),
                )
            )

        _update_team_state(team_states[home], int(match["home_score"]), int(match["away_score"]))
        _update_team_state(team_states[away], int(match["away_score"]), int(match["home_score"]))

    return pd.DataFrame(rows)


def make_feature_row(
    home_team: str,
    away_team: str,
    neutral: bool,
    ranking_map: dict,
    wc_map: dict,
    home_state: dict | None = None,
    away_state: dict | None = None,
    result: str | None = None,
    match_date=None,
    tournament: str = "",
) -> dict:
    home_state = home_state or {}
    away_state = away_state or {}
    home_rank = ranking_map.get(home_team, {})
    away_rank = ranking_map.get(away_team, {})
    home_wc = wc_map.get(home_team, {})
    away_wc = wc_map.get(away_team, {})

    row = {
        "date": match_date,
        "tournament": tournament,
        "home_team": home_team,
        "away_team": away_team,
        "neutral": int(neutral),
        "home_rank": home_rank.get("rank", DEFAULT_RANK),
        "away_rank": away_rank.get("rank", DEFAULT_RANK),
        "home_points": home_rank.get("points", DEFAULT_POINTS),
        "away_points": away_rank.get("points", DEFAULT_POINTS),
        "rank_diff": home_rank.get("rank", DEFAULT_RANK) - away_rank.get("rank", DEFAULT_RANK),
        "points_diff": home_rank.get("points", DEFAULT_POINTS) - away_rank.get("points", DEFAULT_POINTS),
        "home_wc_win_rate": home_wc.get("wc_win_rate", 0.0),
        "away_wc_win_rate": away_wc.get("wc_win_rate", 0.0),
        "wc_win_rate_diff": home_wc.get("wc_win_rate", 0.0) - away_wc.get("wc_win_rate", 0.0),
    }

    for prefix, state in [("home", home_state), ("away", away_state)]:
        for key in [
            "matches_played",
            "win_rate",
            "draw_rate",
            "loss_rate",
            "goals_for_avg",
            "goals_against_avg",
            "goal_diff_avg",
            "recent_points_per_match",
        ]:
            row[f"{prefix}_{key}"] = state.get(key, 0.0)

    for key in [
        "win_rate",
        "goals_for_avg",
        "goals_against_avg",
        "goal_diff_avg",
        "recent_points_per_match",
    ]:
        row[f"{key}_diff"] = row[f"home_{key}"] - row[f"away_{key}"]

    if result is not None:
        row["result"] = result
    return row


FEATURE_COLUMNS = [
    "neutral",
    "home_rank",
    "away_rank",
    "home_points",
    "away_points",
    "rank_diff",
    "points_diff",
    "home_wc_win_rate",
    "away_wc_win_rate",
    "wc_win_rate_diff",
    "home_matches_played",
    "away_matches_played",
    "home_win_rate",
    "away_win_rate",
    "home_draw_rate",
    "away_draw_rate",
    "home_loss_rate",
    "away_loss_rate",
    "home_goals_for_avg",
    "away_goals_for_avg",
    "home_goals_against_avg",
    "away_goals_against_avg",
    "home_goal_diff_avg",
    "away_goal_diff_avg",
    "home_recent_points_per_match",
    "away_recent_points_per_match",
    "win_rate_diff",
    "goals_for_avg_diff",
    "goals_against_avg_diff",
    "goal_diff_avg_diff",
    "recent_points_per_match_diff",
]
