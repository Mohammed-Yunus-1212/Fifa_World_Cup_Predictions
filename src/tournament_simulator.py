from __future__ import annotations

import re

import pandas as pd

from src.data_preprocessing import load_2026_fixtures
from src.predict_match import MatchPredictor


def _is_placeholder(team: str) -> bool:
    text = str(team)
    return any(token in text for token in ["/", "Winner ", "Runner-up", "Winners ", "Losers "])


def _match_number_value(match_number: str) -> int:
    match = re.search(r"(\d+)", str(match_number))
    return int(match.group(1)) if match else 0


def _round_name(match_number: int) -> str:
    if 73 <= match_number <= 88:
        return "Round of 32"
    if 89 <= match_number <= 96:
        return "Round of 16"
    if 97 <= match_number <= 100:
        return "Quarter-finals"
    if 101 <= match_number <= 102:
        return "Semi-finals"
    if match_number == 103:
        return "Third-place"
    if match_number == 104:
        return "Final"
    return "Group Stage"


def _predict_knockout_match(predictor: MatchPredictor, team_a: str, team_b: str) -> dict:
    result = predictor.predict(team_a, team_b, neutral=True)
    winner = result["winner"]
    if winner == "Draw":
        winner = team_a if result["home_win_probability"] >= result["away_win_probability"] else team_b
    loser = team_b if winner == team_a else team_a
    return {
        **result,
        "winner": winner,
        "loser": loser,
    }


def simulate_group_stage(predictor: MatchPredictor | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictor = predictor or MatchPredictor()
    fixtures = load_2026_fixtures()
    group_fixtures = fixtures[fixtures["group"].astype(str).str.contains("Group", na=False)].copy()

    predictions = []
    table = {}

    for _, fixture in group_fixtures.iterrows():
        group = fixture["group"]
        home = fixture["home_team"]
        away = fixture["away_team"]

        for team in [home, away]:
            table.setdefault(
                (group, team),
                {"Group": group, "Team": team, "Played": 0, "Won": 0, "Drawn": 0, "Lost": 0, "GF": 0, "GA": 0, "GD": 0, "Points": 0},
            )

        if _is_placeholder(home) or _is_placeholder(away):
            predictions.append({**fixture.to_dict(), "predicted_winner": "Pending qualified team", "home_win_probability": None, "draw_probability": None, "away_win_probability": None})
            continue

        result = predictor.predict(home, away, neutral=True)
        home_goals = 1
        away_goals = 1
        if result["winner"] == home:
            home_goals, away_goals = 2, 1
        elif result["winner"] == away:
            home_goals, away_goals = 1, 2

        home_row = table[(group, home)]
        away_row = table[(group, away)]
        home_row["Played"] += 1
        away_row["Played"] += 1
        home_row["GF"] += home_goals
        home_row["GA"] += away_goals
        away_row["GF"] += away_goals
        away_row["GA"] += home_goals

        if home_goals > away_goals:
            home_row["Won"] += 1
            away_row["Lost"] += 1
            home_row["Points"] += 3
        elif home_goals < away_goals:
            away_row["Won"] += 1
            home_row["Lost"] += 1
            away_row["Points"] += 3
        else:
            home_row["Drawn"] += 1
            away_row["Drawn"] += 1
            home_row["Points"] += 1
            away_row["Points"] += 1

        home_row["GD"] = home_row["GF"] - home_row["GA"]
        away_row["GD"] = away_row["GF"] - away_row["GA"]
        predictions.append(
            {
                **fixture.to_dict(),
                "predicted_winner": result["winner"],
                "home_win_probability": result["home_win_probability"],
                "draw_probability": result["draw_probability"],
                "away_win_probability": result["away_win_probability"],
            }
        )

    predictions_df = pd.DataFrame(predictions)
    table_df = pd.DataFrame(table.values())
    if not table_df.empty:
        table_df = table_df.sort_values(["Group", "Points", "GD", "GF"], ascending=[True, False, False, False]).reset_index(drop=True)
        table_df["Predicted Position"] = table_df.groupby("Group").cumcount() + 1
    return predictions_df, table_df


def _group_position_lookup(table: pd.DataFrame) -> dict:
    lookup = {}
    for _, row in table.iterrows():
        group_letter = str(row["Group"]).replace("Group ", "").strip()
        position = int(row["Predicted Position"])
        lookup[(group_letter, position)] = row["Team"]
    return lookup


def _third_place_lookup(table: pd.DataFrame) -> tuple[dict, set]:
    third_rows = table[table["Predicted Position"] == 3].copy()
    third_rows = third_rows.sort_values(["Points", "GD", "GF"], ascending=[False, False, False])
    qualified = third_rows.head(8).copy()
    lookup = {
        str(row["Group"]).replace("Group ", "").strip(): row["Team"]
        for _, row in qualified.iterrows()
    }
    return lookup, set(lookup.keys())


def _resolve_group_seed(seed: str, position_lookup: dict, third_lookup: dict, available_thirds: set) -> str:
    text = " ".join(str(seed).split())
    lower = text.lower()

    group_match = re.search(r"group ([a-l])", lower)
    if group_match and "winner" in lower:
        return position_lookup[(group_match.group(1).upper(), 1)]
    if group_match and ("runner" in lower or "runners" in lower):
        return position_lookup[(group_match.group(1).upper(), 2)]

    third_match = re.search(r"group ([a-l](?:/[a-l])*) third place", lower)
    if third_match:
        candidate_groups = [group.upper() for group in third_match.group(1).split("/")]
        for group in candidate_groups:
            if group in third_lookup and group in available_thirds:
                available_thirds.remove(group)
                return third_lookup[group]
        for group in candidate_groups:
            if group in third_lookup:
                return third_lookup[group]

    return text


def _resolve_match_seed(seed: str, match_results: dict) -> str:
    text = " ".join(str(seed).split())
    match = re.search(r"(winner|runner-up) match (\d+)", text.lower())
    if not match:
        return text
    result = match_results.get(int(match.group(2)), {})
    return result.get("winner" if match.group(1) == "winner" else "loser", text)


def simulate_tournament(predictor: MatchPredictor | None = None) -> dict:
    predictor = predictor or MatchPredictor()
    group_predictions, group_table = simulate_group_stage(predictor)
    fixtures = load_2026_fixtures()
    knockout_fixtures = fixtures[~fixtures["group"].astype(str).str.contains("Group", na=False)].copy()
    knockout_fixtures["match_number_int"] = knockout_fixtures["match_number"].map(_match_number_value)
    knockout_fixtures = knockout_fixtures.sort_values("match_number_int")

    position_lookup = _group_position_lookup(group_table)
    third_lookup, available_thirds = _third_place_lookup(group_table)
    match_results = {}
    rows = []

    for _, fixture in knockout_fixtures.iterrows():
        match_number = int(fixture["match_number_int"])
        team_a_seed = fixture["home_team"]
        team_b_seed = fixture["away_team"]

        if "match" in str(team_a_seed).lower():
            team_a = _resolve_match_seed(team_a_seed, match_results)
        else:
            team_a = _resolve_group_seed(team_a_seed, position_lookup, third_lookup, available_thirds)

        if "match" in str(team_b_seed).lower():
            team_b = _resolve_match_seed(team_b_seed, match_results)
        else:
            team_b = _resolve_group_seed(team_b_seed, position_lookup, third_lookup, available_thirds)

        if team_a == team_b:
            winner = team_a
            loser = team_b
            home_probability = 0.5
            away_probability = 0.5
            draw_probability = 0.0
        else:
            result = _predict_knockout_match(predictor, team_a, team_b)
            winner = result["winner"]
            loser = result["loser"]
            home_probability = result["home_win_probability"]
            away_probability = result["away_win_probability"]
            draw_probability = result["draw_probability"]

        match_results[match_number] = {"winner": winner, "loser": loser}
        rows.append(
            {
                "round": _round_name(match_number),
                "date": fixture["date"],
                "match_number": fixture["match_number"],
                "team_a_seed": team_a_seed,
                "team_b_seed": team_b_seed,
                "team_a": team_a,
                "team_b": team_b,
                "predicted_winner": winner,
                "runner_up": loser,
                "team_a_win_probability": home_probability,
                "draw_probability": draw_probability,
                "team_b_win_probability": away_probability,
                "stadium": fixture["stadium"],
            }
        )

    knockout_predictions = pd.DataFrame(rows)
    final_row = knockout_predictions[knockout_predictions["match_number"] == "Match 104"]
    champion = final_row["predicted_winner"].iloc[0] if not final_row.empty else ""
    return {
        "group_predictions": group_predictions,
        "group_table": group_table,
        "knockout_predictions": knockout_predictions,
        "champion": champion,
    }
