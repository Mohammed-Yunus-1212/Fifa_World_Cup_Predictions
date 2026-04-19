from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def load_international_matches() -> pd.DataFrame:
    matches = _read_csv(RAW_DIR / "international_matches.csv")
    matches = matches.rename(
        columns={
            "home_team": "home_team",
            "away_team": "away_team",
            "home_score": "home_score",
            "away_score": "away_score",
        }
    )
    matches["date"] = pd.to_datetime(matches["date"], format="mixed", errors="coerce")
    matches["home_score"] = pd.to_numeric(matches["home_score"], errors="coerce")
    matches["away_score"] = pd.to_numeric(matches["away_score"], errors="coerce")
    matches["neutral"] = matches["neutral"].astype(str).str.upper().eq("TRUE")
    matches = matches.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    matches["home_team"] = matches["home_team"].astype(str).str.strip()
    matches["away_team"] = matches["away_team"].astype(str).str.strip()
    matches["goal_diff"] = matches["home_score"] - matches["away_score"]
    matches["result"] = matches["goal_diff"].map(lambda value: "home_win" if value > 0 else "away_win" if value < 0 else "draw")
    return matches.sort_values("date").reset_index(drop=True)


def load_rankings() -> pd.DataFrame:
    rankings = _read_csv(RAW_DIR / "FIFA_Full_Rankings.csv")
    rankings = rankings.rename(
        columns={
            "Rank": "rank",
            "Team": "team",
            "Points": "points",
            "Previous Rank": "previous_rank",
            "Change": "rank_change",
            "Confederation": "confederation",
            "Last Updated": "last_updated",
        }
    )
    rankings["team"] = rankings["team"].astype(str).str.strip()
    for column in ["rank", "points", "previous_rank", "rank_change"]:
        rankings[column] = pd.to_numeric(rankings[column], errors="coerce")
    rankings["last_updated"] = pd.to_datetime(rankings["last_updated"], format="mixed", dayfirst=True, errors="coerce")
    return rankings.dropna(subset=["team"]).drop_duplicates("team", keep="first")


def load_world_cup_matches() -> pd.DataFrame:
    path = RAW_DIR / "world_cup_matches.csv"
    if not path.exists():
        return pd.DataFrame()
    matches = pd.read_csv(path)
    matches = matches.rename(columns={"home_goals": "home_score", "away_goals": "away_score"})
    for column in ["home_score", "away_score", "year"]:
        matches[column] = pd.to_numeric(matches[column], errors="coerce")
    matches["home_team"] = matches["home_team"].astype(str).str.strip()
    matches["away_team"] = matches["away_team"].astype(str).str.strip()
    matches = matches.dropna(subset=["home_team", "away_team", "home_score", "away_score"])
    return matches


def load_2026_fixtures() -> pd.DataFrame:
    fixtures = _read_csv(RAW_DIR / "world_cup_2026_fixtures.csv")
    fixtures["date_dt"] = pd.to_datetime(fixtures["date_dt"], format="mixed", dayfirst=True, errors="coerce")
    teams = fixtures["teams"].astype(str).str.split(" v ", n=1, expand=True)
    fixtures["home_team"] = teams[0].str.strip()
    fixtures["away_team"] = teams[1].str.strip()
    fixtures["stage"] = fixtures["group"].where(fixtures["group"].astype(str).str.contains("Group", na=False), "Knockout")
    return fixtures


def load_2026_standings() -> pd.DataFrame:
    path = RAW_DIR / "FIFA_World_Cup_2026_Standings.csv"
    if not path.exists():
        return pd.DataFrame()
    standings = pd.read_csv(path)
    standings["Team"] = standings["Team"].astype(str).str.strip()
    return standings


def save_processed(df: pd.DataFrame, filename: str) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / filename
    df.to_csv(path, index=False)
    return path
