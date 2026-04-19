from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_preprocessing import PROJECT_ROOT, load_2026_fixtures, load_rankings
from src.predict_match import MODEL_PATH, MatchPredictor
from src.tournament_simulator import simulate_tournament
from src.train_model import train


st.set_page_config(page_title="FIFA World Cup 2026 Predictor", layout="wide")


@st.cache_resource
def get_predictor() -> MatchPredictor:
    return MatchPredictor()


@st.cache_data
def get_rankings() -> pd.DataFrame:
    return load_rankings()


st.title("FIFA World Cup 2026 Predictor")
st.caption("Match predictions using historical international results, FIFA rankings, and World Cup history.")


def _percent_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = df.copy()
    for column in columns:
        if column in output:
            output[column] = output[column].map(lambda value: f"{value:.1%}" if pd.notna(value) else "")
    return output

with st.sidebar:
    st.header("Project")
    page = st.radio(
        "Choose a page",
        ["Home", "2026 Simulation", "Rankings", "Model Performance"],
    )
    st.divider()
    if st.button("Train / Refresh Model"):
        with st.spinner("Training model..."):
            metrics = train()
        st.success(f"Model trained. Accuracy: {metrics['accuracy']:.2%}")
        st.cache_resource.clear()

if not MODEL_PATH.exists():
    st.warning("No trained model found. Click **Train / Refresh Model** in the sidebar first.")
    st.stop()

predictor = get_predictor()

if page == "Home":
    fixtures = load_2026_fixtures()
    known_group_games = fixtures[
        fixtures["group"].astype(str).str.contains("Group", na=False)
        & ~fixtures["home_team"].astype(str).str.contains("/", regex=False)
        & ~fixtures["away_team"].astype(str).str.contains("/", regex=False)
    ]

    col1, col2, col3 = st.columns(3)
    col1.metric("Teams in model", len(predictor.teams()))
    col2.metric("2026 fixtures loaded", len(fixtures))
    col3.metric("Known group games", len(known_group_games))

    st.subheader("What this version predicts")
    st.write(
        "Use the match predictor for any two national teams, or run a group-stage simulation for fixtures where both teams are already known."
    )

    if not known_group_games.empty:
        st.subheader("Upcoming known group fixtures")
        st.dataframe(known_group_games[["date", "match_number", "group", "home_team", "away_team", "stadium"]], use_container_width=True)

elif page == "2026 Simulation":
    st.subheader("Full Tournament Simulation")
    simulation = simulate_tournament(predictor)
    predictions = simulation["group_predictions"]
    table = simulation["group_table"]
    knockouts = simulation["knockout_predictions"]
    champion = simulation["champion"]

    if champion:
        st.metric("Predicted Champion", champion)

    with st.expander("Group fixture predictions", expanded=False):
        st.dataframe(
            _percent_columns(
                predictions[
                    [
                        "date",
                        "match_number",
                        "group",
                        "home_team",
                        "away_team",
                        "predicted_winner",
                        "home_win_probability",
                        "draw_probability",
                        "away_win_probability",
                    ]
                ],
                ["home_win_probability", "draw_probability", "away_win_probability"],
            ),
            use_container_width=True,
        )

    st.subheader("Predicted Group Standings")
    group_names = sorted(table["Group"].unique())
    for start in range(0, len(group_names), 3):
        columns = st.columns(3)
        for column, group_name in zip(columns, group_names[start : start + 3]):
            group_table = table[table["Group"] == group_name][
                ["Predicted Position", "Team", "Played", "Won", "Drawn", "Lost", "GF", "GA", "GD", "Points"]
            ]
            with column.container(border=True):
                st.markdown(f"**{group_name}**")
                st.dataframe(group_table, hide_index=True, use_container_width=True)

    st.subheader("Knockout Predictions")
    round_order = ["Round of 32", "Round of 16", "Quarter-finals", "Semi-finals", "Third-place", "Final"]
    for round_name in round_order:
        round_df = knockouts[knockouts["round"] == round_name]
        if round_df.empty:
            continue
        with st.container(border=True):
            st.markdown(f"**{round_name}**")
            display_df = round_df[
            [
                "date",
                "match_number",
                "team_a",
                "team_b",
                "predicted_winner",
                "team_a_win_probability",
                "draw_probability",
                "team_b_win_probability",
                "stadium",
            ]
            ]
            st.dataframe(
                _percent_columns(display_df, ["team_a_win_probability", "draw_probability", "team_b_win_probability"]),
                hide_index=True,
                use_container_width=True,
            )

elif page == "Rankings":
    st.subheader("FIFA Ranking Data")
    rankings = get_rankings()
    st.dataframe(rankings.sort_values("rank"), use_container_width=True)
    top = rankings.sort_values("rank").head(20)
    st.bar_chart(top.set_index("team")["points"])

elif page == "Model Performance":
    st.subheader("Model Performance")
    metrics_path = PROJECT_ROOT / "data" / "processed" / "model_metrics.txt"
    dataset_path = PROJECT_ROOT / "data" / "processed" / "final_model_dataset.csv"

    if metrics_path.exists():
        st.text(metrics_path.read_text(encoding="utf-8"))
    else:
        st.info("Metrics file not found. Train the model from the sidebar.")

    if dataset_path.exists():
        dataset = pd.read_csv(dataset_path)
        st.subheader("Training Dataset Preview")
        st.dataframe(dataset.head(100), use_container_width=True)
