# FIFA World Cup 2026 Prediction Model

An end-to-end data analyst and machine learning project that predicts FIFA World Cup 2026 match outcomes, simulates the tournament, and displays the results in a Streamlit dashboard.

## Project Overview

This project uses historical international football results, FIFA rankings, World Cup history, and 2026 fixture data to predict:

- Match winners and probabilities
- Group-stage results
- Group standings
- Round of 32 winners
- Round of 16 winners
- Quarter-final winners
- Semi-final winners
- Final winner
- Overall predicted champion

The dashboard is built with Streamlit so users can interactively compare teams and view the predicted tournament path.

## Current Prediction

Based on the current uploaded datasets and Version 1 model:

```text
Predicted Champion: England
Predicted Final: Spain vs England
```

These predictions may change when the data or model is updated.

## Features

- Interactive match predictor
- Team A vs Team B win probability
- Draw probability for normal-time match prediction
- Group-stage fixture prediction
- Separate group standings boxes for all 12 groups
- Knockout-stage simulation
- FIFA rankings overview
- Model performance summary
- Re-train model directly from the Streamlit sidebar

## Dataset Files

Raw datasets are stored in:

```text
data/raw/
```

Expected files:

```text
FIFA_Full_Rankings.csv
FIFA_World_Cup_2026_Standings.csv
international_matches.csv
player_stats.csv
world_cup_2026_fixtures.csv
world_cup_matches.csv
```

The main model currently uses:

- `international_matches.csv`
- `FIFA_Full_Rankings.csv`
- `world_cup_matches.csv`
- `world_cup_2026_fixtures.csv`

The `player_stats.csv` file is included for future improvement. It currently contains club-level player statistics, so it needs a reliable player-to-national-team mapping before it can safely be used for country-level prediction.

## Project Structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
├── models/
│   └── world_cup_model.pkl
├── notebooks/
└── src/
    ├── __init__.py
    ├── data_preprocessing.py
    ├── feature_engineering.py
    ├── predict_match.py
    ├── simple_model.py
    ├── tournament_simulator.py
    └── train_model.py
```

## Methodology

### 1. Data Preprocessing

The project loads and cleans international match results, FIFA ranking data, historical World Cup matches, and 2026 fixtures.

Main cleaning steps:

- Parse match dates
- Standardize team names
- Convert scores, rankings, and points to numeric values
- Create match result labels
- Split 2026 fixtures into home and away teams

### 2. Feature Engineering

The model builds team-level and match-level features such as:

- FIFA rank
- FIFA points
- Rank difference
- Points difference
- Historical win rate
- Recent points per match
- Average goals scored
- Average goals conceded
- Average goal difference
- World Cup win rate
- Neutral venue indicator

### 3. Model

Version 1 uses a lightweight weighted probability model implemented in Python. This was chosen because the current Python environment supports pandas and numpy, while scikit-learn was not available during initial setup.

The model predicts three possible normal-time results:

```text
home_win
draw
away_win
```

For knockout rounds, draws are resolved by choosing the team with the higher win probability.

### 4. Tournament Simulation

The simulator:

1. Predicts all group-stage matches.
2. Creates group tables using points, goal difference, and goals scored.
3. Selects group winners, runners-up, and best third-place teams.
4. Resolves knockout fixture placeholders.
5. Predicts Round of 32 through Final.
6. Returns the predicted champion.

## Model Performance

Latest model result:

```text
Accuracy: 56.75%
Log loss: 1.0674
```

The metrics are saved in:

```text
data/processed/model_metrics.txt
```

## How To Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train or refresh the model:

```bash
python -m src.train_model
```

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Streamlit Pages

### Home

Shows project summary, loaded fixtures, and basic dataset counts.

### Match Predictor

Allows users to select any two teams and view:

- Predicted winner
- Team A win probability
- Draw probability
- Team B win probability
- Ranking and form signals

### 2026 Simulation

Shows:

- Group fixture predictions
- Separate standings boxes for each group
- Round of 32 predictions
- Round of 16 predictions
- Quarter-final predictions
- Semi-final predictions
- Third-place match prediction
- Final prediction
- Predicted champion

### Rankings

Displays FIFA ranking data and top-ranked teams.

### Model Performance

Displays saved model metrics and a preview of the training dataset.

## Technologies Used

- Python
- pandas
- numpy
- Streamlit
- matplotlib
- seaborn

## Future Improvements

- Add Elo ratings
- Add player-to-national-team mapping
- Create squad strength features
- Add continental tournament features such as Euros, Copa America, AFCON, Asian Cup, and Gold Cup
- Upgrade to Random Forest, XGBoost, or LightGBM
- Add Monte Carlo simulations
- Improve probability calibration
- Add SHAP or feature-importance explanation
- Improve knockout bracket visualization

## Author

Mohammed Yunus
