import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

df = pd.read_csv("C:\\Users\\HP\\Downloads\\data.csv.zip")

# Keep only matches reasonably progressed (overs >= 5) for stable predictions
df = df[df['overs'] >= 5.0].copy()

# Consolidate team name changes over the years
team_map = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Pune Warriors': 'Rising Pune Supergiant',
    'Rising Pune Supergiants': 'Rising Pune Supergiant',
    'Kochi Tuskers Kerala': 'Kochi Tuskers Kerala',
    'Gujarat Lions': 'Gujarat Lions'
}
df['batting_team'] = df['batting_team'].replace(team_map)
df['bowling_team'] = df['bowling_team'].replace(team_map)

# Keep only consistent/current-ish teams with enough data
consistent_teams = ['Chennai Super Kings', 'Delhi Capitals', 'Kings XI Punjab',
                     'Kolkata Knight Riders', 'Mumbai Indians', 'Rajasthan Royals',
                     'Royal Challengers Bangalore', 'Sunrisers Hyderabad']
df = df[df['batting_team'].isin(consistent_teams) & df['bowling_team'].isin(consistent_teams)]

features = ['batting_team', 'bowling_team', 'venue', 'runs', 'wickets', 'overs',
            'runs_last_5', 'wickets_last_5']
target = 'total'

X = df[features]
y = df[target]

categorical = ['batting_team', 'bowling_team', 'venue']
numeric = ['runs', 'wickets', 'overs', 'runs_last_5', 'wickets_last_5']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
], remainder='passthrough')

model = Pipeline([
    ('prep', preprocessor),
    ('reg', RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"MAE: {mae:.2f} runs")
print(f"R2 score: {r2:.3f}")

joblib.dump(model, 'ipl_score_model.pkl')
print("Model saved.")

# Quick sample predictions
sample = X_test.iloc[:5].copy()
sample['actual'] = y_test.iloc[:5].values
sample['predicted'] = np.round(preds[:5])
print(sample[['batting_team','bowling_team','overs','runs','wickets','actual','predicted']])

import joblib
import pandas as pd

model = joblib.load('ipl_score_model.pkl')

def predict_score(batting_team, bowling_team, venue, current_runs, current_wickets,
                   overs_completed, runs_last_5, wickets_last_5):
    row = pd.DataFrame([{
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'venue': venue,
        'runs': current_runs,
        'wickets': current_wickets,
        'overs': overs_completed,
        'runs_last_5': runs_last_5,
        'wickets_last_5': wickets_last_5
    }])
    pred = model.predict(row)[0]
    return round(pred)

if __name__ == "__main__":
    # Example: CSK batting, 10 overs done, 78/2, scored 42 in last 5 overs
    score = predict_score(
        batting_team="Chennai Super Kings",
        bowling_team="Mumbai Indians",
        venue="Wankhede Stadium",
        current_runs=78,
        current_wickets=2,
        overs_completed=10.0,
        runs_last_5=42,
        wickets_last_5=1
    )
    print(f"Predicted final total: {score} runs")
