# src/train_poisson.py
import pandas as pd, numpy as np, pickle, pathlib
from patsy import dmatrices
import statsmodels.api as sm

DATA = pathlib.Path("data/processed/matches.csv")
ARTIFACTS = pathlib.Path("data/processed")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

def make_long(df: pd.DataFrame) -> pd.DataFrame:
    home = df[["home","away","hg"]].rename(columns={"hg":"goals"})
    home["team"], home["opponent"], home["is_home"] = home["home"], home["away"], 1
    home = home[["team","opponent","is_home","goals"]]

    away = df[["home","away","ag"]].rename(columns={"ag":"goals"})
    away["team"], away["opponent"], away["is_home"] = away["away"], away["home"], 0
    away = away[["team","opponent","is_home","goals"]]

    return pd.concat([home, away], ignore_index=True)

if __name__ == "__main__":
    matches = pd.read_csv(DATA, parse_dates=["Date"])
    long = make_long(matches)

    # GLM Poisson: goals ~ is_home + attack(team) + defence(opponent)
    y, X = dmatrices("goals ~ is_home + C(team) + C(opponent)", long, return_type="dataframe")
    model = sm.GLM(y, X, family=sm.families.Poisson()).fit()

    # Save ONLY the params and the column names (no patsy objects)
    params = model.params  # pandas Series indexed by X.columns
    artifact = {
        "columns": list(X.columns),
        "params": params.to_dict()  # plain dict for robust pickling
    }
    with open(ARTIFACTS / "poisson_model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    print(model.summary().as_text().splitlines()[:15])
    print("saved", ARTIFACTS / "poisson_model.pkl")
