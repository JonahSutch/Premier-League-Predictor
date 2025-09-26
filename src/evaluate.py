# src/evaluate.py
import pathlib, math
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from patsy import dmatrices
import statsmodels.api as sm

DATA = pathlib.Path("data/processed/matches.csv")
OUT  = pathlib.Path("data/processed/eval_windows.csv")

# ---------- helpers (mirror predict.py approach) ----------
def _make_long(df: pd.DataFrame) -> pd.DataFrame:
    home = df[["home","away","hg"]].rename(columns={"hg":"goals"})
    home["team"], home["opponent"], home["is_home"] = home["home"], home["away"], 1
    home = home[["team","opponent","is_home","goals"]]
    away = df[["home","away","ag"]].rename(columns={"ag":"goals"})
    away["team"], away["opponent"], away["is_home"] = away["away"], away["home"], 0
    away = away[["team","opponent","is_home","goals"]]
    return pd.concat([home, away], ignore_index=True)

def _fit_poisson(train_matches: pd.DataFrame):
    long = _make_long(train_matches)
    y, X = dmatrices("goals ~ is_home + C(team) + C(opponent)", long, return_type="dataframe")
    model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
    artifact = {"columns": list(X.columns), "params": model.params.to_dict()}
    return artifact

def _row_for(columns, *, team, opponent, is_home):
    row = pd.Series(0.0, index=columns, dtype=float)
    if "Intercept" in row.index: row["Intercept"] = 1.0
    if "is_home" in row.index:   row["is_home"]   = float(is_home)
    tcol = f"C(team)[T.{team}]"
    ocol = f"C(opponent)[T.{opponent}]"
    if tcol in row.index: row[tcol] = 1.0
    if ocol in row.index: row[ocol] = 1.0
    return row

def _expected_goals(artifact, *, team, opponent, is_home):
    params = pd.Series(artifact["params"], dtype=float)
    row = _row_for(artifact["columns"], team=team, opponent=opponent, is_home=is_home)
    row = row.reindex(index=params.index).fillna(0.0)
    return float(np.exp(np.dot(row.values, params.values)))

def _poisson_prob(mu, k):  # scalar
    return float(np.exp(-mu) * (mu**k) / math.factorial(k))

def _triplet_from_lams(lh, la, max_g=10):
    ph = np.array([_poisson_prob(lh, i) for i in range(max_g+1)])
    pa = np.array([_poisson_prob(la, j) for j in range(max_g+1)])
    grid = np.outer(ph, pa)
    p_home = float(grid[np.tril_indices_from(grid, k=-1)].sum())
    p_draw = float(np.trace(grid))
    p_away = float(grid[np.triu_indices_from(grid, k=1)].sum())
    return np.array([p_home, p_draw, p_away], dtype=float)

def _brier(y_idx, P):
    onehot = np.eye(3)[y_idx]
    return float(np.mean(np.sum((P - onehot)**2, axis=1)))

# ---------- main backtest ----------
if __name__ == "__main__":
    df = pd.read_csv(DATA, parse_dates=["Date"])
    # outcome index: 0=home,1=draw,2=away
    y_idx = np.where(df["hg"] > df["ag"], 0, np.where(df["hg"] == df["ag"], 1, 2))

    # roll by date: train on all past, predict next ~1 week (5 matchdays in our granularity)
    dates = np.array(sorted(df["Date"].unique()))
    # wait until we have enough history (~35% of timeline)
    start_i = int(len(dates) * 0.35)

    rows = []
    for i in range(start_i, len(dates) - 5, 5):
        start = dates[i]
        end   = dates[min(i + 5, len(dates) - 1)]

        train_m = df[df["Date"] < start]
        test_m  = df[(df["Date"] >= start) & (df["Date"] < end)]

        if len(test_m) == 0 or len(train_m) < 200:  # sanity guard
            continue

        art = _fit_poisson(train_m)

        probs = []
        truey = []
        for idx, r in test_m.iterrows():
            lh = _expected_goals(art, team=r["home"], opponent=r["away"], is_home=1)
            la = _expected_goals(art, team=r["away"], opponent=r["home"], is_home=0)
            probs.append(_triplet_from_lams(lh, la))
            truey.append(0 if r["hg"]>r["ag"] else 1 if r["hg"]==r["ag"] else 2)

        P = np.vstack(probs)                      # (n,3)
        y = np.array(truey, dtype=int)

        brier = _brier(y, P)
        lloss = float(log_loss(y, P, labels=[0,1,2]))
        rows.append({
            "cutoff_start": pd.Timestamp(start),
            "cutoff_end":   pd.Timestamp(end),
            "n_matches":    int(len(y)),
            "brier":        brier,
            "logloss":      lloss
        })

    res = pd.DataFrame(rows).sort_values("cutoff_start").reset_index(drop=True)
    if len(res) == 0:
        print("No evaluation windows produced. Check your processed data and date parsing.")
        raise SystemExit(1)

    # print tail & summary
    print(res.tail(10).to_string(index=False))
    print("\nAverages over windows:")
    print(f"  Brier:   {res['brier'].mean():.4f}")
    print(f"  LogLoss: {res['logloss'].mean():.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nSaved window metrics → {OUT}")
