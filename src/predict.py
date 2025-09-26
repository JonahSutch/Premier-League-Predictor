# src/predict.py
import numpy as np, pandas as pd, pickle, sys, pathlib, math, json

ART = pathlib.Path("data/processed/poisson_model.pkl")

def poisson_prob(mu, k):
    return float(np.exp(-mu) * (mu**k) / math.factorial(k))

def grid_probs(lam_h, lam_a, max_g=10):
    ph = np.array([poisson_prob(lam_h, i) for i in range(max_g+1)])
    pa = np.array([poisson_prob(lam_a, j) for j in range(max_g+1)])
    grid = np.outer(ph, pa)
    home = float(grid[np.tril_indices_from(grid, k=-1)].sum())
    draw = float(np.trace(grid))
    away = float(grid[np.triu_indices_from(grid, k=1)].sum())
    return home, draw, away, grid

def _make_row(columns, *, team, opponent, is_home):
    row = pd.Series(0.0, index=columns, dtype=float)
    if "Intercept" in row.index:
        row["Intercept"] = 1.0
    if "is_home" in row.index:
        row["is_home"] = float(is_home)
    tcol = f"C(team)[T.{team}]"
    ocol = f"C(opponent)[T.{opponent}]"
    if tcol in row.index:
        row[tcol] = 1.0
    if ocol in row.index:
        row[ocol] = 1.0
    return row

def _expected_goals(artifact, *, team, opponent, is_home):
    params = pd.Series(artifact["params"], dtype=float)
    cols   = artifact["columns"]
    row = _make_row(cols, team=team, opponent=opponent, is_home=is_home)
    row = row.reindex(index=params.index).fillna(0.0)
    linpred = float(np.dot(row.values, params.values))
    return float(np.exp(linpred))

def match_probs(home_team, away_team, *, most_likely_score=False):
    with open(ART, "rb") as f:
        artifact = pickle.load(f)
    lam_h = _expected_goals(artifact, team=home_team, opponent=away_team, is_home=1)
    lam_a = _expected_goals(artifact, team=away_team, opponent=home_team, is_home=0)
    home, draw, away, grid = grid_probs(lam_h, lam_a)

    result = {
        "home": float(home),
        "draw": float(draw),
        "away": float(away),
        "xhg": float(lam_h),
        "xag": float(lam_a),
    }

    if most_likely_score:
        # argmax over 0..10 grid
        i, j = divmod(int(grid.argmax()), grid.shape[1])
        result["ml_score"] = {"home_goals": int(i), "away_goals": int(j), "p": float(grid[i, j])}
    return result

def list_teams():
    """Return sorted list of team names seen during training (as encoded in columns)."""
    with open(ART, "rb") as f:
        artifact = pickle.load(f)
    cols = artifact["columns"]
    teams = sorted({c.split('[T.', 1)[1][:-1] for c in cols if c.startswith("C(team)[T.")})
    return teams

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--teams":
        print("\n".join(list_teams()))
        sys.exit(0)
    if len(sys.argv) < 3:
        print("usage: python src/predict.py 'Home Team' 'Away Team' [--json] [--score]")
        sys.exit(1)

    h, a = sys.argv[1], sys.argv[2]
    want_json = "--json" in sys.argv
    want_score = "--score" in sys.argv
    out = match_probs(h, a, most_likely_score=want_score)

    if want_json:
        print(json.dumps(out, indent=2))
    else:
        pct = lambda x: f"{x*100:.1f}%"
        line1 = f"{h} vs {a}"
        line2 = f"P(Home) {pct(out['home'])} | P(Draw) {pct(out['draw'])} | P(Away) {pct(out['away'])}"
        line3 = f"Exp Goals — {h}: {out['xhg']:.2f}, {a}: {out['xag']:.2f}"
        print(line1)
        print(line2)
        print(line3)
        if "ml_score" in out:
            s = out["ml_score"]
            print(f"Most-likely scoreline: {h} {s['home_goals']}–{s['away_goals']} {a} (p={pct(s['p'])})")
