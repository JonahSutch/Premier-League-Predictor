# src/simulate_league.py
import pathlib, sys, math, pickle, re
import numpy as np
import pandas as pd
from difflib import get_close_matches

ROOT = pathlib.Path(".")
ART  = ROOT / "data/processed/poisson_model.pkl"
MATCHES = ROOT / "data/processed/matches.csv"
FIXTURES_PATH = ROOT / "data/fixtures_full.csv"   # you moved it here; keep as default

OUT_SUMMARY = ROOT / "data/processed/projected_final_table.csv"
OUT_MD      = ROOT / "data/processed/projected_final_table.md"
OUT_DIST    = ROOT / "data/processed/finish_distribution.csv"

# --------- alias + name alignment helpers ----------
ALIASES = {
    "Arsenal FC":"Arsenal",
    "Aston Villa FC":"Aston Villa",
    "Brentford FC":"Brentford",
    "Brighton & Hove Albion FC":"Brighton",
    "Burnley FC":"Burnley",
    "Chelsea FC":"Chelsea",
    "Crystal Palace FC":"Crystal Palace",
    "Everton FC":"Everton",
    "Fulham FC":"Fulham",
    "Leeds United FC":"Leeds",
    "Liverpool FC":"Liverpool",
    "Manchester City FC":"Man City",
    "Manchester United FC":"Man Utd",
    "Newcastle United FC":"Newcastle",
    "Nottingham Forest FC":"Nottingham Forest",
    "Tottenham Hotspur FC":"Tottenham",
    "West Ham United FC":"West Ham",
    "Wolverhampton Wanderers FC":"Wolverhampton",
    "AFC Bournemouth":"Bournemouth",
    "Sunderland AFC":"Sunderland",
    # if your processed data uses this compact form, uncomment next line:
    # "Nottingham Forest":"Nott'm Forest",
}

def load_model_team_names():
    art = pickle.loads(ART.read_bytes())
    cols = art["columns"]
    return sorted({c.split("[T.",1)[1][:-1] for c in cols if c.startswith("C(team)[T.")})

def simple_key(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(fc|afc|u21|u23)\b", "", s)
    s = s.replace("&", " and ")
    s = re.sub(r"united|hotspur|wanderers", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def align_name(name: str, model_names, model_keys):
    # 1) direct alias
    if name in ALIASES:
        return ALIASES[name], "alias"
    # 2) exact
    if name in model_names:
        return name, "exact"
    # 3) fuzzy on simplified keys
    key = simple_key(name)
    inv = {}
    for mn in model_names:
        inv.setdefault(model_keys[mn], []).append(mn)
    cand = get_close_matches(key, list(inv.keys()), n=1, cutoff=0.6)
    if cand:
        return inv[cand[0]][0], "fuzzy"
    return name, "unmatched"

def build_key_map(names):
    return {n: simple_key(n) for n in names}

# --------- model goal helpers ----------
def _make_row(columns, *, team, opponent, is_home):
    row = pd.Series(0.0, index=columns, dtype=float)
    if "Intercept" in row.index: row["Intercept"] = 1.0
    if "is_home"  in row.index: row["is_home"]  = float(is_home)
    tcol = f"C(team)[T.{team}]"
    ocol = f"C(opponent)[T.{opponent}]"
    if tcol in row.index: row[tcol] = 1.0
    if ocol in row.index: row[ocol] = 1.0
    return row

def _expected_goals(artifact, *, team, opponent, is_home) -> float:
    params = pd.Series(artifact["params"], dtype=float)
    row = _make_row(artifact["columns"], team=team, opponent=opponent, is_home=is_home)
    row = row.reindex(index=params.index).fillna(0.0)
    return float(np.exp(np.dot(row.values, params.values)))

def _predict_lambdas(artifact, home, away):
    return (
        _expected_goals(artifact, team=home, opponent=away, is_home=1),
        _expected_goals(artifact, team=away, opponent=home, is_home=0),
    )

# --------- table helpers ----------
def _current_table_from_results(df: pd.DataFrame, all_teams) -> pd.DataFrame:
    table = pd.DataFrame({"team": sorted(all_teams),
                          "P":0,"W":0,"D":0,"L":0,"GF":0,"GA":0,"GD":0,"Pts":0}).set_index("team")
    for _, r in df.iterrows():
        h, a, hg, ag = r["home"], r["away"], int(r["hg"]), int(r["ag"])
        table.at[h, "GF"] += hg; table.at[h, "GA"] += ag; table.at[h, "P"] += 1
        table.at[a, "GF"] += ag; table.at[a, "GA"] += hg; table.at[a, "P"] += 1
        if   hg > ag: table.at[h,"W"]+=1; table.at[a,"L"]+=1; table.at[h,"Pts"]+=3
        elif hg < ag: table.at[a,"W"]+=1; table.at[h,"L"]+=1; table.at[a,"Pts"]+=3
        else:         table.at[h,"D"]+=1; table.at[a,"D"]+=1; table.at[h,"Pts"]+=1; table.at[a,"Pts"]+=1
    table["GD"] = table["GF"] - table["GA"]
    return table

def _sort_epl(table: pd.DataFrame) -> pd.DataFrame:
    return table.sort_values(by=["Pts","GD","GF"], ascending=[False,False,False])

def _award_points(table: pd.DataFrame, home: str, away: str, hg: int, ag: int):
    table.at[home,"GF"]+=hg; table.at[home,"GA"]+=ag; table.at[home,"P"]+=1
    table.at[away,"GF"]+=ag; table.at[away,"GA"]+=hg; table.at[away,"P"]+=1
    if   hg > ag: table.at[home,"W"]+=1; table.at[away,"L"]+=1; table.at[home,"Pts"]+=3
    elif hg < ag: table.at[away,"W"]+=1; table.at[home,"L"]+=1; table.at[away,"Pts"]+=3
    else:         table.at[home,"D"]+=1; table.at[away,"D"]+=1; table.at[home,"Pts"]+=1; table.at[away,"Pts"]+=1

# --------- main simulation ----------
def main(n_sims: int = 5000, seed: int = 42):
    # load artifact & data
    artifact = pickle.loads(ART.read_bytes())
    hist = pd.read_csv(MATCHES, parse_dates=["Date"])
    fixtures = pd.read_csv(FIXTURES_PATH, parse_dates=["Date"], dayfirst=False)

    if not {"HomeTeam","AwayTeam"}.issubset(fixtures.columns):
        raise SystemExit("fixtures_full.csv must have columns HomeTeam, AwayTeam (and optional Date).")

    # Align fixture names to model names
    model_names = load_model_team_names()
    model_keys  = build_key_map(model_names)
    def fix_col(series):
        mapped, hows = [], []
        for x in series.astype(str):
            y, how = align_name(x, model_names, model_keys)
            mapped.append(y); hows.append(how)
        return pd.Series(mapped), pd.Series(hows)

    fixtures["HomeTeam"], hhow = fix_col(fixtures["HomeTeam"])
    fixtures["AwayTeam"], ahow = fix_col(fixtures["AwayTeam"])

    # Sanity print (first few mappings)
    print("Sample name mappings:")
    print(pd.DataFrame({"HomeTeam_mapped": fixtures["HomeTeam"].head(5),
                        "AwayTeam_mapped": fixtures["AwayTeam"].head(5),
                        "H_method": hhow.head(5),
                        "A_method": ahow.head(5)}).to_string(index=False))

    # Team set from fixtures (after mapping)
    teams = sorted(set(fixtures["HomeTeam"]).union(set(fixtures["AwayTeam"])))
    print(f"Teams in fixtures (mapped): {len(teams)} -> {teams}")
    if len(teams) == 0:
        raise SystemExit("After mapping, found 0 teams. Check your fixtures file contents.")

    # Season window from fixtures dates
    if fixtures["Date"].notna().any():
        first = pd.to_datetime(fixtures["Date"].min())
        season_start_year = first.year if first.month >= 7 else first.year - 1
        season_start = pd.Timestamp(season_start_year, 8, 1)
        season_end   = pd.Timestamp(season_start_year + 1, 6, 30, 23, 59, 59)
    else:
        season_start, season_end = hist["Date"].min(), hist["Date"].max()

    # Restrict history to the season window AND to these teams only
    hist_season = hist[(hist["Date"] >= season_start) & (hist["Date"] <= season_end)].copy()
    hist_season = hist_season[
        hist_season["home"].isin(teams) & hist_season["away"].isin(teams)
    ].copy()

    # Remaining fixtures = fixtures minus already played THIS season (using mapped names)
    played = hist_season[["home","away","hg","ag"]].copy()
    played["key"] = played["home"] + "___" + played["away"]
    fixtures["key"] = fixtures["HomeTeam"] + "___" + fixtures["AwayTeam"]
    remaining = fixtures[~fixtures["key"].isin(set(played["key"]))].copy()

    print(f"History matches in window between these teams: {len(hist_season)}")
    print(f"Remaining fixtures to simulate: {len(remaining)} of total {len(fixtures)}")

    # Build the live table from real results so far (this season, these teams)
    table0 = _current_table_from_results(hist_season.dropna(subset=["hg","ag"]), teams)

    # Accumulators
    rng = np.random.default_rng(seed)
    sum_points = pd.Series(0.0, index=teams)
    sum_rank   = pd.Series(0.0, index=teams)
    title_cnt  = pd.Series(0, index=teams, dtype=int)
    top4_cnt   = pd.Series(0, index=teams, dtype=int)
    top6_cnt   = pd.Series(0, index=teams, dtype=int)
    releg_cnt  = pd.Series(0, index=teams, dtype=int)
    finish_counts = pd.DataFrame(0, index=teams, columns=range(1, len(teams)+1))
    points_samples = {t: [] for t in teams}

    # Precompute lambdas for remaining fixtures
    lam_cache = {}
    for _, fx in remaining.iterrows():
        h, a = fx["HomeTeam"], fx["AwayTeam"]
        lam_cache[fx["key"]] = _predict_lambdas(artifact, h, a)

    # Simulation
    for _ in range(n_sims):
        table = table0.copy()
        for _, fx in remaining.iterrows():
            h, a = fx["HomeTeam"], fx["AwayTeam"]
            lam_h, lam_a = lam_cache[fx["key"]]
            hg = int(rng.poisson(lam_h)); ag = int(rng.poisson(lam_a))
            _award_points(table, h, a, hg, ag)
        table["GD"] = table["GF"] - table["GA"]
        final = _sort_epl(table)

        # if for some reason final is empty, bail with info
        if final.empty:
            raise SystemExit("Final table empty after simulation. Check team name alignment.")

        for rank, (team, row) in enumerate(final.iterrows(), start=1):
            sum_points[team] += row["Pts"]
            sum_rank[team]   += rank
            finish_counts.at[team, rank] += 1
            points_samples[team].append(int(row["Pts"]))

        title_cnt[final.index[0]] += 1
        for team in final.index[:4]:  top4_cnt[team]  += 1
        for team in final.index[:6]:  top6_cnt[team]  += 1
        for team in final.index[-3:]: releg_cnt[team] += 1

    # Build outputs
    def q(team, p): return float(np.percentile(points_samples[team], p)) if points_samples[team] else float("nan")
    summary = pd.DataFrame({
        "Team": teams,
        "ExpPoints": (sum_points / n_sims).round(2),
        "Pts_p10": [round(q(t,10),1) for t in teams],
        "Pts_p50": [round(q(t,50),1) for t in teams],
        "Pts_p90": [round(q(t,90),1) for t in teams],
        "MeanFinish": (sum_rank / n_sims).round(2),
        "Title%": (title_cnt / n_sims * 100).round(2),
        "Top4%":  (top4_cnt / n_sims * 100).round(2),
        "Top6%":  (top6_cnt / n_sims * 100).round(2),
        "Relegation%": (releg_cnt / n_sims * 100).round(2),
    }).sort_values(["ExpPoints","MeanFinish"], ascending=[False,True]).reset_index(drop=True)
    summary.index = summary.index + 1
    summary.index_name = "ProjPos"

    dist = finish_counts.div(n_sims).mul(100).round(2)
    dist.index.name = "Team"
    dist.columns = [f"pos_{p}" for p in dist.columns]

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_SUMMARY)
    dist.to_csv(OUT_DIST)

    # Markdown export (best-effort; skip if tabulate missing)
    try:
        md = ["# Projected Final Table (Monte Carlo)\n",
              f"*Simulations:* **{n_sims}**\n",
              summary.to_markdown()]
        OUT_MD.write_text("\n".join(md), encoding="utf-8")
    except Exception as e:
        print(f"(Skipping Markdown export: {e})")

    print(summary.head(20).to_string())
    print(f"\nSaved table → {OUT_SUMMARY}")
    print(f"Saved finish distribution → {OUT_DIST}")
    print(f"(Markdown at {OUT_MD} if tabulate installed.)")

if __name__ == "__main__":
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    main(n_sims=sims, seed=seed)
