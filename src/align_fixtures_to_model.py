# src/align_fixtures_to_model.py
import argparse, pathlib, re, pickle
import pandas as pd
from difflib import get_close_matches

ROOT = pathlib.Path(".")
ART  = ROOT / "data/processed/poisson_model.pkl"

# Common EPL name fixes
ALIASES = {
    # long → model-style short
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
    # sometimes football-data history uses this alt:
    "Nottingham Forest":"Nott'm Forest",  # if your processed data used this
}

def load_model_teams():
    art = pickle.loads(ART.read_bytes())
    cols = art["columns"]
    # extract team names from dummy columns like C(team)[T.Man Utd]
    teams = sorted({c.split("[T.",1)[1][:-1] for c in cols if c.startswith("C(team)[T.")})
    return teams

def simple_key(s: str) -> str:
    s = s.lower()
    s = re.sub(r"fc\b|afc\b|united\b|hotspur\b|wanderers\b", "", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def build_key_map(names):
    return {n: simple_key(n) for n in names}

def align_name(name, model_names, model_keys):
    # 1) direct alias
    if name in ALIASES:
        return ALIASES[name], "alias"
    # 2) exact match to model
    if name in model_names:
        return name, "exact"
    # 3) fuzzy match on simplified keys
    key = simple_key(name)
    inv_keys = {}
    for mn in model_names:
        inv_keys.setdefault(model_keys[mn], []).append(mn)
    # closest key
    candidates = get_close_matches(key, list(inv_keys.keys()), n=1, cutoff=0.6)
    if candidates:
        # choose first model name under that key
        return inv_keys[candidates[0]][0], "fuzzy"
    return name, "unmatched"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/processed/fixtures_full.csv",
                    help="Path to your current fixtures file")
    ap.add_argument("--out", dest="out", default="data/fixtures_full_aligned.csv",
                    help="Where to write the aligned fixtures")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    if not {"HomeTeam","AwayTeam"}.issubset(df.columns):
        raise SystemExit("fixtures CSV must have columns HomeTeam, AwayTeam (and optional Date).")

    model_names = load_model_teams()
    model_keys  = build_key_map(model_names)

    report = []
    def fix(col):
        out = []
        for x in df[col].astype(str):
            y, how = align_name(x, model_names, model_keys)
            report.append((x, y, how))
            out.append(y)
        return out

    df["HomeTeam"] = fix("HomeTeam")
    df["AwayTeam"] = fix("AwayTeam")

    # show mapping summary (unique rows)
    rep = pd.DataFrame(sorted(set(report)), columns=["Original","MappedTo","Method"])
    print("\nName mapping preview (unique):")
    print(rep.to_string(index=False))

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    print(f"\nWrote aligned fixtures → {outp}")

if __name__ == "__main__":
    main()
