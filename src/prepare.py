# src/prepare.py
import pandas as pd
import glob, pathlib

RAW = "data/raw/E0_*.csv"
OUT = pathlib.Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

ALIASES = {
    "Man United":"Man Utd", "Manchester United":"Man Utd",
    "Manchester City":"Man City",
    "Tottenham":"Tottenham", "Spurs":"Tottenham",
    "Wolves":"Wolverhampton",
}

def unify(name: str) -> str:
    return ALIASES.get(name, name)

def load_all():
    frames = []
    for path in sorted(glob.glob(RAW)):
        df = pd.read_csv(path)
        # keep columns we need (many CSVs have extras)
        keep = ["Date","HomeTeam","AwayTeam","FTHG","FTAG"]
        df = df[keep].dropna()
        df["HomeTeam"] = df["HomeTeam"].map(unify)
        df["AwayTeam"] = df["AwayTeam"].map(unify)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    # helpful types
    all_df["Date"] = pd.to_datetime(all_df["Date"], errors="coerce", dayfirst=True)
    all_df = all_df.dropna(subset=["Date"])
    all_df = all_df.rename(columns={"HomeTeam":"home","AwayTeam":"away","FTHG":"hg","FTAG":"ag"})
    all_df = all_df.sort_values("Date").reset_index(drop=True)
    return all_df

if __name__ == "__main__":
    df = load_all()
    df.to_csv(OUT / "matches.csv", index=False)
    print("wrote", OUT / "matches.csv", "rows:", len(df))
