# src/fetch_fixtures.py
"""
Fetch full-season Premier League fixtures via football-data.org v4 and save
to data/fixtures_full.csv with columns: Date,HomeTeam,AwayTeam,Matchday,Status.

Auth: set env var FOOTBALL_DATA_API_TOKEN
Season: default auto-detects current EPL season; or pass --season 2025 for 2025/26.
"""
import os, argparse, pathlib, sys, datetime as dt, requests, pandas as pd

OUT = pathlib.Path("data/fixtures_full.csv")
BASE = "https://api.football-data.org/v4"  # docs: https://docs.football-data.org/  # noqa

# Keep in sync with src/prepare.py
ALIASES = {
    "Man United":"Man Utd", "Manchester United":"Man Utd",
    "Manchester City":"Man City",
    "Spurs":"Tottenham", "Tottenham Hotspur":"Tottenham",
    "Wolves":"Wolverhampton", "Wolverhampton Wanderers":"Wolverhampton",
    # add any others you discover here
}

def unify(name: str) -> str:
    return ALIASES.get(name, name)

def guess_season_start_year(today: dt.date) -> int:
    # EPL season runs Aug–May. If month >= Jul, season starts this calendar year.
    return today.year if today.month >= 7 else today.year - 1

def fetch_matches(token: str, season_start_year: int) -> pd.DataFrame:
    # Premier League code is 'PL'
    url = f"{BASE}/competitions/PL/matches"
    params = {"season": season_start_year}  # e.g., 2025 -> 2025/26
    headers = {"X-Auth-Token": token}
    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()

    rows = []
    for m in data.get("matches", []):
        # Only league stage
        if m.get("competition", {}).get("code") != "PL":
            continue
        h = m["homeTeam"]["name"]
        a = m["awayTeam"]["name"]
        rows.append({
            "Date": pd.to_datetime(m["utcDate"]),   # ISO8601 UTC
            "HomeTeam": unify(h),
            "AwayTeam": unify(a),
            "Matchday": m.get("matchday"),
            "Status": m.get("status"),              # SCHEDULED, FINISHED, etc.
        })
    df = pd.DataFrame(rows).sort_values(["Matchday","Date"]).reset_index(drop=True)
    # Output as YYYY-MM-DD for convenience
    df["Date"] = df["Date"].dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=None,
                    help="Season start year, e.g., 2025 for 2025/26. Defaults to current.")
    args = ap.parse_args()

    token = os.getenv("FOOTBALL_DATA_API_TOKEN")
    if not token:
        print("Error: set FOOTBALL_DATA_API_TOKEN in your environment.", file=sys.stderr)
        sys.exit(1)

    season = args.season or guess_season_start_year(dt.date.today())
    df = fetch_matches(token, season)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} fixtures to {OUT} for season {season}/{season+1}")

if __name__ == "__main__":
    main()
