# src/download_epl.py
import os, requests, pathlib

OUT = pathlib.Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

# football-data.co.uk season codes, e.g. 2324 => 2023/24
SEASONS = [f"{y:02d}{y+1:02d}" for y in range(12, 25)]  # 2012/13 .. 2024/25
BASE = "https://www.football-data.co.uk/mmz4281"

def fetch_csv(season_code: str):
    url = f"{BASE}/{season_code}/E0.csv"   # E0 = Premier League
    dest = OUT / f"E0_{season_code}.csv"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print("saved", dest)

if __name__ == "__main__":
    for s in SEASONS:
        try:
            fetch_csv(s)
        except Exception as e:
            print("skip", s, "->", e)
