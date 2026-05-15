import requests
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
SEASON = "25-26"
API_BASE = "https://fantasy.premierleague.com/api/"
MAX_WORKERS = 10
MAX_RETRIES = 3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────
def fetch_json(session: requests.Session, url: str) -> dict:
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(url, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                log.error(f"Failed {url} after {MAX_RETRIES} attempts: {e}")
                raise
            wait = 2 ** attempt
            log.warning(f"Attempt {attempt + 1} failed for {url}, retrying in {wait}s")
            time.sleep(wait)


def fetch_player_history(args):
    session, player_code = args
    url = f"{API_BASE}element-summary/{player_code}/"
    try:
        data = fetch_json(session, url)
        return player_code, data.get("history", [])
    except Exception:
        return player_code, []


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    session = requests.Session()

    # 1. Bootstrap: teams + players
    log.info("Fetching bootstrap data...")
    r = fetch_json(session, API_BASE + "bootstrap-static/")

    # Fix: use team 'code' (not 'id') so it matches player team_code field
    team_codes_table = pd.DataFrame([
        {"team_id": t["id"], "team_code": t["code"], "team_name": t["name"]}
        for t in r["teams"]
    ])

    player_codes_table = pd.DataFrame([
        {
            "player_code": e["id"],
            "player_first_name": e["first_name"],
            "player_second_name": e["second_name"],
            "team_code": e["team_code"],
        }
        for e in r["elements"]
    ])
    log.info(f"  {len(team_codes_table)} teams, {len(player_codes_table)} players")

    # 2. Fixtures
    log.info("Fetching fixtures...")
    r1 = fetch_json(session, API_BASE + "fixtures/")

    match_table = pd.DataFrame([
        {
            "match_code": m["id"],
            "team_a_score": m["team_a_score"],
            "team_h_score": m["team_h_score"],
            "kickoff_time": m["kickoff_time"],
            "gameweek": m["event"],
        }
        for m in r1
    ])
    match_table["kickoff_time"] = pd.to_datetime(match_table["kickoff_time"], utc=True)
    match_table["score"] = (
        match_table["team_h_score"].astype(str) + "-" + match_table["team_a_score"].astype(str)
    )
    log.info(f"  {len(match_table)} fixtures loaded")

    # 3. Player match history — parallel fetch
    log.info(f"Fetching player histories ({len(player_codes_table)} players, {MAX_WORKERS} workers)...")
    player_codes = player_codes_table["player_code"].tolist()
    rows = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(fetch_player_history, (session, pid)): pid for pid in player_codes}
        for future in tqdm(as_completed(futures), total=len(player_codes), desc="Players"):
            pid, history = future.result()
            for h in history:
                rows.append({
                    "match_code": h["fixture"],
                    "player_code": h["element"],
                    "total_points": h["total_points"],
                    "minutes": h["minutes"],
                    "goals_scored": h["goals_scored"],
                    "assists": h["assists"],
                    "clean_sheets": h["clean_sheets"],
                    "bonus": h["bonus"],
                    "bps": h["bps"],
                    "opponent_team": h["opponent_team"],
                })

    player_match_table = pd.DataFrame(rows)
    log.info(f"  {len(player_match_table)} player-match records")

    # ── Analysis ──────────────────────────────────────────────────────────────

    log.info("\nTop 5 most common scores:")
    log.info(match_table[["score"]].value_counts(normalize=True).head().to_string())

    # Match-level aggregations by score
    joined1 = (
        match_table.merge(player_match_table, on="match_code")
        .groupby(["match_code", "score"])
        .agg(Max=("total_points", "max"), Sum=("total_points", "sum"), players=("player_code", "nunique"))
    )

    joined2 = (
        joined1.reset_index()
        .groupby("score")
        .agg(
            Count=("match_code", "nunique"),
            Sum=("Sum", "sum"),
            Avg_max=("Max", "mean"),
            MAX_max=("Max", "max"),
            stdev_max=("Max", "std"),
            players=("players", "sum"),
        )
    )
    joined2["per_match"] = joined2["Sum"] / joined2["Count"]
    joined2["per_player"] = joined2["Sum"] / joined2["players"]

    # BPS by score
    bps_by_score = (
        match_table.merge(player_match_table, on="match_code")
        .groupby("score")
        .agg(mean=("bps", "mean"), median=("bps", "median"), min=("bps", "min"), max=("bps", "max"), std_dev=("bps", "std"))
        .sort_values("mean", ascending=False)
    )

    # Player-level stats
    player_match_with_names = player_match_table.merge(player_codes_table, on="player_code")

    joined3 = player_match_with_names.groupby(
        ["player_code", "player_first_name", "player_second_name"]
    ).agg(
        Max=("total_points", "max"),
        Sum=("total_points", "sum"),
        mean=("total_points", "mean"),
        Std_Dev=("total_points", "std"),
        Median=("total_points", "median"),
        Max_bps=("bps", "max"),
        Sum_bps=("bps", "sum"),
        mean_bps=("bps", "mean"),
        Std_Dev_bps=("bps", "std"),
        Median_bps=("bps", "median"),
        matches=("match_code", "nunique"),
    )
    joined3["cv"] = joined3["mean"] / joined3["Std_Dev"]
    joined3["cv_bps"] = joined3["mean_bps"] / joined3["Std_Dev_bps"]

    mask = np.isinf(joined3["cv"]) | np.isinf(joined3["cv_bps"])
    filtered_joined3 = joined3[~mask & (joined3["Sum"] > 0)].dropna(subset=["cv"])

    # Team-level stats
    joined4 = player_match_with_names.groupby(
        ["player_code", "player_first_name", "player_second_name", "team_code"]
    ).agg(total_points=("total_points", "sum"), bps=("bps", "sum"))

    joined5 = joined4.groupby("team_code").agg(
        Max=("total_points", "max"),
        Sum=("total_points", "sum"),
        mean=("total_points", "mean"),
        Std_Dev=("total_points", "std"),
        Median=("total_points", "median"),
        Max_bps=("bps", "max"),
        Sum_bps=("bps", "sum"),
        mean_bps=("bps", "mean"),
        Std_Dev_bps=("bps", "std"),
        Median_bps=("bps", "median"),
    )
    joined5["cv"] = joined5["mean"] / joined5["Std_Dev"]
    joined5["cv_bps"] = joined5["mean_bps"] / joined5["Std_Dev_bps"]

    # ── Visualizations ────────────────────────────────────────────────────────

    # 1. Violin: sum of total points by score
    log.info("Generating violin plot...")
    grouped_data = joined1.groupby("score")["Sum"].apply(list)
    plt.figure(figsize=(14, 6))
    plt.violinplot(grouped_data.values.tolist(), positions=range(len(grouped_data)), showextrema=True)
    plt.xticks(range(len(grouped_data)), grouped_data.index.tolist(), rotation=90)
    plt.xlabel("Score")
    plt.ylabel("Sum of Total Points")
    plt.title(f"FPL Points Distribution by Score ({SEASON})")
    plt.tight_layout()
    plt.savefig(f"violin_by_score_{SEASON}.png", dpi=150)
    plt.close()

    # 2. Top 20 players bar chart
    log.info("Generating top 20 players chart...")
    top20 = filtered_joined3.sort_values("Sum", ascending=False).head(20).reset_index()
    top20["name"] = top20["player_first_name"] + " " + top20["player_second_name"]
    plt.figure(figsize=(10, 8))
    plt.barh(top20["name"][::-1], top20["Sum"][::-1])
    plt.xlabel("Total FPL Points")
    plt.title(f"Top 20 Players by Total FPL Points ({SEASON})")
    plt.tight_layout()
    plt.savefig(f"top20_players_{SEASON}.png", dpi=150)
    plt.close()

    # 3. Team consistency scatter (mean pts vs CV), annotated with team names
    log.info("Generating team consistency scatter...")
    team_plot = joined5.reset_index().merge(team_codes_table, on="team_code", how="left")
    plt.figure(figsize=(10, 7))
    plt.scatter(team_plot["mean"], team_plot["cv"])
    for _, row in team_plot.iterrows():
        label = row["team_name"] if pd.notna(row.get("team_name")) else str(int(row["team_code"]))
        plt.annotate(label, (row["mean"], row["cv"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    plt.xlabel("Mean Points per Player")
    plt.ylabel("Consistency (CV = mean/std)")
    plt.title(f"Team Consistency vs Mean Points ({SEASON})")
    plt.tight_layout()
    plt.savefig(f"team_consistency_{SEASON}.png", dpi=150)
    plt.close()

    # 4. Average FPL points per gameweek
    log.info("Generating gameweek chart...")
    gw_pts = (
        match_table[["match_code", "gameweek"]]
        .merge(player_match_table, on="match_code")
        .groupby("gameweek")["total_points"]
        .mean()
    )
    plt.figure(figsize=(12, 5))
    plt.plot(gw_pts.index, gw_pts.values, marker="o", linewidth=1.5, markersize=4)
    plt.xlabel("Gameweek")
    plt.ylabel("Average FPL Points")
    plt.title(f"Average FPL Points per Gameweek ({SEASON})")
    plt.tight_layout()
    plt.savefig(f"points_by_gameweek_{SEASON}.png", dpi=150)
    plt.close()

    # ── Export CSVs ───────────────────────────────────────────────────────────
    log.info("Saving CSVs...")
    player_match_table.to_csv(f"all_data_{SEASON}.csv", index=False)
    player_match_with_names.to_csv(f"player_match_with_names_{SEASON}.csv", index=False)
    joined5.to_csv(f"team_stats_{SEASON}.csv")

    log.info("Done. Output files:")
    for f in [
        f"all_data_{SEASON}.csv",
        f"player_match_with_names_{SEASON}.csv",
        f"team_stats_{SEASON}.csv",
        f"violin_by_score_{SEASON}.png",
        f"top20_players_{SEASON}.png",
        f"team_consistency_{SEASON}.png",
        f"points_by_gameweek_{SEASON}.png",
    ]:
        log.info(f"  {f}")


if __name__ == "__main__":
    main()
