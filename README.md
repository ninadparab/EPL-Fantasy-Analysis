# EPL Fantasy Analysis

Analysis of Fantasy Premier League (FPL) data — player performance, team consistency, and score-based point patterns across EPL seasons.

## Files

| File | Description |
|------|-------------|
| `Fantasy_Premier_League.ipynb` | Original analysis notebook for the 2024-25 season |
| `Fantasy_Premier_League_25-26.ipynb` | Improved notebook for the 2025-26 season |
| `fpl_analysis.py` | Standalone Python script version — runs the full analysis end-to-end |

## What the analysis covers

- **Score distribution** — frequency of each scoreline across all 380 matches
- **FPL points by scoreline** — which results produce the most/least fantasy points
- **BPS (Bonus Point System) by scoreline** — bonus point patterns per result type
- **Player performance** — total points, mean, std dev, and coefficient of variation (CV) per player
- **Team consistency** — which teams produce reliable vs boom-or-bust FPL returns
- **Gameweek trends** — average FPL points across the league per gameweek

## Output files (generated on run)

| File | Description |
|------|-------------|
| `all_data_25-26.csv` | Raw player-match records |
| `player_match_with_names_25-26.csv` | Player-match records with names |
| `team_stats_25-26.csv` | Aggregated team-level statistics |
| `violin_by_score_25-26.png` | Points distribution by scoreline |
| `top20_players_25-26.png` | Top 20 players by total FPL points |
| `team_consistency_25-26.png` | Team consistency scatter plot |
| `points_by_gameweek_25-26.png` | Average FPL points per gameweek |

## Setup

```bash
pip install requests pandas numpy matplotlib tqdm
```

## Usage

**Run the script:**
```bash
python fpl_analysis.py
```

**Or use the notebook interactively:**
Open `Fantasy_Premier_League_25-26.ipynb` in Jupyter.

Data is fetched live from the [FPL API](https://fantasy.premierleague.com/api/) — no API key required.

## Data source

All data is pulled from the official FPL API:
- `/bootstrap-static/` — team and player metadata
- `/fixtures/` — all 380 match results
- `/element-summary/{id}/` — individual player match histories (~800 players, fetched in parallel)

## Improvements in the 25-26 version

- **~10x faster data collection** — parallel API fetching with `ThreadPoolExecutor`
- **Retry logic** — automatic retries with exponential backoff on failed API calls
- **Correct team joins** — player `team_code` now correctly matched to team names
- **Datetime parsing** — `kickoff_time` stored as proper UTC datetime; gameweek sourced from API
- **Season-stamped outputs** — CSV and PNG files include the season label (e.g. `25-26`)
- **Three new charts** — top-20 players bar, team consistency scatter, points-by-gameweek line
