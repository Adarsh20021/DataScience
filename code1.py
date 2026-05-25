"""
Part B - Section 1 (10 Marks)
IPL Ball-by-Ball Dataset (2008-2020) - Data Processing & Analysis Pipeline
Dataset: https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020

Demonstrates:
  - namedtuple, defaultdict, Counter
  - Dictionary comprehensions
  - Generator expressions
  - Structured exception handling + JSON export
  - Random Forest classifier (match outcome prediction)
  - Visualizations: Matplotlib, Seaborn, Bokeh
"""

import os
import json
import random
import sys
import warnings
import importlib
from collections import namedtuple, defaultdict, Counter

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")


def configure_console_encoding() -> None:
    """Keep Unicode status messages from crashing on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


configure_console_encoding()

# ---------------------------------------------
# 0. CONSTANTS & namedtuple DEFINITIONS
# ---------------------------------------------

# namedtuple: represents a single delivery record
Delivery = namedtuple(
    "Delivery",
    [
        "match_id", "inning", "batting_team", "bowling_team",
        "over", "ball", "batsman", "non_striker", "bowler",
        "is_super_over", "wide_runs", "bye_runs", "legbye_runs",
        "noball_runs", "penalty_runs", "batsman_runs", "extra_runs", "total_runs",
        "player_dismissed", "dismissal_kind", "fielder",
    ],
)

# namedtuple: aggregated batsman summary
BatsmanSummary = namedtuple("BatsmanSummary", ["name", "runs", "balls", "strike_rate"])

# namedtuple: aggregated bowler summary
BowlerSummary = namedtuple("BowlerSummary", ["name", "wickets", "runs", "economy"])


# ---------------------------------------------
# 1. DATA LOADING WITH EXCEPTION HANDLING
# ---------------------------------------------

def normalize_deliveries_schema(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize common IPL delivery CSV variants to the columns used below.
    Supports both older datasets with match_id/wide_runs columns and the
    Kaggle 2008-2020 dataset with id/extras_type columns.
    """
    deliveries = deliveries.copy()

    if "match_id" not in deliveries.columns and "id" in deliveries.columns:
        deliveries = deliveries.rename(columns={"id": "match_id"})

    defaults = {
        "is_super_over": 0,
        "wide_runs": 0,
        "bye_runs": 0,
        "legbye_runs": 0,
        "noball_runs": 0,
        "penalty_runs": 0,
        "extra_runs": 0,
        "player_dismissed": "",
        "dismissal_kind": "",
        "fielder": "",
    }
    for column, default in defaults.items():
        if column not in deliveries.columns:
            deliveries[column] = default

    if "extras_type" in deliveries.columns:
        extras_type = deliveries["extras_type"].fillna("").astype(str).str.lower()
        extras = pd.to_numeric(deliveries["extra_runs"], errors="coerce").fillna(0).astype(int)
        for extras_name, runs_column in {
            "wides": "wide_runs",
            "noballs": "noball_runs",
            "byes": "bye_runs",
            "legbyes": "legbye_runs",
            "penalty": "penalty_runs",
        }.items():
            deliveries[runs_column] = deliveries[runs_column].where(
                ~extras_type.eq(extras_name),
                extras,
            )

    text_columns = [
        "batting_team", "bowling_team", "batsman", "non_striker", "bowler",
        "player_dismissed", "dismissal_kind", "fielder",
    ]
    for column in text_columns:
        if column in deliveries.columns:
            deliveries[column] = deliveries[column].fillna("")

    numeric_columns = [
        "match_id", "inning", "over", "ball", "is_super_over", "wide_runs",
        "bye_runs", "legbye_runs", "noball_runs", "penalty_runs",
        "batsman_runs", "extra_runs", "total_runs",
    ]
    for column in numeric_columns:
        if column in deliveries.columns:
            deliveries[column] = pd.to_numeric(deliveries[column], errors="coerce").fillna(0).astype(int)

    required = set(Delivery._fields)
    missing = sorted(required.difference(deliveries.columns))
    if missing:
        raise ValueError(f"Deliveries data is missing required columns: {', '.join(missing)}")

    return deliveries


def normalize_matches_schema(matches: pd.DataFrame) -> pd.DataFrame:
    """Normalize match CSV variants to the columns used by this pipeline."""
    matches = matches.copy()

    if "season" not in matches.columns:
        if "date" in matches.columns:
            matches["season"] = pd.to_datetime(matches["date"], errors="coerce").dt.year
        else:
            matches["season"] = np.nan

    for column in ["winner", "team1", "team2"]:
        if column not in matches.columns:
            matches[column] = ""
        matches[column] = matches[column].fillna("")

    if "id" not in matches.columns:
        raise ValueError("Matches data is missing required column: id")

    matches["id"] = pd.to_numeric(matches["id"], errors="coerce").fillna(0).astype(int)
    return matches


def load_data(deliveries_path: str, matches_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load IPL deliveries and matches CSVs with structured exception handling.
    Falls back to synthetic data when files are absent (for demonstration).
    """
    try:
        if not os.path.exists(deliveries_path):
            raise FileNotFoundError(f"Deliveries file not found: {deliveries_path}")
        if not os.path.exists(matches_path):
            raise FileNotFoundError(f"Matches file not found: {matches_path}")

        deliveries = normalize_deliveries_schema(pd.read_csv(deliveries_path))
        matches = normalize_matches_schema(pd.read_csv(matches_path))
        print(f"[INFO] Loaded {len(deliveries):,} deliveries and {len(matches):,} matches.")
        return deliveries, matches

    except FileNotFoundError as e:
        print(f"[WARNING] {e}\n[INFO] Generating synthetic data for demonstration ...")
        return _generate_synthetic_data()

    except pd.errors.ParserError as e:
        print(f"[ERROR] CSV parsing failed: {e}")
        raise

    except MemoryError:
        print("[ERROR] Dataset too large for available memory. Try chunked loading.")
        raise


def _generate_synthetic_data(n_deliveries: int = 193_468, n_matches: int = 816):
    """Generate realistic synthetic IPL data for offline demonstration."""
    random.seed(42)
    np.random.seed(42)

    teams = [
        "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
        "Kolkata Knight Riders", "Sunrisers Hyderabad", "Delhi Capitals",
        "Rajasthan Royals", "Kings XI Punjab",
    ]
    batsmen = [f"Batsman_{i}" for i in range(1, 51)]
    bowlers = [f"Bowler_{i}" for i in range(1, 31)]
    seasons = list(range(2008, 2021))
    venues = [f"Venue_{i}" for i in range(1, 20)]
    toss_decisions = ["bat", "field"]
    results = ["Normal", "D/L"]

    match_ids = list(range(1, n_matches + 1))
    match_df_data = {
        "id": match_ids,
        "season": np.random.choice(seasons, n_matches),
        "city": [f"City_{i % 15}" for i in range(n_matches)],
        "venue": np.random.choice(venues, n_matches),
        "team1": np.random.choice(teams, n_matches),
        "team2": np.random.choice(teams, n_matches),
        "toss_winner": np.random.choice(teams, n_matches),
        "toss_decision": np.random.choice(toss_decisions, n_matches),
        "result": np.random.choice(results, n_matches, p=[0.95, 0.05]),
        "winner": np.random.choice(teams, n_matches),
        "player_of_match": np.random.choice(batsmen, n_matches),
    }
    matches_df = pd.DataFrame(match_df_data)

    innings = np.random.choice([1, 2], n_deliveries)
    del_match_ids = np.random.choice(match_ids, n_deliveries)

    deliveries_df = pd.DataFrame({
        "match_id":         del_match_ids,
        "inning":           innings,
        "batting_team":     np.random.choice(teams, n_deliveries),
        "bowling_team":     np.random.choice(teams, n_deliveries),
        "over":             np.random.randint(0, 20, n_deliveries),
        "ball":             np.random.randint(1, 7, n_deliveries),
        "batsman":          np.random.choice(batsmen, n_deliveries),
        "non_striker":      np.random.choice(batsmen, n_deliveries),
        "bowler":           np.random.choice(bowlers, n_deliveries),
        "is_super_over":    np.random.choice([0, 1], n_deliveries, p=[0.99, 0.01]),
        "wide_runs":        np.random.choice([0, 1], n_deliveries, p=[0.9, 0.1]),
        "bye_runs":         np.zeros(n_deliveries, dtype=int),
        "legbye_runs":      np.random.choice([0, 1], n_deliveries, p=[0.95, 0.05]),
        "noball_runs":      np.random.choice([0, 1], n_deliveries, p=[0.97, 0.03]),
        "penalty_runs":     np.zeros(n_deliveries, dtype=int),
        "batsman_runs":     np.random.choice([0, 1, 2, 3, 4, 6], n_deliveries,
                                            p=[0.35, 0.30, 0.10, 0.02, 0.17, 0.06]),
        "extra_runs":       np.random.choice([0, 1], n_deliveries, p=[0.85, 0.15]),
        "total_runs":       np.random.choice([0, 1, 2, 3, 4, 6], n_deliveries,
                                            p=[0.30, 0.32, 0.10, 0.02, 0.18, 0.08]),
        "player_dismissed": np.random.choice(["", "Batsman_1"], n_deliveries, p=[0.94, 0.06]),
        "dismissal_kind":   np.random.choice(
            ["", "caught", "bowled", "lbw", "run out"], n_deliveries,
            p=[0.94, 0.03, 0.01, 0.01, 0.01]
        ),
        "fielder":          np.random.choice(["", "Fielder_1"], n_deliveries, p=[0.9, 0.1]),
    })
    return deliveries_df, matches_df


# ---------------------------------------------
# 2. BUILD namedtuple RECORDS WITH GENERATOR
# ---------------------------------------------

def build_delivery_records(df: pd.DataFrame):
    """
    Generator expression: yields Delivery namedtuples row by row
    for memory-efficient iteration (avoids loading all rows at once).
    """
    for row in df.itertuples(index=False):
        yield Delivery(
            match_id        = row.match_id,
            inning          = row.inning,
            batting_team    = row.batting_team,
            bowling_team    = row.bowling_team,
            over            = row.over,
            ball            = row.ball,
            batsman         = row.batsman,
            non_striker     = row.non_striker,
            bowler          = row.bowler,
            is_super_over   = row.is_super_over,
            wide_runs       = row.wide_runs,
            bye_runs        = row.bye_runs,
            legbye_runs     = row.legbye_runs,
            noball_runs     = row.noball_runs,
            penalty_runs    = row.penalty_runs,
            batsman_runs    = row.batsman_runs,
            extra_runs      = row.extra_runs,
            total_runs      = row.total_runs,
            player_dismissed= row.player_dismissed,
            dismissal_kind  = row.dismissal_kind,
            fielder         = row.fielder,
        )


# ---------------------------------------------
# 3. ADVANCED COLLECTIONS
# ---------------------------------------------

def aggregate_with_collections(deliveries: pd.DataFrame) -> dict:
    """
    Uses defaultdict and Counter to aggregate runs and wickets.
    """
    # defaultdict(int): total runs per batsman
    batsman_runs_dd  = defaultdict(int)
    batsman_balls_dd = defaultdict(int)

    # defaultdict(list): list of runs per over for each team
    team_over_runs = defaultdict(list)

    # Counter: dismissal types distribution
    dismissal_counter = Counter()

    # Iterate via generator - memory efficient
    for d in build_delivery_records(deliveries):
        batsman_runs_dd[d.batsman]  += d.batsman_runs
        batsman_balls_dd[d.batsman] += 1  # legal deliveries only for simplicity

        if d.batting_team:
            team_over_runs[d.batting_team].append(d.total_runs)

        if d.dismissal_kind and d.dismissal_kind != "":
            dismissal_counter[d.dismissal_kind] += 1

    print(f"[INFO] Aggregated {len(batsman_runs_dd):,} unique batsmen via defaultdict.")
    print(f"[INFO] Dismissal types found: {dict(dismissal_counter.most_common(5))}")

    return {
        "batsman_runs":    dict(batsman_runs_dd),
        "batsman_balls":   dict(batsman_balls_dd),
        "team_over_runs":  dict(team_over_runs),
        "dismissal_counter": dismissal_counter,
    }


# ---------------------------------------------
# 4. DICTIONARY COMPREHENSIONS
# ---------------------------------------------

def top_batsmen_comprehension(agg: dict, top_n: int = 10) -> list[BatsmanSummary]:
    """
    Dictionary comprehension -> BatsmanSummary namedtuples for top batsmen.
    Only include batsmen with >= 50 balls (generator filter inside comprehension).
    """
    runs  = agg["batsman_runs"]
    balls = agg["batsman_balls"]

    # Dict comprehension: strike rate per batsman (filter: >= 50 balls)
    strike_rate_dict = {
        batsman: round((runs[batsman] / balls[batsman]) * 100, 2)
        for batsman in runs
        if balls.get(batsman, 0) >= 50
    }

    # Sort by total runs descending; take top_n
    top = sorted(strike_rate_dict, key=lambda b: runs[b], reverse=True)[:top_n]

    summaries = [
        BatsmanSummary(
            name=b,
            runs=runs[b],
            balls=balls[b],
            strike_rate=strike_rate_dict[b],
        )
        for b in top
    ]
    print(f"\n[INFO] Top {top_n} Batsmen (Dictionary Comprehension):")
    for s in summaries:
        print(f"  {s.name:20s}  Runs: {s.runs:5d}  SR: {s.strike_rate:.1f}")
    return summaries


def bowler_economy_comprehension(deliveries: pd.DataFrame, top_n: int = 10) -> list[BowlerSummary]:
    """
    Dictionary comprehension -> BowlerSummary namedtuples for best economy bowlers.
    """
    # Exclude wides and no-balls from legal deliveries
    legal = deliveries[deliveries["wide_runs"] == 0]

    bowler_runs   = legal.groupby("bowler")["total_runs"].sum().to_dict()
    bowler_balls  = legal.groupby("bowler")["ball"].count().to_dict()
    wicket_mask   = deliveries["player_dismissed"].notna() & (deliveries["player_dismissed"] != "")
    bowler_wickets = deliveries[wicket_mask].groupby("bowler")["player_dismissed"].count().to_dict()

    # Dict comprehension: economy = runs / overs (>= 120 legal balls)
    economy_dict = {
        bowler: round(bowler_runs[bowler] / (bowler_balls[bowler] / 6), 2)
        for bowler in bowler_balls
        if bowler_balls[bowler] >= 120
    }

    # Sort by economy ascending
    top = sorted(economy_dict, key=lambda b: economy_dict[b])[:top_n]

    summaries = [
        BowlerSummary(
            name=b,
            wickets=bowler_wickets.get(b, 0),
            runs=bowler_runs.get(b, 0),
            economy=economy_dict[b],
        )
        for b in top
    ]
    print(f"\n[INFO] Top {top_n} Bowlers by Economy (Dictionary Comprehension):")
    for s in summaries:
        print(f"  {s.name:20s}  Economy: {s.economy:.2f}  Wickets: {s.wickets}")
    return summaries


# ---------------------------------------------
# 5. GENERATOR EXPRESSIONS - MEMORY-EFFICIENT FILTERING
# ---------------------------------------------

def generator_stats(deliveries: pd.DataFrame) -> dict:
    """
    Generator expressions for memory-efficient single-pass statistics.
    """
    # Gen expr 1: sum of all sixes without building an intermediate list
    six_run_total = sum(
        d.total_runs
        for d in build_delivery_records(deliveries)
        if d.batsman_runs == 6
    )

    # Gen expr 2: count of dot balls
    dot_ball_count = sum(
        1
        for d in build_delivery_records(deliveries)
        if d.batsman_runs == 0 and d.wide_runs == 0
    )

    # Gen expr 3: over-15 powerplay runs (death overs) - lazy evaluation
    death_runs = sum(
        d.total_runs
        for d in build_delivery_records(deliveries)
        if d.over >= 15
    )

    print(f"\n[INFO] Generator Results:")
    print(f"  Total runs from sixes : {six_run_total:,}")
    print(f"  Dot ball count        : {dot_ball_count:,}")
    print(f"  Death-over runs (>15) : {death_runs:,}")

    return {
        "six_run_total": six_run_total,
        "dot_ball_count": dot_ball_count,
        "death_runs": death_runs,
    }


# ---------------------------------------------
# 6. FILESYSTEM OPERATIONS - JSON EXPORT
# ---------------------------------------------

def export_results_to_json(
    top_batsmen: list[BatsmanSummary],
    top_bowlers: list[BowlerSummary],
    gen_stats: dict,
    output_dir: str = "ipl_outputs",
) -> None:
    """
    Structured exception handling around JSON filesystem operations.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        payload = {
            "top_batsmen": [b._asdict() for b in top_batsmen],
            "top_bowlers": [b._asdict() for b in top_bowlers],
            "generator_stats": gen_stats,
        }

        output_path = os.path.join(output_dir, "ipl_analysis_results.json")
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=4)

        print(f"\n[INFO] Results exported -> {output_path}")

    except PermissionError as e:
        print(f"[ERROR] Permission denied writing to {output_dir}: {e}")
    except OSError as e:
        print(f"[ERROR] Filesystem error: {e}")
    except TypeError as e:
        print(f"[ERROR] JSON serialization error (non-serializable type): {e}")


# ---------------------------------------------
# 7. RANDOM FOREST - MATCH OUTCOME PREDICTION
# ---------------------------------------------

def train_match_outcome_model(deliveries: pd.DataFrame, matches: pd.DataFrame) -> float:
    """
    Trains a Random Forest classifier to predict match outcome (win/loss).
    Features: inning-1 total runs, wickets lost, run-rate, extras.
    Returns accuracy score.
    """
    try:
        # Aggregate inning-1 stats per match
        inn1 = deliveries[deliveries["inning"] == 1].copy()
        inn1_agg = inn1.groupby("match_id").agg(
            total_runs   = ("total_runs",      "sum"),
            extras       = ("extra_runs",      "sum"),
            wickets      = ("player_dismissed", lambda x: (x != "").sum()),
            balls_faced  = ("ball",             "count"),
        ).reset_index()

        inn1_agg["run_rate"] = inn1_agg["total_runs"] / (inn1_agg["balls_faced"] / 6 + 1e-6)

        # Merge with match result
        merged = inn1_agg.merge(matches[["id", "winner", "team1", "team2"]], left_on="match_id", right_on="id")

        winner_labels = merged["winner"].fillna("No Result").astype(str).tolist()
        winner_to_code = {
            winner: index
            for index, winner in enumerate(sorted(set(winner_labels)))
        }
        winner_encoded = [winner_to_code[winner] for winner in winner_labels]
        merged = merged.assign(winner_enc=winner_encoded)

        features = ["total_runs", "extras", "wickets", "run_rate"]
        X = merged[features].fillna(0)
        y = merged["winner_enc"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))

        print(f"\n[INFO] Random Forest Accuracy: {acc:.1%}")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Feature importances
        fi = dict(zip(features, clf.feature_importances_))
        print("[INFO] Feature Importances:")
        for feat, imp in sorted(fi.items(), key=lambda x: -x[1]):
            print(f"  {feat:15s}: {imp:.4f}")

        return acc

    except Exception as e:
        print(f"[ERROR] Model training failed: {e}")
        return 0.0


# ---------------------------------------------
# 8. VISUALISATIONS (Matplotlib + Seaborn)
# ---------------------------------------------

def plot_top_batsmen(top_batsmen: list[BatsmanSummary], save_dir: str = "ipl_outputs") -> None:
    """VIZ 1 - Horizontal bar chart of top batsmen by runs (Matplotlib)."""
    os.makedirs(save_dir, exist_ok=True)
    names = [b.name for b in top_batsmen]
    runs  = [b.runs for b in top_batsmen]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = colormaps["viridis"]([i / len(names) for i in range(len(names))])
    bars = ax.barh(names, runs, color=colors)
    ax.set_xlabel("Total Runs", fontsize=12)
    ax.set_title("Top 10 IPL Batsmen by Total Runs (2008-2020)", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    for bar, val in zip(bars, runs):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(save_dir, "viz1_top_batsmen.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_dismissal_distribution(dismissal_counter: Counter, save_dir: str = "ipl_outputs") -> None:
    """VIZ 2 - Pie chart of dismissal types (Matplotlib)."""
    os.makedirs(save_dir, exist_ok=True)
    labels, sizes = zip(*dismissal_counter.most_common(6))
    explode = [0.05] * len(labels)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(sizes, labels=labels, explode=explode, autopct="%1.1f%%",
           startangle=140, colors=sns.color_palette("Set2", len(labels)))
    ax.set_title("IPL Dismissal Type Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "viz2_dismissal_types.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_runs_per_over_heatmap(deliveries: pd.DataFrame, save_dir: str = "ipl_outputs") -> None:
    """VIZ 3 - Heatmap of average runs per over per inning (Seaborn)."""
    os.makedirs(save_dir, exist_ok=True)
    pivot = deliveries.groupby(["inning", "over"])["total_runs"].mean().reset_index()
    pivot = pivot.pivot(index="inning", columns="over", values="total_runs")

    fig, ax = plt.subplots(figsize=(16, 4))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0.3,
                cbar_kws={"label": "Avg Runs"})
    ax.set_title("Average Runs per Over by Inning", fontsize=14, fontweight="bold")
    ax.set_xlabel("Over")
    ax.set_ylabel("Inning")
    plt.tight_layout()
    path = os.path.join(save_dir, "viz3_runs_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_bowler_economy(top_bowlers: list[BowlerSummary], save_dir: str = "ipl_outputs") -> None:
    """VIZ 4 - Scatter plot of bowler economy vs wickets (Seaborn)."""
    os.makedirs(save_dir, exist_ok=True)
    df = pd.DataFrame([b._asdict() for b in top_bowlers])

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(df["economy"], df["wickets"],
                         s=df["runs"] / 5, alpha=0.7,
                         c=df["economy"], cmap="coolwarm", edgecolors="k", linewidths=0.5)
    for _, row in df.iterrows():
        ax.annotate(row["name"], (row["economy"], row["wickets"]),
                    fontsize=8, textcoords="offset points", xytext=(5, 3))
    plt.colorbar(scatter, ax=ax, label="Economy Rate")
    ax.set_xlabel("Economy Rate (runs/over)", fontsize=11)
    ax.set_ylabel("Total Wickets", fontsize=11)
    ax.set_title("Bowler Economy vs Wickets - Top 10 Economical Bowlers", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "viz4_bowler_economy_scatter.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved: {path}")


def plot_season_run_trends(deliveries: pd.DataFrame, matches: pd.DataFrame,
                            save_dir: str = "ipl_outputs") -> None:
    """VIZ 5 - Line chart of season-wise total runs (Matplotlib)."""
    os.makedirs(save_dir, exist_ok=True)
    merged = deliveries.merge(matches[["id", "season"]], left_on="match_id", right_on="id")
    season_runs = merged.groupby("season")["total_runs"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(11, 5))
    seasons = season_runs["season"].to_numpy(dtype=float)
    total_runs = season_runs["total_runs"].to_numpy(dtype=float)

    ax.plot(seasons, total_runs,
            marker="o", linewidth=2.5, color="#e74c3c", markersize=8)
    ax.fill_between(seasons, total_runs, alpha=0.15, color="#e74c3c")
    ax.set_xlabel("Season", fontsize=12)
    ax.set_ylabel("Total Runs", fontsize=12)
    ax.set_title("IPL Season-wise Total Runs Trend (2008-2020)", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    path = os.path.join(save_dir, "viz5_season_runs_trend.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved: {path}")


# ---------------------------------------------
# 9. BOKEH INTERACTIVE VISUALISATION
# ---------------------------------------------

def plot_bokeh_interactive(top_batsmen: list[BatsmanSummary],
                            save_dir: str = "ipl_outputs") -> None:
    """VIZ - Interactive Bokeh bar chart of top batsmen (exports HTML)."""
    try:
        bokeh_plotting = importlib.import_module("bokeh.plotting")
        bokeh_models = importlib.import_module("bokeh.models")
        bokeh_transform = importlib.import_module("bokeh.transform")
        bokeh_palettes = importlib.import_module("bokeh.palettes")

        figure = getattr(bokeh_plotting, "figure")
        output_file = getattr(bokeh_plotting, "output_file")
        save = getattr(bokeh_plotting, "save")
        ColumnDataSource = getattr(bokeh_models, "ColumnDataSource")
        HoverTool = getattr(bokeh_models, "HoverTool")
        factor_cmap = getattr(bokeh_transform, "factor_cmap")
        viridis10 = getattr(bokeh_palettes, "Viridis10")

        os.makedirs(save_dir, exist_ok=True)

        names = [b.name for b in top_batsmen]
        runs  = [b.runs for b in top_batsmen]
        srs   = [b.strike_rate for b in top_batsmen]

        source = ColumnDataSource(dict(names=names, runs=runs, strike_rate=srs))

        p = figure(
            x_range=names,
            height=450, width=800,
            title="Top IPL Batsmen - Interactive (Bokeh)",
            toolbar_location="above",
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )
        p.vbar(
            x="names", top="runs", width=0.7, source=source,
            fill_color=factor_cmap("names", palette=viridis10, factors=names),
            line_color="white",
        )
        p.add_tools(HoverTool(tooltips=[
            ("Batsman", "@names"),
            ("Runs",    "@runs"),
            ("SR",      "@strike_rate"),
        ]))
        p.xaxis.major_label_orientation = 0.8
        p.yaxis.axis_label = "Total Runs"
        p.title.text_font_size = "14pt"

        path = os.path.join(save_dir, "viz_bokeh_batsmen.html")
        output_file(path)
        save(p)
        print(f"[INFO] Bokeh interactive chart saved -> {path}")

    except ImportError:
        print("[WARNING] Bokeh not installed. Skipping interactive visualization.")
        print("[TIP]     Run: pip install bokeh")


# ---------------------------------------------
# 10. MAIN ORCHESTRATION
# ---------------------------------------------

def main():
    print("=" * 60)
    print("  IPL Data Science Pipeline - Part B Section 1")
    print("=" * 60)

    # -- Load data ----------------------------------------------
    deliveries, matches = load_data("deliveries.csv", "matches.csv")

    # -- Advanced collections ------------------------------------
    agg = aggregate_with_collections(deliveries)

    # -- Dictionary comprehensions --------------------------------
    top_batsmen = top_batsmen_comprehension(agg, top_n=10)
    top_bowlers = bowler_economy_comprehension(deliveries, top_n=10)

    # -- Generator expressions ------------------------------------
    gen_stats = generator_stats(deliveries)

    # -- Filesystem / JSON export ---------------------------------
    export_results_to_json(top_batsmen, top_bowlers, gen_stats)

    # -- Machine learning -----------------------------------------
    accuracy = train_match_outcome_model(deliveries, matches)
    print(f"\n[RESULT] Final Model Accuracy: {accuracy:.1%}")

    # -- Visualisations --------------------------------------------
    print("\n[INFO] Generating visualizations ...")
    plot_top_batsmen(top_batsmen)
    plot_dismissal_distribution(agg["dismissal_counter"])
    plot_runs_per_over_heatmap(deliveries)
    plot_bowler_economy(top_bowlers)
    plot_season_run_trends(deliveries, matches)
    plot_bokeh_interactive(top_batsmen)

    print("\n[DONE] Section 1 pipeline complete.")


if __name__ == "__main__":
    main()


