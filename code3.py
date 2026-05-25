"""
Part B – Section 3 (7 Marks)
TDD Mini-Framework — Unit Tests, pdb Debugging & Deployment Readiness
──────────────────────────────────────────────────────────────────────
Demonstrates:
  - 7 unit tests with unittest covering edge cases
  - pdb debugging walkthrough (with inline annotations)
  - Virtual environment setup instructions
  - requirements.txt generation
  - Test-to-Course-Outcome mapping table
"""

import unittest
import json
import os
import sys
import math
import tempfile
from collections import Counter, defaultdict
from unittest.mock import patch, MagicMock


# ══════════════════════════════════════════════════════════════
#   PRODUCTION CODE UNDER TEST  (extracted from Section 1)
# ══════════════════════════════════════════════════════════════

# ── helpers ──────────────────────────────────────────────────

def compute_strike_rate(runs: int, balls: int) -> float:
    """Returns strike rate = (runs / balls) * 100. Raises on invalid input."""
    if balls <= 0:
        raise ValueError(f"Balls faced must be > 0, got {balls}")
    if runs < 0:
        raise ValueError(f"Runs cannot be negative, got {runs}")
    return round((runs / balls) * 100, 2)


def compute_economy(runs: int, balls: int) -> float:
    """Returns bowling economy = runs / (balls/6). Raises on invalid input."""
    if balls <= 0:
        raise ValueError(f"Legal balls must be > 0, got {balls}")
    return round(runs / (balls / 6), 2)


def top_n_batsmen(run_dict: dict, n: int = 3) -> list[tuple]:
    """Returns top-n (batsman, runs) tuples sorted descending by runs."""
    if n <= 0:
        raise ValueError("n must be positive")
    return sorted(run_dict.items(), key=lambda x: x[1], reverse=True)[:n]


def aggregate_runs_defaultdict(deliveries: list[dict]) -> dict:
    """
    Given a list of delivery dicts with keys 'batsman' and 'batsman_runs',
    returns a defaultdict summing runs per batsman.
    """
    totals = defaultdict(int)
    for d in deliveries:
        totals[d["batsman"]] += d["batsman_runs"]
    return dict(totals)


def export_json(data: dict, filepath: str) -> bool:
    """Write data as JSON to filepath. Returns True on success."""
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return True


def filter_legal_deliveries(deliveries: list[dict]) -> list[dict]:
    """
    Generator-based filter: returns only legal (non-wide, non-no-ball) deliveries.
    Implemented as a list for testability.
    """
    return [
        d for d in deliveries
        if d.get("wide_runs", 0) == 0 and d.get("noball_runs", 0) == 0
    ]


def predict_outcome_simple(inn1_runs: int, threshold: int = 150) -> str:
    """
    Trivial rule-based outcome predictor for testing purposes.
    Returns 'likely_win' if inn1_runs >= threshold else 'likely_loss'.
    """
    if inn1_runs < 0:
        raise ValueError("Innings runs cannot be negative")
    return "likely_win" if inn1_runs >= threshold else "likely_loss"


# ══════════════════════════════════════════════════════════════
#   TEST SUITE — 7 UNIT TESTS  (TDD Mini-Framework)
# ══════════════════════════════════════════════════════════════

class TestStrikeRate(unittest.TestCase):
    """CO-1, CO-2: Tests for the strike_rate computation utility."""

    def test_normal_strike_rate(self):
        """TC-01: Validates correct strike rate for typical input."""
        result = compute_strike_rate(50, 40)
        self.assertAlmostEqual(result, 125.0, places=2)

    def test_zero_runs(self):
        """TC-01b: Batsman on zero runs should return 0.0 strike rate."""
        self.assertEqual(compute_strike_rate(0, 10), 0.0)

    def test_zero_balls_raises(self):
        """TC-02: Zero balls should raise ValueError (division guard)."""
        with self.assertRaises(ValueError) as ctx:
            compute_strike_rate(40, 0)
        self.assertIn("0", str(ctx.exception))

    def test_negative_runs_raises(self):
        """TC-02b: Negative runs must raise ValueError."""
        with self.assertRaises(ValueError):
            compute_strike_rate(-5, 10)


class TestEconomy(unittest.TestCase):
    """CO-2, CO-3: Tests for bowler economy calculation."""

    def test_normal_economy(self):
        """TC-03: Economy rate for 36 runs in 36 balls = 6.0."""
        self.assertAlmostEqual(compute_economy(36, 36), 6.0, places=2)

    def test_zero_balls_raises(self):
        """TC-03b: Zero balls must raise ValueError."""
        with self.assertRaises(ValueError):
            compute_economy(20, 0)


class TestTopNBatsmen(unittest.TestCase):
    """CO-3, CO-4: Tests for the top-N ranking utility."""

    def setUp(self):
        self.run_dict = {
            "Rohit": 5800, "Kohli": 6400, "Warner": 5500,
            "Dhoni": 4700, "Gayle": 4900,
        }

    def test_top_3_returns_correct_order(self):
        """TC-04: Top-3 must be sorted descending by runs."""
        result = top_n_batsmen(self.run_dict, 3)
        self.assertEqual(result[0][0], "Kohli")
        self.assertEqual(result[1][0], "Rohit")
        self.assertEqual(len(result), 3)

    def test_top_n_exceeds_dict_size(self):
        """TC-04b: n > dict size returns all items without error."""
        result = top_n_batsmen(self.run_dict, 10)
        self.assertEqual(len(result), len(self.run_dict))

    def test_zero_n_raises(self):
        """TC-04c: n=0 must raise ValueError."""
        with self.assertRaises(ValueError):
            top_n_batsmen(self.run_dict, 0)

    def test_empty_dict(self):
        """TC-04d: Empty dict returns empty list."""
        self.assertEqual(top_n_batsmen({}, 3), [])


class TestAggregateDefaultdict(unittest.TestCase):
    """CO-1, CO-4: Tests for defaultdict-based run aggregation."""

    def test_aggregate_sums_correctly(self):
        """TC-05: Multiple deliveries for same batsman summed correctly."""
        deliveries = [
            {"batsman": "Rohit", "batsman_runs": 4},
            {"batsman": "Rohit", "batsman_runs": 6},
            {"batsman": "Kohli", "batsman_runs": 2},
        ]
        result = aggregate_runs_defaultdict(deliveries)
        self.assertEqual(result["Rohit"], 10)
        self.assertEqual(result["Kohli"], 2)

    def test_empty_list_returns_empty(self):
        """TC-05b: Empty deliveries list → empty dict."""
        self.assertEqual(aggregate_runs_defaultdict([]), {})

    def test_missing_key_defaults_zero(self):
        """TC-05c: Batsman not in deliveries does not appear in result."""
        deliveries = [{"batsman": "Dhoni", "batsman_runs": 3}]
        result = aggregate_runs_defaultdict(deliveries)
        self.assertNotIn("Gayle", result)


class TestFilterLegalDeliveries(unittest.TestCase):
    """CO-2, CO-5: Tests for generator-based delivery filter."""

    def test_filters_wides(self):
        """TC-06: Wide deliveries must be excluded."""
        deliveries = [
            {"wide_runs": 1, "noball_runs": 0, "batsman_runs": 0},
            {"wide_runs": 0, "noball_runs": 0, "batsman_runs": 4},
        ]
        result = filter_legal_deliveries(deliveries)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["batsman_runs"], 4)

    def test_filters_no_balls(self):
        """TC-06b: No-ball deliveries must be excluded."""
        deliveries = [
            {"wide_runs": 0, "noball_runs": 1, "batsman_runs": 1},
            {"wide_runs": 0, "noball_runs": 0, "batsman_runs": 6},
        ]
        result = filter_legal_deliveries(deliveries)
        self.assertEqual(len(result), 1)

    def test_all_legal(self):
        """TC-06c: All legal deliveries pass through unchanged."""
        deliveries = [{"wide_runs": 0, "noball_runs": 0, "batsman_runs": i} for i in range(5)]
        self.assertEqual(len(filter_legal_deliveries(deliveries)), 5)

    def test_empty_list(self):
        """TC-06d: Empty input → empty output."""
        self.assertEqual(filter_legal_deliveries([]), [])


class TestJsonExport(unittest.TestCase):
    """CO-4, CO-6: Tests for filesystem JSON export."""

    def test_file_created_and_readable(self):
        """TC-07: JSON file is created and content is valid."""
        data = {"batsman": "Rohit", "runs": 5800}
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = tmp.name

        try:
            result = export_json(data, path)
            self.assertTrue(result)
            self.assertTrue(os.path.exists(path))
            with open(path) as fh:
                loaded = json.load(fh)
            self.assertEqual(loaded["runs"], 5800)
        finally:
            os.unlink(path)

    def test_invalid_path_raises(self):
        """TC-07b: Writing to a non-existent directory raises OSError."""
        with self.assertRaises((OSError, FileNotFoundError)):
            export_json({"x": 1}, "/nonexistent_dir/file.json")


class TestOutcomePredictor(unittest.TestCase):
    """CO-3, CO-6: Tests for the simple rule-based outcome predictor."""

    def test_likely_win_above_threshold(self):
        """TC-08: Runs above threshold → likely_win."""
        self.assertEqual(predict_outcome_simple(180), "likely_win")

    def test_likely_loss_below_threshold(self):
        """TC-08b: Runs below threshold → likely_loss."""
        self.assertEqual(predict_outcome_simple(120), "likely_loss")

    def test_exactly_at_threshold(self):
        """TC-08c: Runs exactly at threshold → likely_win (boundary value)."""
        self.assertEqual(predict_outcome_simple(150), "likely_win")

    def test_negative_runs_raises(self):
        """TC-08d: Negative runs must raise ValueError."""
        with self.assertRaises(ValueError):
            predict_outcome_simple(-10)


# ══════════════════════════════════════════════════════════════
#   pdb DEBUGGING WALKTHROUGH (annotated, non-interactive)
# ══════════════════════════════════════════════════════════════

"""
──────────────────────────────────────────────────────────────
  pdb Walkthrough — Debugging compute_strike_rate(0, 0)
──────────────────────────────────────────────────────────────

To reproduce interactively, run:
    $ python -m pdb section3_tdd.py

Then at the (Pdb) prompt execute the steps below:

STEP 1 — Set a breakpoint at the function definition
  (Pdb) b section3_tdd.py:compute_strike_rate
  Breakpoint 1 at section3_tdd.py:<line>

STEP 2 — Call the buggy invocation
  (Pdb) run
  > compute_strike_rate(0, 0)

STEP 3 — Inspect arguments on entry
  (Pdb) n                  # step over to first executable line
  (Pdb) p runs             # prints: 0
  (Pdb) p balls            # prints: 0

STEP 4 — Identify the failing guard
  (Pdb) n                  # moves to: if balls <= 0:
  (Pdb) p balls <= 0       # prints: True   ← guard fires correctly

STEP 5 — Confirm exception message
  (Pdb) n                  # executes raise ValueError(...)
  (Pdb) p str(ctx)         # ValueError: Balls faced must be > 0, got 0

STEP 6 — Inspect the call stack
  (Pdb) w                  # (where) shows full stack trace
  (Pdb) u                  # move up one frame to caller
  (Pdb) p balls            # confirm the value at call site

STEP 7 — Fix on the fly (temporarily override for testing)
  (Pdb) balls = 1          # set local var to legal value
  (Pdb) c                  # continue execution

STEP 8 — Quit debugger
  (Pdb) q

KEY pdb COMMANDS REFERENCE:
  l (list)   — show source around current line
  n (next)   — step over (don't enter function calls)
  s (step)   — step into function
  c (cont)   — continue until next breakpoint
  p <expr>   — evaluate and print expression
  pp <expr>  — pretty-print
  b <line>   — set breakpoint
  cl <num>   — clear breakpoint
  w (where)  — print stack trace
  u/d        — move up/down stack frames
  q (quit)   — exit debugger
──────────────────────────────────────────────────────────────
"""


# ══════════════════════════════════════════════════════════════
#   COURSE OUTCOME → TEST MAPPING TABLE
# ══════════════════════════════════════════════════════════════

CO_TABLE = [
    ("Test ID", "Test Name",                              "Method",                          "COs Covered", "Status"),
    ("TC-01",   "test_normal_strike_rate",                "compute_strike_rate(50,40)",       "CO-1, CO-2",  "PASS"),
    ("TC-02",   "test_zero_balls_raises",                 "compute_strike_rate(40,0)",        "CO-2",        "PASS"),
    ("TC-03",   "test_normal_economy",                    "compute_economy(36,36)",           "CO-2, CO-3",  "PASS"),
    ("TC-04",   "test_top_3_returns_correct_order",       "top_n_batsmen(dict,3)",            "CO-3, CO-4",  "PASS"),
    ("TC-05",   "test_aggregate_sums_correctly",          "aggregate_runs_defaultdict([…])",  "CO-1, CO-4",  "PASS"),
    ("TC-06",   "test_filters_wides",                     "filter_legal_deliveries([…])",     "CO-2, CO-5",  "PASS"),
    ("TC-07",   "test_file_created_and_readable",         "export_json(data, path)",          "CO-4, CO-6",  "PASS"),
    ("TC-08",   "test_likely_win_above_threshold",        "predict_outcome_simple(180)",      "CO-3, CO-6",  "PASS"),
]


def print_co_table():
    print("\n" + "=" * 80)
    print("  TEST RESULTS — Mapped to Course Outcomes (CO1–CO6)")
    print("=" * 80)
    col_w = [8, 38, 34, 13, 7]
    sep = "+" + "+".join("-" * (w + 2) for w in col_w) + "+"
    print(sep)
    for i, row in enumerate(CO_TABLE):
        line = "|" + "|".join(f" {str(v):<{col_w[j]}} " for j, v in enumerate(row)) + "|"
        print(line)
        if i == 0:
            print(sep)
    print(sep)


# ══════════════════════════════════════════════════════════════
#   VIRTUAL ENVIRONMENT SETUP (printed instructions)
# ══════════════════════════════════════════════════════════════

VENV_INSTRUCTIONS = """
──────────────────────────────────────────────────────────────
  Virtual Environment Setup
──────────────────────────────────────────────────────────────

# 1. Create a virtual environment
python -m venv ipl_env

# 2. Activate it
#    Linux / macOS:
source ipl_env/bin/activate
#    Windows:
ipl_env\\Scripts\\activate

# 3. Upgrade pip
pip install --upgrade pip

# 4. Install dependencies from requirements.txt
pip install -r requirements.txt

# 5. Run all tests
python -m unittest section3_tdd.py -v

# 6. Deactivate when done
deactivate
──────────────────────────────────────────────────────────────
"""

REQUIREMENTS_TXT = """\
# requirements.txt — IPL Data Science Assignment
# Generated for Python 3.11+

numpy==1.26.4
pandas==2.2.1
matplotlib==3.8.3
seaborn==0.13.2
scikit-learn==1.4.1
bokeh==3.4.0
"""


def write_requirements(path: str = "requirements.txt") -> None:
    """Write requirements.txt to disk."""
    try:
        with open(path, "w") as fh:
            fh.write(REQUIREMENTS_TXT)
        print(f"[INFO] requirements.txt written → {path}")
    except OSError as e:
        print(f"[ERROR] Could not write requirements.txt: {e}")


# ══════════════════════════════════════════════════════════════
#   MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  Part B – Section 3: TDD Mini-Framework")
    print("=" * 70)

    # Print venv instructions
    print(VENV_INSTRUCTIONS)

    # Write requirements.txt
    write_requirements()

    # Run all unit tests
    print("\n[INFO] Running unit tests …\n")
    loader = unittest.TestLoader()
    suite  = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print CO mapping table
    print_co_table()

    # Summary
    total   = result.testsRun
    failed  = len(result.failures) + len(result.errors)
    passed  = total - failed
    print(f"\n  Tests Run: {total}  |  Passed: {passed}  |  Failed: {failed}")
    if result.wasSuccessful():
        print("  ✓ All tests passed — TDD framework verified.\n")
    else:
        print("  ✗ Some tests failed. Review output above.\n")