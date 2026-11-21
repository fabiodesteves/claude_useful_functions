"""Export every number and chart series used in the case-study deck to one JSON file.

The deck never hard-codes a result: it is filled from this file, and this file is
rebuilt from the cleaned data with the same functions the notebooks use. Re-run it
whenever the data or a rule changes:

    uv run python scripts/export_deck_numbers.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helpers import (  # noqa: E402
    add_expected_overdue,
    add_score_bands,
    compare_policies,
    describe_population,
    summarize_cells,
)
from processing import calculate_approval_rate, calculate_pd30  # noqa: E402
from rules import (  # noqa: E402
    calculate_threshold_curve,
    find_best_predictors,
    fit_rule_tree,
    simulate_policy,
    split_by_customer,
    summarize_risk_by_bin,
    summarize_segments,
)

DATA_PATH = ROOT / "data/processed/sessions_clean.parquet"
OUT_PATH = ROOT / "reports/deck_numbers.json"
TARGET_PD30 = 0.018
MIN_SHARE = 0.02

FEATURES = [
    "buyer_customer_scoring",
    "third_party_score",
    "buyer_loans_days_overdue_max",
    "amount",
    "age",
    "merchant_category",
    "country_code",
    "nationality_code",
    "gender",
    "session_customer_type",
    "is_default_score",
    "customer_profile_inconsistent",
]

# Rules, exactly as in notebooks 02 and 03
R1 = "buyer_customer_scoring <= 300"
R2 = "buyer_customer_scoring <= 460 and amount <= 800"
F1 = "merchant_group_id == '1dc4207b-40c4-48e9-9d01-9f863b6718f9'"
T1 = "third_party_score <= 9"
T2 = "third_party_score == 10 and buyer_customer_scoring <= 460"
FIRST_ATTEMPT = "is_repeat_rejection == False"
NOTEBOOK_02_RULES = {"R1": R1, "R2": R2, "F1": F1}
REJECT_RULES = {"R1": R1, "T1": T1, "T2": T2, "F1": F1}
SWAP_IN_RULES = {
    "S1": f"{FIRST_ATTEMPT} and third_party_score >= 11 and buyer_customer_scoring > 460",
    "S2": f"{FIRST_ATTEMPT} and third_party_score == 10 and buyer_customer_scoring > 460",
    "S3": f"{FIRST_ATTEMPT} and third_party_score >= 11 "
    "and buyer_customer_scoring > 300 and buyer_customer_scoring <= 460",
}
POLICY_OPTIONS = {
    "A": (NOTEBOOK_02_RULES, {}),
    "B": (REJECT_RULES, {}),
    "C": (REJECT_RULES, SWAP_IN_RULES),
    "D": (REJECT_RULES | {"R2": R2}, SWAP_IN_RULES),
}


def load_sessions() -> pd.DataFrame:
    """Load the cleaned sessions with the same dtypes and bands as notebooks 02–03.

    Returns:
        All checkout sessions, with score bands and expected overdue for swap-in.
    """
    sessions = pd.read_parquet(DATA_PATH)
    sessions["third_party_score"] = sessions["third_party_score"].astype("float")
    for col in ["country_code", "nationality_code"]:
        sessions[col] = sessions[col].astype("category")
    return add_score_bands(sessions)


def summarize_countries(sessions: pd.DataFrame) -> list[dict]:
    """Measure volume, approval and risk per country (the brief's first hint).

    Args:
        sessions: All checkout sessions.

    Returns:
        One dict per country with requested and issued share, approval rate,
        PD30, average ticket and share of overdue amount.
    """
    loans = sessions[sessions["is_issued"]]
    rows = []
    for country, group in sessions.groupby("country_code", observed=True):
        issued = group[group["is_issued"]]
        rows.append(
            {
                "country": str(country),
                "pct_requested": group["amount"].sum() / sessions["amount"].sum(),
                "pct_issued": issued["amount"].sum() / loans["amount"].sum(),
                "pct_overdue": issued["overdue_amount"].sum()
                / loans["overdue_amount"].sum(),
                "approval_rate": calculate_approval_rate(group),
                "pd30": calculate_pd30(issued),
                "avg_ticket": issued["amount"].mean(),
                "n_loans": len(issued),
            }
        )
    return sorted(rows, key=lambda r: -r["pct_issued"])


def convert_table(table: pd.DataFrame, index_name: str = "label") -> list[dict]:
    """Turn a table into JSON-ready records, keeping the index as a column.

    Args:
        table: Any table.
        index_name: Name for the index column.

    Returns:
        A list of row dicts with NaN as None.
    """
    out = table.reset_index(names=index_name)
    out = out.astype(object).where(out.notna(), None)
    return out.to_dict(orient="records")


def build_numbers() -> dict:
    """Recompute every deck number from the cleaned data.

    Returns:
        A dict of sections, one per slide topic.
    """
    sessions = load_sessions()
    total_requested = sessions["amount"].sum()
    loans = sessions[sessions["is_issued"]].copy()
    loans["risk_flag"] = loans["is_overdue"].astype(int)

    train_sessions, test_sessions = split_by_customer(sessions, test_size=0.3)
    train = loans[loans["customer_id"].isin(train_sessions["customer_id"])]
    test = loans[loans["customer_id"].isin(test_sessions["customer_id"])]

    numbers = {
        "baseline": {
            "pd30": calculate_pd30(loans),
            "approval_rate": calculate_approval_rate(sessions),
            "approval_rate_no_open_gate": calculate_approval_rate(
                sessions.assign(
                    decision=sessions["decision"].mask(
                        sessions["open_gate_status"], "rejected"
                    )
                )
            ),
            "approval_rate_no_repeats": calculate_approval_rate(
                sessions[~sessions["is_repeat_rejection"]]
            ),
            "n_sessions": len(sessions),
            "n_loans": len(loans),
            "n_customers": sessions["customer_id"].nunique(),
            "issued_amount": loans["amount"].sum(),
            "overdue_amount": loans["overdue_amount"].sum(),
            "requested_amount": total_requested,
            "pct_overdue_paid_zero": (
                loans.loc[loans["is_overdue"], "amount_paid"].eq(0).mean()
            ),
        },
        "countries": summarize_countries(sessions),
    }

    # EDA: risk profiles of the main dimensions
    numbers["profiles"] = {
        feature: convert_table(
            summarize_risk_by_bin(loans, feature, n_bins=n_bins, special_values=special),
            "index",
        )
        for feature, n_bins, special in [
            ("buyer_customer_scoring", 10, (488,)),
            ("merchant_category", 10, ()),
            ("amount", 10, ()),
            ("age", 6, ()),
            ("gender", 10, ()),
            ("third_party_score", 10, ()),
        ]
    }

    # Find predictors and thresholds (train customers only, as in notebook 02)
    numbers["predictors"] = (
        find_best_predictors(train, FEATURES, n=len(FEATURES)).round(4).to_dict()
    )
    curve = calculate_threshold_curve(train, "buyer_customer_scoring")
    low_tail = curve[(curve["side"] == "<=") & (curve["pct_amount_removed"] <= 0.25)]
    numbers["score_curve"] = convert_table(low_tail.drop(columns=["feature", "side"]))

    residual_train = train[train["buyer_customer_scoring"] > 300]
    residual_test = test[test["buyer_customer_scoring"] > 300]
    tree_features = [f for f in FEATURES if f != "third_party_score"]
    numbers["residual_leaves"] = convert_table(
        fit_rule_tree(
            residual_train, tree_features, test=residual_test, max_depth=2,
            min_leaf_share=MIN_SHARE,
        ),
        "rule",
    )

    # Fraud in country 2
    country_2 = loans[loans["country_code"] == 2]
    numbers["fraud"] = {
        "categories": convert_table(
            summarize_segments(country_2, "merchant_category", min_loans=10), "segment"
        ),
        "merchants": convert_table(
            summarize_segments(country_2, "merchant_group_id", min_loans=10).head(8),
            "segment",
        ),
    }
    ring = sessions[sessions["merchant_group_id"] == "1dc4207b-40c4-48e9-9d01-9f863b6718f9"]
    ring_loans = ring[ring["is_issued"]]
    profile = ring_loans[
        (ring_loans["nationality_code"] == 3) & (ring_loans["gender"] == "M")
    ]
    numbers["fraud"]["ring"] = {
        "sessions": len(ring),
        "loans": len(ring_loans),
        "pd30": calculate_pd30(ring_loans),
        "profile_loans": len(profile),
        "profile_overdue_loans": int(profile["is_overdue"].sum()),
        "profile_age_min": int(profile["age"].min()),
        "profile_age_max": int(profile["age"].max()),
        "profile_median_score": float(profile["buyer_customer_scoring"].median()),
        "profile_pct_new": float((profile["session_customer_type"] == "new").mean()),
    }

    # Open gate and swap-in grid
    is_referred = sessions["third_party_score"].notna()
    open_gate = sessions[sessions["open_gate_status"] & is_referred]
    pool = sessions[is_referred & sessions["decision"].eq("rejected")]
    pool_first = pool[~pool["is_repeat_rejection"]]
    cells = summarize_cells(open_gate, pool_first, total_requested)
    numbers["open_gate"] = {
        "populations": {
            "open_gate": describe_population(open_gate, total_requested),
            "pool": describe_population(pool, total_requested),
            "pool_first_attempts": describe_population(pool_first, total_requested),
        },
        "open_gate_pd30": calculate_pd30(open_gate),
        "score_correlation": open_gate[["third_party_score", "buyer_customer_scoring"]]
        .corr(method="spearman")
        .iloc[0, 1],
        "cells": convert_table(cells.reset_index(), "i"),
    }

    # Policy simulation
    sessions = add_expected_overdue(sessions, cells)
    waterfall = simulate_policy(sessions, REJECT_RULES, SWAP_IN_RULES)
    numbers["waterfall_c"] = convert_table(waterfall.drop(columns="condition"), "rule")
    numbers["waterfall_a"] = convert_table(
        simulate_policy(sessions, NOTEBOOK_02_RULES).drop(columns="condition"), "rule"
    )

    train_sessions, test_sessions = split_by_customer(sessions, test_size=0.3)
    numbers["options"] = {
        "all": convert_table(compare_policies(sessions, POLICY_OPTIONS), "option"),
        "train": convert_table(compare_policies(train_sessions, POLICY_OPTIONS), "option"),
        "test": convert_table(compare_policies(test_sessions, POLICY_OPTIONS), "option"),
    }

    # Are the swap-in cells' PD30 estimates stable across customer halves?
    cell_check = {}
    for half, half_sessions in [("train", train_sessions), ("test", test_sessions)]:
        half_open_gate = open_gate[open_gate["customer_id"].isin(half_sessions["customer_id"])]
        half_cells = summarize_cells(half_open_gate, pool_first, total_requested)
        cell_check[half] = convert_table(
            half_cells[["og_loans", "og_pd30"]].reset_index(), "i"
        )
    numbers["swap_in_cell_check"] = cell_check

    # Business impact: overdue amount at today's volume vs. under option C
    final = waterfall.iloc[-1]
    issued_after = final["approval_rate_after"] * total_requested
    overdue_after = final["pd30_after"] * issued_after
    numbers["impact_c"] = {
        "issued_before": loans["amount"].sum(),
        "issued_after": issued_after,
        "overdue_before": loans["overdue_amount"].sum(),
        "overdue_after": overdue_after,
        "overdue_avoided": loans["overdue_amount"].sum() - overdue_after,
        "volume_given_up": loans["amount"].sum() - issued_after,
    }
    return numbers


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(build_numbers(), indent=1, default=float))
    print(f"Saved → {OUT_PATH.relative_to(ROOT)}")
