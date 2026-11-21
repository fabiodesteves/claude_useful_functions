"""Notebook helpers: table formatting and the swap-in analysis of notebook 03."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from rules import COLOR_RISK, TEMPLATE, simulate_policy

THIRD_PARTY_BINS = [0, 9, 10, 15]
THIRD_PARTY_LABELS = ["7–9", "10", "11–15"]
INTERNAL_BINS = [0, 300, 460, 550, 1000]
INTERNAL_LABELS = ["≤ 300", "301–460", "461–550", "> 550"]
CELL = ["third_party_band", "internal_band"]


def format_pcts(table: pd.DataFrame):
    """Show share and rate columns as percentages.

    A column counts as a percentage when its name contains "pct_", "pd30" or
    "approval".

    Args:
        table: Any table.

    Returns:
        A pandas Styler, ready to display.
    """
    pct_columns = [
        c for c in table.columns if "pct_" in c or "pd30" in c or "approval" in c
    ]
    return table.style.format("{:.2%}", subset=pct_columns, na_rep="")


# Swap-in (notebook 03)
def add_score_bands(sessions: pd.DataFrame) -> pd.DataFrame:
    """Add the third-party and internal score bands that define the risk-grid cells.

    Args:
        sessions: Checkout sessions with `third_party_score` and
            `buyer_customer_scoring`.

    Returns:
        A copy of sessions with `third_party_band` and `internal_band` columns.
        Sessions without a third-party score get a missing band.
    """
    out = sessions.copy()
    out["third_party_band"] = pd.cut(
        out["third_party_score"], THIRD_PARTY_BINS, labels=THIRD_PARTY_LABELS
    )
    out["internal_band"] = pd.cut(
        out["buyer_customer_scoring"], INTERNAL_BINS, labels=INTERNAL_LABELS
    )
    return out


def describe_population(df: pd.DataFrame, total_requested: float) -> dict:
    """Count sessions and amount, and the approval-rate points that amount is worth.

    Args:
        df: A group of sessions.
        total_requested: Amount of all sessions (the approval rate's denominator).

    Returns:
        A dict with sessions, amount and pct_of_requested.
    """
    return {
        "sessions": len(df),
        "amount": df["amount"].sum(),
        "pct_of_requested": df["amount"].sum() / total_requested,
    }


def summarize_cells(
    open_gate: pd.DataFrame,
    pool: pd.DataFrame,
    total_requested: float,
    min_loans: int = 30,
) -> pd.DataFrame:
    """Measure open-gate risk and pool volume per cell of the risk grid.

    Args:
        open_gate: Open-gate loans (outcome known), with score bands.
        pool: Rejected referred sessions that swap-in could approve, with score bands.
        total_requested: Amount of all sessions (the approval rate's denominator).
        min_loans: Cells with fewer open-gate loans are flagged as thin_sample.

    Returns:
        One row per (third_party_band, internal_band) with og_loans, og_amount,
        og_pd30, pool_sessions, pool_amount, pool_pct_of_requested and thin_sample.
    """
    og = open_gate.groupby(CELL, observed=True).agg(
        og_loans=("amount", "size"),
        og_amount=("amount", "sum"),
        og_overdue=("overdue_amount", "sum"),
    )
    og["og_pd30"] = og["og_overdue"] / og["og_amount"]

    in_pool = pool.groupby(CELL, observed=True).agg(
        pool_sessions=("amount", "size"), pool_amount=("amount", "sum")
    )
    in_pool["pool_pct_of_requested"] = in_pool["pool_amount"] / total_requested

    cells = og.join(in_pool, how="outer").fillna(
        {
            "og_loans": 0,
            "pool_sessions": 0,
            "pool_amount": 0,
            "pool_pct_of_requested": 0,
        }
    )
    cells["thin_sample"] = cells["og_loans"] < min_loans
    return cells.drop(columns="og_overdue").astype(
        {"og_loans": int, "pool_sessions": int}
    )


def add_expected_overdue(sessions: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Give every session its cell's open-gate PD30 as expected PD30.

    `simulate_policy` uses `expected_overdue` for swapped-in sessions, which have
    no outcome.

    Args:
        sessions: Checkout sessions with score bands.
        cells: Output of `summarize_cells`.

    Returns:
        A copy of sessions with `expected_pd30` and `expected_overdue`
        (amount × expected_pd30). Missing for sessions without a cell.
    """
    expected = cells["og_pd30"].rename("expected_pd30").reset_index()
    out = sessions.merge(expected, on=CELL, how="left")
    out["expected_overdue"] = out["amount"] * out["expected_pd30"]
    return out


def plot_cell_heatmap(
    cells: pd.DataFrame, column: str, title: str, text_format: str
) -> go.Figure:
    """Plot one column of `summarize_cells` as a third-party × internal score grid.

    Args:
        cells: Output of `summarize_cells`.
        column: Column to show, e.g. "og_pd30".
        title: Chart title.
        text_format: d3 format for the cell labels, e.g. ".1%".

    Returns:
        The plotly figure.
    """
    fig = px.imshow(
        cells[column].unstack("internal_band"),
        text_auto=text_format,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={
            "x": "internal score (buyer_customer_scoring)",
            "y": "third-party score",
            "color": "",
        },
        title=title,
    )
    fig.update_layout(template=TEMPLATE, height=320, coloraxis_showscale=False)
    return fig


def compare_policies(sessions: pd.DataFrame, options: dict) -> pd.DataFrame:
    """Measure the final PD30 and approval rate of each policy option.

    Args:
        sessions: All checkout sessions (with `expected_overdue` if any option
            has swap-in rules).
        options: Option name → (reject_rules, approve_rules), as taken by
            `simulate_policy`.

    Returns:
        One row per option, plus today's baseline, with pd30_after and
        approval_rate_after.
    """
    rows = {"Baseline (today)": simulate_policy(sessions, {}).iloc[-1]}
    for name, (reject_rules, approve_rules) in options.items():
        rows[name] = simulate_policy(sessions, reject_rules, approve_rules).iloc[-1]
    return pd.DataFrame(rows).T[["pd30_after", "approval_rate_after"]].astype(float)


def plot_policy_options(options: pd.DataFrame, target_pd30: float) -> go.Figure:
    """Plot PD30 against approval rate for each policy option.

    Args:
        options: Output of `compare_policies`.
        target_pd30: PD30 target, drawn as a dashed line.

    Returns:
        The plotly figure.
    """
    fig = px.scatter(
        options.reset_index(names="option"),
        x="approval_rate_after",
        y="pd30_after",
        text="option",
        title="PD30 vs. approval rate by policy option",
    )
    fig.update_traces(
        marker={"size": 12, "color": COLOR_RISK}, textposition="top center"
    )
    fig.add_hline(
        y=target_pd30,
        line_dash="dash",
        line_width=1,
        annotation_text=f"PD30 target {target_pd30:.1%}",
    )
    fig.add_vline(
        x=options.loc["Baseline (today)", "approval_rate_after"],
        line_dash="dot",
        line_width=1,
        annotation_text="today's approval",
    )
    fig.update_xaxes(tickformat=".0%", title="approval rate (amount)")
    fig.update_yaxes(tickformat=".1%", title="PD30", rangemode="tozero")
    fig.update_layout(template=TEMPLATE, height=450)
    return fig
