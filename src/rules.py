"""Helpers to find risk drivers, pick thresholds and simulate credit-policy rules.

Workflow: find_best_predictors → find_best_thresholds → fit_rule_tree (combine
2–3 features) → simulate_policy (PD30 and approval rate after the rules).

Conventions:
    loans: issued loans only, one row per loan, with `amount` and `overdue_amount`.
    sessions: every checkout session, approved and rejected. Needed whenever the
        approval rate matters, because its denominator includes rejections.

Every risk number is amount-weighted, like the brief's PD30:
PD30 = overdue amount / issued amount. This equals `calculate_pd30` because
amount_paid + overdue_amount = amount for every loan.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

AMOUNT = "amount"
OVERDUE = "overdue_amount"
COLOR_RISK = "#2a78d6"
COLOR_VOLUME = "#b4b2a9"
TEMPLATE = "plotly_white"
# Half-percent steps: risk is often concentrated in the far tail
PERCENTILES = np.arange(0.5, 100, 0.5)


def split_by_customer(
    df: pd.DataFrame, test_size: float = 0.3, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into train and test so that each customer lands on one side only.

    A plain row split would put a repeat customer in both halves, and a rule could
    look stable just because it memorised that customer.

    Args:
        df: Any table with a `customer_id` column.
        test_size: Share of customers sent to the test set.
        seed: Random seed, for a reproducible split.

    Returns:
        The (train, test) tables.
    """
    customers = pd.Series(df["customer_id"].unique())
    test_customers = customers.sample(frac=test_size, random_state=seed)
    is_test = df["customer_id"].isin(test_customers)
    return df[~is_test], df[is_test]


def _is_numeric(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(
        values
    )


def _add_risk_kpis(
    table: pd.DataFrame, total_amount: float, total_overdue: float
) -> pd.DataFrame:
    """Add share, PD30 and lift columns to a table with `amount` and `overdue` sums."""
    table["pct_amount"] = table["amount"] / total_amount
    table["pct_overdue"] = table["overdue"] / total_overdue
    table["pd30"] = table["overdue"] / table["amount"]
    table["lift"] = table["pd30"] / (total_overdue / total_amount)
    return table


# 1. Find predictors
def find_best_predictors(
    loans: pd.DataFrame,
    features: list[str],
    target_col: str = "risk_flag",
    n: int = 10,
    folds: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Rank features by how well each one, on its own, predicts the target.

    For every feature, a small random forest is trained on that feature alone.
    Cross-validation scores each loan with a model that never saw it, so a feature
    can't look good by memorising the data. Categorical features are passed as
    integer codes (a forest can isolate any category with a few splits); missing
    values become -1. Loans are weighted by amount, both when training and when
    scoring, so the ranking reflects PD30 rather than the share of loans overdue.

    Args:
        loans: Issued loans.
        features: Candidate features, numeric or categorical.
        target_col: Binary target column (1 = risky).
        n: How many of the best features to return.
        folds: Number of cross-validation folds.
        seed: Random seed.

    Returns:
        Gini (= 2·AUC − 1, amount-weighted) per feature, best first, top `n`.
        0 means no predictive power, 1 means perfect separation.
    """
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        min_samples_leaf=0.01,  # each leaf holds >= 1% of loans: no tiny, noisy leaves
        n_jobs=-1,
        random_state=seed,
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    target = loans[target_col]

    scores = {}
    for feature in features:
        values = loans[feature]
        if pd.api.types.is_numeric_dtype(values):
            x = values.astype(float).fillna(-1)
        else:
            x = values.astype("category").cat.codes
        predicted = cross_val_predict(
            model,
            x.to_frame(),
            target,
            cv=cv,
            method="predict_proba",
            params={"sample_weight": loans[AMOUNT].to_numpy()},
        )[:, 1]
        auc = roc_auc_score(target, predicted, sample_weight=loans[AMOUNT])
        scores[feature] = 2 * auc - 1
    return pd.Series(scores, name="gini").sort_values(ascending=False).head(n)


def bin_feature(
    values: pd.Series, n_bins: int = 10, special_values: tuple = ()
) -> pd.Series:
    """Label every value with its bin, ready for a group-by.

    Categorical and boolean values, and numeric features with at most `n_bins`
    distinct values, keep one bin per value. Other numeric features get quantile
    (equal-count) bins. Special values (e.g. the default score 488) and missing
    values get their own bins, so they don't distort the bin they'd fall into.

    Args:
        values: The feature column.
        n_bins: Number of quantile bins for numeric features.
        special_values: Numeric values to keep in a bin of their own.

    Returns:
        An ordered categorical: numeric bins ascending, then specials, then missing.
    """
    if not _is_numeric(values):
        return values.astype("string").fillna("missing").astype("category")

    numbers = values.astype(float)
    is_special = numbers.isin(special_values)
    regular = numbers.where(~is_special)

    if regular.nunique() <= n_bins:
        order = [f"{v:g}" for v in sorted(regular.dropna().unique())]
        labels = regular.map(lambda v: f"{v:g}", na_action="ignore")
    else:
        _, edges = pd.qcut(regular, q=n_bins, retbins=True, duplicates="drop")
        order = [f"[{edges[0]:g}, {edges[1]:g}]"] + [
            f"({lo:g}, {hi:g}]" for lo, hi in pairwise(edges[1:])
        ]
        labels = pd.cut(regular, bins=edges, labels=order, include_lowest=True)

    labels = labels.astype("object")
    labels[is_special] = numbers[is_special].map(lambda v: f"{v:g} (special)")
    labels[numbers.isna()] = "missing"
    order += sorted(labels[is_special].unique()) + ["missing"] * int(
        numbers.isna().any()
    )
    return pd.Series(
        pd.Categorical(labels, categories=order, ordered=True), index=values.index
    )


def summarize_risk_by_bin(
    loans: pd.DataFrame, feature: str, n_bins: int = 10, special_values: tuple = ()
) -> pd.DataFrame:
    """Measure volume and risk in each bin of a feature.

    Args:
        loans: Issued loans.
        feature: Column to bin (see `bin_feature`).
        n_bins: Number of quantile bins for numeric features.
        special_values: Numeric values to keep in a bin of their own.

    Returns:
        One row per bin with n_loans, pct_amount (share of issued amount),
        pct_overdue (share of overdue amount), pd30 and lift (bin PD30 / portfolio
        PD30; 2.0 means twice as risky as average).
    """
    bins = bin_feature(loans[feature], n_bins, special_values).rename("bin")
    table = loans.groupby(bins, observed=True).agg(
        n_loans=(AMOUNT, "size"), amount=(AMOUNT, "sum"), overdue=(OVERDUE, "sum")
    )
    table = _add_risk_kpis(table, loans[AMOUNT].sum(), loans[OVERDUE].sum())
    return table.drop(columns=["amount", "overdue"]).reset_index()


def plot_risk_by_feature(
    loans: pd.DataFrame, feature: str, n_bins: int = 10, special_values: tuple = ()
) -> go.Figure:
    """Plot PD30 per bin (top) and the share of issued amount per bin (bottom).

    Numeric bins keep their natural order, so the trend is visible. Categories are
    sorted from riskiest to safest.

    Args:
        loans: Issued loans.
        feature: Column to plot.
        n_bins: Number of quantile bins for numeric features.
        special_values: Numeric values to keep in a bin of their own.

    Returns:
        The plotly figure.
    """
    table = summarize_risk_by_bin(loans, feature, n_bins, special_values)
    if not _is_numeric(loans[feature]):
        table = table.sort_values("pd30", ascending=False)
    labels = table["bin"].astype(str)
    portfolio_pd30 = loans[OVERDUE].sum() / loans[AMOUNT].sum()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05
    )
    fig.add_bar(
        x=labels,
        y=table["pd30"],
        marker_color=COLOR_RISK,
        customdata=table[["pct_amount", "n_loans", "lift"]],
        hovertemplate="%{x}<br>PD30 %{y:.2%} · lift %{customdata[2]:.1f}×"
        "<br>%{customdata[0]:.1%} of amount · %{customdata[1]:,} loans<extra></extra>",
        row=1,
        col=1,
    )
    fig.add_bar(
        x=labels,
        y=table["pct_amount"],
        marker_color=COLOR_VOLUME,
        hovertemplate="%{x}<br>%{y:.1%} of issued amount<extra></extra>",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=portfolio_pd30,
        line_dash="dash",
        line_width=1,
        annotation_text=f"portfolio {portfolio_pd30:.1%}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="PD30", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="% amount", tickformat=".0%", row=2, col=1)
    fig.update_xaxes(type="category")  # keep labels like "7" or "488" as categories
    fig.update_layout(
        title=feature, template=TEMPLATE, showlegend=False, height=420, bargap=0.3
    )
    return fig


# 2. Find thresholds
def calculate_threshold_curve(
    loans: pd.DataFrame,
    feature: str,
    percentiles: np.ndarray = PERCENTILES,
) -> pd.DataFrame:
    """Measure the segment below (`<=`) and above (`>=`) every percentile of a feature.

    Missing values are never part of a segment.

    Args:
        loans: Issued loans.
        feature: Numeric column to cut.
        percentiles: Percentiles to try as thresholds.

    Returns:
        One row per (threshold, side) with pct_amount_removed and
        pct_overdue_removed (share of issued and overdue amount in the segment),
        segment_pd30, and pd30_after (portfolio PD30 if the segment were declined).
    """
    values = loans[feature].astype(float)
    total_amount, total_overdue = loans[AMOUNT].sum(), loans[OVERDUE].sum()
    rows = []
    for threshold in np.unique(np.nanpercentile(values, percentiles)):
        for side, in_segment in (
            ("<=", values <= threshold),
            (">=", values >= threshold),
        ):
            amount = loans.loc[in_segment, AMOUNT].sum()
            if amount == total_amount:  # nothing would be left to measure
                continue
            overdue = loans.loc[in_segment, OVERDUE].sum()
            rows.append(
                {
                    "feature": feature,
                    "side": side,
                    "threshold": threshold,
                    "pct_amount_removed": amount / total_amount,
                    "pct_overdue_removed": overdue / total_overdue,
                    "segment_pd30": overdue / amount,
                    "pd30_after": (total_overdue - overdue) / (total_amount - amount),
                }
            )
    return pd.DataFrame(rows)


def find_best_thresholds(
    loans: pd.DataFrame, features: list[str], min_share: float = 0.02
) -> pd.DataFrame:
    """Find, for each numeric feature, the riskiest tail with enough volume.

    Args:
        loans: Issued loans.
        features: Numeric columns to cut.
        min_share: Smallest segment worth a rule, as a share of issued amount.

    Returns:
        One row per feature, indexed by the rule (e.g. "age <= 21"), riskiest first.
        Columns as in `calculate_threshold_curve`.
    """
    best = []
    for feature in features:
        curve = calculate_threshold_curve(loans, feature)
        eligible = curve[curve["pct_amount_removed"] >= min_share]
        best.append(eligible.loc[eligible["segment_pd30"].idxmax()])
    table = pd.DataFrame(best)
    table["rule"] = (
        table["feature"]
        + " "
        + table["side"]
        + " "
        + table["threshold"].map("{:g}".format)
    )
    return (
        table.set_index("rule")
        .drop(columns=["feature", "side", "threshold"])
        .sort_values("segment_pd30", ascending=False)
    )


def plot_threshold_curve(
    curve: pd.DataFrame,
    side: str,
    max_share: float = 0.3,
    target_pd30: float | None = None,
) -> go.Figure:
    """Plot the trade-off of every threshold against the volume it declines.

    Left: PD30 inside the declined segment. Right: portfolio PD30 left after
    declining it. The elbow on the right is where extra declines stop paying off.

    Args:
        curve: Output of `calculate_threshold_curve`.
        side: "<=" (decline the low tail) or ">=" (decline the high tail).
        max_share: Show thresholds declining up to this share of issued amount.
        target_pd30: Optional target, drawn as a dashed line on the right panel.

    Returns:
        The plotly figure.
    """
    data = curve[(curve["side"] == side) & (curve["pct_amount_removed"] <= max_share)]
    feature = data["feature"].iloc[0]
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_xaxes=True,
        subplot_titles=[
            "PD30 of the declined segment",
            "Portfolio PD30 after declining it",
        ],
    )
    for col, column in ((1, "segment_pd30"), (2, "pd30_after")):
        fig.add_scatter(
            x=data["pct_amount_removed"],
            y=data[column],
            mode="lines",
            line={"color": COLOR_RISK, "width": 2},
            customdata=data["threshold"],
            hovertemplate=f"{feature} {side} %{{customdata:g}}"
            "<br>declines %{x:.1%} of amount<br>PD30 %{y:.2%}<extra></extra>",
            row=1,
            col=col,
        )
    if target_pd30 is not None:
        fig.add_hline(
            y=target_pd30,
            line_dash="dash",
            line_width=1,
            annotation_text=f"target {target_pd30:.1%}",
            annotation_position="top right",
            row=1,
            col=2,
        )
    fig.update_xaxes(
        title_text=f"% of issued amount declined ({feature} {side} t)", tickformat=".0%"
    )
    fig.update_yaxes(tickformat=".1%")
    fig.update_layout(template=TEMPLATE, showlegend=False, height=380)
    return fig


# 3. Combine features
def _encode_for_tree(
    loans: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """One-hot encode categoricals and turn booleans into 0/1.

    Returns:
        The encoded table, and for every 0/1 column its readable conditions
        (when the column is 1, when it is 0).
    """
    columns, conditions = {}, {}
    for feature in features:
        values = loans[feature]
        if values.isna().any():
            raise ValueError(f"{feature} has missing values: fill or drop it first")
        if _is_numeric(values):
            columns[feature] = values.astype(float)
        elif pd.api.types.is_bool_dtype(values):
            columns[feature] = values.astype(float)
            conditions[feature] = (f"{feature} == True", f"{feature} == False")
        else:
            for category in values.unique():
                category = category.item() if hasattr(category, "item") else category
                name = f"{feature}={category}"
                columns[name] = (values == category).astype(float)
                conditions[name] = (
                    f"{feature} == {category!r}",
                    f"{feature} != {category!r}",
                )
    return pd.DataFrame(columns, index=loans.index), conditions


def _describe_leaves(
    model: DecisionTreeRegressor, columns, conditions
) -> dict[int, str]:
    """Write the path to each leaf as a pandas query string."""
    tree = model.tree_
    rules = {}

    def walk(node: int, path: list[str]) -> None:
        if tree.children_left[node] == -1:
            rules[node] = " and ".join(path) or "all loans"
            return
        column = columns[tree.feature[node]]
        if column in conditions:
            right, left = conditions[column]
        else:
            threshold = tree.threshold[node]
            left, right = f"{column} <= {threshold:g}", f"{column} > {threshold:g}"
        walk(tree.children_left[node], path + [left])
        walk(tree.children_right[node], path + [right])

    walk(0, [])
    return rules


def _summarize_leaves(
    model, x: pd.DataFrame, loans: pd.DataFrame, rules: dict
) -> pd.DataFrame:
    leaf = pd.Series(model.apply(x), index=loans.index).map(rules).rename("rule")
    table = loans.groupby(leaf).agg(
        n_loans=(AMOUNT, "size"), amount=(AMOUNT, "sum"), overdue=(OVERDUE, "sum")
    )
    table = _add_risk_kpis(table, loans[AMOUNT].sum(), loans[OVERDUE].sum())
    return table.drop(columns=["amount", "overdue"]).sort_values(
        "pd30", ascending=False
    )


def fit_rule_tree(
    train: pd.DataFrame,
    features: list[str],
    test: pd.DataFrame | None = None,
    max_depth: int = 2,
    min_leaf_share: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit a shallow decision tree and return its leaves as candidate rules.

    The target is overdue_amount / amount, weighted by amount, so each leaf's
    value is exactly that segment's PD30. (With a 0/1 target, the tree's
    squared-error criterion is proportional to Gini impurity, so this is a
    classification tree in disguise.)

    Args:
        train: Issued loans to learn from.
        features: Columns to combine. Numeric, boolean or categorical; no missing
            values (leave sparse columns like third_party_score out).
        test: Optional held-out loans; adds pct_amount_test and pd30_test columns
            to check each leaf holds out of sample.
        max_depth: Maximum conditions per rule (2–3 keeps rules business-friendly).
        min_leaf_share: Smallest leaf, as a share of issued amount.
        seed: Random seed.

    Returns:
        One row per leaf, riskiest first, indexed by the rule as a pandas query
        string (ready for `simulate_policy`), with n_loans, pct_amount,
        pct_overdue, pd30 and lift.
    """
    x_train, conditions = _encode_for_tree(train, features)
    model = DecisionTreeRegressor(
        max_depth=max_depth, min_weight_fraction_leaf=min_leaf_share, random_state=seed
    )
    model.fit(x_train, train[OVERDUE] / train[AMOUNT], sample_weight=train[AMOUNT])
    rules = _describe_leaves(model, x_train.columns, conditions)

    leaves = _summarize_leaves(model, x_train, train, rules)
    if test is not None:
        x_test = _encode_for_tree(test, features)[0].reindex(
            columns=x_train.columns, fill_value=0
        )
        on_test = _summarize_leaves(model, x_test, test, rules)
        leaves = leaves.join(on_test[["pct_amount", "pd30"]].add_suffix("_test"))
    return leaves


# 4. Measure segments and policies
def summarize_segments(
    loans: pd.DataFrame, by: str | list[str], min_loans: int = 20
) -> pd.DataFrame:
    """Measure risk per segment, ranked by overdue amount (where the money is lost).

    Useful for fraud, which shows up as concentration: a few merchants or customer
    profiles holding a large share of the overdue amount at a very high PD30.

    Args:
        loans: Issued loans.
        by: Column(s) defining the segments.
        min_loans: Hide segments with fewer loans than this.

    Returns:
        One row per segment with n_loans, n_customers, overdue, pct_amount,
        pct_overdue, pd30 and lift.
    """
    table = loans.groupby(by, observed=True).agg(
        n_loans=(AMOUNT, "size"),
        n_customers=("customer_id", "nunique"),
        amount=(AMOUNT, "sum"),
        overdue=(OVERDUE, "sum"),
    )
    table = _add_risk_kpis(table, loans[AMOUNT].sum(), loans[OVERDUE].sum())
    table = table[table["n_loans"] >= min_loans]
    return table.drop(columns="amount").sort_values("overdue", ascending=False)


def simulate_policy(
    sessions: pd.DataFrame,
    reject_rules: dict[str, str],
    approve_rules: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Apply reject rules, then swap-in (approve) rules, in order, and measure the impact.

    Each row is one step of a waterfall: it counts only the sessions its rule changes
    on top of the rules above it, and pd30_after / approval_rate_after are cumulative.

    - Reject rules turn approved sessions into rejections.
    - Approve rules turn currently rejected sessions into loans, except those hit by
      a reject rule. These sessions have no outcome, so their overdue amount comes
      from an `expected_overdue` column (amount × the PD30 expected for them).

    Args:
        sessions: All checkout sessions, approved and rejected.
        reject_rules: Rule name → pandas query string, e.g. {"R1": "age <= 21"}.
        approve_rules: Optional swap-in rules, same format.

    Returns:
        A Baseline row, then one row per rule with: action, condition, n_loans and
        pct_amount (loans removed or added, as a share of baseline issued amount),
        segment_pd30 (their actual or expected PD30), pd30_after and
        approval_rate_after.
    """
    amount = sessions[AMOUNT]
    issued = sessions["is_issued"].copy()
    overdue = sessions[OVERDUE].where(issued)
    if approve_rules:
        overdue = overdue.fillna(sessions["expected_overdue"])
    baseline_issued = amount[issued].sum()
    hit_by_reject_rule = pd.Series(False, index=sessions.index)

    def describe_step(name: str, action: str, condition: str, changed: pd.Series):
        return {
            "rule": name,
            "action": action,
            "condition": condition,
            "n_loans": changed.sum(),
            "pct_amount": amount[changed].sum() / baseline_issued,
            "segment_pd30": overdue[changed].sum() / amount[changed].sum()
            if changed.any()
            else np.nan,
            "pd30_after": overdue[issued].sum() / amount[issued].sum(),
            "approval_rate_after": amount[issued].sum() / amount.sum(),
        }

    rows = [describe_step("Baseline", "", "", issued & False)]
    for name, condition in reject_rules.items():
        hit = sessions.eval(condition, engine="python").fillna(False).astype(bool)
        changed = hit & issued
        issued &= ~hit
        hit_by_reject_rule |= hit
        rows.append(describe_step(name, "reject", condition, changed))

    for name, condition in (approve_rules or {}).items():
        hit = sessions.eval(condition, engine="python").fillna(False).astype(bool)
        changed = hit & ~issued & ~hit_by_reject_rule
        if overdue[changed].isna().any():
            raise ValueError(
                f"{name}: some swapped-in sessions have no expected_overdue"
            )
        issued |= changed
        rows.append(describe_step(name, "approve", condition, changed))

    table = pd.DataFrame(rows).set_index("rule")
    table.loc["Baseline", ["n_loans", "pct_amount", "segment_pd30"]] = np.nan
    return table.astype({"n_loans": "Int64"})
