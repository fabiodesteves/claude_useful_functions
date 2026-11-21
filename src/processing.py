"""Helpers for ingesting, validating and measuring the Tabby case-study data."""

from dataclasses import dataclass, field

import pandas as pd


# Cleaning
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with snake_case column names.

    Example: "3rd Party Score" -> "3rd_party_score", "Nationality_Code" -> "nationality_code".

    Args:
        df: Table with raw column names.

    Returns:
        A copy of df with normalised column names.
    """
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^0-9a-z]+", "_", regex=True)
        .str.strip("_")
    )
    return out


# Profiling & validation
def profile_columns(
    df: pd.DataFrame, near_zero_threshold: float = 99.0
) -> pd.DataFrame:
    """Profile every column: dtype, missingness, cardinality and dominance of the top value.

    Args:
        df: Table to profile.
        near_zero_threshold: Percentage of rows the top value must cover to flag
            the column as near-zero-variance.

    Returns:
        One row per column with dtype, n_missing, pct_missing, n_unique, top_value,
        top_share_pct, zero_variance (a single distinct value, useless as a
        feature) and near_zero_variance (top value covers >= near_zero_threshold%).
    """
    rows = []
    for col in df.columns:
        s = df[col]
        counts = s.value_counts(dropna=True)
        n_present = s.notna().sum()
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "pct_missing": 100 * s.isna().mean(),
                "n_unique": int(s.nunique(dropna=True)),
                "top_value": counts.index[0] if len(counts) else None,
                "top_share_pct": 100 * counts.iloc[0] / n_present
                if n_present
                else float("nan"),
            }
        )
    out = pd.DataFrame(rows).set_index("column")
    out["zero_variance"] = out["n_unique"] <= 1
    out["near_zero_variance"] = out["top_share_pct"] >= near_zero_threshold
    return out.round(2)


@dataclass
class ValidationLog:
    """Collect data checks, printing each as it runs, to summarise at the end.

    Attributes:
        results: One dict per check with its name, status (PASS / WARN / FAIL)
            and detail.
    """

    results: list = field(default_factory=list)

    def check(
        self, name: str, passed: bool, detail: str = "", severity: str = "error"
    ) -> None:
        """Record and print the result of one check.

        Args:
            name: What is being checked.
            passed: Whether the check passed.
            detail: Extra context printed next to the result.
            severity: "error" if the data can't be trusted when this fails, "warn"
                for a known quirk that is documented and handled, not a blocker.
        """
        status = "PASS" if passed else ("FAIL" if severity == "error" else "WARN")
        icon = {"PASS": "✅", "WARN": "⚠️ ", "FAIL": "❌"}[status]
        self.results.append({"check": name, "status": status, "detail": detail})
        print(f"{icon} {name}" + (f"  —  {detail}" if detail else ""))

    def summarize(self) -> pd.DataFrame:
        """Return all recorded checks as a table, one row per check."""
        return pd.DataFrame(self.results)


# Business metrics (both amount-weighted, as defined in the brief)
def calculate_pd30(
    loans: pd.DataFrame, amount_col: str = "amount", paid_col: str = "amount_paid"
) -> float:
    """Calculate PD30 = overdue amount / (amount paid + overdue amount).

    Args:
        loans: Issued loans (PD30 is only meaningful on issued loans).
        amount_col: Column with the loan amount.
        paid_col: Column with the amount repaid.

    Returns:
        PD30 as a fraction (0.04 = 4%).
    """
    overdue = (loans[amount_col] - loans[paid_col]).sum()
    paid = loans[paid_col].sum()
    return overdue / (paid + overdue)


def calculate_approval_rate(
    sessions: pd.DataFrame, decision_col: str = "decision", amount_col: str = "amount"
) -> float:
    """Calculate approval rate = approved amount / (approved amount + rejected amount).

    Args:
        sessions: Checkout sessions, approved and rejected.
        decision_col: Column with "approved" / "rejected".
        amount_col: Column with the requested amount.

    Returns:
        Approval rate as a fraction (0.65 = 65%).
    """
    approved = sessions.loc[sessions[decision_col] == "approved", amount_col].sum()
    rejected = sessions.loc[sessions[decision_col] == "rejected", amount_col].sum()
    return approved / (approved + rejected)
