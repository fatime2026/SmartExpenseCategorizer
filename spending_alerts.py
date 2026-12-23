import streamlit as st
import pandas as pd
import json

from pathlib import Path


# ==================== CONFIGURATION ====================

BUDGET_FILE = Path(__file__).resolve().parent / "database" / "budget.json"

BUDGET_WARNING_THRESHOLD = 0.80
SPENDING_INCREASE_THRESHOLD = 30
MINIMUM_INCREASE_MKD = 300


# ==================== BUDGET STORAGE ====================

def load_budget():

    if BUDGET_FILE.exists():

        with open(BUDGET_FILE, "r", encoding="utf-8") as file:

            data = json.load(file)

            return float(data.get("monthly_budget", 0))

    return 0.0


def save_budget(budget):

    BUDGET_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(BUDGET_FILE, "w", encoding="utf-8") as file:

        json.dump(
            {"monthly_budget": float(budget)},
            file,
            indent=4
        )


# ==================== MONTHLY BUDGET WARNING ====================

def render_budget_warning(expenses):

    st.subheader("Monthly Budget")

    today = pd.Timestamp.today().normalize()

    month_start = today.replace(day=1)

    monthly_expenses = expenses[
        (expenses["Date"] >= month_start)
        &
        (expenses["Date"] <= today)
    ]

    monthly_total = float(
        monthly_expenses["Amount_MKD"].sum()
    )

    saved_budget = load_budget()

    with st.expander("Set Monthly Budget"):

        budget = st.number_input(
            "Monthly budget (MKD)",
            min_value=0.0,
            value=saved_budget,
            step=500.0,
            format="%.2f"
        )

        if st.button("Save Budget"):

            save_budget(budget)

            saved_budget = budget

            st.success("Monthly budget saved successfully.")

    if saved_budget <= 0:

        st.info(
            "Set a monthly budget to monitor your spending."
        )

        return

    usage = monthly_total / saved_budget

    remaining = saved_budget - monthly_total

    col1, col2 = st.columns(2)

    col1.metric(
        "Monthly Budget",
        f"{saved_budget:,.2f} MKD"
    )

    col2.metric(
        "Remaining Budget",
        f"{remaining:,.2f} MKD"
    )

    st.progress(
        min(usage, 1.0),
        text=f"{usage * 100:.1f}% of monthly budget used"
    )

    st.caption(
        f"{monthly_total:,.2f} / "
        f"{saved_budget:,.2f} MKD"
    )

    if usage > 1:

        st.error(
            f"You have exceeded your monthly budget "
            f"by {abs(remaining):,.2f} MKD."
        )

    elif usage >= 1:

        st.warning(
            "You have reached your monthly budget limit."
        )

    elif usage >= BUDGET_WARNING_THRESHOLD:

        st.warning(
            f"You have used {usage * 100:.1f}% "
            "of your monthly budget. "
            "Consider reducing unnecessary expenses."
        )

    else:

        st.success(
            "Your recorded spending is within "
            "your monthly budget."
        )


# ==================== UNUSUAL SPENDING WARNING ====================

def render_unusual_spending_warning(expenses):

    st.subheader("Unusual Spending")

    today = pd.Timestamp.today().normalize()

    recent_start = today - pd.Timedelta(days=13)

    previous_end = recent_start - pd.Timedelta(days=1)

    previous_start = previous_end - pd.Timedelta(days=13)

    recent = expenses[
        (expenses["Date"] >= recent_start)
        &
        (expenses["Date"] <= today)
    ]

    previous = expenses[
        (expenses["Date"] >= previous_start)
        &
        (expenses["Date"] <= previous_end)
    ]

    st.caption(
        "Comparing recorded spending during the last "
        "14 days with the previous 14 days."
    )

    if (
        expenses.empty
        or expenses["Date"].min() > previous_start
        or previous.empty
    ):

        st.info(
            "Insufficient historical data. "
            "More expense history is required "
            "to detect unusual spending."
        )

        return

    recent_totals = recent.groupby(
        "Category"
    )["Amount_MKD"].sum()

    previous_totals = previous.groupby(
        "Category"
    )["Amount_MKD"].sum()

    alerts = []

    for category, current_amount in recent_totals.items():

        previous_amount = float(
            previous_totals.get(category, 0)
        )

        if previous_amount <= 0:

            continue

        increase = current_amount - previous_amount

        percentage = (
            increase / previous_amount
        ) * 100

        if (
            percentage >= SPENDING_INCREASE_THRESHOLD
            and increase >= MINIMUM_INCREASE_MKD
        ):

            alerts.append({

                "Category": category,

                "Previous": previous_amount,

                "Current": float(current_amount),

                "Increase": float(increase),

                "Percentage": float(percentage)

            })

    alerts.sort(
        key=lambda alert: alert["Increase"],
        reverse=True
    )

    if alerts:

        for alert in alerts:

            st.warning(
                f"Your {alert['Category']} expenses "
                f"increased by {alert['Percentage']:.1f}% "
                "compared to the previous 14 days."
            )

            st.caption(
                f"Previous: {alert['Previous']:,.2f} MKD | "
                f"Current: {alert['Current']:,.2f} MKD | "
                f"Increase: {alert['Increase']:,.2f} MKD"
            )

    else:

        st.success(
            "No unusual spending increases detected "
            "in comparable recorded categories."
        )

    st.caption(
        "Analysis is based on saved expenses only. "
        "Unrecorded purchases may affect the results."
    )


# ==================== MAIN ALERTS COMPONENT ====================

def render_spending_alerts(expenses):

    expenses = expenses.copy()

    expenses["Date"] = pd.to_datetime(
        expenses["Date"]
    ).dt.normalize()

    st.header("Spending Alerts")

    left, right = st.columns(2)

    with left:

        render_budget_warning(expenses)

    with right:

        render_unusual_spending_warning(expenses)