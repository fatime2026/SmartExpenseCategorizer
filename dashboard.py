import streamlit as st
import pandas as pd
import plotly.express as px

from html import escape
from database import get_expenses, get_user


# ==================== CONFIGURATION ====================

COLORS = [
    "#059669",
    "#60A5FA",
    "#F59E0B",
    "#8B5CF6",
    "#F472B6",
    "#14B8A6",
    "#FB7185",
    "#6366F1",
    "#84CC16",
    "#F97316",
    "#64748B",
    "#06B6D4"
]

INCOME_WARNING_THRESHOLD = 0.80
SPENDING_INCREASE_THRESHOLD = 30
MINIMUM_INCREASE_MKD = 300


# ==================== DASHBOARD DESIGN ====================

def load_dashboard_style():

    st.html("""
    <style>

    .dashboard-greeting {
        margin-bottom: 12px;
    }

    .dashboard-date {
        color: #64748B;
        font-size: 13px;
        font-weight: 500;
        margin-bottom: 5px;
    }

    .dashboard-greeting h1 {
        color: #172B25;
        font-size: 30px !important;
        margin: 0;
        padding: 0;
        letter-spacing: -1px;
    }

    .dashboard-subtitle {
        color: #64748B;
        font-size: 14px;
        margin-top: 6px;
    }

    .balance-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(
            125deg,
            #064E3B 0%,
            #087F5B 100%
        );
        border-radius: 24px;
        padding: 30px;
        color: white;
        box-shadow: 0 12px 28px rgba(6,78,59,.16);
        margin-bottom: 8px;
    }

    .balance-card::before {
        content: "";
        position: absolute;
        width: 250px;
        height: 250px;
        border-radius: 50%;
        border: 40px solid rgba(255,255,255,.05);
        right: -80px;
        top: -110px;
        pointer-events: none;
    }

    .balance-card::after {
        content: "";
        position: absolute;
        width: 200px;
        height: 200px;
        border-radius: 50%;
        background: rgba(255,255,255,.04);
        right: 50px;
        bottom: -130px;
        pointer-events: none;
    }

    .balance-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        position: relative;
        z-index: 1;
    }

    .balance-label {
        font-size: 14px;
        color: #C5EBDD;
        font-weight: 500;
    }

    .balance-month {
        background: rgba(255,255,255,.12);
        padding: 7px 12px;
        border-radius: 20px;
        font-size: 12px;
        color: white;
    }

    .balance-value {
        font-size: clamp(28px,4vw,44px);
        font-weight: 750;
        letter-spacing: -1.5px;
        margin: 10px 0 24px;
        line-height: 1.2;
        overflow-wrap: anywhere;
        position: relative;
        z-index: 1;
        color: white;
    }

    .balance-currency {
        font-size: 16px;
        color: #C5EBDD;
        font-weight: 500;
        letter-spacing: 0;
    }

    .balance-details {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 18px;
        position: relative;
        z-index: 1;
    }

    .balance-detail {
        background: rgba(255,255,255,.09);
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 15px;
        padding: 15px;
        min-width: 0;
    }

    .balance-detail-label {
        font-size: 12px;
        color: #C5EBDD;
        margin-bottom: 7px;
    }

    .balance-detail-value {
        font-size: clamp(16px,2.5vw,23px);
        font-weight: 650;
        overflow-wrap: anywhere;
        color: white;
    }

    .balance-progress {
        height: 7px;
        background: rgba(255,255,255,.18);
        border-radius: 20px;
        overflow: hidden;
        margin-top: 24px;
    }

    .balance-progress-fill {
        height: 100%;
        border-radius: 20px;
    }

    .balance-progress-text {
        color: #D1FAE5;
        font-size: 12px;
        margin-top: 9px;
    }

    .st-key-dashboard_scan_receipt button {
        min-height: 50px !important;
        border-radius: 14px !important;
        background: #059669 !important;
        color: white !important;
        font-weight: 650 !important;
    }

    .stats-grid {
        display: grid;
        grid-template-columns: repeat(4,minmax(0,1fr));
        gap: 14px;
        margin: 12px 0 20px;
    }

    .stats-card {
        background: white;
        border: 1px solid #E2E8E5;
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 4px 14px rgba(6,78,59,.04);
        min-width: 0;
    }

    .stats-icon {
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #ECFDF5;
        color: #059669;
        font-size: 19px;
        font-weight: 600;
        margin-bottom: 13px;
    }

    .stats-label {
        color: #64748B;
        font-size: 12px;
        margin-bottom: 7px;
    }

    .stats-value {
        color: #172B25;
        font-size: clamp(17px,2vw,25px);
        font-weight: 700;
        letter-spacing: -.5px;
        overflow-wrap: anywhere;
    }

    .stats-unit {
        font-size: 11px;
        color: #64748B;
        font-weight: 500;
    }

    .category-list {
        background: white;
        border: 1px solid #E2E8E5;
        border-radius: 18px;
        padding: 18px;
        margin-top: 10px;
    }

    .category-item {
        margin-bottom: 17px;
    }

    .category-item:last-child {
        margin-bottom: 0;
    }

    .category-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
        font-size: 13px;
    }

    .category-name {
        display: flex;
        align-items: center;
        gap: 9px;
        color: #172B25;
        font-weight: 500;
        min-width: 0;
        overflow-wrap: anywhere;
    }

    .category-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    .category-amount {
        font-weight: 650;
        color: #172B25;
        text-align: right;
        flex-shrink: 0;
    }

    .category-track {
        height: 6px;
        background: #EDF2EF;
        border-radius: 20px;
        overflow: hidden;
    }

    .category-fill {
        height: 100%;
        border-radius: 20px;
    }

    .transaction-list {
        background: white;
        border: 1px solid #E2E8E5;
        border-radius: 18px;
        padding: 5px 18px;
    }

    .transaction-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 15px 0;
        border-bottom: 1px solid #EDF2EF;
    }

    .transaction-row:last-child {
        border-bottom: none;
    }

    .transaction-icon {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        background: #ECFDF5;
        color: #059669;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 19px;
        flex-shrink: 0;
    }

    .transaction-details {
        flex: 1;
        min-width: 0;
    }

    .transaction-name {
        font-size: 14px;
        font-weight: 600;
        color: #172B25;
        overflow-wrap: anywhere;
    }

    .transaction-category {
        font-size: 11px;
        color: #64748B;
        margin-top: 4px;
    }

    .transaction-price {
        font-size: 14px;
        font-weight: 700;
        color: #172B25;
        text-align: right;
    }

    .transaction-date {
        font-size: 11px;
        color: #64748B;
        text-align: right;
        margin-top: 4px;
    }

    @media screen and (max-width: 1000px) {

        .stats-grid {
            grid-template-columns: repeat(2,minmax(0,1fr));
        }
    }

    @media screen and (max-width: 768px) {

        .dashboard-greeting {
            margin-bottom: 8px !important;
        }

        .dashboard-greeting h1 {
            font-size: 25px !important;
        }

        .dashboard-subtitle {
            font-size: 12px;
        }

        .balance-card {
            padding: 21px;
            border-radius: 22px;
            margin-bottom: 0 !important;
        }

        .balance-value {
            font-size: 32px;
            margin-bottom: 20px;
        }

        .balance-month {
            font-size: 10px;
        }

        .balance-details {
            gap: 10px;
        }

        .balance-detail {
            padding: 12px;
        }

        .balance-detail-value {
            font-size: 17px;
        }

        .balance-currency {
            font-size: 12px;
        }

        .stats-grid {
            grid-template-columns: repeat(2,minmax(0,1fr));
            gap: 10px;
        }

        .stats-card {
            padding: 14px;
            border-radius: 15px;
        }

        .stats-value {
            font-size: 19px;
        }

        .category-list {
            padding: 14px;
        }

        .category-row {
            flex-wrap: wrap;
        }

        .transaction-list {
            padding: 4px 12px;
        }

        .transaction-name,
        .transaction-price {
            font-size: 12px;
        }

        .transaction-icon {
            width: 36px;
            height: 36px;
        }
    }

    @media screen and (max-width: 360px) {

        .balance-details {
            grid-template-columns: 1fr;
        }
    }

    </style>
    """)


# ==================== HELPER FUNCTIONS ====================

def render_html(content):

    st.html(content)


def format_money(amount):

    return f"{float(amount):,.2f}"


def render_stat_cards(cards):

    html = '<div class="stats-grid">'

    for card in cards:

        icon = escape(str(card["icon"]))
        label = escape(str(card["label"]))
        value = escape(str(card["value"]))
        unit = escape(str(card.get("unit", "")))

        html += f"""
        <div class="stats-card">
            <div class="stats-icon">{icon}</div>
            <div class="stats-label">{label}</div>
            <div class="stats-value">
                {value}
                <span class="stats-unit">{unit}</span>
            </div>
        </div>
        """

    html += "</div>"

    render_html(html)


def style_chart(figure, height=320):

    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, Segoe UI, sans-serif",
            color="#64748B",
            size=12
        ),
        margin=dict(l=10, r=10, t=20, b=10),
        hoverlabel=dict(
            bgcolor="#064E3B",
            font_color="white"
        )
    )

    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        automargin=True
    )

    figure.update_yaxes(
        gridcolor="#EDF2EF",
        zeroline=False,
        automargin=True
    )

    return figure


# ==================== GREETING ====================

def render_greeting(user):

    today = pd.Timestamp.today()

    full_name = str(
        user.get("full_name", "User")
    ).strip()

    first_name = escape(
        full_name.split()[0] if full_name else "User"
    )

    render_html(f"""
    <div class="dashboard-greeting">

        <div class="dashboard-date">
            {today:%A, %d %B %Y}
        </div>

        <h1>Hello, {first_name}! 👋</h1>

        <div class="dashboard-subtitle">
            Here's what's happening with your money.
        </div>

    </div>
    """)


# ==================== FINANCIAL OVERVIEW ====================

def render_financial_overview(user, expenses, on_scan=None):

    today = pd.Timestamp.today().normalize()

    month_start = today.replace(day=1)

    monthly_expenses = expenses[
        (expenses["Date"] >= month_start)
        &
        (expenses["Date"] <= today)
    ]

    monthly_income = float(user["monthly_income"])

    monthly_spending = float(
        monthly_expenses["Amount_MKD"].sum()
    )

    remaining_income = monthly_income - monthly_spending

    income_percentage = (
        monthly_spending / monthly_income * 100
        if monthly_income > 0
        else None
    )

    progress_width = (
        max(0, min(income_percentage, 100))
        if income_percentage is not None
        else 0
    )

    if income_percentage is None:

        progress_color = "#CBD5E1"

        progress_text = (
            "Set your monthly income to track spending."
        )

    else:

        if income_percentage >= 100:
            progress_color = "#FDA4AF"

        elif income_percentage >= 80:
            progress_color = "#FCD34D"

        else:
            progress_color = "#86EFAC"

        progress_text = (
            f"{income_percentage:.1f}% "
            "of monthly income spent"
        )

    render_html(f"""
    <div class="balance-card">

        <div class="balance-top">

            <div class="balance-label">
                Remaining monthly income
            </div>

            <div class="balance-month">
                {today:%B %Y}
            </div>

        </div>

        <div class="balance-value">

            {format_money(remaining_income)}

            <span class="balance-currency">
                MKD
            </span>

        </div>

        <div class="balance-details">

            <div class="balance-detail">

                <div class="balance-detail-label">
                    ↙ Monthly Income
                </div>

                <div class="balance-detail-value">
                    {format_money(monthly_income)}
                    <span class="balance-currency">MKD</span>
                </div>

            </div>

            <div class="balance-detail">

                <div class="balance-detail-label">
                    ↗ Monthly Expenses
                </div>

                <div class="balance-detail-value">
                    {format_money(monthly_spending)}
                    <span class="balance-currency">MKD</span>
                </div>

            </div>

        </div>

        <div class="balance-progress">

            <div
                class="balance-progress-fill"
                style="
                    width:{progress_width:.2f}%;
                    background:{progress_color};
                ">
            </div>

        </div>

        <div class="balance-progress-text">
            {progress_text}
        </div>

    </div>
    """)

    # ==================== QUICK ACTION ====================

    if on_scan is not None:

        st.button(
            "Scan New Receipt",
            icon=":material/document_scanner:",
            type="primary",
            use_container_width=True,
            key="dashboard_scan_receipt",
            on_click=on_scan
        )

    # ==================== INCOME WARNING ====================

    if monthly_income <= 0:

        if monthly_spending > 0:

            st.warning(
                "You have recorded expenses but no "
                "monthly income. Update your financial "
                "information in My Profile."
            )

        else:

            st.info(
                "Set your monthly income in My Profile "
                "to enable income-based spending analysis."
            )

    elif monthly_spending > monthly_income:

        st.error(
            f"You have exceeded your monthly income "
            f"by {abs(remaining_income):,.2f} MKD."
        )

    elif monthly_spending == monthly_income:

        st.warning(
            "You have spent your entire monthly income."
        )

    elif (
        monthly_spending / monthly_income
        >= INCOME_WARNING_THRESHOLD
    ):

        st.warning(
            f"You have already spent "
            f"{income_percentage:.1f}% "
            "of your monthly income. "
            "Consider reducing unnecessary expenses."
        )

    else:

        st.success(
            "Your recorded spending is within "
            "your monthly income."
        )

    st.caption(
        "Remaining income is based on your current "
        "monthly income and recorded product expenses."
    )


# ==================== SPENDING INSIGHTS ====================

def render_unusual_spending(expenses):

    st.subheader("Spending Insights")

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

    if (
        expenses.empty
        or expenses["Date"].min() > previous_start
        or previous.empty
        or recent.empty
    ):

        st.info(
            "Insufficient historical data to detect "
            "unusual spending patterns. Continue recording "
            "your expenses to receive personalized insights."
        )

        return

    recent_totals = recent.groupby(
        "Category"
    )["Amount_MKD"].sum()

    previous_totals = previous.groupby(
        "Category"
    )["Amount_MKD"].sum()

    alerts = []

    comparable_categories = 0

    for category, current_amount in recent_totals.items():

        previous_amount = float(
            previous_totals.get(category, 0)
        )

        if previous_amount <= 0:
            continue

        comparable_categories += 1

        increase = current_amount - previous_amount

        percentage = increase / previous_amount * 100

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
                "during the last two weeks compared "
                "with the previous two weeks."
            )

            st.caption(
                f"Previous: {alert['Previous']:,.2f} MKD | "
                f"Current: {alert['Current']:,.2f} MKD | "
                f"Increase: {alert['Increase']:,.2f} MKD"
            )

    elif comparable_categories == 0:

        st.info(
            "There are not enough comparable categories "
            "to analyze spending changes."
        )

    else:

        st.success(
            "No unusual spending increases detected "
            "in comparable recorded categories."
        )

    st.caption(
        f"Recent period: {recent_start:%d %b} – "
        f"{today:%d %b %Y} | "
        f"Previous period: {previous_start:%d %b} – "
        f"{previous_end:%d %b %Y}"
    )

    st.caption(
        "Insights are based on recorded expenses only. "
        "Incomplete expense history may affect the results."
    )


# ==================== CATEGORY LIST ====================

def render_category_list(
    category_totals,
    total_spending,
    category_colors
):

    html = '<div class="category-list">'

    for _, row in category_totals.iterrows():

        category = str(row["Category"])

        amount = float(row["Amount_MKD"])

        percentage = (
            amount / total_spending * 100
            if total_spending > 0
            else 0
        )

        width = max(0, min(percentage, 100))

        color = category_colors.get(
            category,
            "#059669"
        )

        html += f"""
        <div class="category-item">

            <div class="category-row">

                <div class="category-name">

                    <span
                        class="category-dot"
                        style="background:{color}">
                    </span>

                    {escape(category)}

                </div>

                <div class="category-amount">

                    {amount:,.2f} MKD
                    · {percentage:.1f}%

                </div>

            </div>

            <div class="category-track">

                <div
                    class="category-fill"
                    style="
                        width:{width:.2f}%;
                        background:{color};
                    ">
                </div>

            </div>

        </div>
        """

    html += "</div>"

    render_html(html)


# ==================== RECENT TRANSACTIONS ====================

def render_recent_transactions(expenses):

    st.subheader("Recent Transactions")

    recent = expenses.sort_values(
        ["Date", "Expense_ID"],
        ascending=False
    ).head(10)

    if recent.empty:

        st.info("No recent transactions.")

        return

    html = '<div class="transaction-list">'

    for _, row in recent.iterrows():

        description = escape(str(row["Description"]))

        category = escape(str(row["Category"]))

        amount = float(row["Amount_MKD"])

        transaction_date = pd.Timestamp(
            row["Date"]
        ).strftime("%d %b %Y")

        html += f"""
        <div class="transaction-row">

            <div class="transaction-icon">
                ↗
            </div>

            <div class="transaction-details">

                <div class="transaction-name">
                    {description}
                </div>

                <div class="transaction-category">
                    {category}
                </div>

            </div>

            <div>

                <div class="transaction-price">
                    -{amount:,.2f} MKD
                </div>

                <div class="transaction-date">
                    {transaction_date}
                </div>

            </div>

        </div>
        """

    html += "</div>"

    render_html(html)


# ==================== EXPENSE FORECAST ====================

def render_forecast_placeholder():

    st.subheader("Expense Forecast")

    st.info(
        "Monthly expense prediction will be available "
        "in the next development stage."
    )


# ==================== MAIN DASHBOARD ====================

def render_dashboard(user_id, on_scan=None):

    load_dashboard_style()

    user = get_user(user_id)

    if user is None:

        st.error("User account not found.")

        return

    expenses = get_expenses(user_id)

    expenses["Date"] = pd.to_datetime(
        expenses["Date"]
    ).dt.normalize()

    today = pd.Timestamp.today().normalize()

    # ==================== HEADER ====================

    render_greeting(user)

    # ==================== BALANCE AND QUICK ACTION ====================

    render_financial_overview(
        user,
        expenses,
        on_scan=on_scan
    )

    # ==================== SPENDING INSIGHTS ====================

    render_unusual_spending(expenses)

    # ==================== EMPTY DASHBOARD ====================

    if expenses.empty:

        render_stat_cards([
            {
                "icon": "↗",
                "label": "Total Spending",
                "value": "0.00",
                "unit": "MKD"
            },
            {
                "icon": "▤",
                "label": "Total Receipts",
                "value": "0"
            },
            {
                "icon": "≈",
                "label": "Daily Average",
                "value": "0.00",
                "unit": "MKD"
            },
            {
                "icon": "□",
                "label": "Total Products",
                "value": "0"
            }
        ])

        st.info(
            "No expenses recorded yet. "
            "Go to Scan Receipt to add your first receipt."
        )

        render_forecast_placeholder()

        return

    # ==================== PERIOD FILTER ====================

    st.subheader("Expense Overview")

    col1, col2 = st.columns([2, 1])

    with col1:

        period = st.selectbox(
            "Select period",
            [
                "This Week",
                "This Month",
                "This Year",
                "All Time",
                "Custom Range"
            ],
            index=1
        )

    if period == "This Week":

        start_date = today - pd.Timedelta(
            days=today.weekday()
        )

        end_date = today

    elif period == "This Month":

        start_date = today.replace(day=1)

        end_date = today

    elif period == "This Year":

        start_date = today.replace(month=1, day=1)

        end_date = today

    elif period == "All Time":

        start_date = expenses["Date"].min()

        end_date = max(
            today,
            expenses["Date"].max()
        )

    else:

        selected_dates = st.date_input(
            "Select date range",
            value=(
                min(
                    expenses["Date"].min(),
                    today
                ).date(),
                today.date()
            )
        )

        if len(selected_dates) != 2:

            st.info("Select a start and end date.")

            return

        start_date = pd.Timestamp(selected_dates[0])

        end_date = pd.Timestamp(selected_dates[1])

    with col2:

        st.caption("Selected period")

        st.write(
            f"{start_date:%d %b %Y} – "
            f"{end_date:%d %b %Y}"
        )

    # ==================== FILTER EXPENSES ====================

    filtered = expenses[
        (expenses["Date"] >= start_date)
        &
        (expenses["Date"] <= end_date)
    ].copy()

    if filtered.empty:

        st.info(
            "No expenses found for the selected period."
        )

        render_forecast_placeholder()

        return

    # ==================== STATISTICS ====================

    total_spending = float(
        filtered["Amount_MKD"].sum()
    )

    total_receipts = filtered["Receipt_ID"].nunique()

    total_products = len(filtered)

    number_of_days = (end_date - start_date).days + 1

    average_daily = (
        total_spending / max(number_of_days, 1)
    )

    average_receipt = (
        total_spending / total_receipts
        if total_receipts > 0
        else 0
    )

    category_totals = (
        filtered.groupby(
            "Category",
            as_index=False
        )["Amount_MKD"]
        .sum()
        .sort_values(
            "Amount_MKD",
            ascending=False
        )
    )

    top_category = category_totals.iloc[0]["Category"]

    all_categories = sorted(
        expenses["Category"].unique()
    )

    category_colors = {
        category: COLORS[index % len(COLORS)]
        for index, category in enumerate(all_categories)
    }

    # ==================== STAT CARDS ====================

    render_stat_cards([
        {
            "icon": "↗",
            "label": "Total Spending",
            "value": format_money(total_spending),
            "unit": "MKD"
        },
        {
            "icon": "▤",
            "label": "Total Receipts",
            "value": total_receipts
        },
        {
            "icon": "≈",
            "label": "Daily Average",
            "value": format_money(average_daily),
            "unit": "MKD"
        },
        {
            "icon": "□",
            "label": "Total Products",
            "value": total_products
        }
    ])

    # ==================== PERIOD COMPARISON ====================

    previous_end = start_date - pd.Timedelta(days=1)

    previous_start = start_date - pd.Timedelta(
        days=number_of_days
    )

    previous_expenses = expenses[
        (expenses["Date"] >= previous_start)
        &
        (expenses["Date"] <= previous_end)
    ]

    previous_total = previous_expenses["Amount_MKD"].sum()

    if period != "All Time" and previous_total > 0:

        spending_change = (
            (total_spending - previous_total)
            / previous_total
        ) * 100

        st.caption(
            f"Spending change: {spending_change:+.1f}% "
            "compared with the previous period "
            "of equal duration."
        )

    # ==================== SPENDING BREAKDOWN ====================

    left, right = st.columns(2)

    with left:

        st.subheader("Spending Breakdown")

        if total_spending > 0:

            donut = px.pie(
                category_totals,
                names="Category",
                values="Amount_MKD",
                color="Category",
                hole=0.76,
                color_discrete_map=category_colors
            )

            donut.update_traces(
                textinfo="none",
                marker=dict(
                    line=dict(color="#FFFFFF", width=3)
                ),
                hovertemplate=(
                    "%{label}<br>"
                    "%{value:,.2f} MKD<br>"
                    "%{percent}<extra></extra>"
                )
            )

            donut.add_annotation(
                text=(
                    "<span style='font-size:12px;"
                    "color:#64748B'>Total spent</span>"
                    "<br>"
                    f"<b>{total_spending:,.0f}</b>"
                    "<br>"
                    "<span style='font-size:12px'>"
                    "MKD</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(
                    size=21,
                    color="#064E3B"
                )
            )

            style_chart(donut, height=300)

            donut.update_layout(showlegend=False)

            st.plotly_chart(
                donut,
                use_container_width=True,
                config={"displayModeBar": False}
            )

        else:

            st.info("No positive spending to display.")

    with right:

        st.subheader("Expenses by Category")

        render_category_list(
            category_totals,
            total_spending,
            category_colors
        )

    # ==================== ADDITIONAL STATISTICS ====================

    col1, col2 = st.columns(2)

    col1.metric(
        "Top Spending Category",
        top_category,
        border=True
    )

    col2.metric(
        "Average Receipt Value",
        f"{average_receipt:,.2f} MKD",
        border=True
    )

    # ==================== SPENDING TREND ====================

    st.subheader("Spending Trend")

    if number_of_days <= 62:

        daily_index = pd.date_range(
            start_date,
            end_date,
            freq="D"
        )

        trend = (
            filtered.groupby("Date")["Amount_MKD"]
            .sum()
            .reindex(daily_index, fill_value=0)
            .rename_axis("Date")
            .reset_index()
        )

        trend_label = "Daily Spending"

    else:

        monthly_index = pd.period_range(
            start=start_date,
            end=end_date,
            freq="M"
        )

        trend = (
            filtered.groupby(
                filtered["Date"].dt.to_period("M")
            )["Amount_MKD"]
            .sum()
            .reindex(monthly_index, fill_value=0)
            .rename_axis("Month")
            .reset_index()
        )

        trend["Date"] = trend["Month"].dt.to_timestamp()

        trend_label = "Monthly Spending"

    trend_chart = px.area(
        trend,
        x="Date",
        y="Amount_MKD",
        markers=True,
        color_discrete_sequence=["#059669"]
    )

    trend_chart.update_traces(
        line=dict(color="#059669", width=3),
        fillcolor="rgba(5,150,105,0.12)",
        marker=dict(size=5, color="#059669"),
        hovertemplate=(
            "%{x|%d %b %Y}<br>"
            "%{y:,.2f} MKD"
            "<extra></extra>"
        )
    )

    style_chart(trend_chart, height=290)

    trend_chart.update_layout(
        xaxis_title=None,
        yaxis_title="Amount (MKD)"
    )

    st.caption(trend_label)

    st.plotly_chart(
        trend_chart,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.caption(
        "Days or months without recorded expenses "
        "are displayed as zero."
    )

    # ==================== RECENT TRANSACTIONS ====================

    render_recent_transactions(filtered)

    # ==================== ADVANCED ANALYTICS ====================

    with st.expander("View Detailed Analytics"):

        st.subheader("Category Comparison")

        category_chart = px.bar(
            category_totals.sort_values("Amount_MKD"),
            x="Amount_MKD",
            y="Category",
            orientation="h",
            color="Category",
            color_discrete_map=category_colors,
            text_auto=".2f"
        )

        style_chart(
            category_chart,
            height=max(300, len(category_totals) * 36)
        )

        category_chart.update_layout(
            showlegend=False,
            xaxis_title="Amount (MKD)",
            yaxis_title=None
        )

        st.plotly_chart(
            category_chart,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # ==================== MONTHLY OVERVIEW ====================

        st.subheader("Monthly Spending Overview")

        monthly = expenses.copy()

        monthly["Month"] = (
            monthly["Date"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_totals = (
            monthly.groupby(
                ["Month", "Category"],
                as_index=False
            )["Amount_MKD"].sum()
        )

        monthly_chart = px.bar(
            monthly_totals,
            x="Month",
            y="Amount_MKD",
            color="Category",
            barmode="stack",
            color_discrete_map=category_colors
        )

        style_chart(monthly_chart, height=330)

        monthly_chart.update_layout(
            xaxis_title=None,
            yaxis_title="Amount (MKD)",
            legend_title=None,
            legend=dict(
                orientation="h",
                y=-0.2
            )
        )

        st.plotly_chart(
            monthly_chart,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.caption(
            "Monthly overview includes all "
            "your saved expenses."
        )

        # ==================== HIGHEST EXPENSES ====================

        st.subheader("Highest Expenses")

        highest = filtered.sort_values(
            "Amount_MKD",
            ascending=False
        ).head(5)

        st.dataframe(
            highest[
                [
                    "Description",
                    "Category",
                    "Amount_MKD"
                ]
            ],
            hide_index=True,
            use_container_width=True,
            column_config={
                "Description": "Product",
                "Amount_MKD": st.column_config.NumberColumn(
                    "Amount (MKD)",
                    format="%.2f"
                )
            }
        )

        # ==================== CATEGORY SUMMARY ====================

        st.subheader("Category Summary")

        summary = category_totals.copy()

        summary["Percentage"] = (
            summary["Amount_MKD"] / total_spending * 100
            if total_spending > 0
            else 0
        )

        st.dataframe(
            summary,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Amount_MKD": st.column_config.NumberColumn(
                    "Amount (MKD)",
                    format="%.2f"
                ),
                "Percentage": st.column_config.ProgressColumn(
                    "Share (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%"
                )
            }
        )

    # ==================== FORECAST ====================

    render_forecast_placeholder()