import streamlit as st
import pandas as pd
import joblib
import hashlib
import math

from pathlib import Path
from datetime import date
from io import BytesIO
from PIL import Image
from html import escape

from receipt_pipeline import process_receipt
from dashboard import render_dashboard

from auth import (
    initialize_auth,
    get_current_user,
    render_auth_page,
    render_profile,
    logout
)

from database import (
    initialize_database,
    save_receipt,
    get_expenses,
    get_receipts,
    delete_receipt
)


# ==================== CONFIGURATION ====================

st.set_page_config(
    page_title="SmartExpense",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="auto"
)

# Enable only for academic presentation
SHOW_AI_ANALYSIS = False

RESULTS_FOLDER = Path("results")


# ==================== CUSTOM CSS ====================

def load_css():

    css_path = Path(__file__).resolve().parent / "style.css"

    if css_path.exists():

        st.html(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>"
        )


load_css()


# ==================== INITIALIZATION ====================

initialize_database()
initialize_auth()

if st.session_state.user_id is None:

    render_auth_page()
    st.stop()


current_user = get_current_user()

if current_user is None:

    logout()
    st.stop()


user_id = current_user["id"]


# ==================== LOAD CATEGORIES ====================

@st.cache_resource
def load_categories():

    model = joblib.load(
        "models/final_logistic_regression.pkl"
    )

    return sorted(
        str(category)
        for category in model.classes_
    )


categories = load_categories()


# ==================== SESSION STATE ====================

defaults = {

    "receipt_result": None,
    "current_image_hash": None,
    "receipt_saved": False,
    "analysis_version": 0,
    "active_page": "Dashboard"

}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==================== HELPER FUNCTIONS ====================

def display_results_file(filename):

    path = RESULTS_FOLDER / filename

    if not path.exists():

        st.warning(f"File not found: {filename}")

        return None

    data = pd.read_csv(path)

    st.dataframe(
        data,
        hide_index=True,
        use_container_width=True
    )

    return data


def optional_number(value):

    if value is None or pd.isna(value):

        return None

    return float(value)


def receipt_already_exists(image_hash):

    receipts = get_receipts(user_id)

    if receipts.empty:

        return False

    return receipts["Image_Name"].fillna("").str.endswith(
        f"__{image_hash}"
    ).any()


def format_date(value):

    try:

        return date.fromisoformat(
            str(value)[:10]
        ).strftime("%d %B %Y")

    except (ValueError, TypeError):

        return str(value)


# ==================== HISTORY PRODUCT CARD ====================

def render_product_card(
    description,
    amount,
    category,
    expense_date=None
):

    category_icons = {

        "Food & Beverages": "🛒",
        "Health & Pharmacy": "💊",
        "Personal Care": "🧴",
        "Electronics & Technology": "💻",
        "Transportation": "🚗",
        "Household & Cleaning": "🧹",
        "Clothing & Accessories": "👕",
        "Education": "📚",
        "Entertainment & Travel": "🎬",
        "Housing & Rent": "🏠",
        "Bills & Utilities": "💡",
        "Other Expenses": "📦"

    }

    icon = category_icons.get(
        str(category),
        "📦"
    )

    date_label = ""

    if expense_date is not None:

        date_label = (
            f" · {escape(format_date(expense_date))}"
        )

    st.html(f"""

        <div class="history-product">

            <div class="history-product-icon">
                {icon}
            </div>

            <div class="history-product-info">

                <div class="history-product-name">
                    {escape(str(description))}
                </div>

                <div class="history-product-category">
                    {escape(str(category))}
                    {date_label}
                </div>

            </div>

            <div class="history-product-price">

                <strong>
                    {float(amount):,.2f}
                </strong>

                <small>MKD</small>

            </div>

        </div>

    """)


# ==================== NAVIGATION ====================

PAGES = [

    ("Dashboard", "Home", ":material/home:"),

    ("Scan Receipt", "Scan", ":material/document_scanner:"),

    ("History", "History", ":material/receipt_long:")

]

if SHOW_AI_ANALYSIS:

    PAGES.append(
        ("AI Analysis", "AI", ":material/monitoring:")
    )

PAGES.append(
    ("My Profile", "Profile", ":material/person:")
)


def navigate(destination):

    st.session_state.active_page = destination


available_pages = [
    destination
    for destination, _, _ in PAGES
]

if st.session_state.active_page not in available_pages:

    st.session_state.active_page = "Dashboard"


page = st.session_state.active_page


# ==================== APP DESIGN ====================

st.html("""
<style>

.smart-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 0 0 14px;
}

.smart-logo {
    background: #064E3B;
    color: white;
    border-radius: 13px;
    width: 44px;
    height: 44px;
    display: grid;
    place-items: center;
    flex-shrink: 0;
}

.smart-name {
    font-size: 24px;
    font-weight: 750;
    color: #064E3B;
    line-height: 1.15;
    letter-spacing: -0.6px;
}

.smart-tagline {
    font-size: 12px;
    color: #64748B;
    margin-top: 3px;
}

.st-key-mobile_nav {
    display: none !important;
}

.st-key-desktop_nav button {
    justify-content: flex-start;
    border-radius: 12px;
    min-height: 45px;
    padding: 10px 14px;
}

.st-key-desktop_nav button:hover {
    border-color: #059669;
}

/* History product cards */

.history-product {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 15px;
    background: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 15px;
    margin-bottom: 8px;
    box-shadow: 0 2px 8px rgba(6, 78, 59, 0.03);
}

.history-product-icon {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    background: #ECFDF5;
    border-radius: 12px;
    font-size: 20px;
    flex-shrink: 0;
}

.history-product-info {
    flex: 1;
    min-width: 0;
}

.history-product-name {
    font-size: 14px;
    font-weight: 650;
    color: #172B25;
    overflow-wrap: anywhere;
}

.history-product-category {
    font-size: 12px;
    color: #64748B;
    margin-top: 4px;
    overflow-wrap: anywhere;
}

.history-product-price {
    text-align: right;
    color: #064E3B;
    flex-shrink: 0;
    font-size: 15px;
}

.history-product-price small {
    display: block;
    font-size: 11px;
    color: #64748B;
}

@media screen and (max-width: 768px) {

    .st-key-mobile_nav {
        display: block !important;
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        z-index: 999;
        background: #FFFFFF;
        border-top: 1px solid #E2E8E5;
        padding: 8px 8px calc(8px + env(safe-area-inset-bottom, 0px));
        box-shadow: 0 -4px 18px rgba(6, 78, 59, .08);
    }

    .st-key-mobile_nav [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 3px !important;
    }

    .st-key-mobile_nav [data-testid="stColumn"] {
        flex: 1 1 0 !important;
        width: 0 !important;
        min-width: 0 !important;
    }

    .st-key-mobile_nav button {
        min-height: 48px;
        padding: 5px 1px;
        font-size: 11px;
        border-radius: 10px;
        gap: 2px;
        flex-direction: column;
    }

    .st-key-mobile_nav button p {
        font-size: 11px;
    }

    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-bottom: 105px !important;
    }

    .smart-name {
        font-size: 21px;
    }

    .smart-logo {
        width: 40px;
        height: 40px;
    }

    .history-product {
        gap: 9px;
        padding: 12px;
    }

    .history-product-icon {
        width: 36px;
        height: 36px;
        font-size: 18px;
    }

    .history-product-name {
        font-size: 13px;
    }

    .history-product-price {
        font-size: 13px;
    }

}

</style>
""")


# ==================== HEADER ====================

st.html("""
<div class="smart-brand">

    <div class="smart-logo">

        <svg width="25" height="25"
             viewBox="0 0 24 24"
             fill="none"
             stroke="currentColor"
             stroke-width="1.8"
             stroke-linecap="round"
             stroke-linejoin="round">

            <rect x="3" y="5"
                  width="18" height="15" rx="3"/>

            <path d="M3 8V6a2 2 0 0 1 2-2h13"/>

            <path d="M21 11h-6a2 2 0 0 0 0 4h6"/>

            <path d="M16 13h.01"/>

        </svg>

    </div>

    <div>

        <div class="smart-name">
            SmartExpense
        </div>

        <div class="smart-tagline">
            Your money, made simple.
        </div>

    </div>

</div>
""")


# ==================== DESKTOP NAVIGATION ====================

with st.sidebar:

    st.subheader("SmartExpense")

    st.caption(current_user["full_name"])

    with st.container(key="desktop_nav"):

        for destination, short_label, icon in PAGES:

            st.button(

                destination,

                icon=icon,

                key=f"desktop_{short_label}",

                type="primary"
                if page == destination
                else "secondary",

                use_container_width=True,

                on_click=navigate,

                args=(destination,)

            )

    st.divider()

    if st.button(

        "Logout",

        icon=":material/logout:",

        use_container_width=True

    ):

        logout()

    st.caption(
        "AI-powered personal expense management"
    )


# ==================== MOBILE NAVIGATION ====================

with st.container(key="mobile_nav"):

    nav_columns = st.columns(
        len(PAGES),
        gap="small"
    )

    for column, (destination, short_label, icon) in zip(
        nav_columns,
        PAGES
    ):

        with column:

            st.button(

                short_label,

                icon=icon,

                key=f"mobile_{short_label}",

                type="primary"
                if page == destination
                else "secondary",

                use_container_width=True,

                on_click=navigate,

                args=(destination,)

            )


# ==================== DASHBOARD ====================

if page == "Dashboard":

    render_dashboard(

        user_id,

        on_scan=lambda: navigate("Scan Receipt")

    )


# ==================== PROFILE ====================

elif page == "My Profile":

    render_profile()


# ==================== SCAN RECEIPT ====================

elif page == "Scan Receipt":

    st.header("Scan Receipt")

    st.write(
        "Upload a receipt to automatically extract and categorize your expenses. "
        "On your phone, choose a photo from your gallery or use your camera "
        "if your browser offers that option."
    )

    uploaded_file = st.file_uploader(
        "Upload receipt",
        type=["jpg", "jpeg", "png"],
        key="receipt_upload"
    )


    # ==================== PROCESS IMAGE ====================

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if image_hash != st.session_state.current_image_hash:

            st.session_state.current_image_hash = image_hash

            st.session_state.receipt_result = None

            st.session_state.receipt_saved = False

            st.session_state.analysis_version += 1

        try:

            image = Image.open(
                BytesIO(image_bytes)
            )

            st.image(
                image,
                caption="Uploaded receipt",
                width=350
            )

        except Exception as error:

            st.error(f"Invalid image: {error}")

            st.stop()

        duplicate = receipt_already_exists(image_hash)

        if duplicate:

            st.warning(
                "This exact receipt image has already been saved."
            )


        # ==================== OCR AND AI ====================

        if st.button(

            "Analyze Receipt",

            icon=":material/auto_awesome:",

            type="primary",

            disabled=duplicate,

            use_container_width=True

        ):

            st.session_state.receipt_result = None

            st.session_state.receipt_saved = False

            st.session_state.analysis_version += 1

            with st.spinner(
                "Extracting receipt data and categorizing expenses..."
            ):

                try:

                    result = process_receipt(
                        BytesIO(image_bytes)
                    )

                    st.session_state.receipt_result = result

                except Exception as error:

                    st.error(
                        f"Receipt processing failed: {error}"
                    )

        result = st.session_state.receipt_result


        # ==================== RECEIPT INFORMATION ====================

        if result is not None:

            version = st.session_state.analysis_version

            st.success("Receipt analysis completed!")

            st.divider()

            st.subheader("Receipt Information")

            original_products = result.get(
                "Products", []
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Extracted Products",
                len(original_products)
            )

            detected_total = result.get(
                "Receipt_Total_MKD"
            )

            col2.metric(

                "Detected Receipt Total",

                f"{detected_total:.2f} MKD"
                if detected_total is not None
                else "Not detected"

            )

            col3.metric(

                "Calculated OCR Total",

                f"{result.get('Calculated_Total_MKD', 0):.2f} MKD"

            )

            st.warning(
                "OCR may contain incorrect or missing data. "
                "Please verify the receipt before saving."
            )

            detected_date = result.get("Date")

            initial_date = None

            if detected_date:

                try:

                    initial_date = date.fromisoformat(
                        detected_date
                    )

                except ValueError:

                    initial_date = None

            receipt_date = st.date_input(

                "Receipt Date",

                value=initial_date,

                key=f"receipt_date_{version}"

            )


            # ==================== REVIEW PRODUCTS ====================

            st.subheader("Review and Correct Products")

            st.caption(
                "Edit descriptions, amounts and categories. "
                "Add missing products or remove incorrect rows."
            )

            editable_products = []

            for index, product in enumerate(
                original_products,
                start=1
            ):

                suggested_category = product.get(
                    "Suggested_Category"
                )

                if suggested_category not in categories:

                    suggested_category = None

                editable_products.append({

                    "Product_ID": index,

                    "Description": product.get(
                        "Description", ""
                    ),

                    "Amount_MKD": product.get(
                        "Amount_MKD"
                    ),

                    "Category": suggested_category,

                    "Naive_Bayes": product.get(
                        "Naive_Bayes_Category"
                    ),

                    "Logistic_Regression": product.get(
                        "Logistic_Regression_Category"
                    )

                })

            editor_df = pd.DataFrame(

                editable_products,

                columns=[

                    "Product_ID",
                    "Description",
                    "Amount_MKD",
                    "Category",
                    "Naive_Bayes",
                    "Logistic_Regression"

                ]

            )

            editor_df["Product_ID"] = pd.array(

                editor_df["Product_ID"],

                dtype="Int64"

            )

            editor_df["Amount_MKD"] = pd.to_numeric(

                editor_df["Amount_MKD"],

                errors="coerce"

            ).astype(float)

            if editor_df.empty:

                st.warning(
                    "No products were extracted. "
                    "You can add missing products below."
                )

            edited_products = st.data_editor(

                editor_df,

                num_rows="dynamic",

                hide_index=True,

                use_container_width=True,

                disabled=[

                    "Product_ID",
                    "Naive_Bayes",
                    "Logistic_Regression"

                ],

                column_config={

                    "Product_ID": None,

                    "Description": st.column_config.TextColumn(

                        "Product Description",

                        required=True,

                        width="large"

                    ),

                    "Amount_MKD": st.column_config.NumberColumn(

                        "Amount (MKD)",

                        min_value=0.0,

                        format="%.2f",

                        required=True

                    ),

                    "Category": st.column_config.SelectboxColumn(

                        "Confirmed Category",

                        options=categories,

                        required=True

                    ),

                    "Naive_Bayes": None,

                    "Logistic_Regression": None

                },

                key=f"product_editor_{version}"

            )


            # ==================== AI DETAILS ====================

            if SHOW_AI_ANALYSIS:

                with st.expander(
                    "View AI Classification Details"
                ):

                    confidence_rows = []

                    for product in original_products:

                        confidence_rows.append({

                            "Description": product.get(
                                "Description"
                            ),

                            "Naive Bayes": product.get(
                                "Naive_Bayes_Category"
                            ),

                            "NB Confidence (%)": product.get(
                                "Naive_Bayes_Confidence"
                            ),

                            "Logistic Regression": product.get(
                                "Logistic_Regression_Category"
                            ),

                            "LR Confidence (%)": product.get(
                                "Logistic_Regression_Confidence"
                            ),

                            "Models Agree": product.get(
                                "Models_Agree"
                            )

                        })

                    if confidence_rows:

                        st.dataframe(

                            pd.DataFrame(confidence_rows),

                            hide_index=True,

                            use_container_width=True

                        )

                    else:

                        st.info(
                            "No AI classification details available."
                        )

                    st.caption(
                        "Confidence values represent original "
                        "model predictions, not verified accuracy."
                    )


            # ==================== VERIFY TOTAL ====================

            st.divider()

            st.subheader("Verify Receipt Total")

            calculated_total = float(

                pd.to_numeric(

                    edited_products["Amount_MKD"],

                    errors="coerce"

                ).fillna(0).sum()

            )

            verified_total = st.number_input(

                "Actual receipt total (MKD)",

                min_value=0.0,

                value=float(detected_total)
                if detected_total is not None
                else None,

                step=0.01,

                format="%.2f",

                key=f"verified_total_{version}"

            )

            col1, col2 = st.columns(2)

            col1.metric(

                "Verified Products Total",

                f"{calculated_total:.2f} MKD"

            )

            if verified_total is not None:

                difference = round(

                    verified_total - calculated_total,

                    2

                )

                col2.metric(

                    "Difference",

                    f"{difference:.2f} MKD"

                )

                if abs(difference) > 0.01:

                    st.warning(
                        "The sum of products differs from "
                        "the receipt total. Please review "
                        "the amounts and possible rounding."
                    )

                else:

                    st.success(
                        "Product amounts match the receipt total."
                    )

            else:

                col2.metric(

                    "Difference",

                    "Not available"

                )


            # ==================== SAVE RECEIPT ====================

            st.divider()

            confirmed = st.checkbox(

                "I have verified the date, products, "
                "amounts and categories.",

                key=f"confirmation_{version}"

            )

            if st.session_state.receipt_saved:

                st.success(
                    "This receipt has been saved successfully."
                )

            if st.button(

                "Save Receipt",

                icon=":material/save:",

                type="primary",

                use_container_width=True,

                disabled=(

                    not confirmed

                    or st.session_state.receipt_saved

                    or duplicate

                ),

                key=f"save_receipt_{version}"

            ):

                try:

                    if receipt_already_exists(image_hash):

                        raise ValueError(
                            "This receipt is already saved."
                        )

                    if receipt_date is None:

                        raise ValueError(
                            "Please enter the receipt date."
                        )

                    if verified_total is None:

                        raise ValueError(
                            "Please enter the actual receipt total."
                        )

                    if edited_products.empty:

                        raise ValueError(
                            "Add at least one product."
                        )

                    products_to_save = []

                    original_by_id = {

                        index: product

                        for index, product in enumerate(

                            original_products,

                            start=1

                        )

                    }

                    for _, row in edited_products.iterrows():

                        description = row["Description"]

                        amount = optional_number(
                            row["Amount_MKD"]
                        )

                        category = row["Category"]

                        if pd.isna(description) or not str(description).strip():

                            raise ValueError(
                                "A product description is missing."
                            )

                        if (

                            amount is None

                            or not math.isfinite(amount)

                            or amount < 0

                        ):

                            raise ValueError(
                                "A product amount is missing or invalid."
                            )

                        if pd.isna(category) or category not in categories:

                            raise ValueError(
                                "Please confirm a category for every product."
                            )

                        product_id = row["Product_ID"]

                        original = {}

                        if pd.notna(product_id):

                            original = original_by_id.get(

                                int(product_id),

                                {}

                            )

                        products_to_save.append({

                            "Description": str(
                                description
                            ).strip(),

                            "Amount_MKD": amount,

                            "Category": category,

                            "Naive_Bayes_Category": original.get(
                                "Naive_Bayes_Category"
                            ),

                            "Logistic_Regression_Category": original.get(
                                "Logistic_Regression_Category"
                            ),

                            "Naive_Bayes_Confidence": original.get(
                                "Naive_Bayes_Confidence"
                            ),

                            "Logistic_Regression_Confidence": original.get(
                                "Logistic_Regression_Confidence"
                            )

                        })

                    receipt_id = save_receipt(

                        user_id=user_id,

                        image_name=f"{uploaded_file.name}__{image_hash}",

                        receipt_date=receipt_date,

                        receipt_total=verified_total,

                        products=products_to_save,

                        confirmed=True

                    )

                    st.session_state.receipt_saved = True

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Could not save receipt: {error}"
                    )


# ==================== HISTORY ====================

elif page == "History":

    st.header("Expense History")

    st.caption(
        "View and manage your saved receipts and expenses."
    )

    receipts = get_receipts(user_id)

    expenses = get_expenses(user_id)

    if receipts.empty:

        st.info(
            "You haven't saved any receipts yet."
        )

        st.button(

            "Scan Your First Receipt",

            icon=":material/document_scanner:",

            type="primary",

            use_container_width=True,

            on_click=navigate,

            args=("Scan Receipt",)

        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Total Expenses",

            f"{expenses['Amount_MKD'].sum():,.2f} MKD"

        )

        col2.metric(

            "Receipts",

            len(receipts)

        )

        col3.metric(

            "Products",

            len(expenses)

        )

        st.divider()

        tab1, tab2 = st.tabs([

            "Receipts",

            "Products"

        ])


        # ==================== RECEIPT CARDS ====================

        with tab1:

            st.subheader("Your Receipts")

            st.caption(
                "Select a receipt to view its products."
            )

            previous_date = None

            for _, receipt in receipts.iterrows():

                receipt_id = int(
                    receipt["Receipt_ID"]
                )

                receipt_date = str(
                    receipt["Date"]
                )

                if receipt_date != previous_date:

                    st.markdown(
                        f"**{format_date(receipt_date)}**"
                    )

                    previous_date = receipt_date

                total = receipt["Receipt_Total_MKD"]

                if pd.isna(total):

                    total = receipt["Calculated_Total_MKD"]

                product_count = int(
                    receipt["Product_Count"]
                )

                label = (

                    f"🧾  {float(total):,.2f} MKD"

                    f"  ·  {product_count} "

                    f"{'product' if product_count == 1 else 'products'}"

                )

                with st.expander(label):

                    st.caption(
                        f"Receipt #{receipt_id}"
                    )

                    selected_products = expenses[

                        expenses["Receipt_ID"]
                        == receipt_id

                    ]

                    for _, product in selected_products.iterrows():

                        render_product_card(

                            description=product["Description"],

                            amount=product["Amount_MKD"],

                            category=product["Category"]

                        )

                    st.divider()

                    st.write(

                        "**Total:** "

                        f"{float(total):,.2f} MKD"

                    )

                    confirm_delete = st.checkbox(

                        "Confirm receipt deletion",

                        key=f"delete_confirm_{receipt_id}"

                    )

                    if st.button(

                        "Delete Receipt",

                        icon=":material/delete:",

                        key=f"delete_receipt_{receipt_id}",

                        disabled=not confirm_delete,

                        use_container_width=True

                    ):

                        delete_receipt(

                            user_id,

                            receipt_id

                        )

                        st.rerun()


        # ==================== PRODUCT CARDS ====================

        with tab2:

            st.subheader("Your Products")

            selected_category = st.selectbox(

                "Category",

                ["All Categories"] + categories

            )

            filtered_expenses = expenses.copy()

            if selected_category != "All Categories":

                filtered_expenses = filtered_expenses[

                    filtered_expenses["Category"]
                    == selected_category

                ]

            st.caption(

                f"{len(filtered_expenses)} products"

            )

            if filtered_expenses.empty:

                st.info(
                    "No expenses found in this category."
                )

            else:

                for _, product in filtered_expenses.iterrows():

                    render_product_card(

                        description=product["Description"],

                        amount=product["Amount_MKD"],

                        category=product["Category"],

                        expense_date=product["Date"]

                    )

                st.download_button(

                    "Download Expenses",

                    icon=":material/download:",

                    data=filtered_expenses[[

                        "Date",
                        "Description",
                        "Amount_MKD",
                        "Category",
                        "Receipt_ID"

                    ]].to_csv(index=False).encode("utf-8-sig"),

                    file_name="expense_history.csv",

                    mime="text/csv",

                    use_container_width=True

                )


# ==================== AI ANALYSIS ====================

elif page == "AI Analysis" and SHOW_AI_ANALYSIS:

    st.header("AI Model Analysis")

    st.caption(
        "Academic evaluation of the expense categorization system."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Samples", "5,431")

    col2.metric("Categories", len(categories))

    col3.metric("Algorithms", "2")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([

        "Model Performance",

        "Feature Analysis",

        "Real Receipts",

        "OCR + AI"

    ])


    # ==================== FINAL MODEL RESULTS ====================

    with tab1:

        st.subheader(
            "Final Cross-Validation Results"
        )

        display_results_file(
            "final_nb_lr_cross_validation.csv"
        )

        st.subheader(
            "Final Synthetic Testing Results"
        )

        display_results_file(
            "final_nb_lr_testing.csv"
        )

        comparison = pd.DataFrame({

            "Experiment": [

                "Synthetic Test",

                "Real Manual Input",

                "Real OCR Input"

            ],

            "Naive Bayes": [

                66.37,

                78.26,

                77.78

            ],

            "Logistic Regression": [

                74.23,

                82.61,

                80.56

            ]

        })

        st.subheader(
            "Classification Accuracy Comparison"
        )

        st.bar_chart(

            comparison.set_index("Experiment")

        )

        st.caption(
            "Synthetic testing: 1,106 samples. "
            "Real manual input: 46 products. "
            "Real OCR input: 36 matched products."
        )


    # ==================== FEATURE ANALYSIS ====================

    with tab2:

        st.subheader(
            "Feature Ablation Study"
        )

        ablation = display_results_file(
            "feature_ablation.csv"
        )

        if ablation is not None and {

            "Experiment",
            "Algorithm",
            "Accuracy (%)"

        }.issubset(ablation.columns):

            st.bar_chart(

                ablation.pivot_table(

                    index="Experiment",

                    columns="Algorithm",

                    values="Accuracy (%)"

                )

            )

        st.info(
            "Description is the most important feature. "
            "Amount provides additional classification information."
        )

        st.subheader("Date Ablation Study")

        date_results = display_results_file(
            "date_ablation.csv"
        )

        if date_results is not None and {

            "Experiment",
            "Algorithm",
            "Accuracy (%)"

        }.issubset(date_results.columns):

            st.bar_chart(

                date_results.pivot_table(

                    index="Experiment",

                    columns="Algorithm",

                    values="Accuracy (%)"

                )

            )

        st.caption(
            "Feature and date ablation results are "
            "from earlier development experiments."
        )


    # ==================== REAL RECEIPTS ====================

    with tab3:

        st.subheader(
            "Real Expense Evaluation"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Real Receipts", 14)

        col2.metric("Real Products", 46)

        col3.metric("Represented Categories", 6)

        display_results_file(
            "real_test_metrics.csv"
        )

        st.warning(
            "The real receipt dataset is small and "
            "contains imbalanced categories. A majority-class "
            "baseline would achieve 84.78% accuracy, "
            "so accuracy alone is not sufficient."
        )


    # ==================== OCR + AI ====================

    with tab4:

        st.subheader(
            "End-to-End Pipeline Evaluation"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Expected Products", 46)

        col2.metric("Extracted Products", 43)

        col3.metric("Matched Products", 36)

        st.subheader(
            "Receipt Parser Performance"
        )

        display_results_file(
            "parser_v2_metrics.csv"
        )

        st.subheader(
            "OCR + AI Classification Performance"
        )

        pipeline_metrics = display_results_file(
            "pipeline_metrics.csv"
        )

        if pipeline_metrics is not None:

            chart_columns = [

                "Classification_Accuracy_Percent",

                "Balanced_Accuracy_Percent",

                "Macro_F1_Percent",

                "End_to_End_F1_Percent"

            ]

            if set(

                ["Model"] + chart_columns

            ).issubset(pipeline_metrics.columns):

                st.bar_chart(

                    pipeline_metrics.set_index("Model")[
                        chart_columns
                    ]

                )

        st.caption(
            "Development evaluation, not independent validation. "
            "End-to-end metrics measure product recognition "
            "and classification, not price accuracy."
        )