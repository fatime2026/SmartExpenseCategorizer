import streamlit as st

from database import (
    register_user,
    authenticate_user,
    get_user,
    update_monthly_income
)


# ==================== SESSION MANAGEMENT ====================

def initialize_auth():

    if "user_id" not in st.session_state:
        st.session_state.user_id = None

    if "auth_page" not in st.session_state:
        st.session_state.auth_page = "Login"


def is_authenticated():

    return st.session_state.get("user_id") is not None


def get_current_user():

    if not is_authenticated():
        return None

    return get_user(
        st.session_state.user_id
    )


# ==================== LOGIN ====================

def render_login():

    st.header("Welcome Back")

    st.caption(
        "Sign in to manage your personal expenses."
    )

    with st.form("login_form"):

        email = st.text_input(
            "Email Address"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Sign In",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not email.strip() or not password:

            st.warning(
                "Please enter your email and password."
            )

        else:

            try:

                user = authenticate_user(
                    email,
                    password
                )

                if user is not None:

                    st.session_state.clear()

                    st.session_state.user_id = user["id"]

                    st.rerun()

                else:

                    st.error(
                        "Invalid email or password."
                    )

            except Exception:

                st.error(
                    "Unable to sign in. Please try again."
                )

    st.divider()

    st.write("Don't have an account?")

    if st.button(
        "Create an Account",
        use_container_width=True
    ):

        st.session_state.auth_page = "Register"

        st.rerun()


# ==================== REGISTRATION ====================

def render_register():

    st.header("Create Your Account")

    st.caption(
        "Start managing your personal finances."
    )

    with st.form("register_form"):

        full_name = st.text_input(
            "Full Name"
        )

        email = st.text_input(
            "Email Address"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        monthly_income = st.number_input(
            "Monthly Income (MKD)",
            min_value=0.0,
            value=None,
            step=500.0,
            format="%.2f",
            help=(
                "Your monthly income will be used "
                "to analyze your spending and "
                "generate overspending warnings."
            )
        )

        submitted = st.form_submit_button(
            "Create Account",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not full_name.strip():

            st.warning(
                "Please enter your full name."
            )

        elif not email.strip():

            st.warning(
                "Please enter your email address."
            )

        elif len(password) < 8:

            st.warning(
                "Password must contain at least "
                "8 characters."
            )

        elif password != confirm_password:

            st.warning(
                "Passwords do not match."
            )

        elif monthly_income is None:

            st.warning(
                "Please enter your monthly income."
            )

        else:

            try:

                register_user(
                    full_name=full_name,
                    email=email,
                    password=password,
                    monthly_income=monthly_income
                )

                st.session_state.auth_page = "Login"

                st.session_state.registration_success = True

                st.rerun()

            except ValueError as error:

                st.error(str(error))

            except Exception:

                st.error(
                    "Unable to create your account. "
                    "Please try again."
                )

    st.divider()

    st.write("Already have an account?")

    if st.button(
        "Back to Sign In",
        use_container_width=True
    ):

        st.session_state.auth_page = "Login"

        st.rerun()


# ==================== AUTHENTICATION PAGE ====================

def render_auth_page():

    initialize_auth()

    st.html("""
    <div style="
        text-align: center;
        padding: 20px 0 24px;
    ">

        <div style="
            font-size: 48px;
            margin-bottom: 8px;
        ">
            💰
        </div>

        <div style="
            color: #064E3B;
            font-size: 32px;
            font-weight: 800;
            letter-spacing: -1px;
        ">
            SmartExpense
        </div>

        <div style="
            color: #64748B;
            font-size: 14px;
            margin-top: 5px;
        ">
            Your money, made simple.
        </div>

    </div>
    """)

    left, center, right = st.columns(
        [1, 2, 1]
    )

    with center:

        if st.session_state.pop(
            "registration_success",
            False
        ):

            st.success(
                "Account created successfully! "
                "You can now sign in."
            )

        if st.session_state.auth_page == "Register":

            render_register()

        else:

            render_login()


# ==================== LOGOUT ====================

def logout():

    st.session_state.clear()

    st.session_state.user_id = None

    st.session_state.auth_page = "Login"

    st.rerun()


# ==================== PROFILE SETTINGS ====================

def render_profile():

    user = get_current_user()

    if user is None:

        logout()

        return

    st.header("My Profile")

    st.caption(
        "Manage your personal and financial information."
    )

    st.subheader("Account Information")

    col1, col2 = st.columns(2)

    with col1:

        st.text_input(
            "Full Name",
            value=user["full_name"],
            disabled=True
        )

    with col2:

        st.text_input(
            "Email Address",
            value=user["email"],
            disabled=True
        )

    st.divider()

    # ==================== FINANCIAL SETTINGS ====================

    st.subheader("Financial Settings")

    st.metric(
        "Current Monthly Income",
        f"{user['monthly_income']:,.2f} MKD"
    )

    with st.form("income_form"):

        monthly_income = st.number_input(
            "Update Monthly Income (MKD)",
            min_value=0.0,
            value=float(user["monthly_income"]),
            step=500.0,
            format="%.2f"
        )

        submitted = st.form_submit_button(
            "Save Changes",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            update_monthly_income(
                user_id=user["id"],
                monthly_income=monthly_income
            )

            st.session_state.income_updated = True

            st.rerun()

        except ValueError as error:

            st.error(str(error))

        except Exception:

            st.error(
                "Unable to update monthly income."
            )

    if st.session_state.pop(
        "income_updated",
        False
    ):

        st.success(
            "Monthly income updated successfully."
        )

    st.info(
        "Your monthly income is used to calculate "
        "remaining income and generate spending warnings."
    )

    # ==================== ACCOUNT SETTINGS ====================

    st.divider()

    st.subheader("Account Settings")

    st.caption(
        "Sign out of your SmartExpense account."
    )

    st.html("""
    <style>

    .st-key-profile_logout button {
        background: #FEF2F2 !important;
        color: #DC2626 !important;
        border: 1px solid #FECACA !important;
        border-radius: 12px !important;
        min-height: 48px !important;
        font-weight: 600 !important;
    }

    .st-key-profile_logout button:hover {
        background: #FEE2E2 !important;
        border-color: #FCA5A5 !important;
    }

    </style>
    """)

    if st.button(
        "Sign Out",
        icon=":material/logout:",
        key="profile_logout",
        use_container_width=True
    ):

        logout()