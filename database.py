import sqlite3
import pandas as pd
import math
import bcrypt

from pathlib import Path
from datetime import date


# ==================== CONFIGURATION ====================

DB_PATH = Path(__file__).resolve().parent / "database" / "expenses.db"


# ==================== CONNECTION ====================

def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DB_PATH)

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# ==================== CREATE TABLES ====================

def initialize_database():

    connection = get_connection()

    try:

        with connection:

            connection.execute("BEGIN IMMEDIATE")

            # ==================== USERS ====================

            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    monthly_income REAL NOT NULL
                        CHECK(monthly_income >= 0),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # ==================== RECEIPTS ====================

            connection.execute("""
                CREATE TABLE IF NOT EXISTS receipts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    image_name TEXT,
                    receipt_date TEXT NOT NULL,
                    receipt_total REAL CHECK(receipt_total >= 0),
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
                )
            """)

            # ==================== DATABASE MIGRATION ====================

            receipt_columns = connection.execute("""
                PRAGMA table_info(receipts)
            """).fetchall()

            column_names = [
                column[1]
                for column in receipt_columns
            ]

            if "user_id" not in column_names:

                connection.execute("""
                    ALTER TABLE receipts
                    ADD COLUMN user_id INTEGER
                    REFERENCES users(id)
                    ON DELETE CASCADE
                """)

            # ==================== EXPENSES ====================

            connection.execute("""
                CREATE TABLE IF NOT EXISTS expenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    receipt_id INTEGER NOT NULL,
                    description TEXT NOT NULL,
                    amount_mkd REAL NOT NULL
                        CHECK(amount_mkd >= 0),
                    category TEXT NOT NULL,
                    nb_category TEXT,
                    lr_category TEXT,
                    nb_confidence REAL,
                    lr_confidence REAL,

                    FOREIGN KEY (receipt_id)
                    REFERENCES receipts(id)
                    ON DELETE CASCADE
                )
            """)

            # ==================== INDEXES ====================

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_receipts_user
                ON receipts(user_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_expenses_receipt
                ON expenses(receipt_id)
            """)

            # Require an owner for all new receipts,
            # including receipts in migrated databases.

            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS require_receipt_owner
                BEFORE INSERT ON receipts
                WHEN NEW.user_id IS NULL
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Receipt owner is required'
                    );
                END
            """)

            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS prevent_owner_removal
                BEFORE UPDATE OF user_id ON receipts
                WHEN NEW.user_id IS NULL
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Receipt owner is required'
                    );
                END
            """)

    finally:

        connection.close()


# ==================== VALIDATE INCOME ====================

def validate_income(monthly_income):

    monthly_income = float(monthly_income)

    if (
        not math.isfinite(monthly_income)
        or monthly_income < 0
    ):

        raise ValueError("Invalid monthly income.")

    return monthly_income


# ==================== REGISTER USER ====================

def register_user(
    full_name,
    email,
    password,
    monthly_income
):

    full_name = full_name.strip()

    email = email.strip().lower()

    if not full_name:

        raise ValueError("Full name is required.")

    if (
        email.count("@") != 1
        or not email.split("@")[0]
        or "." not in email.split("@")[-1]
        or any(char.isspace() for char in email)
    ):

        raise ValueError("Enter a valid email address.")

    if len(password) < 8:

        raise ValueError(
            "Password must contain at least 8 characters."
        )

    if len(password.encode("utf-8")) > 72:

        raise ValueError(
            "Password is too long."
        )

    monthly_income = validate_income(
        monthly_income
    )

    password_hash = bcrypt.hashpw(

        password.encode("utf-8"),

        bcrypt.gensalt()

    ).decode("utf-8")

    initialize_database()

    connection = get_connection()

    try:

        with connection:

            cursor = connection.execute("""
                INSERT INTO users (
                    full_name,
                    email,
                    password_hash,
                    monthly_income
                )
                VALUES (?, ?, ?, ?)
            """, (
                full_name,
                email,
                password_hash,
                monthly_income
            ))

            user_id = cursor.lastrowid

        return user_id

    except sqlite3.IntegrityError as error:

        if "users.email" in str(error):

            raise ValueError(
                "An account with this email already exists."
            ) from error

        raise

    finally:

        connection.close()


# ==================== LOGIN USER ====================

def authenticate_user(email, password):

    email = email.strip().lower()

    if len(password.encode("utf-8")) > 72:

        return None

    initialize_database()

    connection = get_connection()

    connection.row_factory = sqlite3.Row

    try:

        user = connection.execute("""
            SELECT
                id,
                full_name,
                email,
                password_hash,
                monthly_income
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

        if user is None:

            return None

        valid_password = bcrypt.checkpw(

            password.encode("utf-8"),

            user["password_hash"].encode("utf-8")

        )

        if not valid_password:

            return None

        return {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "monthly_income": user["monthly_income"]
        }

    finally:

        connection.close()


# ==================== GET USER PROFILE ====================

def get_user(user_id):

    initialize_database()

    connection = get_connection()

    connection.row_factory = sqlite3.Row

    try:

        user = connection.execute("""
            SELECT
                id,
                full_name,
                email,
                monthly_income,
                created_at
            FROM users
            WHERE id = ?
        """, (user_id,)).fetchone()

        if user is None:

            return None

        return dict(user)

    finally:

        connection.close()


# ==================== UPDATE MONTHLY INCOME ====================

def update_monthly_income(
    user_id,
    monthly_income
):

    monthly_income = validate_income(
        monthly_income
    )

    initialize_database()

    connection = get_connection()

    try:

        with connection:

            cursor = connection.execute("""
                UPDATE users
                SET monthly_income = ?
                WHERE id = ?
            """, (
                monthly_income,
                user_id
            ))

            if cursor.rowcount == 0:

                raise ValueError("User not found.")

        return True

    finally:

        connection.close()


# ==================== SAVE VERIFIED RECEIPT ====================

def save_receipt(
    user_id,
    image_name,
    receipt_date,
    receipt_total,
    products,
    confirmed=False
):

    if user_id is None:

        raise ValueError("Authentication required.")

    if not confirmed:

        raise ValueError(
            "Receipt must be verified before saving."
        )

    if not products:

        raise ValueError(
            "Receipt must contain at least one product."
        )

    receipt_date = date.fromisoformat(
        str(receipt_date)
    ).isoformat()

    if receipt_total is not None:

        receipt_total = float(receipt_total)

        if (
            not math.isfinite(receipt_total)
            or receipt_total < 0
        ):

            raise ValueError("Invalid receipt total.")

    validated_products = []

    for product in products:

        description = str(
            product.get("Description") or ""
        ).strip()

        amount = product.get("Amount_MKD")

        category = str(
            product.get("Category") or ""
        ).strip()

        if not description:

            raise ValueError(
                "Missing product description."
            )

        if amount is None:

            raise ValueError(
                "Missing product amount."
            )

        amount = float(amount)

        if not math.isfinite(amount) or amount < 0:

            raise ValueError(
                "Invalid product amount."
            )

        if not category:

            raise ValueError(
                "Missing confirmed category."
            )

        validated_products.append((
            description,
            amount,
            category,
            product.get("Naive_Bayes_Category"),
            product.get("Logistic_Regression_Category"),
            product.get("Naive_Bayes_Confidence"),
            product.get("Logistic_Regression_Confidence")
        ))

    initialize_database()

    connection = get_connection()

    try:

        with connection:

            cursor = connection.execute("""
                INSERT INTO receipts (
                    user_id,
                    image_name,
                    receipt_date,
                    receipt_total
                )
                VALUES (?, ?, ?, ?)
            """, (
                user_id,
                image_name,
                receipt_date,
                receipt_total
            ))

            receipt_id = cursor.lastrowid

            connection.executemany("""
                INSERT INTO expenses (
                    receipt_id,
                    description,
                    amount_mkd,
                    category,
                    nb_category,
                    lr_category,
                    nb_confidence,
                    lr_confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (receipt_id, *product)
                for product in validated_products
            ])

        return receipt_id

    finally:

        connection.close()


# ==================== GET USER EXPENSES ====================

def get_expenses(user_id):

    if user_id is None:

        raise ValueError("Authentication required.")

    initialize_database()

    connection = get_connection()

    try:

        expenses = pd.read_sql_query("""
            SELECT
                e.id AS Expense_ID,
                r.id AS Receipt_ID,
                r.receipt_date AS Date,
                e.description AS Description,
                e.amount_mkd AS Amount_MKD,
                e.category AS Category,
                e.nb_category AS Naive_Bayes_Category,
                e.lr_category AS Logistic_Regression_Category,
                e.nb_confidence AS Naive_Bayes_Confidence,
                e.lr_confidence AS Logistic_Regression_Confidence,
                r.image_name AS Image_Name

            FROM expenses e

            JOIN receipts r
                ON e.receipt_id = r.id

            WHERE r.user_id = ?

            ORDER BY r.receipt_date DESC, e.id DESC

        """, connection, params=(user_id,))

        return expenses

    finally:

        connection.close()


# ==================== GET USER RECEIPTS ====================

def get_receipts(user_id):

    if user_id is None:

        raise ValueError("Authentication required.")

    initialize_database()

    connection = get_connection()

    try:

        receipts = pd.read_sql_query("""
            SELECT
                r.id AS Receipt_ID,
                r.image_name AS Image_Name,
                r.receipt_date AS Date,
                r.receipt_total AS Receipt_Total_MKD,
                COUNT(e.id) AS Product_Count,
                COALESCE(SUM(e.amount_mkd), 0)
                    AS Calculated_Total_MKD

            FROM receipts r

            LEFT JOIN expenses e
                ON r.id = e.receipt_id

            WHERE r.user_id = ?

            GROUP BY r.id

            ORDER BY r.receipt_date DESC, r.id DESC

        """, connection, params=(user_id,))

        return receipts

    finally:

        connection.close()


# ==================== DELETE USER RECEIPT ====================

def delete_receipt(
    user_id,
    receipt_id
):

    if user_id is None:

        raise ValueError("Authentication required.")

    initialize_database()

    connection = get_connection()

    try:

        with connection:

            cursor = connection.execute("""
                DELETE FROM receipts
                WHERE id = ?
                AND user_id = ?
            """, (
                receipt_id,
                user_id
            ))

        return cursor.rowcount > 0

    finally:

        connection.close()


# ==================== DATABASE TEST ====================

if __name__ == "__main__":

    initialize_database()

    print("\n===== DATABASE INITIALIZATION =====")

    print("Database initialized successfully.")

    print("Database path:", DB_PATH)

    connection = get_connection()

    try:

        tables = connection.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """).fetchall()

        print("\nAvailable tables:")

        for table in tables:

            print("-", table[0])

        total_users = connection.execute("""
            SELECT COUNT(*) FROM users
        """).fetchone()[0]

        total_receipts = connection.execute("""
            SELECT COUNT(*) FROM receipts
        """).fetchone()[0]

        total_expenses = connection.execute("""
            SELECT COUNT(*) FROM expenses
        """).fetchone()[0]

        legacy_receipts = connection.execute("""
            SELECT COUNT(*) FROM receipts
            WHERE user_id IS NULL
        """).fetchone()[0]

        print("\nTotal users:", total_users)

        print("Total receipts:", total_receipts)

        print("Total expenses:", total_expenses)

        print("Unassigned legacy receipts:", legacy_receipts)

    finally:

        connection.close()

    print("\n===== DATABASE READY =====")