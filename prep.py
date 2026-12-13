import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    """Load the raw customers CSV as strings without converting empty values to NaN."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (ChatGPT), checked by me
def clean_customers(raw):
    """Clean raw customer records according to rules R1 through R8."""
    orig_cols = list(raw.columns)
    df = raw.copy()

    # R1: Strip leading and trailing spaces from every value.
    df = df.apply(lambda col: col.str.strip())

    # R2: Convert plan and area_type into Title case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee into a whole number by removing "Rs" and commas.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No (case-insensitive) into 1/0. Drop other values.
    churn_lower = df["churned"].str.lower()
    df = df[churn_lower.isin(["yes", "no"])].copy()
    df["churned"] = churn_lower[df.index].map({"yes": 1, "no": 0}).astype(int)

    # R5: Remove duplicate customer_id rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Convert tenure_months to integer. Drop empty, zero and negative values.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[tenure.notna() & (tenure > 0)].copy()
    df["tenure_months"] = tenure[df.index].astype(int)

    # R7: Convert avg_speed_mbps to numeric, preserving missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert outages_last_3m, support_calls_last_3m and late_payments_last_6m to int.
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    return df[orig_cols].reset_index(drop=True)


# AI-assisted (ChatGPT), checked by me
def churn_rate_by(df, column):
    """Calculate churn rate (%) rounded to 1 decimal, sorted by group value ascending."""
    rates = df.groupby(column)["churned"].mean() * 100
    return rates.round(1).sort_index(ascending=True)


# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    """Run data loading, cleaning, summary output, CSV export, and EDA plotting."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    churn_rate = round(clean["churned"].mean() * 100, 1)
    missing_speed = int(clean["avg_speed_mbps"].isna().sum())

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)

    by_payment = churn_rate_by(clean, "payment_mode")
    by_calls = churn_rate_by(clean, "support_calls_last_3m")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    by_payment.plot(kind="bar", ax=axes[0], color="steelblue", edgecolor="black")
    axes[0].set_title("Churn Percentage by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=30)

    by_calls.plot(kind="bar", ax=axes[1], color="coral", edgecolor="black")
    axes[1].set_title("Churn Percentage by Support Calls (Last 3m)")
    axes[1].set_xlabel("Support Calls (Last 3m)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    fig.savefig("out/eda.png", dpi=150)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())
