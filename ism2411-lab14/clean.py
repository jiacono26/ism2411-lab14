# Self-Assessment
#
# 1. Which cleaning decision - drop, fill, or flag - feels most
# ambiguous, and what more would you want to know?
# Filling feels most ambiguous to me, especially filling a missing
# unit_price with the column mean: the order really happened, but the
# price I invent flows straight into revenue, so I am manufacturing a
# number the business will report. Before doing that on real data I
# would want to know why the values are missing (a broken export? one
# store? one week?), how many there are, and whether a better source -
# the product catalog, or the median price for that product category -
# could supply the real price instead of an overall average.
#
# 2. Would someone who didn't know this dataset understand why each
# decision was made, just from the comments?
# That is the standard I wrote the comments to: each one gives the
# reason, not just the action - essential identifiers are dropped
# because an order with no ID or date cannot be attributed or audited,
# numeric gaps are filled because they are few and dropping whole
# orders over one blank would lose real sales, and negative prices are
# kept because they are returns, not typos. Where I only described the
# mechanics at first (the date and price conversions), I revised the
# comment to say what goes wrong if you skip the step.
#
# 3. After describe(), what was the most important unexpected thing?
# How much a handful of bad rows can dominate the summary: the 9,999
# quantity placeholders pushed the maximum revenue into the millions
# and dragged the mean well above the median, so the "average order"
# describe() first reported was mostly measuring a data-entry error.
# I also did not expect negative revenue at all until I saw the
# minimum - checking before assuming it was a mistake mattered,
# because those rows are returns and are real.

import pandas as pd

# --- Exercise 1: Inspect ---
df = pd.read_csv("data/messy_sales.csv")
df.info()
print(df.isnull().sum())
# Data quality issues observed on first inspection:
# 1. "Unit Price" is dtype object, not float, because values are stored
#    as text like "$1,299.00" (and returns as "-$45.00").
# 2. "Quantity Sold" loads as float64 instead of int64, and
#    "Order Date" loads as object (text), because both contain blanks
#    and, for dates, mixed formats and junk values like "TBD".
# 3. Missing values are spread across the file: Order ID and
#    Order Date are each missing on roughly 1% of rows, and
#    Unit Price and Quantity Sold are each missing on roughly 2%.
# 4. There are exact duplicate rows, and a few Quantity Sold values of
#    9999 that are placeholders, not real orders (see Exercise 6).

# --- Exercise 2: Standardize column names ---
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())

# --- Exercise 3: Handle missing values ---
print("Shape before cleaning:", df.shape)
# Why drop here: an order with no order_id or no order_date cannot be
# traced, dated, or audited, so there is nothing trustworthy to fill in.
df = df.dropna(subset=["order_id", "order_date"])
# Why fill here: quantity_sold is missing on only a small share of
# rows, and dropping those orders would throw away real sales over one
# blank field, so the column mean is a reasonable stand-in.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].mean())
# unit_price also has only a few missing values, but it is still text
# at this point ("$1,299.00"), so it has to be made numeric before a
# mean exists. That conversion is done in Exercise 4; its missing
# values are filled with the mean immediately after conversion, for
# the same reason as quantity_sold.
print("Shape after dropping essential-column rows:", df.shape)
print(df.isnull().sum())

# --- Exercise 4: Fix types ---
# Why errors="coerce": the column mixes ISO dates, US-style dates like
# 03/14/2025, and junk like "TBD". Coercing turns anything pandas
# cannot parse in the main format into NaT instead of crashing, and
# counting the NaT values tells us how much date data we lost.
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print("Dates that became NaT:", df["order_date"].isna().sum())
# Why strip first: "$" and "," are characters, not numbers - without
# removing both, "$1,299.00" cannot become the float 1299.0. Stripping
# "$" from "-$45.00" leaves "-45.00", so returns stay negative.
df["unit_price"] = (
    df["unit_price"].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False)
)
df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
# Fill the few missing prices with the mean now that the column is
# numeric (see Exercise 3 for why filling, not dropping).
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].mean())
df["unit_price"] = df["unit_price"].astype(float)
df["quantity_sold"] = df["quantity_sold"].astype(int)
# order_id loaded as float only because blanks forced it; now that the
# blank-ID rows are dropped, it converts back to a true integer ID.
df["order_id"] = df["order_id"].astype(int)
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)

# --- Exercise 5: Check duplicates ---
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Shape after dropping duplicates:", df.shape)

# --- Exercise 6: Describe ---
print(df.describe())
# Two statistics that look suspicious, and what probably explains them:
# 1. Minimum revenue is negative. Business explanation: these are
#    returns - unit_price was entered as "-$45.00" - money that went
#    back to customers. That is real activity, so we KEEP these rows.
# 2. Maximum revenue is absurdly high (millions) and the mean sits far
#    above the median. Business explanation: a few rows have
#    quantity_sold = 9999, a placeholder someone typed when the real
#    quantity was unknown, and price x 9999 invents a giant order.
# Action on the clear error: drop the quantity_sold == 9999 rows,
# because a placeholder is not an order and leaving it in would
# inflate every total and average Lab 15 reports.
df = df[df["quantity_sold"] != 9999]
print("Shape after dropping 9999 placeholder rows:", df.shape)

# --- Exercise 7: Save ---
df.to_csv("data/clean_sales.csv", index=False)
reloaded = pd.read_csv("data/clean_sales.csv")
reloaded.info()
# order_date comes back as object (text) above, because a CSV stores
# characters, not dates. Parsing it on load restores datetime64:
reloaded = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
reloaded.info()
print(reloaded.shape)
