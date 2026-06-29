# =============================================================================
# OLIST E-COMMERCE - FULL PROJECT ANALYSIS
# =============================================================================
import pandas as pd
import matplotlib.pyplot as plt


def print_story(question, insight, impact, action):
    # Prints the Insight -> Impact -> Action summary of a question to the terminal.
    print("\n" + "-" * 78)
    print("STORY  |  " + question)
    print("-" * 78)
    print("INSIGHT:", insight)
    print("IMPACT :", impact)
    print("ACTION :", action)


# Load all the tables we will use across the questions.
orders = pd.read_csv("olist_orders_dataset.csv")
items = pd.read_csv("olist_order_items_dataset.csv")
payments = pd.read_csv("olist_order_payments_dataset.csv")
reviews = pd.read_csv("olist_order_reviews_dataset.csv")
customers = pd.read_csv("olist_customers_dataset.csv")
products = pd.read_csv("olist_products_dataset.csv")
sellers = pd.read_csv("olist_sellers_dataset.csv")
translation = pd.read_csv("product_category_name_translation.csv")

# Turn the order date columns into real dates
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
for column in date_columns:
    orders[column] = pd.to_datetime(
        orders[column], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )

print("Setup done. Orders loaded:", orders.shape)


# #############################################################################
# Q1 - DELIVERY PERFORMANCE & SLA
# Question: Are we delivering orders on time,how do delays affect customers?
# #############################################################################

# Keep only delivered orders that have the dates we need
delivered = orders[orders["order_status"] == "delivered"].copy()
delivered = delivered.dropna(subset=[
    "order_purchase_timestamp",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
])
delivered["delivery_days"] = (
    delivered["order_delivered_customer_date"] - delivered["order_purchase_timestamp"]
).dt.total_seconds() / 86400
delivered["delay_days"] = (
    delivered["order_delivered_customer_date"] - delivered["order_estimated_delivery_date"]
).dt.total_seconds() / 86400
delivered["late"] = delivered["delay_days"] > 0

# KPIs
on_time_rate = (delivered["late"] == False).mean() * 100
late_rate = delivered["late"].mean() * 100
late_orders = delivered[delivered["late"] == True]
print("\n[Q1] On-time rate:", round(on_time_rate, 1), "%   Late rate:", round(late_rate, 1), "%")
print("[Q1] Avg delivery:", round(delivered["delivery_days"].mean(), 1), "days")
print("[Q1] Avg delay of late orders:", round(late_orders["delay_days"].mean(), 1), "days")

# Chart: late rate by month (only months with >=200 orders)
delivered["month"] = delivered["order_purchase_timestamp"].dt.to_period("M")
monthly = delivered.groupby("month").agg(orders=("order_id", "count"), late_rate=("late", "mean"))
monthly = monthly[monthly["orders"] >= 200]
plt.figure(figsize=(9, 4))
plt.plot(monthly.index.astype(str), monthly["late_rate"] * 100, marker="o", color="indianred")
plt.title("Q1 - Late delivery rate by month")
plt.xlabel("Month"); plt.ylabel("Late rate (%)")
plt.xticks(rotation=90); plt.tight_layout(); plt.show()

# Chart: worst states by late rate
delivered_geo = delivered.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left")
state_late = delivered_geo.groupby("customer_state").agg(orders=("order_id", "count"), late_rate=("late", "mean"))
state_late = state_late[state_late["orders"] >= 200]
worst_states = (state_late["late_rate"] * 100).sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 4))
plt.bar(worst_states.index, worst_states.values, color="indianred")
plt.title("Q1 - Worst 10 states by late delivery rate")
plt.xlabel("State"); plt.ylabel("Late rate (%)")
plt.tight_layout(); plt.show()

# Chart: review score by size of delay
order_review = reviews[["order_id", "review_score"]].drop_duplicates("order_id")
delivered_review = delivered.merge(order_review, on="order_id", how="left").dropna(subset=["review_score"])
delivered_review["delay_group"] = pd.cut(
    delivered_review["delay_days"], bins=[-1000, 0, 3, 7, 1000],
    labels=["On time", "1-3 days late", "3-7 days late", "7+ days late"],
)
score_by_delay = delivered_review.groupby("delay_group", observed=True)["review_score"].mean()
print("[Q1] Avg review by delay:\n", score_by_delay.round(2))
plt.figure(figsize=(7, 4))
plt.bar(score_by_delay.index.astype(str), score_by_delay.values, color="indianred")
plt.title("Q1 - Average review score by delay")
plt.xlabel("Delay group"); plt.ylabel("Review score (1-5)"); plt.ylim(0, 5)
plt.tight_layout(); plt.show()

# Where does the time go?
steps = delivered.dropna(subset=["order_approved_at", "order_delivered_carrier_date"]).copy()
steps["purchase_to_approval"] = (steps["order_approved_at"] - steps["order_purchase_timestamp"]).dt.total_seconds() / 86400
steps["approval_to_carrier"] = (steps["order_delivered_carrier_date"] - steps["order_approved_at"]).dt.total_seconds() / 86400
steps["carrier_to_customer"] = (steps["order_delivered_customer_date"] - steps["order_delivered_carrier_date"]).dt.total_seconds() / 86400
step_names = ["Purchase to approval", "Approval to carrier", "Carrier to customer"]
step_values = [steps["purchase_to_approval"].mean(), steps["approval_to_carrier"].mean(), steps["carrier_to_customer"].mean()]
print("[Q1] Time at each step (days):", [round(float(v), 1) for v in step_values])
plt.figure(figsize=(7, 4))
plt.bar(step_names, step_values, color="steelblue")
plt.title("Q1 - Average time at each step (days)"); plt.ylabel("Days")
plt.tight_layout(); plt.show()

print_story(
    "Q1 Delivery & SLA",
    "About 92% of orders arrive on time, but the promise (~24 days) is heavily padded "
    "vs the real ~13 days, late orders are ~10 days late, late delivery drops reviews "
    "from ~4.3 to ~2.6 stars, and the carrier/last-mile step is ~74% of the total time.",
    "The high on-time rate hides severe, fragile failures that are the #1 cause of bad "
    "reviews - and bad reviews scare away future customers.",
    "Tighten the padded promise, focus fixes on the carrier/last-mile step and the worst "
    "regions, and recover late orders quickly with an apology or voucher.",
)


# #############################################################################
# Q2 - REVENUE & BUSINESS GROWTH
# Question: How big is the business, is it growing, and what drives revenue?
# #############################################################################

# Revenue (GMV) = total of all item prices. AOV = revenue / number of orders.
gmv = items["price"].sum()
freight_total = items["freight_value"].sum()
num_orders = items["order_id"].nunique()
aov = gmv / num_orders
print("\n[Q2] GMV (total revenue):", round(gmv))
print("[Q2] Average order value:", round(aov, 2))
print("[Q2] Freight as % of (price + freight):", round(100 * freight_total / (gmv + freight_total), 1), "%")

# Chart: revenue by month
items_dates = items.merge(orders[["order_id", "order_purchase_timestamp"]], on="order_id", how="left")
items_dates["month"] = items_dates["order_purchase_timestamp"].dt.to_period("M")
rev_month = items_dates.groupby("month").agg(revenue=("price", "sum"), orders=("order_id", "nunique"))
rev_month = rev_month[rev_month["orders"] >= 200]
plt.figure(figsize=(9, 4))
plt.plot(rev_month.index.astype(str), rev_month["revenue"], marker="o", color="seagreen")
plt.title("Q2 - Revenue by month"); plt.xlabel("Month"); plt.ylabel("Revenue (R$)")
plt.xticks(rotation=90); plt.tight_layout(); plt.show()

# Chart: top categories by revenue
items_cat = (items.merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
                  .merge(translation, on="product_category_name", how="left"))
top_cat_rev = items_cat.groupby("product_category_name_english")["price"].sum().sort_values(ascending=False).head(10)
print("[Q2] Top 5 categories share of revenue:", round(100 * top_cat_rev.head(5).sum() / gmv), "%")
plt.figure(figsize=(9, 4))
plt.bar(top_cat_rev.index, top_cat_rev.values, color="seagreen")
plt.title("Q2 - Top 10 categories by revenue"); plt.ylabel("Revenue (R$)")
plt.xticks(rotation=75); plt.tight_layout(); plt.show()

print_story(
    "Q2 Revenue & Growth",
    "Total revenue is about R$13.6M with an average order value of ~R$138. Revenue ramped "
    "up early (a young marketplace) but flattened in 2018, and the top 5 categories make "
    "about 40% of all revenue.",
    "Growth has stalled, and the business leans heavily on a few categories (dependency risk).",
    "Investigate why 2018 plateaued, and grow the weaker categories to spread the risk.",
)


# #############################################################################
# Q3 - CUSTOMER BEHAVIOR & RETENTION
# Question: Who are our customers and do they come back?
# #############################################################################
orders_cust = orders.merge(
    customers[["customer_id", "customer_unique_id", "customer_state"]],
    on="customer_id", how="left",
)
orders_per_person = orders_cust.groupby("customer_unique_id")["order_id"].nunique()
repeat_rate = 100 * (orders_per_person > 1).mean()
print("\n[Q3] Repeat customers (more than 1 order):", round(repeat_rate, 1), "%")
print("[Q3] One-time customers:", round(100 - repeat_rate, 1), "%")

# Chart: top states by number of orders
top_states = orders_cust.groupby("customer_state")["order_id"].nunique().sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 4))
plt.bar(top_states.index, top_states.values, color="slateblue")
plt.title("Q3 - Top 10 states by number of orders"); plt.ylabel("Orders")
plt.tight_layout(); plt.show()

print_story(
    "Q3 Customer Behavior & Retention",
    "Only about 3% of customers ever order twice (96.9% are one-time buyers), and the three "
    "states SP, RJ and MG together make about 67% of all orders.",
    "The business depends almost entirely on expensive new-customer acquisition and is "
    "concentrated in a few states.",
    "Build retention with follow-ups and loyalty, and target under-served states for growth.",
)


# #############################################################################
# Q4 - SELLER PERFORMANCE & DISTRIBUTION
# Question: How healthy and concentrated is the seller marketplace?
# #############################################################################

# Revenue per sellerand how concentrated revenue is (Pareto).
revenue_per_seller = items.groupby("seller_id")["price"].sum().sort_values(ascending=False)
num_sellers = len(revenue_per_seller)
top_20pct = int(num_sellers * 0.20)
top20_share = 100 * revenue_per_seller.head(top_20pct).sum() / revenue_per_seller.sum()
print("\n[Q4] Active sellers:", num_sellers)
print("[Q4] Top 20% of sellers share of revenue:", round(top20_share), "%")

# Chart: top seller states
seller_states = sellers.groupby("seller_state").size().sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 4))
plt.bar(seller_states.index, seller_states.values, color="darkorange")
plt.title("Q4 - Top 10 states by number of sellers"); plt.ylabel("Sellers")
plt.tight_layout(); plt.show()

print_story(
    "Q4 Seller Performance & Distribution",
    "The top 20% of sellers make about 83% of revenue, and roughly 60% of all sellers are "
    "located in Sao Paulo.",
    "There is heavy dependence on a small group of sellers, and a lopsided supply base that "
    "also helps explain slower delivery outside SP (see Q1).",
    "Protect and support the top sellers, help mid-tier sellers grow, and recruit sellers in "
    "other regions to shorten delivery distances.",
)


# #############################################################################
# Q5 - DELIVERY & LOGISTICS OPERATIONS
# #############################################################################
# The question is almost the same as Q1 answer
print("\n[Q5] Covered within Q1 (logistics bottleneck, geography, freight vs speed).")

print_story(
    "Q5 Delivery & Logistics Operations",
    "The logistics picture is already answered in Q1: the carrier/last-mile step is ~74% of "
    "the delivery time, and delays are worst in the north/north-east regions.",
    "The biggest operational lever is the last-mile transport step, not the seller or payment.",
    "Invest in the carrier/last-mile step (better carriers, local delivery hubs) rather than "
    "pushing sellers to ship faster.",
)


# #############################################################################
# Q6 - PRODUCT & CATEGORY INTELLIGENCE
# Question: What sells more
# #############################################################################

# Chart: top categories by number of orders
top_cat_orders = items_cat.groupby("product_category_name_english")["order_id"].nunique().sort_values(ascending=False).head(10)
plt.figure(figsize=(9, 4))
plt.bar(top_cat_orders.index, top_cat_orders.values, color="teal")
plt.title("Q6 - Top 10 categories by number of orders"); plt.ylabel("Orders")
plt.xticks(rotation=75); plt.tight_layout(); plt.show()

# Do more photos mean more sales?
sales_per_product = items.groupby("product_id").size().rename("sales").reset_index()
prod_sales = products.merge(sales_per_product, on="product_id", how="left").fillna({"sales": 0})
corr_photos = prod_sales["product_photos_qty"].corr(prod_sales["sales"])
print("\n[Q6] Correlation between number of photos and sales:", round(corr_photos, 3))

print_story(
    "Q6 Product & Category Intelligence",
    "A few everyday categories dominate orders, but the number of product photos has almost "
    "no relationship with sales (correlation ~0.00).",
    "Adding more photos is not a reliable way to sell more; category and price matter more "
    "(note: most products sell in tiny numbers, so this signal is weak).",
    "Keep the top categories well stocked and focus on pricing and assortment, not photo count.",
)


# #############################################################################
# Q7 - PAYMENTS & FINANCIAL PATTERNS
# Question: How do customers pay, and does it affect how much they spend?
# #############################################################################

# Chart: payment method mix
pay_mix = payments["payment_type"].value_counts(normalize=True) * 100
print("\n[Q7] Payment method mix (%):\n", pay_mix.round(1))
plt.figure(figsize=(7, 4))
plt.bar(pay_mix.index, pay_mix.values, color="mediumvioletred")
plt.title("Q7 - Payment method mix"); plt.ylabel("Share of payments (%)")
plt.tight_layout(); plt.show()

# Do installment users spend more?
one_installment = payments[payments["payment_installments"] == 1]["payment_value"].mean()
many_installments = payments[payments["payment_installments"] > 1]["payment_value"].mean()
print("[Q7] Avg payment - 1 installment:", round(one_installment, 2))
print("[Q7] Avg payment - many installments:", round(many_installments, 2))
plt.figure(figsize=(6, 4))
plt.bar(["1 installment", "More than 1"], [one_installment, many_installments], color="mediumvioletred")
plt.title("Q7 - Average payment by installment use"); plt.ylabel("Average payment (R$)")
plt.tight_layout(); plt.show()

print_story(
    "Q7 Payments & Financial Patterns",
    "Credit cards are about 74% of payments, and customers who pay in installments spend "
    "about 75% more per order (R$197 vs R$112).",
    "There is heavy reliance on one payment method (fees and risk), but installments clearly "
    "drive bigger baskets.",
    "Keep alternative payment methods healthy, and promote installments to lift order value "
    "while watching fees and credit risk.",
)