import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# 1. Load Dataset
# -----------------------------
pizdf = pd.read_csv("pizza_sales.csv")

print("Dataset Shape:", pizdf.shape)
print("Columns:", pizdf.columns)

# -----------------------------
# 2. Basic KPIs
# -----------------------------
total_revenue = pizdf["total_price"].sum()
total_orders = pizdf["order_id"].nunique()
total_quantity = pizdf["quantity"].sum()

average_order_value = total_revenue / total_orders
avg_pizzas_per_order = total_quantity / total_orders

print("Total Revenue:", total_revenue)
print("Total Orders:", total_orders)
print("Total Quantity Sold:", total_quantity)
print("Average Order Value:", average_order_value)
print("Average Pizzas per Order:", avg_pizzas_per_order)

# -----------------------------
# 3. Date & Time Feature Engineering
# -----------------------------
pizdf['order_date'] = pd.to_datetime(pizdf['order_date'], dayfirst=True, errors='coerce')
pizdf['order_time'] = pd.to_datetime(pizdf['order_time'], format='%H:%M:%S', errors='coerce')

pizdf['year'] = pizdf['order_date'].dt.year
pizdf['month'] = pizdf['order_date'].dt.month
pizdf['day'] = pizdf['order_date'].dt.day
pizdf['hour'] = pizdf['order_time'].dt.hour

# -----------------------------
# 4. Quantity Sold by Hour & Pizza Category
# -----------------------------
qty_hour_cat = (
    pizdf.groupby(['hour', 'pizza_category'])['quantity']
    .sum()
    .unstack()
    .fillna(0)
)

qty_hour_cat.plot(kind='bar', stacked=True)
plt.title("Quantity Sold by Hour and Pizza Category")
plt.xlabel("Hour of Day")
plt.ylabel("Quantity Sold")
plt.tight_layout()
plt.show()

# -----------------------------
# 5. Revenue by Pizza Size
# -----------------------------
rev_size = pizdf.groupby('pizza_size')['total_price'].sum()

plt.figure()
plt.pie(
    rev_size,
    labels=rev_size.index,
    autopct='%1.1f%%',
    startangle=90
)
plt.title("Revenue Contribution by Pizza Size")
plt.show()

# -----------------------------
# 6. Top 10 Pizzas by Revenue
# -----------------------------
revenue_by_pizza = (
    pizdf.groupby('pizza_name')['total_price']
    .sum()
    .sort_values(ascending=False)
)

plt.figure()
revenue_by_pizza.head(10).plot(kind='barh')
plt.title("Top 10 Pizzas by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Pizza Name")
plt.gca().invert_yaxis()
plt.show()

# -----------------------------
# 7. Top 10 Pizzas by Number of Orders
# -----------------------------
orders_by_pizza = (
    pizdf.groupby('pizza_name')['order_id']
    .nunique()
    .sort_values(ascending=False)
)

plt.figure()
orders_by_pizza.head(10).plot(kind='barh')
plt.title("Top 10 Pizzas by Number of Orders")
plt.xlabel("Number of Orders")
plt.ylabel("Pizza Name")
plt.gca().invert_yaxis()
plt.show()
