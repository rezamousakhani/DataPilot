# Sample datasets

Three synthetic, deterministic CSV files live here. They contain no real
customer or business data; values are generated to be internally consistent and
to demonstrate the product's real capabilities. They are loaded through the same
`POST /datasets` upload API as a user's own file.

Each file is paired with guided questions in
[`frontend/samples.py`](../frontend/samples.py). Every question carries a fixed,
validated analysis plan that is sent to `POST /datasets/{id}/analysis`; the test
suite uploads each file and executes every plan against the real backend.

## `retail_sales.csv` — Retail Sales

182 order lines (180 generated rows + 2 exact duplicates) across 2024.

| Column | Kind | Notes |
| --- | --- | --- |
| `order_id` | text | `ORD-10001`… |
| `order_date` | date | 2024-01-01 … 2024-12-31 |
| `region` | text | North, South, East, West |
| `category` | text | Electronics, Home, Apparel, Grocery |
| `channel` | text | Online, Store, Partner |
| `units` | number | 1–8, plus two bulk orders of 42 |
| `unit_price` | number | Category-dependent |
| `discount_pct` | number | 0–25; a few values are missing |
| `sales_amount` | number | `units × unit_price × (1 − discount)` rounded to cents |
| `customer_segment` | text | Consumer, Small Business, Enterprise; a few values are missing |
| `returned` | boolean | Complete |

Quality issues: 2 duplicate rows, missing `discount_pct` and
`customer_segment`, two bulk-order outliers.

Guided questions:

1. What is the total sales amount by region?
2. Which categories have the highest total sales?
3. How did monthly sales change over the year?
4. What is the average sales amount by channel for returned orders?
5. How many orders are in the dataset?
6. Which columns have missing values?

## `ecommerce_customers.csv` — E-commerce Customers

152 customers (150 generated + 2 exact duplicates) with 2024 signup dates.

| Column | Kind | Notes |
| --- | --- | --- |
| `customer_id` | text | `CUST-1001`… |
| `signup_date` | date | 2024 |
| `country` | text | US, UK, DE, FR, CA, AU |
| `segment` | text | Consumer, SMB, Enterprise |
| `sessions` | number | 2–40; a few values are missing |
| `purchases` | number | 0–12, never more than sessions |
| `lifetime_value` | number | Derived from purchases, segment, and variation; a few missing |
| `churn_risk` | number | 0.05–0.95, lower for engaged customers |
| `is_active` | boolean | `churn_risk < 0.62` |
| `acquisition_channel` | text | Organic, Paid Search, Referral, Social; a few missing |

Quality issues: 2 duplicate rows, missing `sessions`, `lifetime_value`, and
`acquisition_channel`.

Guided questions:

1. What is the average lifetime value by segment?
2. Which 5 countries have the most customers?
3. How many customers signed up each month?
4. What is the average lifetime value for active Enterprise customers?
5. How many distinct countries do customers come from?
6. Which columns have missing values?

## `support_operations.csv` — Support Operations

162 tickets (160 generated + 2 exact duplicates) created July–December 2024.

| Column | Kind | Notes |
| --- | --- | --- |
| `ticket_id` | text | `TKT-20001`… |
| `created_date` | date | 2024-07-01 … 2024-12-31 |
| `team` | text | Billing, Technical, Onboarding, Returns |
| `priority` | text | Low, Medium, High, Urgent |
| `channel` | text | Email, Chat, Phone |
| `issue_type` | text | Billing, Login, Delivery, Refund, Other; a few missing |
| `resolution_hours` | number | Priority-dependent; empty for every non-Closed ticket; two long escalations |
| `first_response_minutes` | number | 2–180 |
| `satisfaction` | number | 1–5 for closed tickets; missing otherwise |
| `status` | text | Closed, Open, Pending |
| `reopened` | boolean | Complete |

Quality issues: 2 duplicate rows, missing `resolution_hours`, `satisfaction`,
and `issue_type`, two long-running escalations as outliers.

Guided questions:

1. What is the average resolution time by team?
2. Which 3 teams handle the most tickets?
3. How many tickets were created each month?
4. What is the average satisfaction for High priority tickets?
5. How many tickets were reopened?
6. Which columns have missing values?

## Suggested preparation walkthrough

1. Load a sample on the **Dataset** page.
2. Open **Prepare** and review the quality panel (missing values, duplicates,
   numeric summaries, categorical summaries, correlation).
3. Add **Drop duplicate rows**, then **Fill missing values** or
   **Drop rows with missing values**, and preview the plan.
4. Confirm and **Apply plan** to store a new version; the original stays intact.
5. Open the derived version and run a guided question on the **Analyst** page —
   the duplicate count is now zero and totals reflect the cleaned data.
