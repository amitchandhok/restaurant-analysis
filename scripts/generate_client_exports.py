"""Create messy synthetic exports for the simulated client data."""

from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_DIR = ROOT / "data" / "raw" / "historical"
EXPERIMENT_DIR = ROOT / "data" / "raw" / "experiment"

HISTORICAL_SEED = 20261227
EXPERIMENTAL_SEED = 20261227

def generate_order_truth() -> pd.DataFrame:
    rng = np.random.default_rng(HISTORICAL_SEED)
    dates = pd.date_range(start="2023-01-01", end="2023-06-30", freq="D")

    weather = pd.DataFrame({
        "date": dates})
    weather["temp_c"] = np.clip(
        2
        + 18
        * np.sin(
            (weather["date"].dt.dayofyear - 80)
            / 365
            * 2
            * np.pi
        )
        + rng.normal(0, 4, len(dates)),
        -12,
        32,
    )

    weather["precip_mm"] = np.where(
        rng.random(len(dates)) < 0.28,
        rng.gamma(1.5,4, len(dates)),
        0,
    )

    records: list[dict[str, object]] = []
    order_id = 100001

    for i, date in enumerate(dates):
        weekend = date.weekday() >= 5

        expected_orders = (
            (54 if weekend else 38)
            * (1 + 0.004 * i)
            * (0.92 if weather.loc[i, "precip_mm"] > 8 else 1.0)
        )

        for _ in range(rng.poisson(expected_orders)):
            if weekend:
                daypart = rng.choice(["lunch", "dinner", "late"], p=[0.27, 0.58, 0.15],
                                     )
            else:
                daypart = rng.choice(["lunch", "dinner", "late"], p=[0.22, 0.68, 0.10],
                                     )

            channel = rng.choice(
                ["dine_in", "pickup", "delivery"],
                p=[0.52, 0.22, 0.26],
            )

            expected_subtotal = {
                "lunch": 21,
                "dinner": 30,
                "late": 16,
            }[daypart]

            subtotal = max(
                8,
                rng.gamma(4, expected_subtotal / 4)
            )

            promotion = rng.choice(
                ["NONE", "WELCOME20", "BOGO_SIDE"],
                p=[0.78, 0.14, 0.08],
            )

            discount = (
                subtotal
                * (0.20 if promotion == "WELCOME20" else 0)
                + (5 if promotion == "BOGO_SIDE" else 0)
            )
            discount = min(discount, subtotal * 0.45)

            net_sales = subtotal - discount

            food_cost_rate = {
                "lunch": 0.32,
                "dinner": 0.30,
                "late": 0.34,
            }[daypart]

            food_cost = subtotal * (food_cost_rate + rng.normal(0, 0.025))

            channel_fee = (
                net_sales * 0.26 if channel == "delivery" else 0
            )

            payment_fee = (
                net_sales
                * (0.029 if channel in ["pickup", "delivery"] else 0.018)
                + 0.30
            )

            packaging = {
                "dine_in": 0.35,
                "pickup": 1.15,
                "delivery": 1.65,
            }[channel]

            variable_labour = {
                "dine_in": 0.62,
                "pickup": 0.82,
                "delivery": 0.72,
            }[channel]

            identified = rng.random() < {
                "dine_in": 0.62,
                "pickup": 0.82,
                "delivery": 0.72,
            }[channel]

            if identified:
                segment = rng.choice(
                    ["office", "neighbourhood", "destination"],
                    p=[0.28, 0.54, 0.18],
                )
            else:
                segment = None

            records.append({
                "order_id": order_id,
                "date": date,
                "daypart": daypart,
                "channel": channel,
                "segment": segment,
                "promotion": promotion,
                "subtotal": subtotal,
                "discount": discount,
                "net_sales": net_sales,
                "food_cost": food_cost,
                "channel_fee": channel_fee,
                "payment_fee": payment_fee,
                "packaging": packaging,
                "variable_labour": variable_labour,
            })

            order_id += 1

    return pd.DataFrame.from_records(records)

def add_timestamps_and_customers(orders: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(HISTORICAL_SEED + 1)
    result = orders.copy()

    hours = {
        "lunch": np.arange(11, 14),
        "dinner": np.arange(17, 22),
        "late": np.arange(22, 24),
    }

    result["ordered_at_toronto"] = [
        date
        + pd.Timedelta(
            hours=int(rng.choice(hours[daypart])),
            minutes=int(rng.integers(0, 60)),
        )
        for date,daypart in zip(result["date"], result["daypart"])
    ]

    segment_prefixes = {
        "office": "O",
        "neighbourhood": "N",
        "destination": "D",
    }

    customer_ids = []

    for segment in result["segment"]:
        if pd.isna(segment):
            customer_ids.append(None)
            continue

        prefix = segment_prefixes[str(segment)]
        customer_number = int(np.clip(rng.zipf(1.7), 1, 700))
        customer_ids.append (f"{prefix}{customer_number:04d}")

    result["customer_id"] = customer_ids
    return result

def make_historical_exports(orders: pd.DataFrame) -> None:
    rng = np.random.default_rng(HISTORICAL_SEED + 2)
    costs = orders[["order_id", "food_cost", "packaging", "variable_labour"]].copy()

    pos = orders.loc[
        orders["channel"].isin(["dine_in", "pickup"])
    ].copy()

    pos["tax"] = pos["net_sales"] * 0.13
    pos["tip"] = np.where(
        pos["channel"] == "dine_in",
        pos["net_sales"]
        * rng.choice(
            [0, 0.15, 0.18, 0.20],
            size=len(pos),
            p=[0.12, 0.45, 0.40, 0.03],
        ),
        0,
    )

    pos["customer_payment"] = pos["net_sales"] + pos["tax"] + pos["tip"]

    pos["status"] = "completed"

    pos["updated_at"] = (
        pos["ordered_at_toronto"]
        + pd.Timedelta(minutes = 5)
    )

    pos_columns = [
        "order_id",
        "ordered_at_toronto",
        "updated_at",
        "customer_payment",
        "status",
        "channel",
        "promotion",
        "subtotal",
        "discount",
        "tax",
        "tip",
        "segment",
        "customer_id",
        "payment_fee",
    ]

    pos = pos[pos_columns]

    duplicated_rows = pos.sample(
        n = 423,
        random_state = HISTORICAL_SEED,
    ).copy()

    duplicated_rows["updated_at"] = (
        duplicated_rows["updated_at"] + pd.Timedelta(minutes=2)
    )
    cancelled = pos.sample(n=12, random_state=HISTORICAL_SEED + 5).copy()

    cancelled["status"] = "cancelled"
    cancelled["customer_payment"] = 0

    pos_raw = pd.concat(
        [pos, duplicated_rows, cancelled],
        ignore_index=True,
    ).sample(
        frac=1,
        random_state=HISTORICAL_SEED,
    )

    delivery = orders.loc[
        orders["channel"] == "delivery"
    ].copy()

    delivery["created_at_utc"] = (
        pd.to_datetime(delivery["ordered_at_toronto"])
        .dt.tz_localize("America/Toronto")
        .dt.tz_convert("UTC")
    )

    delivery["status"] = "completed"
    delivery["platform_commission"] = delivery["channel_fee"]
    delivery["restaurant_payout"] = (delivery["net_sales"] - delivery["channel_fee"] - delivery["platform_commission"])

    delivery_columns = [
        "order_id",
        "created_at_utc",
        "status",
        "platform_commission",
        "restaurant_payout",
        "customer_id",
        "segment",
        "discount",
        "promotion",
        "subtotal",
        "net_sales",
        "payment_fee",
    ]

    delivery = delivery[delivery_columns]

    customers = (
        orders.loc[orders["customer_id"].notna()]
        .groupby("customer_id", as_index=False)
        .agg(
            segment=("segment", "first"),
            first_order_date=("date", "min"),
            last_order_date=("date", "max"),
            historical_orders = ("order_id", "size"),
        )
    )

    customers["marketing_concent"] = (rng.random(len(customers)) < 0.78)

    redemptions = orders.loc[
        orders["promotion"].ne("NONE"),
        ["order_id", "customer_id", "promotion", "date"]
    ].copy()

    weather = (
        orders[["date"]]
        .drop_duplicates()
        .sort_values("date")
        .reset_index(drop=True)
    )

    weather["precip_mm"] = np.where(
        rng.random(len(weather)) < 0.28,
        rng.gamma(1.5, 4, len(weather)),
        0,
    )

    pos_raw.to_csv(HISTORICAL_DIR / "pos_orders.csv", index=False)
    delivery.to_csv(HISTORICAL_DIR / "delivery_orders.csv", index=False)
    customers.to_csv(HISTORICAL_DIR / "customers.csv", index=False)
    redemptions.to_csv(HISTORICAL_DIR / "redemptions.csv", index=False)
    weather.to_csv(HISTORICAL_DIR / "weather.csv", index=False)
    costs.to_csv(HISTORICAL_DIR / "costs.csv", index=False)

def generate_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(EXPERIMENTAL_SEED)
    customer_count = 12000

    assignments = pd.DataFrame({
        "customer_id": [f"C{n:05d}" for n in range(1, customer_count + 1)],
        "segment": rng.choice(["office", "neighbourhood"], size=customer_count, p=[0.62, 0.38]),
    })

    expected_frequency = np.where(
        assignments["segment"] == "office",
        1.3,
        0.8
    )

    assignments["baseline_orders_28d"] = np.clip(
        rng.poisson(expected_frequency),
        0,
        5
    )

    frequency_band = pd.cut(
        assignments["baseline_orders_28d"],
        bins=[-1, 0, 2, 99],
        labels=["0", "1_2", "3_plus"],
    )

    assignments["stratum"] = assignments["segment"].astype(str) + "_" + frequency_band.astype(str)

    assignments["variant"] = ""

    for stratum_indices in assignments.groupby("stratum").groups.values():
        shuffled = np.array(list(stratum_indices))
        rng.shuffle(shuffled)
        split = len(shuffled) // 2

        assignments.loc[shuffled[:split], "variant"] = "control"
        assignments.loc[shuffled[split:], "variant"] = "treatment"

    is_office = assignments["segment"].eq("office")
    is_treatment = assignments["variant"].eq("treatment")
    log_odds = (
        -2.55
        + 0.32 * assignments["baseline_orders_28d"]
        + 0.18 * is_office
        + 0.42 * is_treatment
        + 0.18
        + 0.18 * (is_office & is_treatment)
    )
    probability = 1 / (1 + np.exp(-log_odds))
    converted = rng.random(customer_count) < probability

    outcomes = assignments[["customer_id"]].copy()
    outcomes["converted"] = converted
    outcomes["orders_14d"] = (
        converted.astype(int)
        + ((rng.random(customer_count) < 0.12) & converted).astype(int)
    )

    order_value = np.maximum(
        10,
        rng.normal(22.50, 5, customer_count),
    )
    outcomes["net_sales"] = np.where(
        outcomes["converted"],
        outcomes["orders_14d"] * order_value,
        0,
    )
    outcomes["promo_cost"] = np.where(
        is_treatment & outcomes["converted"],
        5,
        0,
    )
    outcomes["contribution_margin"] = np.where(
        outcomes["converted"],
        outcomes["net_sales"] * 0.49
        - outcomes["orders_14d"] * 4
        - outcomes["promo_cost"],
        0,
    )
    outcomes["received_offer"] = is_treatment

    contaminated_control = assignments.loc[
        assignments["variant"].eq("control"),
        "customer_id",
    ].sample(n=9, random_state=HISTORICAL_SEED)
    outcomes.loc[
        outcomes["customer_id"].isin(contaminated_control),
        "received_offer",
    ] = True

    return assignments, outcomes

def main() -> None:
    HISTORICAL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

    orders = generate_order_truth()
    orders = add_timestamps_and_customers(orders)
    make_historical_exports(orders)

    assignments, outcomes = generate_experiment()

    assignments.to_csv(
        EXPERIMENT_DIR / "assignments.csv",
        index=False
    )

    outcomes.to_csv(
        EXPERIMENT_DIR / "outcomes.csv",
        index= False
    )

    print("Synthetic client exports generated")
    print(f"True historical orders: {len(orders):,}")
    print(f"Experiment Customers: {len(assignments):,}")

if __name__ == "__main__":
    main()
