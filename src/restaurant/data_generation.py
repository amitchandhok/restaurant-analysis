"""Generate deterministic data for restaurants and reviews."""

import numpy as np
import pandas as pd

HISTORICAL_SEED = 20261227
EXPERIMENTAL_SEED = 20261227

def generate_historical_orders(
        seed: int = HISTORICAL_SEED,
) -> pd.DataFrame:
    """Generate six months of syuthetic historical orders data for restaurants."""
    rng = np.random.default_rng(seed)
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
            * (1 + 0.004 + i)
            * (0.92 if weather.iloc[i, "precip_mm"] > 8 else 1.0)
        )