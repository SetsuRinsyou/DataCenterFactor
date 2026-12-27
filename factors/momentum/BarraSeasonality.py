"""CNE6 Seasonality 二级因子。"""

import pandas as pd

from factor_base import FactorBase
from factors.barra.BarraCNE6Descriptors import (
    calculate_season,
    standardize_descriptor,
)


class BarraSeasonality(FactorBase):
    """过去五年同日历日之后一个月的日收益均值/标准差。"""

    def __init__(self):
        super().__init__(window="6Y", data_fields=["close", "total_mv"])

    def calculate_daily_factor(
        self,
        trade_date: str,
        symbols: list[str],
        market_data: dict[str, pd.DataFrame],
        history_start: str,
    ) -> pd.Series:
        close = market_data["close"].loc[history_start:trade_date].reindex(
            columns=symbols
        )
        descriptor = calculate_season(close, trade_date)
        market_cap = market_data["total_mv"].reindex(
            index=[trade_date], columns=symbols
        ).iloc[0] * 10_000
        return standardize_descriptor(descriptor, market_cap).reindex(symbols)
