"""最新可见报告期的成本费用TTM除以期末总资产。"""

import numpy as np
import pandas as pd

from factor_base import FactorBase


class OperatingLeveragePIT(FactorBase):
    """PIT成本费用TTM与同一期总资产MRQ比较，字段缺失不回退。"""

    def __init__(self):
        super().__init__(
            window="1D",
            data_fields=[],
            financial_report_fields=[
                "oper_cost_ttm",
                "sell_exp_ttm",
                "admin_exp_ttm",
                "total_assets_mrq",
            ],
        )

    def calculate_daily_factor(
        self, trade_date, symbols, market_data, history_start, financial_report_data
    ):
        """销售、管理费用至少一项有效；营业成本或资产缺失则返回NaN。"""
        if financial_report_data.empty:
            return pd.Series(np.nan, index=symbols, dtype=float)
        latest = (
            financial_report_data.reset_index().sort_values("report_end_date")
            .groupby("ts_code", sort=False).tail(1)
            .set_index("ts_code").reindex(symbols)
        )
        cost = latest["oper_cost_ttm"]
        sga = latest[["sell_exp_ttm", "admin_exp_ttm"]].sum(axis=1, min_count=1)
        assets = latest["total_assets_mrq"]
        numerator = cost + sga
        valid = np.isfinite(numerator) & np.isfinite(assets) & assets.ne(0)
        return (numerator.where(valid) / assets.where(valid)).replace(
            [np.inf, -np.inf], np.nan
        ).reindex(symbols)
