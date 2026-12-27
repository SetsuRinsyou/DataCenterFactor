"""最新可见报告期的流动负债 MRQ 除以总负债 MRQ。"""

import numpy as np
import pandas as pd

from factor_base import FactorBase


class CurrentLiabilityRatioPIT(FactorBase):
    """读取PIT事件；两项余额取同一期，字段缺失不回退旧报告。"""

    def __init__(self):
        super().__init__(
            window="1D", data_fields=[],
            financial_report_fields=["total_cur_liab_mrq", "total_liab_mrq"],
        )

    def calculate_daily_factor(
        self, trade_date, symbols, market_data, history_start, financial_report_data
    ):
        """按所有来源中最新报告期选值；可得日期和修订由DataManager处理。"""
        if financial_report_data.empty:
            return pd.Series(np.nan, index=symbols, dtype=float)
        latest = (
            financial_report_data.reset_index().sort_values("report_end_date")
            .groupby("ts_code", sort=False).tail(1)
            .set_index("ts_code").reindex(symbols)
        )
        numerator = latest["total_cur_liab_mrq"]
        denominator = latest["total_liab_mrq"]
        valid = np.isfinite(numerator) & np.isfinite(denominator) & denominator.ne(0)
        return (numerator.where(valid) / denominator.where(valid)).replace(
            [np.inf, -np.inf], np.nan
        ).reindex(symbols)
