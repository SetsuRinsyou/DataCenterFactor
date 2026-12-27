"""归母权益 MRQ的报告期同比增长率。"""

import numpy as np
import pandas as pd

from factor_base import FactorBase


class EquityGrowth(FactorBase):
    """最新已知报告期与去年同期比较，以基期绝对值为分母。"""

    def __init__(self, window: str = "1Y"):
        if window != "1Y":
            raise ValueError("window must be '1Y' for report-period year-over-year growth")
        super().__init__(
            window=window, data_fields=[], financial_report_fields=["total_hldr_eqy_exc_min_int_mrq"]
        )

    def calculate_daily_factor(
        self, trade_date, symbols, market_data, history_start, financial_report_data
    ):
        """使用截至信号日可见的报告版本；缺失同期或零基期返回 NaN。"""
        result = pd.Series(np.nan, index=symbols, dtype=float)
        if financial_report_data.empty:
            return result

        # 先选最新报告期，再读取字段，避免字段缺失时退回旧报告。
        latest = (
            financial_report_data.reset_index()
            .sort_values("report_end_date")
            .groupby("ts_code", sort=False).tail(1)
            .set_index("ts_code")
            .reindex(symbols)
        )
        prior_period = (
            pd.to_datetime(latest["report_end_date"], format="%Y%m%d")
            - pd.DateOffset(years=1)
        ).dt.strftime("%Y%m%d")
        prior_index = pd.MultiIndex.from_arrays(
            [prior_period, symbols], names=["report_end_date", "ts_code"]
        )
        previous = pd.Series(
            financial_report_data["total_hldr_eqy_exc_min_int_mrq"].reindex(prior_index).to_numpy(),
            index=symbols,
        )
        current = latest["total_hldr_eqy_exc_min_int_mrq"]
        valid = np.isfinite(current) & np.isfinite(previous) & previous.ne(0)
        growth = (current.where(valid) - previous.where(valid)) / previous.abs().where(valid)
        return growth.replace([np.inf, -np.inf], np.nan).reindex(symbols)
