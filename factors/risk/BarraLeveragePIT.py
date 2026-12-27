"""使用PIT年报事件的CNE6 Leverage等权复现。"""

import numpy as np
import pandas as pd

from factor_base import FactorBase
from factors.barra.BarraCNE6Descriptors import (
    calculate_blev,
    calculate_dtoa,
    calculate_mlev,
    combine_descriptors_equal_weight,
)


class BarraLeveragePIT(FactorBase):
    """同一年报构造MLEV、BLEV、DTOA，保留原截面标准化与合成。"""

    def __init__(self):
        super().__init__(
            window="7Y",
            data_fields=["total_mv"],
            financial_report_fields=[
                "total_hldr_eqy_exc_min_int_mrq",
                "oth_eqt_tools_p_shr_mrq",
                "total_liab_mrq",
                "total_cur_liab_mrq",
                "total_assets_mrq",
            ],
        )

    def calculate_daily_factor(
        self,
        trade_date: str,
        symbols: list[str],
        market_data: dict[str, pd.DataFrame],
        history_start: str,
        financial_report_data: pd.DataFrame,
    ) -> pd.Series:
        """取所有来源中最新可见年报；缺失字段不回退其他年度。"""
        result = pd.Series(np.nan, index=symbols, dtype=float)
        if financial_report_data.empty:
            return result
        annual = financial_report_data.reset_index()
        annual = annual[annual["report_end_date"].str.endswith("1231")]
        if annual.empty:
            return result
        latest = (
            annual.sort_values("report_end_date")
            .groupby("ts_code", sort=False).tail(1)
            .set_index("ts_code").reindex(symbols)
        )
        latest["oth_eqt_tools_p_shr_mrq"] = latest["oth_eqt_tools_p_shr_mrq"].fillna(0)
        latest = latest.replace([np.inf, -np.inf], np.nan)
        preferred_equity = latest["oth_eqt_tools_p_shr_mrq"]
        total_liabilities = latest["total_liab_mrq"]
        current_liabilities = latest["total_cur_liab_mrq"]
        total_assets = latest["total_assets_mrq"]
        book_common_equity = (
            latest["total_hldr_eqy_exc_min_int_mrq"] - preferred_equity
        )
        long_term_debt = total_liabilities - current_liabilities

        market_cap_history = market_data["total_mv"].loc[
            history_start:trade_date
        ].reindex(columns=symbols)
        current_market_cap = market_cap_history.loc[trade_date] * 10_000
        previous_market_cap = market_cap_history.shift(1).loc[trade_date] * 10_000

        descriptors = pd.DataFrame(
            {
                "MLEV": calculate_mlev(
                    previous_market_cap, preferred_equity, long_term_debt
                ),
                "BLEV": calculate_blev(
                    book_common_equity, preferred_equity, long_term_debt
                ),
                "DTOA": calculate_dtoa(total_liabilities, total_assets),
            }
        )
        return combine_descriptors_equal_weight(
            descriptors, current_market_cap
        ).reindex(symbols)
