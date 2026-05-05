"""回测执行模块 — CPU（VectorBT 单次）和批量（numpy 向量化）。

所有回测默认使用「次日开盘价成交」模型：
  - 信号在 bar i 的收盘后产生（基于 bar i 的收盘数据计算指标）
  - 实际成交发生在 bar i+1 的开盘价（消除了前视偏差）

提供两种回测路径：
  - run_backtest:       使用 VectorBT 的 Portfolio.from_signals 做单次回测
  - run_backtest_batch: 向量化批量回测，所有 combo 同时处理
"""

import numpy as np
import pandas as pd
import vectorbt as vbt


# ══════════════════════════════════════════════════════════════════
# CPU 回测 — 基于 VectorBT
# ══════════════════════════════════════════════════════════════════


def run_backtest(close: pd.Series, entries: np.ndarray, exits: np.ndarray,
                 sizes: np.ndarray, init_cash: float = 100_000.0,
                 open_: pd.Series | None = None) -> dict:
    """使用 VectorBT 执行单次回测并返回关键指标。

    执行模型：
      - 未传 open_: 信号 bar Close 成交（简单测试用）
      - 传入 open_: 信号 bar i 的指令在 bar i+1 的 Open 成交（消除前视偏差）

    Args:
        close:     收盘价序列（带 DatetimeIndex）
        entries:   入场 bool 数组
        exits:     离场 bool 数组
        sizes:     仓位比例数组（percent 模式）
        init_cash: 初始资金
        open_:     开盘价序列。传入则使用 next-bar Open 成交

    Returns:
        dict: total_return, sharpe_ratio, max_drawdown, calmar_ratio,
              num_trades, win_rate
    """
    idx = close.index
    if open_ is not None:
        fill_price = open_.shift(-1).reindex(idx)
    else:
        fill_price = close

    pf = vbt.Portfolio.from_signals(
        fill_price,
        entries=pd.Series(entries, index=idx),
        exits=pd.Series(exits, index=idx),
        size=pd.Series(sizes, index=idx),
        size_type="percent",
        init_cash=init_cash,
        freq="D",
    )
    dd = pf.max_drawdown()
    return {
        "total_return": pf.total_return(),
        "sharpe_ratio": pf.sharpe_ratio(),
        "max_drawdown": dd,
        "calmar_ratio": pf.total_return() / abs(dd) if dd != 0 else float("nan"),
        "num_trades": pf.trades.count(),
        "win_rate": pf.trades.win_rate() if pf.trades.count() > 0 else 0.0,
    }


# ══════════════════════════════════════════════════════════════════
# 批量回测 — numpy 向量化（替代原 CuPy RawKernel）
#
# 将所有 combo 的 per-bar 操作向量化，在所有平台上运行。
# 成交价（fill_price）和估值价（close）分离：
#   - 入场/离场以 fill_price 成交（通常为次日开盘价）
#   - NAV 以 close 估值（每日收盘价）
#   - 末尾强制平仓
# ══════════════════════════════════════════════════════════════════


def run_backtest_batch(
    close: np.ndarray,
    entries: np.ndarray,    # [n_combos, n_bars] bool
    exits: np.ndarray,      # [n_combos, n_bars] bool
    sizes: np.ndarray,      # [n_combos, n_bars] float64
    init_cash: float = 100_000.0,
    annual_factor: int = 365,
    n_combos: int = 0,
    open_: np.ndarray | None = None,  # 开盘价 [n_bars]
) -> np.ndarray:
    """批量回测：向量化处理所有 combo。

    成交模型（与 VectorBT 逻辑一致）：
      - 未传 open_: close 本身作为成交价
      - 传入 open_: fill_price = shift(open_, -1)，信号 bar i 在 bar i+1 Open 成交
      - NAV 以 close 估值，入场/离场以 fill_price 成交

    Args:
        close:  收盘价 [n_bars]，用于 NAV 估值
        entries/exits/sizes: 信号数组 [n_combos, n_bars]
        init_cash / annual_factor: 初始资金 / 年化因子
        n_combos: 有效组合数（<= entries.shape[0]）
        open_:  可选，开盘价 [n_bars]，传入则启用 next-bar Open 成交

    Returns:
        numpy 数组 [n_combos, 6]: total_return, sharpe, max_drawdown, calmar, num_trades, win_rate
    """
    n_bars = entries.shape[1]
    actual_combos = n_combos if n_combos > 0 else entries.shape[0]
    if n_bars == 0 or actual_combos == 0:
        return np.zeros((actual_combos, 6), dtype=np.float64)

    if open_ is not None:
        fill_price = np.roll(open_, -1)
        fill_price[-1] = close[-1]
    else:
        fill_price = close.copy()

    # ── 每个 combo 的交易状态 ──
    cash = np.full(actual_combos, init_cash, dtype=np.float64)
    position = np.zeros(actual_combos, dtype=np.float64)
    in_position = np.zeros(actual_combos, dtype=np.bool_)
    entry_cost = np.zeros(actual_combos, dtype=np.float64)

    # ── 统计累计量 ──
    peak_nav = np.full(actual_combos, init_cash, dtype=np.float64)
    min_drawdown = np.zeros(actual_combos, dtype=np.float64)
    prev_nav = np.full(actual_combos, init_cash, dtype=np.float64)
    sum_ret = np.zeros(actual_combos, dtype=np.float64)
    sum_ret2 = np.zeros(actual_combos, dtype=np.float64)

    trade_count = np.zeros(actual_combos, dtype=np.int32)
    win_count = np.zeros(actual_combos, dtype=np.int32)

    for i in range(n_bars):
        cl = close[i]
        fp = fill_price[i]

        if cl <= 0.0 or np.isnan(cl):
            continue

        entry_sig = entries[:actual_combos, i]
        exit_sig = exits[:actual_combos, i]
        sz = sizes[:actual_combos, i]

        fp_valid = (fp > 0.0) & ~np.isnan(fp)

        # ── 入场：以 fill_price 成交 ──
        can_enter = entry_sig & ~in_position & fp_valid
        if np.any(can_enter):
            use_size = sz.copy()
            use_size = np.where(np.isinf(use_size) | (use_size > 1.0), 1.0, use_size)
            use_size = np.where(use_size <= 0.0, 1.0, use_size)

            buy_amount = cash[can_enter] * use_size[can_enter]
            shares = buy_amount / fp
            cash[can_enter] -= shares * fp
            position[can_enter] = shares
            entry_cost[can_enter] = shares * fp
            in_position[can_enter] = True

        # ── 离场：以 fill_price 成交 ──
        can_exit = exit_sig & in_position & fp_valid
        if np.any(can_exit):
            sell_amount = position[can_exit] * fp
            cash[can_exit] += sell_amount

            win_trade = sell_amount > entry_cost[can_exit]
            win_count[can_exit] += win_trade.astype(np.int32)
            trade_count[can_exit] += 1

            position[can_exit] = 0.0
            entry_cost[can_exit] = 0.0
            in_position[can_exit] = False

        # ── 每日净值 (NAV) — 以收盘价估值 ──
        nav = cash + position * cl

        valid_prev = prev_nav > 0.0
        ret = np.zeros(actual_combos, dtype=np.float64)
        ret[valid_prev] = (nav[valid_prev] - prev_nav[valid_prev]) / prev_nav[valid_prev]
        sum_ret += ret
        sum_ret2 += ret * ret

        peak_nav = np.maximum(peak_nav, nav)
        dd = (nav - peak_nav) / peak_nav
        min_drawdown = np.minimum(min_drawdown, dd)

        prev_nav = nav

    # ── 末尾强制平仓（以最后收盘价成交）──
    still_in = in_position
    if np.any(still_in):
        final_cl = close[-1]
        if final_cl > 0.0:
            sell_amount = position[still_in] * final_cl
            cash[still_in] += sell_amount
            win_trade = sell_amount > entry_cost[still_in]
            win_count[still_in] += win_trade.astype(np.int32)
            trade_count[still_in] += 1

    # ── 计算最终指标 ──
    final_nav = cash + position * close[-1]
    total_return = (final_nav - init_cash) / init_cash
    max_dd = min_drawdown

    mean_ret = sum_ret / float(n_bars)
    var = sum_ret2 / float(n_bars) - mean_ret * mean_ret
    sharpe = np.zeros(actual_combos, dtype=np.float64)
    valid_var = var > 1e-12
    sharpe[valid_var] = (mean_ret[valid_var] / np.sqrt(var[valid_var])
                         * np.sqrt(float(annual_factor)))

    calmar = np.zeros(actual_combos, dtype=np.float64)
    valid_dd = max_dd < -1e-9
    calmar[valid_dd] = total_return[valid_dd] / np.abs(max_dd[valid_dd])

    win_rate = np.zeros(actual_combos, dtype=np.float64)
    has_trades = trade_count > 0
    win_rate[has_trades] = (win_count[has_trades].astype(np.float64)
                            / trade_count[has_trades].astype(np.float64))

    metrics = np.column_stack([
        total_return,
        sharpe,
        max_dd,
        calmar,
        trade_count.astype(np.float64),
        win_rate,
    ])
    return metrics


def metrics_array_to_dicts(metrics: np.ndarray) -> list[dict]:
    """将 [n_combos, 6] 指标数组转换为 dict 列表。"""
    keys = ["total_return", "sharpe_ratio", "max_drawdown",
            "calmar_ratio", "num_trades", "win_rate"]
    return [dict(zip(keys, row)) for row in metrics]
