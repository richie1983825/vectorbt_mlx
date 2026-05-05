"""Polyfit Grid Strategy — 纯均值回复网格策略。

与 Polyfit-Switch 的区别：移除了 Switch（趋势追踪）模式，
仅保留 Grid（均值回复网格）模式，避免 Switch 的负贡献。

核心逻辑：
  - 基线：滑动窗口线性回归（252 天）预测价格中枢
  - 入场：价格偏离基线下方超过动态网格步长时，分批买入
  - 离场：止盈 / 止损 / 最大持仓天数
  - 执行：次日开盘价成交

批量信号生成使用 numpy 向量化，在所有平台上运行。
"""

from itertools import product
from typing import Tuple

import numpy as np
import pandas as pd

from utils.backtest import run_backtest, run_backtest_batch
from utils.indicators import compute_polyfit_switch_indicators


# ══════════════════════════════════════════════════════════════════
# CPU 信号生成（纯 Grid）
# ══════════════════════════════════════════════════════════════════

def generate_grid_signals(
    close: np.ndarray,
    dev_pct: np.ndarray,
    dev_trend: np.ndarray,
    rolling_vol_pct: np.ndarray,
    poly_base: np.ndarray,
    base_grid_pct: float = 0.012,
    volatility_scale: float = 1.0,
    trend_sensitivity: float = 8.0,
    max_grid_levels: int = 3,
    take_profit_grid: float = 0.85,
    stop_loss_grid: float = 1.6,
    max_holding_days: int = 45,
    cooldown_days: int = 1,
    min_signal_strength: float = 0.45,
    position_size: float = 0.5,
    position_sizing_coef: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成纯 Grid 策略的入场/离场信号。

    相比 polyfit_switch：移除了 Switch 模式的全部逻辑
    （flat_wait_days / switch_deviation / trailing_stop / MA cross）。

    Returns:
        entries, exits, sizes
    """
    n = len(close)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    sizes = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_level = 1
    entry_grid_step = np.nan
    entry_close_price = np.nan
    cooldown = 0

    for i in range(n):
        dp = dev_pct[i]
        dt = dev_trend[i]
        vp = rolling_vol_pct[i]
        pb = poly_base[i]

        if np.isnan(dp) or np.isnan(dt) or np.isnan(vp) or np.isnan(pb) or pb <= 0 or close[i] <= 0:
            continue

        if not in_position:
            entry_bar = -1
            entry_level = 1
            entry_grid_step = np.nan

        if cooldown > 0:
            cooldown -= 1

        # 动态网格步长
        vol_mult = 1.0 + volatility_scale * max(vp, 0.0)
        dynamic_grid_step = (
            base_grid_pct * (1.0 + trend_sensitivity * abs(dt)) * vol_mult
        )
        dynamic_grid_step = max(dynamic_grid_step, base_grid_pct * 0.3)

        if not in_position:
            if cooldown > 0:
                continue
            signal_strength = abs(dp) / max(dynamic_grid_step, 1e-9)
            entry_lvl = int(np.clip(np.floor(signal_strength), 1, max_grid_levels))
            entry_threshold = -entry_lvl * dynamic_grid_step
            if dp <= entry_threshold and signal_strength >= min_signal_strength:
                size = float(np.clip(
                    abs(dp) * (1.0 + max(vp, 0.0)) * position_sizing_coef,
                    0.0, position_size,
                ))
                if size > 0:
                    entries[i] = True
                    sizes[i] = size
                    in_position = True
                    entry_bar = i
                    entry_level = entry_lvl
                    entry_grid_step = dynamic_grid_step
                    entry_close_price = close[i]
        else:
            holding_days = i - entry_bar
            hold_limit = holding_days >= max_holding_days
            ref_step = (max(dynamic_grid_step, entry_grid_step)
                        if not np.isnan(entry_grid_step) else dynamic_grid_step)
            tp_threshold = entry_level * ref_step * take_profit_grid
            sl_threshold = entry_level * ref_step * stop_loss_grid
            if hold_limit or dev_pct[i] >= tp_threshold or dev_pct[i] <= -sl_threshold:
                exits[i] = True
                in_position = False
                cooldown = cooldown_days

    if in_position:
        exits[-1] = True

    return entries, exits, sizes


# ══════════════════════════════════════════════════════════════════
# 批量信号生成 — numpy 向量化（所有平台兼容）
# ══════════════════════════════════════════════════════════════════

def generate_grid_signals_batch(
    close: np.ndarray,
    dev_pct: np.ndarray,
    dev_trend_all: np.ndarray,       # [n_indicator_sets, n_bars]
    rolling_vol_pct_all: np.ndarray, # [n_indicator_sets, n_bars]
    poly_base: np.ndarray,
    base_grid_pcts: np.ndarray,
    volatility_scales: np.ndarray,
    trend_sensitivities: np.ndarray,
    take_profit_grids: np.ndarray,
    stop_loss_grids: np.ndarray,
    indicator_idx: np.ndarray | None = None,
    max_grid_levels_arr: np.ndarray | None = None,
    max_holding_days: int = 45,
    cooldown_days_arr: np.ndarray | None = None,
    min_signal_strength_arr: np.ndarray | None = None,
    position_size_arr: np.ndarray | None = None,
    position_sizing_coef_arr: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化批量生成纯 Grid 策略信号。

    将所有 combo 的 per-bar 状态机向量化，支持多 indicator set。
    """
    n_bars = len(close)
    n_combos = len(base_grid_pcts)

    if dev_trend_all.ndim == 1:
        dev_trend_all = dev_trend_all.reshape(1, -1)
    if rolling_vol_pct_all.ndim == 1:
        rolling_vol_pct_all = rolling_vol_pct_all.reshape(1, -1)

    if indicator_idx is None:
        indicator_idx = np.zeros(n_combos, dtype=np.int32)

    mgl = max_grid_levels_arr if max_grid_levels_arr is not None else np.full(n_combos, 3, dtype=np.int32)
    cd  = cooldown_days_arr if cooldown_days_arr is not None else np.full(n_combos, 1, dtype=np.int32)
    mss = min_signal_strength_arr if min_signal_strength_arr is not None else np.full(n_combos, 0.45, dtype=np.float64)
    ps  = position_size_arr if position_size_arr is not None else np.full(n_combos, 0.5, dtype=np.float64)
    psc = position_sizing_coef_arr if position_sizing_coef_arr is not None else np.full(n_combos, 30.0, dtype=np.float64)

    bgp = base_grid_pcts.astype(np.float64)
    vs  = volatility_scales.astype(np.float64)
    ts  = trend_sensitivities.astype(np.float64)
    tpg = take_profit_grids.astype(np.float64)
    slg = stop_loss_grids.astype(np.float64)

    in_position = np.zeros(n_combos, dtype=np.bool_)
    entry_bar = np.full(n_combos, -1, dtype=np.int32)
    entry_level = np.ones(n_combos, dtype=np.int32)
    entry_grid_step = np.full(n_combos, -1.0, dtype=np.float64)
    cooldown = np.zeros(n_combos, dtype=np.int32)

    entries = np.zeros((n_combos, n_bars), dtype=np.bool_)
    exits = np.zeros((n_combos, n_bars), dtype=np.bool_)
    sizes = np.zeros((n_combos, n_bars), dtype=np.float64)

    for i in range(n_bars):
        cl = close[i]
        dp = dev_pct[i]
        pb = poly_base[i]

        dt = dev_trend_all[indicator_idx, i]
        vp = rolling_vol_pct_all[indicator_idx, i]

        valid = (~np.isnan(cl) & ~np.isnan(dp) & ~np.isnan(dt)
                 & ~np.isnan(vp) & ~np.isnan(pb) & (pb > 0.0) & (cl > 0.0))

        # 状态重置（仅不在持仓的 combo）
        reset_state = ~in_position & valid
        entry_bar[reset_state] = -1
        entry_level[reset_state] = 1
        entry_grid_step[reset_state] = -1.0

        # Cooldown 递减
        cooldown = np.where((cooldown > 0) & valid, cooldown - 1, cooldown)

        # 动态网格步长
        vol_mult = 1.0 + vs * np.maximum(vp, 0.0)
        dgs = bgp * (1.0 + ts * np.abs(dt)) * vol_mult
        dgs = np.maximum(dgs, bgp * 0.3)

        # 入场逻辑
        not_in_pos = ~in_position & valid
        can_enter = not_in_pos & (cooldown == 0)

        sig = np.abs(dp) / np.maximum(dgs, 1e-9)
        el = np.clip(np.floor(sig).astype(np.int32), 1, mgl)
        entry_threshold = -el.astype(np.float64) * dgs
        entry_trigger = can_enter & (dp <= entry_threshold) & (sig >= mss)

        sz = np.abs(dp) * (1.0 + np.maximum(vp, 0.0)) * psc
        sz = np.where(sz > ps, ps, np.where(sz < 0.0, 0.0, sz))
        entry_valid = entry_trigger & (sz > 0.0)

        entries[entry_valid, i] = True
        sizes[entry_valid, i] = sz[entry_valid]

        # 离场逻辑（使用入场前的状态，防止同 bar 进出）
        was_in_position = in_position.copy()
        in_position[entry_valid] = True
        entry_bar[entry_valid] = i
        entry_level[entry_valid] = el[entry_valid]
        entry_grid_step[entry_valid] = dgs[entry_valid]

        in_pos = was_in_position & valid
        holding_days = i - entry_bar
        hold_limit = holding_days >= max_holding_days

        ref_step = np.where(entry_grid_step >= 0.0,
                            np.maximum(dgs, entry_grid_step), dgs)
        tp_threshold = entry_level.astype(np.float64) * ref_step * tpg
        sl_threshold = entry_level.astype(np.float64) * ref_step * slg

        exit_trigger = in_pos & (hold_limit | (dp >= tp_threshold) | (dp <= -sl_threshold))

        exits[exit_trigger, i] = True
        in_position[exit_trigger] = False
        cooldown[exit_trigger] = cd[exit_trigger]

    exits[in_position, -1] = True

    return entries, exits, sizes


# ══════════════════════════════════════════════════════════════════
# 参数扫描
# ══════════════════════════════════════════════════════════════════

_grid_scan_cache: dict[tuple, pd.DataFrame] = {}


def _grid_cache_key(close: pd.Series, open_: pd.Series | None = None) -> tuple:
    return (close.index[0], close.index[-1], len(close), open_ is not None)


def clear_grid_cache() -> None:
    """清除 Grid 扫描缓存（用于跨品种对比等场景）。"""
    _grid_scan_cache.clear()


def scan_polyfit_grid(
    close: pd.Series, open_: pd.Series | None = None,
) -> pd.DataFrame:
    """Polyfit-Grid 策略参数扫描（向量化批量）。

    扫描参数：
      - indicator: trend_window_days × vol_window_days
      - grid: base_grid_pct × vol_scale × trend_sens × max_grid_levels
              × tpg × slg × position_size × position_sizing_coef
              × min_signal_strength
    """
    cache_key = _grid_cache_key(close, open_)
    if cache_key in _grid_scan_cache:
        print("  [PolyfitGrid] Cache hit — reusing scan results")
        return _grid_scan_cache[cache_key].copy()

    open_arr = open_.values if open_ is not None else None

    trend_windows = [10, 15, 20]
    vol_windows = [10, 20, 30]
    grid_pcts = [0.008, 0.010, 0.012, 0.015]
    vol_scales = [0.0, 0.5, 1.0, 1.5, 2.0]
    trend_sens = [4.0, 6.0, 8.0, 10.0]
    max_grid_levels_vals = [2, 3, 4]
    tpg_values = [0.6, 0.8, 1.0]
    slg_values = [1.2, 1.6, 2.0]
    position_sizes = [0.92, 0.94, 0.97, 0.99]
    position_sizing_coefs = [20.0, 30.0, 60.0]
    min_signal_strengths = [0.30, 0.45, 0.60]

    import time as _time
    _t0 = _time.time()
    print("  [PolyfitGrid] Scanning grid params…")

    indicator_combos = list(product(trend_windows, vol_windows))
    grid_combos = list(product(
        grid_pcts, vol_scales, trend_sens, max_grid_levels_vals,
        tpg_values, slg_values, position_sizes, position_sizing_coefs,
        min_signal_strengths,
    ))
    n_ind = len(indicator_combos)
    n_grid = len(grid_combos)
    n_total = n_ind * n_grid
    print(f"    indicator combos={n_ind}  grid combos={n_grid}  total={n_total}")

    from utils.indicators import compute_polyfit_base_only, add_trend_vol_indicators
    base_indicators = compute_polyfit_base_only(close, fit_window_days=252, ma_windows=[])

    indicator_cache = {}
    for tw, vw in indicator_combos:
        key = (tw, vw)
        if key not in indicator_cache:
            indicator_cache[key] = add_trend_vol_indicators(
                base_indicators, close, trend_window_days=tw, vol_window_days=vw,
            )

    common_idx = base_indicators.index
    if len(common_idx) == 0:
        return pd.DataFrame()
    cl_aligned = close.loc[common_idx]
    cl_arr = cl_aligned.values
    op_aligned = open_arr[close.index.get_indexer(common_idx)] if open_arr is not None else None

    poly_base_arr = base_indicators["PolyBasePred"].values
    dev_pct_arr = base_indicators["PolyDevPct"].values

    all_dev_trend = []
    all_vol_pct = []
    ind_keys = []
    for tw, vw in indicator_combos:
        indicators = indicator_cache[(tw, vw)]
        all_dev_trend.append(indicators["PolyDevTrend"].reindex(common_idx).values)
        all_vol_pct.append(indicators["RollingVolPct"].reindex(common_idx).values)
        ind_keys.append((tw, vw))
    dev_trend_all = np.array(all_dev_trend)
    vol_pct_all = np.array(all_vol_pct)

    s1_bgp = np.array([p[0] for p in grid_combos])
    s1_vs = np.array([p[1] for p in grid_combos])
    s1_ts = np.array([p[2] for p in grid_combos])
    s1_mgl = np.array([p[3] for p in grid_combos], dtype=np.int32)
    s1_tpg = np.array([p[4] for p in grid_combos])
    s1_slg = np.array([p[5] for p in grid_combos])
    s1_psz = np.array([p[6] for p in grid_combos])
    s1_psc = np.array([p[7] for p in grid_combos])
    s1_mss = np.array([p[8] for p in grid_combos])

    # 向量化批量路径（所有平台）
    def _tile(arr):
        return np.tile(arr, n_ind).astype(arr.dtype)
    indicator_idx = np.repeat(np.arange(n_ind, dtype=np.int32), n_grid)

    entries_b, exits_b, sizes_b = generate_grid_signals_batch(
        cl_arr, dev_pct_arr, dev_trend_all, vol_pct_all, poly_base_arr,
        _tile(s1_bgp), _tile(s1_vs), _tile(s1_ts),
        _tile(s1_tpg), _tile(s1_slg),
        indicator_idx=indicator_idx,
        max_grid_levels_arr=_tile(s1_mgl),
        cooldown_days_arr=np.full(n_total, 1, dtype=np.int32),
        min_signal_strength_arr=_tile(s1_mss),
        position_size_arr=_tile(s1_psz),
        position_sizing_coef_arr=_tile(s1_psc),
    )
    bt = run_backtest_batch(cl_arr, entries_b, exits_b, sizes_b,
                            n_combos=n_total, open_=op_aligned)

    results = []
    for ii, (tw, vw) in enumerate(ind_keys):
        for gi, (bgp, vs, ts, max_gl, tpg, slg, pos_sz, pos_coef, min_ss) in enumerate(grid_combos):
            idx = ii * n_grid + gi
            if int(bt[idx][4]) == 0:
                continue
            results.append({
                "total_return": bt[idx][0], "sharpe_ratio": bt[idx][1],
                "max_drawdown": bt[idx][2], "calmar_ratio": bt[idx][3],
                "num_trades": int(bt[idx][4]), "win_rate": bt[idx][5],
                "trend_window_days": tw, "vol_window_days": vw,
                "base_grid_pct": bgp, "volatility_scale": vs,
                "trend_sensitivity": ts, "max_grid_levels": max_gl,
                "take_profit_grid": tpg, "stop_loss_grid": slg,
                "max_holding_days": 45, "cooldown_days": 1,
                "min_signal_strength": min_ss,
                "position_size": pos_sz, "position_sizing_coef": pos_coef,
            })

    result = pd.DataFrame(results)
    _grid_scan_cache[cache_key] = result
    _elapsed = _time.time() - _t0
    print(f"    scan completed in {_elapsed:.1f}s ({len(results)} valid combos)")
    return result
