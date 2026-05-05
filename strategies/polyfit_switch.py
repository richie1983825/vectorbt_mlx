"""Polyfit Switch Strategy — 多项式拟合基线 + 均线交叉双模式策略。

与 MA-Switch 策略的核心区别：
  1. 基线：使用滑动窗口线性回归（Polyfit，通常 252 天）预测价格中枢，
     替代简单均线（SMA）。Polyfit 基线在趋势行情中滞后更小，
     且能更好地过滤震荡噪音。
  2. Switch 离场：使用最高价回撤止损（trailing stop），
     从持仓期间的最高收盘价回撤 switch_trailing_stop 比例后离场。
  3. 参数：最大持仓天数 45（vs 30），仓位系数更大（0.92-0.99 vs 0.5）。

双模式说明：
  - Grid 模式（默认）：均值回复网格交易，在 Polyfit 基线下方挂网格多单。
  - Switch 模式（趋势追踪）：当价格连续横盘后在基线上方且偏离超过阈值时激活，
    使用快慢均线金叉入场 + 最高价回撤追踪止损离场。

批量信号生成使用 numpy 向量化，在所有平台上运行。
"""

from itertools import product
from typing import Tuple

import numpy as np
import pandas as pd

from utils.backtest import run_backtest
from utils.indicators import compute_polyfit_switch_indicators


# ══════════════════════════════════════════════════════════════════
# CPU 信号生成
# ══════════════════════════════════════════════════════════════════

def generate_polyfit_switch_signals(
    close: np.ndarray,
    dev_pct: np.ndarray,
    dev_trend: np.ndarray,
    rolling_vol_pct: np.ndarray,
    poly_base: np.ndarray,
    ma_fast: np.ndarray,
    ma_slow: np.ndarray,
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
    switch_deviation_m1: float = 0.03,      # Switch 激活偏离阈值
    switch_deviation_m2: float = 0.02,      # Switch 关闭偏离阈值
    switch_trailing_stop: float = 0.05,     # Switch 追踪止损回撤
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成 Polyfit-Switch 策略的入场/离场信号（v3：共享仓位 + 金叉入场）。

    v3 逻辑：
      - Grid 与 Switch 共享一个仓位（position_mode: 0=idle, 1=grid, 2=switch）
      - Switch 激活条件：偏离度 > m1 且 position_mode == 0
      - Switch 入场：金叉（fma > sma）且 Switch 已激活且金叉未被使用过
      - Switch 离场：追踪止损触发 或 偏离度 < m2
      - Switch 离场后：当前金叉标记为"已使用"，必须等下一根金叉才能重新入场
      - 模式切换（Grid↔Switch）时仓位必须为 0，否则打印 warning

    Returns:
        entries, exits, sizes, entry_modes
        entry_modes: 1=grid 入场, 2=switch 入场, 0=非入场 bar
    """
    import logging
    _log = logging.getLogger(__name__)

    n = len(close)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    sizes = np.zeros(n)
    entry_modes = np.zeros(n, dtype=np.int8)

    # 共享仓位
    position_mode = 0       # 0=idle, 1=grid, 2=switch
    entry_bar = -1
    entry_level = 1
    entry_grid_step = np.nan
    entry_close_price = np.nan  # 入场价，用于 TP/SL 价格计算
    cooldown = 0

    # Switch 状态
    switch_active = False         # Switch 已激活（偏离度满足，等待金叉）
    switch_peak = 0.0             # 持仓期间最高价
    cross_available = False       # 有可用的（未被使用过的）金叉
    prev_fma = 0.0
    prev_sma = 0.0

    for i in range(n):
        dp = dev_pct[i]
        dt = dev_trend[i]
        vp = rolling_vol_pct[i]
        pb = poly_base[i]
        cl = close[i]
        fma = ma_fast[i]
        sma = ma_slow[i]

        if np.isnan(dp) or np.isnan(dt) or np.isnan(vp) or np.isnan(pb) or np.isnan(fma) or np.isnan(sma) or pb <= 0 or cl <= 0:
            prev_fma, prev_sma = fma, sma
            continue

        # 检测金叉（快线上穿慢线）
        new_golden_cross = (fma > sma and prev_fma <= prev_sma)
        if new_golden_cross:
            cross_available = True  # 新鲜金叉可用

        # 动态网格步长
        vol_mult = 1.0 + volatility_scale * max(vp, 0.0)
        dynamic_grid_step = (
            base_grid_pct * (1.0 + trend_sensitivity * abs(dt)) * vol_mult
        )
        dynamic_grid_step = max(dynamic_grid_step, base_grid_pct * 0.3)

        # 持仓冷却
        if cooldown > 0:
            cooldown -= 1

        # ── IDLE 状态：Grid 入场 或 Switch 激活 ──
        if position_mode == 0:
            entry_bar = -1
            entry_level = 1
            entry_grid_step = np.nan

            # Grid 入场（均值回复）
            if cooldown <= 0:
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
                        entry_modes[i] = 1
                        position_mode = 1
                        entry_bar = i
                        entry_level = entry_lvl
                        entry_grid_step = dynamic_grid_step
                        entry_close_price = cl

            # Switch 激活（趋势追踪，等待金叉入场）
            if position_mode == 0 and not switch_active and dp > switch_deviation_m1:
                switch_active = True
                cross_available = new_golden_cross  # 激活时若已有金叉则立即可用

            # Switch 入场：激活中 + 有可用的金叉
            if position_mode == 0 and switch_active and cross_available:
                entries[i] = True
                sizes[i] = float(np.nextafter(1.0, 0.0))  # 接近全仓
                entry_modes[i] = 2
                position_mode = 2
                entry_bar = i
                entry_grid_step = max(base_grid_pct, 1e-9)
                switch_peak = cl
                cross_available = False  # 消耗此金叉

        # ── Grid 持仓状态 ──
        elif position_mode == 1:
            holding_days = i - entry_bar
            hold_limit = holding_days >= max_holding_days
            ref_step = (max(dynamic_grid_step, entry_grid_step)
                        if not np.isnan(entry_grid_step) else dynamic_grid_step)
            tp_threshold = entry_level * ref_step * take_profit_grid
            sl_threshold = entry_level * ref_step * stop_loss_grid
            # TP: 偏离度恢复到 tp_threshold 以上（接近基线）, SL: 偏离度扩大超过 sl_threshold
            if hold_limit or dp >= tp_threshold or dp <= -sl_threshold:
                exits[i] = True
                position_mode = 0
                cooldown = cooldown_days

        # ── Switch 持仓状态 ──
        elif position_mode == 2:
            switch_peak = max(switch_peak, cl)
            trailing_exit = cl <= switch_peak * (1.0 - switch_trailing_stop)
            deviation_exit = dp < switch_deviation_m2
            if trailing_exit or deviation_exit:
                exits[i] = True
                position_mode = 0
                switch_active = False
                switch_peak = 0.0
                cross_available = False  # 离场后必须等下一根金叉
                cooldown = cooldown_days

        # Switch 关闭条件（未持仓时，偏离度回落）
        if switch_active and position_mode != 2 and dp < switch_deviation_m2:
            switch_active = False
            cross_available = False

        prev_fma, prev_sma = fma, sma

    # 末尾强制平仓
    if position_mode != 0:
        exits[-1] = True

    return entries, exits, sizes, entry_modes


    return entries, exits, sizes


# ══════════════════════════════════════════════════════════════════
# 两阶段参数扫描（GPU）
# ══════════════════════════════════════════════════════════════════

def scan_polyfit_switch_two_stage(close: pd.Series,
                                   open_: pd.Series | None = None) -> pd.DataFrame:
    """两阶段扫描：Stage 1 复用 Polyfit-Grid 扫描，Stage 2 扫描 Switch 参数。

    Stage 1: 调用 scan_polyfit_grid() 获取纯 Grid 最优参数（与 Polyfit-Grid 策略一致）
    Stage 2: 固定最优 Grid 参数，GPU 批量扫描 Switch 参数（m1/m2/trailing_stop/MA）

    Args:
        open_: 可选，开盘价序列，传入则使用 next-bar Open 成交
    """
    open_arr = open_.values if open_ is not None else None

    # ── Stage 1: 复用 Polyfit-Grid 扫描（纯Grid，确保与Polyfit-Grid策略一致） ──
    print("  [PolyfitSwitch Stage 1] Reusing Polyfit-Grid scan…")
    from strategies.polyfit_grid import scan_polyfit_grid as _scan_grid
    stage1_df = _scan_grid(close, open_=open_)
    if stage1_df.empty:
        return pd.DataFrame()

    best_grid = stage1_df.nlargest(1, "total_return").iloc[0]
    best_tw = int(best_grid["trend_window_days"])
    best_vw = int(best_grid["vol_window_days"])
    best_bgp = best_grid["base_grid_pct"]
    best_vs = best_grid["volatility_scale"]
    best_ts = best_grid["trend_sensitivity"]
    best_max_gl = int(best_grid["max_grid_levels"])
    best_tpg = best_grid["take_profit_grid"]
    best_slg = best_grid["stop_loss_grid"]
    best_pos_sz = best_grid["position_size"]
    best_pos_coef = best_grid["position_sizing_coef"]
    best_min_ss = best_grid["min_signal_strength"]

    print(f"  [PolyfitSwitch Stage 1] Best: tw={best_tw} vw={best_vw} "
          f"bgp={best_bgp:.4f} vs={best_vs:.1f} ts={best_ts:.0f} "
          f"max_gl={best_max_gl} tpg={best_tpg:.2f} slg={best_slg:.1f} "
          f"pos_sz={best_pos_sz:.2f} pos_coef={best_pos_coef:.0f} "
          f"min_ss={best_min_ss:.2f} ret={best_grid['total_return']:.1%}")

    # ── Stage 2: Switch 参数扫描（Grid 参数固定） ──
    print("  [PolyfitSwitch Stage 2] Scanning switch params (grid fixed)…")

    switch_m1_vals = [0.02, 0.03, 0.04, 0.05]
    switch_m2_vals = [0.005, 0.01, 0.015, 0.02]
    switch_trailing_stop_vals = [0.02, 0.03, 0.05, 0.07, 0.10]
    switch_fast_vals = [5, 10, 20]
    switch_slow_vals = [10, 20, 60]

    all_ma_windows2 = sorted(set(switch_fast_vals + switch_slow_vals))
    ma_to_idx2 = {w: i for i, w in enumerate(all_ma_windows2)}

    switch_combos = []
    for sw_m1, sw_m2, sw_tr, sw_fast, sw_slow in product(
        switch_m1_vals, switch_m2_vals,
        switch_trailing_stop_vals,
        switch_fast_vals, switch_slow_vals,
    ):
        if sw_m2 >= sw_m1 or sw_fast >= sw_slow:
            continue
        switch_combos.append((sw_m1, sw_m2, sw_tr, sw_fast, sw_slow))

    indicators = compute_polyfit_switch_indicators(
        close, fit_window_days=252,
        ma_windows=all_ma_windows2,
        trend_window_days=best_tw, vol_window_days=best_vw,
    )
    common_idx = indicators.index
    cl_aligned = close.loc[common_idx]
    cl_arr = cl_aligned.values
    poly_base_arr = indicators["PolyBasePred"].values
    dev_pct_arr = indicators["PolyDevPct"].values
    dev_trend_arr = indicators["PolyDevTrend"].values
    vol_arr = indicators["RollingVolPct"].values
    ma_all2 = np.array([indicators[f"MA{mw}"].values for mw in all_ma_windows2])

    n_switch = len(switch_combos)
    bgp_a = np.full(n_switch, best_bgp)
    vs_a = np.full(n_switch, best_vs)
    ts_a = np.full(n_switch, best_ts)
    tpg_a = np.full(n_switch, best_tpg)
    slg_a = np.full(n_switch, best_slg)
    m1_a = np.array([c[0] for c in switch_combos])
    m2_a = np.array([c[1] for c in switch_combos])
    str_a = np.array([c[2] for c in switch_combos])
    fi_a = np.array([ma_to_idx2[c[3]] for c in switch_combos], dtype=np.int32)
    si_a = np.array([ma_to_idx2[c[4]] for c in switch_combos], dtype=np.int32)

    stage2_results = []

    # Stage 2 GPU 批量：Grid 参数固定，Switch 参数变化
    mgl_a = np.full(n_switch, best_max_gl, dtype=np.int32)
    cd_a = np.full(n_switch, 1, dtype=np.int32)
    mss_a = np.full(n_switch, best_min_ss)
    ps_a = np.full(n_switch, best_pos_sz)
    psc_a = np.full(n_switch, best_pos_coef)

    cl_s = close.loc[common_idx]
    op_s = open_.reindex(common_idx) if open_ is not None else None
    for (sw_m1, sw_m2, sw_tr, sw_fast, sw_slow) in switch_combos:
        ma_fast_arr = indicators[f"MA{sw_fast}"].values
        ma_slow_arr = indicators[f"MA{sw_slow}"].values
        entries, exits, sizes, _modes = generate_polyfit_switch_signals(
            cl_arr, dev_pct_arr, dev_trend_arr, vol_arr,
            poly_base_arr, ma_fast_arr, ma_slow_arr,
            base_grid_pct=best_bgp, volatility_scale=best_vs,
            trend_sensitivity=best_ts, max_grid_levels=best_max_gl,
            take_profit_grid=best_tpg, stop_loss_grid=best_slg,
            max_holding_days=45, cooldown_days=1,
            min_signal_strength=best_min_ss,
            position_size=best_pos_sz,
            position_sizing_coef=best_pos_coef,
            switch_deviation_m1=sw_m1,
            switch_deviation_m2=sw_m2,
            switch_trailing_stop=sw_tr,
        )
        if entries.sum() == 0:
            continue
        m = run_backtest(cl_s, entries, exits, sizes, open_=op_s)
        m["fit_window_days"] = 252
        m["trend_window_days"] = best_tw
        m["vol_window_days"] = best_vw
        m["base_grid_pct"] = best_bgp
        m["volatility_scale"] = best_vs
        m["trend_sensitivity"] = best_ts
        m["max_grid_levels"] = best_max_gl
        m["take_profit_grid"] = best_tpg
        m["stop_loss_grid"] = best_slg
        m["max_holding_days"] = 45
        m["cooldown_days"] = 1
        m["min_signal_strength"] = best_min_ss
        m["position_size"] = best_pos_sz
        m["position_sizing_coef"] = best_pos_coef
        m["switch_deviation_m1"] = sw_m1
        m["switch_deviation_m2"] = sw_m2
        m["switch_trailing_stop"] = sw_tr
        m["switch_fast_ma"] = sw_fast
        m["switch_slow_ma"] = sw_slow
        stage2_results.append(m)

    return pd.DataFrame(stage2_results)
