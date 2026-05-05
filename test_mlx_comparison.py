"""MLX 转换正确性验证：对比 CPU (VectorBT) 与 MLX (向量化批量) 回测收益。

分别测试信号生成和回测两个环节：
  1. 单 combo 信号对比：CPU vs MLX 生成的 entries/exits/sizes 是否一致
  2. 单 combo 回测对比：相同 signal 下 VectorBT vs MLX batch 回测收益是否一致
  3. 批量对比：多 combo 下 MLX 批量回测与 CPU 逐个回测收益是否一致

用法：
  uv run python test_mlx_comparison.py
"""

import numpy as np
import pandas as pd

from utils.data import load_data
from utils.indicators import compute_polyfit_indicators
from utils.backtest import run_backtest, run_backtest_batch
from strategies.polyfit_grid import (
    generate_grid_signals,
    generate_grid_signals_batch,
)


def _load_close():
    """加载收盘价序列。"""
    df = load_data()
    return df["Close"]


def test_single_combo_signals():
    """测试：单个参数组合的信号生成 CPU vs MLX 是否一致。"""
    print("=" * 70)
    print("Test 1: Single combo signal generation — CPU vs MLX")
    print("=" * 70)

    close = _load_close()
    indicators = compute_polyfit_indicators(close, fit_window_days=252)
    common = close.loc[indicators.index]

    cl_arr = common.values
    pb_arr = indicators["PolyBasePred"].values
    dp_arr = indicators["PolyDevPct"].values
    dt_arr = indicators["PolyDevTrend"].values
    vp_arr = indicators["RollingVolPct"].values

    params = dict(
        base_grid_pct=0.012,
        volatility_scale=1.0,
        trend_sensitivity=8.0,
        max_grid_levels=3,
        take_profit_grid=0.85,
        stop_loss_grid=1.6,
        max_holding_days=45,
        cooldown_days=1,
        min_signal_strength=0.45,
        position_size=0.94,
        position_sizing_coef=30.0,
    )

    # CPU 路径
    e_cpu, x_cpu, s_cpu = generate_grid_signals(
        cl_arr, dp_arr, dt_arr, vp_arr, pb_arr, **params,
    )

    # MLX 向量化路径
    n_combos = 1
    e_mlx, x_mlx, s_mlx = generate_grid_signals_batch(
        cl_arr, dp_arr,
        dev_trend_all=dt_arr.reshape(1, -1),
        rolling_vol_pct_all=vp_arr.reshape(1, -1),
        poly_base=pb_arr,
        base_grid_pcts=np.array([params["base_grid_pct"]]),
        volatility_scales=np.array([params["volatility_scale"]]),
        trend_sensitivities=np.array([params["trend_sensitivity"]]),
        take_profit_grids=np.array([params["take_profit_grid"]]),
        stop_loss_grids=np.array([params["stop_loss_grid"]]),
        indicator_idx=np.zeros(n_combos, dtype=np.int32),
        max_grid_levels_arr=np.array([params["max_grid_levels"]], dtype=np.int32),
        max_holding_days=params["max_holding_days"],
        cooldown_days_arr=np.array([params["cooldown_days"]], dtype=np.int32),
        min_signal_strength_arr=np.array([params["min_signal_strength"]]),
        position_size_arr=np.array([params["position_size"]]),
        position_sizing_coef_arr=np.array([params["position_sizing_coef"]]),
    )
    e_mlx = e_mlx[0]
    x_mlx = x_mlx[0]
    s_mlx = s_mlx[0]

    # 对比
    entries_match = np.array_equal(e_cpu, e_mlx)
    exits_match = np.array_equal(x_cpu, x_mlx)
    sizes_match = np.allclose(s_cpu, s_mlx, rtol=0, atol=0)

    print(f"  Entries match: {entries_match}  (CPU={e_cpu.sum()}, MLX={e_mlx.sum()})")
    print(f"  Exits match:   {exits_match}  (CPU={x_cpu.sum()}, MLX={x_mlx.sum()})")
    print(f"  Sizes match:   {sizes_match}")

    if not entries_match:
        diff_idx = np.where(e_cpu != e_mlx)[0]
        print(f"  Entry diff at indices: {diff_idx[:10]}...")
    if not exits_match:
        diff_idx = np.where(x_cpu != x_mlx)[0]
        print(f"  Exit diff at indices: {diff_idx[:10]}...")
    if not sizes_match:
        diff_idx = np.where(~np.isclose(s_cpu, s_mlx, rtol=0, atol=0))[0]
        print(f"  Size diff at indices: {diff_idx[:10]}...")
        for idx in diff_idx[:5]:
            print(f"    [{idx}] CPU={s_cpu[idx]:.6f}  MLX={s_mlx[idx]:.6f}")

    all_match = entries_match and exits_match and sizes_match
    print(f"  => {'PASS' if all_match else 'FAIL'}")
    return all_match


def test_single_combo_backtest():
    """测试：相同信号下 VectorBT vs MLX batch 回测收益是否一致。"""
    print()
    print("=" * 70)
    print("Test 2: Single combo backtest — VectorBT vs MLX batch")
    print("=" * 70)

    close = _load_close()
    indicators = compute_polyfit_indicators(close, fit_window_days=252)
    common = close.loc[indicators.index]

    cl_arr = common.values
    pb_arr = indicators["PolyBasePred"].values
    dp_arr = indicators["PolyDevPct"].values
    dt_arr = indicators["PolyDevTrend"].values
    vp_arr = indicators["RollingVolPct"].values

    params = dict(
        base_grid_pct=0.012,
        volatility_scale=1.0,
        trend_sensitivity=8.0,
        max_grid_levels=3,
        take_profit_grid=0.85,
        stop_loss_grid=1.6,
        max_holding_days=45,
        cooldown_days=1,
        min_signal_strength=0.45,
        position_size=0.94,
        position_sizing_coef=30.0,
    )

    entries, exits, sizes = generate_grid_signals(
        cl_arr, dp_arr, dt_arr, vp_arr, pb_arr, **params,
    )

    # CPU (VectorBT)
    metrics_cpu = run_backtest(common, entries, exits, sizes)

    # MLX batch (向量化 numpy)
    metrics_mlx = run_backtest_batch(
        cl_arr,
        entries.reshape(1, -1),
        exits.reshape(1, -1),
        sizes.reshape(1, -1),
        n_combos=1,
    )

    print(f"  {'Metric':<18} {'CPU (VectorBT)':<18} {'MLX (batch)':<18} {'Diff':<14}")
    print(f"  {'-'*18} {'-'*18} {'-'*18} {'-'*14}")

    keys = ["total_return", "sharpe_ratio", "max_drawdown",
            "calmar_ratio", "num_trades", "win_rate"]
    cpu_vals = [metrics_cpu[k] for k in keys]
    mlx_vals = [metrics_mlx[0][i] for i in range(6)]

    # 各指标容差：total_return 严格匹配，sharpe 允许 0.1% 偏差（VectorBT 年化方式微异）
    tolerances = {
        "total_return": 1e-10,
        "sharpe_ratio": 0.01,       # VectorBT 年化因子微异，允许 1% 偏差
        "max_drawdown": 1e-10,
        "calmar_ratio": 1e-10,
        "num_trades": 0,
        "win_rate": 1e-10,
    }

    all_close = True
    for k, cv, mv in zip(keys, cpu_vals, mlx_vals):
        diff = abs(cv - mv)
        tol = tolerances.get(k, 1e-6)
        ok = diff <= tol
        if not ok:
            all_close = False
        flag = "✓" if ok else "✗ FAIL"
        print(f"  {k:<18} {cv:<18.10f} {mv:<18.10f} {diff:<14.4e} {flag}")

    print(f"  => {'PASS' if all_close else 'FAIL'}")
    return all_close


def test_batch_comparison():
    """测试：多 combo 批量回测 — MLX batch vs CPU 逐个。"""
    print()
    print("=" * 70)
    print("Test 3: Multi-combo batch — MLX batch vs CPU (one-by-one)")
    print("=" * 70)

    close = _load_close()
    indicators = compute_polyfit_indicators(close, fit_window_days=252)
    common = close.loc[indicators.index]

    cl_arr = common.values
    pb_arr = indicators["PolyBasePred"].values
    dp_arr = indicators["PolyDevPct"].values
    dt_arr = indicators["PolyDevTrend"].values
    vp_arr = indicators["RollingVolPct"].values

    # 多种参数组合
    base_grid_pcts = [0.008, 0.010, 0.012, 0.015]
    vol_scales = [0.0, 0.5, 1.0]
    trend_sens = [4.0, 8.0]
    tpg_vals = [0.6, 0.85]
    slg_vals = [1.2, 1.6]
    pos_sizes = [0.92, 0.97]
    pos_coefs = [20.0, 30.0]
    min_ss_vals = [0.30, 0.45]

    # 构建所有组合
    from itertools import product
    combos = list(product(
        base_grid_pcts, vol_scales, trend_sens, tpg_vals, slg_vals,
        pos_sizes, pos_coefs, min_ss_vals,
    ))
    n_combos = len(combos)
    print(f"  Total combos: {n_combos}")

    # 构建 per-combo 参数数组
    bgp_a = np.array([c[0] for c in combos])
    vs_a = np.array([c[1] for c in combos])
    ts_a = np.array([c[2] for c in combos])
    tpg_a = np.array([c[3] for c in combos])
    slg_a = np.array([c[4] for c in combos])
    psz_a = np.array([c[5] for c in combos])
    psc_a = np.array([c[6] for c in combos])
    mss_a = np.array([c[7] for c in combos])

    # MLX 批量路径
    print("  Running MLX batch signal generation...")
    e_batch, x_batch, s_batch = generate_grid_signals_batch(
        cl_arr, dp_arr,
        dev_trend_all=dt_arr.reshape(1, -1),
        rolling_vol_pct_all=vp_arr.reshape(1, -1),
        poly_base=pb_arr,
        base_grid_pcts=bgp_a,
        volatility_scales=vs_a,
        trend_sensitivities=ts_a,
        take_profit_grids=tpg_a,
        stop_loss_grids=slg_a,
        indicator_idx=np.zeros(n_combos, dtype=np.int32),
        max_grid_levels_arr=np.full(n_combos, 3, dtype=np.int32),
        position_size_arr=psz_a,
        position_sizing_coef_arr=psc_a,
        min_signal_strength_arr=mss_a,
    )

    print("  Running MLX batch backtest...")
    bt_mlx = run_backtest_batch(cl_arr, e_batch, x_batch, s_batch, n_combos=n_combos)

    # CPU 逐个路径（采样验证，避免全量太慢）
    sample_size = min(50, n_combos)
    sample_indices = np.random.RandomState(42).choice(n_combos, sample_size, replace=False)
    sample_indices.sort()

    print(f"  Running CPU backtest on {sample_size} sampled combos...")
    max_diff = 0.0
    fail_count = 0
    for idx in sample_indices:
        bgp, vs, ts, tpg, slg, psz, psc, mss = combos[idx]
        e_cpu, x_cpu, s_cpu = generate_grid_signals(
            cl_arr, dp_arr, dt_arr, vp_arr, pb_arr,
            base_grid_pct=bgp, volatility_scale=vs,
            trend_sensitivity=ts, max_grid_levels=3,
            take_profit_grid=tpg, stop_loss_grid=slg,
            max_holding_days=45, cooldown_days=1,
            min_signal_strength=mss,
            position_size=psz, position_sizing_coef=psc,
        )
        m_cpu = run_backtest(common, e_cpu, x_cpu, s_cpu)

        # 对比 total_return
        cpu_ret = m_cpu["total_return"]
        mlx_ret = bt_mlx[idx][0]
        diff = abs(cpu_ret - mlx_ret)
        max_diff = max(max_diff, diff)
        if diff > 1e-10:
            fail_count += 1
            if fail_count <= 3:
                print(f"    idx={idx}: CPU={cpu_ret:.10f}  MLX={mlx_ret:.10f}  diff={diff:.4e}")

    print(f"  Max total_return diff: {max_diff:.4e}")
    print(f"  Failures (>1e-10): {fail_count}/{sample_size}")
    print(f"  => {'PASS' if fail_count == 0 else 'FAIL'}")

    # 同时验证信号一致性
    print()
    print("  Signal consistency check (sampled):")
    sig_fail = 0
    for idx in sample_indices[:10]:
        bgp, vs, ts, tpg, slg, psz, psc, mss = combos[idx]
        e_cpu, x_cpu, s_cpu = generate_grid_signals(
            cl_arr, dp_arr, dt_arr, vp_arr, pb_arr,
            base_grid_pct=bgp, volatility_scale=vs,
            trend_sensitivity=ts, max_grid_levels=3,
            take_profit_grid=tpg, stop_loss_grid=slg,
            max_holding_days=45, cooldown_days=1,
            min_signal_strength=mss,
            position_size=psz, position_sizing_coef=psc,
        )
        if not np.array_equal(e_cpu, e_batch[idx]):
            sig_fail += 1
            if sig_fail <= 2:
                diff_idx = np.where(e_cpu != e_batch[idx])[0]
                print(f"    idx={idx}: entry mismatch at bars {diff_idx[:5]}...")
    print(f"  Signal mismatches: {sig_fail}/10")

    return fail_count == 0


def main():
    print("MLX Conversion — Correctness Verification")
    print("Comparing CPU (VectorBT) vs MLX (vectorized batch) backtest results")
    print()

    t1 = test_single_combo_signals()
    t2 = test_single_combo_backtest()
    t3 = test_batch_comparison()

    print()
    print("=" * 70)
    print(f"Results: Test1={'PASS' if t1 else 'FAIL'}  "
          f"Test2={'PASS' if t2 else 'FAIL'}  "
          f"Test3={'PASS' if t3 else 'FAIL'}")
    all_pass = t1 and t2 and t3
    print(f"=> Overall: {'ALL PASS' if all_pass else 'SOME FAILURES'}")
    print("=" * 70)
    return all_pass


if __name__ == "__main__":
    main()
