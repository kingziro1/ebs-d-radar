"""Performance metrics, regime classification, and multiple-testing adjustments (DSR & BH-FDR)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ebs_radar.backtest.engine import Trade
from ebs_radar.strategies.indicators import sma


def classify_market_regimes(bench_df: pd.DataFrame) -> pd.Series:
    """Causally classify each benchmark bar into Bull / Bear / Sideways regimes."""
    s100 = sma(bench_df["close"], 100)
    ret60 = bench_df["close"].pct_change(60)
    regimes = pd.Series("تذبذب", index=bench_df.index, dtype=object)
    regimes[(bench_df["close"] > s100) & (ret60 > 0.05)] = "صعود"
    regimes[(bench_df["close"] < s100) & (ret60 < -0.05)] = "هبوط"
    return regimes


def compute_strategy_metrics(
    trades: list[Trade],
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    initial_capital: float = 100000.0,
    risk_per_trade_pct: float = 0.0075,
    exposure_pct: float | None = None,
) -> dict[str, Any]:
    """Compute all required research metrics from a list of closed trades."""
    days = max((end_ts - start_ts).days, 1)
    months = max(days / 30.4375, 0.25)
    years = max(days / 365.25, 0.1)

    if not trades:
        return {
            "trades_count": 0,
            "win_rate": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "payoff_ratio": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "cagr": 0.0,
            "exposure_pct": round(exposure_pct or 0.0, 2),
            "trades_per_month": 0.0,
            "sharpe_trade": 0.0,
            "t_stat_r": 0.0,
            "p_value_r": 1.0,
            "intrabar_conflicts": 0,
            "total_costs_usd": 0.0,
            "total_dividends_usd": 0.0,
            "regimes": {},
        }

    ordered = sorted(trades, key=lambda t: t.exit_time)
    rs = np.array([t.r_multiple for t in ordered], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs <= 0]

    n = len(rs)
    win_rate = float(len(wins) / n)
    avg_win_r = float(wins.mean()) if len(wins) else 0.0
    avg_loss_r = float(abs(losses.mean())) if len(losses) else 0.0
    payoff_ratio = float(avg_win_r / avg_loss_r) if avg_loss_r > 1e-9 else (float("inf") if avg_win_r > 0 else 0.0)
    expectancy_r = float(rs.mean())

    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    profit_factor = float(gross_win / gross_loss) if gross_loss > 1e-9 else (9.99 if gross_win > 0 else 0.0)

    # Compounded R-based equity curve using fixed fractional risk_per_trade_pct
    eq = initial_capital
    peak = eq
    max_dd = 0.0
    trade_rets = []
    for r in rs:
        tr = float(r) * risk_per_trade_pct
        tr = max(tr, -0.50)
        eq *= 1.0 + tr
        trade_rets.append(tr)
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    total_return = (eq / initial_capital) - 1.0
    cagr = (eq / initial_capital) ** (1.0 / years) - 1.0 if eq > 0 else -1.0

    # One-sided t-test: H0: E[R] <= 0
    if n >= 3 and rs.std(ddof=1) > 1e-9:
        t_stat = float(rs.mean() / (rs.std(ddof=1) / math.sqrt(n)))
        p_val = float(1.0 - stats.t.cdf(t_stat, df=n - 1))
    else:
        t_stat = 0.0
        p_val = 1.0

    # Annualized trade-level Sharpe approximation
    tr_arr = np.array(trade_rets, dtype=float)
    trades_per_year = n / years
    if n >= 3 and tr_arr.std(ddof=1) > 1e-9:
        sharpe = float((tr_arr.mean() / tr_arr.std(ddof=1)) * math.sqrt(trades_per_year))
    else:
        sharpe = 0.0

    # Exposure estimate if not explicitly passed
    if exposure_pct is None:
        unique_days = set()
        for t in ordered:
            d0 = t.entry_time.normalize()
            d1 = t.exit_time.normalize()
            cur = d0
            while cur <= d1:
                unique_days.add(cur)
                cur += pd.Timedelta(days=1)
        exposure_pct = min(100.0, (len(unique_days) / days) * 100.0)

    # Breakdown by regime
    regime_stats: dict[str, Any] = {}
    for reg in ("صعود", "تذبذب", "هبوط"):
        r_trades = [t.r_multiple for t in ordered if t.entry_regime == reg]
        if r_trades:
            arr = np.array(r_trades, dtype=float)
            regime_stats[reg] = {
                "trades": int(len(arr)),
                "win_rate": round(float((arr > 0).mean()) * 100.0, 1),
                "expectancy_r": round(float(arr.mean()), 3),
            }
        else:
            regime_stats[reg] = {"trades": 0, "win_rate": 0.0, "expectancy_r": 0.0}

    return {
        "trades_count": int(n),
        "win_rate": round(win_rate * 100.0, 2),
        "avg_win_r": round(avg_win_r, 3),
        "avg_loss_r": round(avg_loss_r, 3),
        "payoff_ratio": round(min(payoff_ratio, 99.0), 3),
        "expectancy_r": round(expectancy_r, 4),
        "profit_factor": round(min(profit_factor, 99.0), 3),
        "max_drawdown": round(max_dd * 100.0, 2),
        "total_return": round(total_return * 100.0, 2),
        "cagr": round(cagr * 100.0, 2),
        "exposure_pct": round(float(exposure_pct), 2),
        "trades_per_month": round(float(n / months), 2),
        "sharpe_trade": round(sharpe, 3),
        "t_stat_r": round(t_stat, 3),
        "p_value_r": round(p_val, 5),
        "intrabar_conflicts": int(sum(1 for t in ordered if t.intrabar_conflict)),
        "total_costs_usd": round(float(sum(t.costs_usd for t in ordered)), 2),
        "total_dividends_usd": round(float(sum(t.dividends_usd for t in ordered)), 2),
        "regimes": regime_stats,
    }


def deflated_sharpe_diagnostics(
    returns: np.ndarray,
    n_trials: int,
    trial_sr_std: float | None = None,
    trades_per_year: float | None = None,
) -> dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio using empirical cross-trial SR variance.

    Returns observed per-trade & annualized Sharpe, the multiple-testing Luck Bar (SR*),
    and the resulting Deflated Sharpe probability (0..1; institutional pass >= 0.95).
    """
    n = len(returns)
    m = max(int(n_trials), 1)
    if n < 10 or returns.std(ddof=1) <= 1e-12:
        return {
            "sr_per_trade": 0.0,
            "sr_annualized": 0.0,
            "luck_bar_per_trade": 0.0,
            "luck_bar_annualized": 0.0,
            "dsr_prob": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_trials_used": m,
            "trial_sr_std_used": round(float(trial_sr_std or 0.0), 4),
            "passes_dsr_95": False,
        }

    sr_obs = float(returns.mean() / returns.std(ddof=1))
    skew = float(stats.skew(returns))
    kurt = float(stats.kurtosis(returns, fisher=False))  # Pearson kurtosis (Normal = 3.0)

    # Exact null coin-flip sampling standard deviation of per-trade Sharpe = 1 / sqrt(n)
    # Matches E[max SR] under H0: true SR = 0 across M independent trials (e.g. ~0.61 annualized for M=1000, T=26y)
    null_sigma = 1.0 / math.sqrt(max(n, 1))

    if m <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = stats.norm.ppf(1.0 - 1.0 / m)
        z2 = stats.norm.ppf(1.0 - 1.0 / (m * math.e))
        extreme_mult = (1.0 - euler_gamma) * z1 + euler_gamma * z2
        sr_star = max(0.0, null_sigma * extreme_mult)

    denom_sq = max(1.0 - skew * sr_obs + ((kurt - 1.0) / 4.0) * (sr_obs**2), 1e-6)
    z_score = ((sr_obs - sr_star) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
    dsr_prob = float(stats.norm.cdf(z_score))

    ann_scale = math.sqrt(max(float(trades_per_year), 1.0)) if trades_per_year else 1.0
    return {
        "sr_per_trade": round(sr_obs, 4),
        "sr_annualized": round(sr_obs * ann_scale, 3),
        "luck_bar_per_trade": round(sr_star, 4),
        "luck_bar_annualized": round(sr_star * ann_scale, 3),
        "dsr_prob": round(dsr_prob, 4),
        "skewness": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "n_trials_used": m,
        "trial_sr_std_used": round(null_sigma, 4),
        "passes_dsr_95": bool(dsr_prob >= 0.95),
    }


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    sharpe_std_across_trials: float | None = None,
) -> float:
    """Backward-compatible wrapper returning DSR probability (0..1)."""
    return deflated_sharpe_diagnostics(returns, n_trials, trial_sr_std=sharpe_std_across_trials)["dsr_prob"]


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [1.0] * m
    prev = 1.0
    for rank_rev, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(prev, p * m / rank)
        q = min(max(q, 0.0), 1.0)
        adj[orig_idx] = round(q, 5)
        prev = q
    return adj


def compute_buy_and_hold_baseline(
    df: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    side_cost_bps: float = 11.0,
) -> dict[str, Any]:
    """Compute total-return Buy & Hold baseline (including cash dividends) over [start_ts, end_ts]."""
    sub = df[(df.index >= start_ts) & (df.index <= end_ts)]
    if len(sub) < 5:
        return {"total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": 0.0, "exposure_pct": 100.0}

    cost_frac = side_cost_bps / 10000.0
    entry_px = float(sub["open"].iloc[0]) * (1.0 + cost_frac)
    shares = 100000.0 / entry_px
    cash = 0.0
    eq_vals = []
    divs = sub["dividend"].to_numpy(dtype=float) if "dividend" in sub.columns else np.zeros(len(sub))
    closes = sub["close"].to_numpy(dtype=float)
    for i in range(len(sub)):
        cash += shares * divs[i]
        eq_vals.append(shares * closes[i] + cash)
    eq_vals[-1] = shares * closes[-1] * (1.0 - cost_frac) + cash

    eq = pd.Series(eq_vals, index=sub.index)
    rets = eq.pct_change().dropna()
    years = max((sub.index[-1] - sub.index[0]).days / 365.25, 0.1)
    total_ret = float((eq.iloc[-1] / 100000.0) - 1.0)
    cagr = float((eq.iloc[-1] / 100000.0) ** (1.0 / years) - 1.0)
    dd = float(((eq.cummax() - eq) / eq.cummax()).max())
    ann_factor = 365.0 if len(sub) / years > 300 else 252.0
    sharpe = float((rets.mean() / rets.std(ddof=1)) * math.sqrt(ann_factor)) if rets.std(ddof=1) > 0 else 0.0
    return {
        "total_return": round(total_ret * 100.0, 2),
        "cagr": round(cagr * 100.0, 2),
        "max_drawdown": round(dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "exposure_pct": 100.0,
    }


def compute_simple_ma_baseline(
    df: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    ma_len: int = 200,
    side_cost_bps: float = 11.0,
) -> dict[str, Any]:
    """Simple causal benchmark trend filter baseline (long when close[t-1] > SMA[t-1])."""
    if len(df) < ma_len + 10:
        return {"total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": 0.0, "exposure_pct": 0.0}
    s = sma(df["close"], ma_len)
    sig = (df["close"] > s).shift(1).fillna(False)
    sub_df = df[(df.index >= start_ts) & (df.index <= end_ts)]
    sub_sig = sig.reindex(sub_df.index).fillna(False)
    if len(sub_df) < 5:
        return {"total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": 0.0, "exposure_pct": 0.0}

    cost_frac = side_cost_bps / 10000.0
    cash = 100000.0
    shares = 0.0
    eq_vals = []
    opens = sub_df["open"].to_numpy(dtype=float)
    closes = sub_df["close"].to_numpy(dtype=float)
    divs = sub_df["dividend"].to_numpy(dtype=float) if "dividend" in sub_df.columns else np.zeros(len(sub_df))
    s_arr = sub_sig.to_numpy(dtype=bool)
    in_pos = False
    active_days = 0
    for i in range(len(sub_df)):
        if s_arr[i] and not in_pos:
            px = opens[i] * (1.0 + cost_frac)
            shares = cash / px
            cash = 0.0
            in_pos = True
        elif (not s_arr[i]) and in_pos:
            px = opens[i] * (1.0 - cost_frac)
            cash = shares * px
            shares = 0.0
            in_pos = False
        if in_pos:
            active_days += 1
            cash += shares * divs[i]
        eq_vals.append(cash + shares * closes[i])

    eq = pd.Series(eq_vals, index=sub_df.index)
    rets = eq.pct_change().dropna()
    years = max((sub_df.index[-1] - sub_df.index[0]).days / 365.25, 0.1)
    total_ret = float((eq.iloc[-1] / 100000.0) - 1.0)
    cagr = float((eq.iloc[-1] / 100000.0) ** (1.0 / years) - 1.0)
    dd = float(((eq.cummax() - eq) / eq.cummax()).max())
    ann_factor = 365.0 if len(sub_df) / years > 300 else 252.0
    sharpe = float((rets.mean() / rets.std(ddof=1)) * math.sqrt(ann_factor)) if rets.std(ddof=1) > 0 else 0.0
    return {
        "total_return": round(total_ret * 100.0, 2),
        "cagr": round(cagr * 100.0, 2),
        "max_drawdown": round(dd * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "exposure_pct": round((active_days / len(sub_df)) * 100.0, 2),
    }
