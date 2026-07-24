"""
ДОПОЛНИТЕЛЬНЫЕ фичи (блоки 6-11) к new_features.py.

Назначение — закрыть оставшиеся слепые зоны для предсказания markout мейкера:
  6. Roll effective spread — реализованный impact/стоимость исполнения.
  7. Fast/Slow vol ratio — детектор СМЕНЫ режима (вола ускоряется -> опасно).
  8. Кросс-биржевой liquidation lead (Bybit, сдвиг +200ms) — опережающий стресс.
  9. Trade autocorrelation / run-length — персистентность одностороннего потока.
 10. Spread- и depth-нормированный микроценовой сигнал + queue-imbalance slope.
 11. Time-of-day (intraday seasonality) — Cont-Kukanov показали внутридневной
     паттерн impact'а; даём модели циклические признаки.

Все фичи безразмерны / нормированы, чтобы переноситься между BTC и ETH.
Интерфейс: calculate(**data) -> (feature (N,1) float32, trades_ts, max_used_ts).
window_sec — в МИКРОсекундах. SECOND = 1_000_000.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from liquidation_task_tools.features.bbo import BboFeature
from liquidation_task_tools.features.liquidation import LiquidationFeature
from liquidation_task_tools.features.trade import TradeFeature

SECOND = 1_000_000


def _trade_side_sign(trades) -> np.ndarray:
    side = trades["side"].to_numpy()
    if side.dtype.kind in "OUS":
        if not np.isin(side, ["buy", "sell"]).all():
            raise ValueError("trades['side'] must contain only buy/sell")
        return np.where(side == "buy", 1.0, -1.0)
    sign = np.sign(side.astype(np.float64))
    if (sign == 0).any():
        raise ValueError("trades['side'] must contain only +/-1")
    return sign


def _mid_arrays(bbo):
    bbo_ts = bbo["timestamp"].to_numpy()
    bid = bbo["bid_price"].to_numpy().astype(np.float64)
    ask = bbo["ask_price"].to_numpy().astype(np.float64)
    return bbo_ts, 0.5 * (bid + ask)


def _max_used_from_window(trades_ts, ref_ts, most_recent, least_recent):
    out = trades_ts.copy()
    mask = (most_recent > least_recent) & (most_recent > 0)
    out[mask] = ref_ts[most_recent[mask] - 1]
    return out


def _rolling_logret_var(ts, logmid, window_us):
    """rolling variance of one-step log-returns в окне [t-window, t]."""
    n = len(ts)
    r = np.zeros(n, dtype=np.float64)
    if n > 1:
        r[1:] = np.diff(logmid)
    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    r2_cum = np.r_[0.0, np.cumsum(r * r, dtype=np.float64)]
    left = np.searchsorted(ts, ts - window_us, side="left")
    right = np.arange(1, n + 1)
    cnt = right - left
    var = np.divide(r2_cum[right] - r2_cum[left], np.maximum(cnt, 1),
                    out=np.zeros(n), where=cnt > 0)
    return var, left, right


# =============================================================================
# БЛОК 6. ROLL EFFECTIVE SPREAD.
# Roll(1984): effective spread = 2*sqrt(-cov(dP_t, dP_{t-1})) когда cov<0.
# Реализованная стоимость "перепрыгивания" спреда — прокси того, насколько
# дорого тебя адверсно отбирают. Нормируем на mid -> bps, потом на волу.
# Считаем по trade-price returns в окне.
# =============================================================================

class TradeRollSpreadBps(TradeFeature):
    def __init__(self, name: str = "trade_roll_spread_bps"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        window_us = int(data["window_sec"])
        ts = trades["timestamp"].to_numpy()
        price = trades["price"].to_numpy().astype(np.float64)
        n = len(ts)

        dlog = np.zeros(n, dtype=np.float64)
        if n > 1:
            dlog[1:] = np.diff(np.log(np.where(price > 0, price, np.nan)))
        dlog = np.nan_to_num(dlog, nan=0.0, posinf=0.0, neginf=0.0)

        # cov(dP_t, dP_{t-1}) в окне = E[d_t * d_{t-1}] - E[d_t]E[d_{t-1}]
        prod = np.zeros(n, dtype=np.float64)
        if n > 1:
            prod[1:] = dlog[1:] * dlog[:-1]
        p_cum = np.r_[0.0, np.cumsum(prod, dtype=np.float64)]
        d_cum = np.r_[0.0, np.cumsum(dlog, dtype=np.float64)]

        left = np.searchsorted(ts, ts - window_us, side="left")
        right = np.arange(1, n + 1)
        cnt = np.maximum(right - left, 1)
        e_prod = (p_cum[right] - p_cum[left]) / cnt
        e_d = (d_cum[right] - d_cum[left]) / cnt
        cov = e_prod - e_d * e_d

        roll = np.zeros_like(cov)
        neg = cov < 0
        roll[neg] = 2.0 * np.sqrt(-cov[neg])
        roll *= 1e4  # bps
        feature = np.log1p(np.clip(roll, 0.0, 1e4)).astype(np.float32).reshape((-1, 1))
        return feature, ts, ts.copy()


# =============================================================================
# БЛОК 7. FAST / SLOW VOL RATIO — детектор СМЕНЫ РЕЖИМА.
# Если короткая вола >> длинной -> рынок только что ускорился -> markout
# становится сильно отрицательным. Безразмерно по построению (ratio).
# Параметры: window_sec = длинное окно; короткое = window_sec / fast_div.
# =============================================================================

class BboVolRegimeRatio(BboFeature):
    def __init__(self, name: str = "bbo_vol_regime_ratio", fast_div: int = 4):
        super().__init__(name)
        self._fast_div = max(2, int(fast_div))

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        bbo = data["bbo"]
        trades_ts = data["trades"]["timestamp"].to_numpy()
        win_slow = int(data["window_sec"])
        win_fast = max(SECOND, win_slow // self._fast_div)

        bbo_ts, mid = _mid_arrays(bbo)
        logmid = np.log(np.where(mid > 0, mid, np.nan))

        # var в окнах на сетке BBO, затем сэмплим на снапшот <= trade_ts
        var_slow_b, _, _ = _rolling_logret_var(bbo_ts, logmid, win_slow)
        var_fast_b, _, _ = _rolling_logret_var(bbo_ts, logmid, win_fast)

        snap = np.searchsorted(bbo_ts, trades_ts, side="right") - 1
        valid = snap >= 0
        feature = np.zeros_like(trades_ts, dtype=np.float64)
        if np.any(valid):
            idx = snap[valid]
            vs = var_slow_b[idx]; vf = var_fast_b[idx]
            ratio = np.divide(vf, vs, out=np.ones_like(vf), where=vs > 0)
            feature[valid] = np.log(np.clip(ratio, 1e-3, 1e3))
        feature = feature.astype(np.float32).reshape((-1, 1))

        left = np.searchsorted(bbo_ts, trades_ts - win_slow, side="left")
        right = np.searchsorted(bbo_ts, trades_ts, side="right")
        max_used_ts = _max_used_from_window(trades_ts, bbo_ts, right, left)
        return feature, trades_ts, max_used_ts


# =============================================================================
# БЛОК 8. КРОСС-БИРЖЕВОЙ LIQUIDATION LEAD (Bybit -> Binance).
# Bybit ликвидации со сдвигом +200ms. Если на Bybit пошёл каскад ликвидаций,
# Binance цена часто следует. Считаем СВЕЖЕСТЬ + силу bybit-стресса относительно
# binance-стресса за то же окно. Нормировано на trade-flow.
# data должен содержать liquidations = bybit, и в train ставишь timestamp_shift_us=200_000.
# =============================================================================

class BybitLiquidationLeadRatio(LiquidationFeature):
    """log1p(bybit_liq_notional / binance_trade_flow), знаково и domножено на сторону мейкера."""
    def __init__(self, name: str = "bybit_liquidation_lead_ratio"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        buy_n, sell_n, trades_ts, liq_ts, right, left = self._prepare_window_notionals(**data)
        liq_total = buy_n + sell_n
        liq_dir = np.sign(buy_n - sell_n)

        trades = data["trades"]
        window_us = int(data["window_sec"])
        t_ts = trades["timestamp"].to_numpy()
        t_not = (trades["price"] * trades["amount"]).to_numpy().astype(np.float64)
        t_cum = np.r_[0.0, np.cumsum(t_not, dtype=np.float64)]
        tleft = np.searchsorted(t_ts, t_ts - window_us, side="left")
        tright = np.arange(1, len(t_ts) + 1)
        flow = t_cum[tright] - t_cum[tleft]

        ratio = np.divide(liq_total, flow, out=np.zeros_like(liq_total), where=flow > 0)
        sign = _trade_side_sign(trades)
        feature = (np.log1p(ratio) * liq_dir * sign).astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=trades_ts, liq_ts=liq_ts, most_recent=right, least_recent=left)
        return feature, trades_ts, max_used_ts


class LiquidationRecencyDecay(LiquidationFeature):
    """
    Экспоненциально-взвешенная свежесть ликвидаций: насколько НЕДАВНО был всплеск.
    Большое значение = ликвидация прямо сейчас => самый острый момент adverse selection.
    Считаем для каждого trade: (последняя liq_ts в окне) -> exp(-dt/halflife).
    halflife = window_sec / 4.
    """
    def __init__(self, name: str = "liquidation_recency_decay"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        buy_n, sell_n, trades_ts, liq_ts, right, left = self._prepare_window_notionals(**data)
        window_us = int(data["window_sec"])
        halflife = max(window_us / 4.0, SECOND / 10.0)

        feature = np.zeros_like(trades_ts, dtype=np.float64)
        has = right > left
        if np.any(has):
            last_liq_ts = liq_ts[right[has] - 1]
            dt = (trades_ts[has] - last_liq_ts).astype(np.float64)
            dt = np.maximum(dt, 0.0)
            feature[has] = np.exp(-dt / halflife)
        feature = feature.astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=trades_ts, liq_ts=liq_ts, most_recent=right, least_recent=left)
        return feature, trades_ts, max_used_ts


# =============================================================================
# БЛОК 9. ПЕРСИСТЕНТНОСТЬ ПОТОКА: signed-trade autocorrelation в окне.
# Сильно автокоррелированный односторонний поток = informed splitting (Bouchaud),
# именно он наносит максимальный markout мейкеру. Безразмерно (corr в [-1,1]).
# =============================================================================

class TradeFlowPersistence(TradeFeature):
    """lag-1 автокорреляция знаков сделок в окне, domножено на сторону мейкера."""
    def __init__(self, name: str = "trade_flow_persistence"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        window_us = int(data["window_sec"])
        ts = trades["timestamp"].to_numpy()
        s = _trade_side_sign(trades)
        n = len(ts)

        prod = np.zeros(n, dtype=np.float64)
        if n > 1:
            prod[1:] = s[1:] * s[:-1]          # +1 если подряд одна сторона
        p_cum = np.r_[0.0, np.cumsum(prod, dtype=np.float64)]
        s_cum = np.r_[0.0, np.cumsum(s, dtype=np.float64)]

        left = np.searchsorted(ts, ts - window_us, side="left")
        right = np.arange(1, n + 1)
        cnt = np.maximum(right - left, 1)
        e_prod = (p_cum[right] - p_cum[left]) / cnt
        e_s = (s_cum[right] - s_cum[left]) / cnt
        ac = e_prod - e_s * e_s                # cov; var(sign)<=1, оставляем как есть

        sign = s
        feature = (np.clip(ac, -1.0, 1.0) * sign).astype(np.float32).reshape((-1, 1))
        return feature, ts, ts.copy()


# =============================================================================
# БЛОК 10. SPREAD-НОРМИРОВАННЫЙ EDGE мейкера + queue-imbalance.
# trade_bbo_edge / spread = на сколько спредов сделка "внутри" — прокси того,
# насколько агрессивно тебя подобрали. Queue imbalance (Gould-Bonart) как
# one-tick-ahead предиктор, в координатах мейкера.
# =============================================================================

class TradeEdgeOverSpread(BboFeature):
    """(-side*(mid-trade_px)/trade_px) / spread_frac. Безразмерно (в "спредах")."""
    def __init__(self, name: str = "trade_edge_over_spread"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx = self._prepare_bbo_window(**data)
        trades = data["trades"]
        trade_px = trades["price"].to_numpy().astype(np.float64)
        sign = _trade_side_sign(trades)

        feature = np.zeros_like(ctx["trades_ts"], dtype=np.float64)
        valid = ctx["snap_valid"]
        if np.any(valid):
            idx = ctx["snap_idx"][valid]
            mid = ctx["mid_price"][idx]
            spread = ctx["ask_price"][idx] - ctx["bid_price"][idx]
            half = np.maximum(spread / 2.0, 1e-12)
            edge = -sign[valid] * (mid - trade_px[valid])
            feature[valid] = np.clip(edge / half, -10.0, 10.0)
        feature = feature.astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=ctx["trades_ts"], bbo_ts=ctx["bbo_ts"],
            most_recent=ctx["snap_idx"] + 1, least_recent=ctx["snap_idx"], mask=valid)
        return feature, ctx["trades_ts"], max_used_ts


class TradeSideQueueImbalance(BboFeature):
    """
    Queue imbalance I = Qb/(Qb+Qa)-0.5 (Gould-Bonart one-tick-ahead predictor),
    centered и domnожено на сторону мейкера. >0 => book давит против мейкера.
    """
    def __init__(self, name: str = "trade_side_queue_imbalance"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx = self._prepare_bbo_window(**data)
        feature = np.zeros_like(ctx["trades_ts"], dtype=np.float64)
        valid = ctx["snap_valid"]
        if np.any(valid):
            idx = ctx["snap_idx"][valid]
            qb = ctx["bid_amount"][idx]; qa = ctx["ask_amount"][idx]
            denom = qb + qa
            imb = np.divide(qb, denom, out=np.full_like(denom, 0.5), where=denom > 0) - 0.5
            feature[valid] = imb
        sign = _trade_side_sign(data["trades"])
        feature = (feature * sign).astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=ctx["trades_ts"], bbo_ts=ctx["bbo_ts"],
            most_recent=ctx["snap_idx"] + 1, least_recent=ctx["snap_idx"], mask=valid)
        return feature, ctx["trades_ts"], max_used_ts


# =============================================================================
# БЛОК 11. INTRADAY SEASONALITY (Cont-Kukanov: impact имеет внутридневной паттерн).
# Циклические признаки времени суток UTC. Не зависят от ассета -> переносимы.
# =============================================================================

class TimeOfDaySin(TradeFeature):
    def __init__(self, name: str = "time_of_day_sin"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ts = data["trades"]["timestamp"].to_numpy()
        sec_of_day = (ts // SECOND) % 86400
        feature = np.sin(2 * np.pi * sec_of_day / 86400.0).astype(np.float32).reshape((-1, 1))
        return feature, ts, ts.copy()


class TimeOfDayCos(TradeFeature):
    def __init__(self, name: str = "time_of_day_cos"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ts = data["trades"]["timestamp"].to_numpy()
        sec_of_day = (ts // SECOND) % 86400
        feature = np.cos(2 * np.pi * sec_of_day / 86400.0).astype(np.float32).reshape((-1, 1))
        return feature, ts, ts.copy()
