"""
Новые фичи для liquidation-signal задачи.

Дизайн-принципы (почему именно так):

1. НОРМИРОВКА НА ВОЛАТИЛЬНОСТЬ. Всё, что измеряется в bps или в notional,
   делится на текущую реализованную волатильность mid в bps. Это делает фичу
   безразмерной и переносимой между BTC и ETH и между режимами рынка.
   Cont-Kukanov-Stoikov показали, что price impact обратно пропорционален depth;
   аналогично markout-сигнал надо мерить в единицах "сколько сигм movement".

2. VPIN / ORDER-FLOW TOXICITY (Easley, Lopez de Prado, O'Hara).
   Прямой прокси вероятности того, что мейкера адверсно отбирают.
   Реализован в time-bucket приближении (у нас trade-by-trade поток, не L2),
   с bulk-volume classification через Z((dMid)/sigma).

3. MICRO-PRICE PREMIUM (Stoikov) уже есть в коде, но добавляю нормированную
   версию и согласованную со стороной мейкера.

4. OFI (Cont-Kukanov) уже есть, добавляю нормировку на волатильность*depth
   (именно так предсказывает теория: dP ~ OFI / depth).

Интерфейс полностью совпадает с твоими существующими фичами:
    calculate(**data) -> (feature (N,1) float32, trades_ts, max_used_ts)
    window_sec — в МИКРОсекундах.
    Bybit liquidations: timestamp_shift_us=200_000 ставишь в train, как и раньше.

SECOND = 1_000_000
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


# =============================================================================
# БЛОК 0. ОБЩИЙ ХЕЛПЕР: реализованная волатильность mid в bps за окно.
# Это ключевой нормирующий множитель. Считается из BBO mid-prices.
# Возвращает на каждом trade: sigma_bps (>0), и индексы окна для max_used_ts.
# =============================================================================

def _mid_arrays(bbo):
    bbo_ts = bbo["timestamp"].to_numpy()
    bid = bbo["bid_price"].to_numpy().astype(np.float64)
    ask = bbo["ask_price"].to_numpy().astype(np.float64)
    mid = 0.5 * (bid + ask)
    return bbo_ts, mid


def _rolling_mid_vol_bps(bbo, trades_ts, window_us, eps=1e-9):
    """
    Реализованная вола log-return'ов mid за окно [t-window, t], в bps.
    Используем сумму квадратов приращений log(mid) между соседними BBO-снапшотами.

    Возвращает:
        sigma_bps  : (N,) float64, >= floor
        left,right : индексы BBO-снапшотов в окне (для causality)
        snap_idx   : индекс последнего снапшота <= trade_ts
    """
    bbo_ts, mid = _mid_arrays(bbo)
    n = len(bbo_ts)

    # log-returns между соседними снапшотами; r2[k] относится к интервалу (k-1, k]
    logmid = np.log(np.where(mid > 0, mid, np.nan))
    r = np.zeros(n, dtype=np.float64)
    if n > 1:
        r[1:] = np.diff(logmid)
    r2 = np.nan_to_num(r * r, nan=0.0, posinf=0.0, neginf=0.0)
    r2_cum = np.r_[0.0, np.cumsum(r2, dtype=np.float64)]

    left = np.searchsorted(bbo_ts, trades_ts - window_us, side="left")
    right = np.searchsorted(bbo_ts, trades_ts, side="right")
    snap_idx = right - 1

    counts = right - left
    sumsq = r2_cum[right] - r2_cum[left]
    # реализованная вола (НЕ annualized) в долях -> в bps
    var = np.divide(sumsq, np.maximum(counts, 1), out=np.zeros_like(sumsq), where=counts > 0)
    sigma = np.sqrt(np.maximum(var, 0.0)) * 1e4  # bps на один tick-интервал

    # суммарная realized vol по окну (масштаб горизонта) тоже полезна,
    # но для нормировки per-tick sigma достаточно; добавим floor чтобы не делить на 0.
    sigma_floor = np.maximum(np.median(sigma[sigma > 0]) * 0.1 if np.any(sigma > 0) else eps, eps)
    sigma_bps = np.maximum(sigma, sigma_floor)
    return sigma_bps, left, right, snap_idx


def _max_used_from_window(trades_ts, ref_ts, most_recent, least_recent):
    out = trades_ts.copy()
    mask = (most_recent > least_recent) & (most_recent > 0)
    out[mask] = ref_ts[most_recent[mask] - 1]
    return out


# =============================================================================
# БЛОК 1. РЕАЛИЗОВАННАЯ ВОЛАТИЛЬНОСТЬ как самостоятельная фича.
# Модель должна знать режим: high-vol режимы = выше adverse selection.
# =============================================================================

class BboRealizedVolBps(BboFeature):
    """Realized vol mid-price за окно, в bps (per-tick). Сырая, в логе."""
    def __init__(self, name: str = "bbo_realized_vol_bps_log"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        bbo = data["bbo"]
        trades_ts = data["trades"]["timestamp"].to_numpy()
        window_us = int(data["window_sec"])
        bbo_ts, _ = _mid_arrays(bbo)

        sigma_bps, left, right, _ = _rolling_mid_vol_bps(bbo, trades_ts, window_us)
        feature = np.log1p(sigma_bps).astype(np.float32).reshape((-1, 1))
        max_used_ts = _max_used_from_window(trades_ts, bbo_ts, right, left)
        return feature, trades_ts, max_used_ts


# =============================================================================
# БЛОК 2. НОРМИРОВАННЫЕ ВЕРСИИ СУЩЕСТВУЮЩИХ bps-ФИЧ.
# Делим bps-сигнал на sigma_bps -> "сколько сигм". Переносимо BTC<->ETH.
# =============================================================================

class _VolNormalizedBboBps(BboFeature):
    """База: считает некий bps-сигнал у снапшота и делит на realized vol bps."""
    def _signal_bps(self, ctx) -> np.ndarray:
        raise NotImplementedError

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx = self._prepare_bbo_window(**data)
        bbo = data["bbo"]
        trades_ts = ctx["trades_ts"]
        window_us = int(data["window_sec"])
        bbo_ts = ctx["bbo_ts"]

        sigma_bps, vleft, vright, _ = _rolling_mid_vol_bps(bbo, trades_ts, window_us)

        feature = np.zeros_like(trades_ts, dtype=np.float64)
        valid = ctx["snap_valid"]
        if np.any(valid):
            sig = self._signal_bps(ctx)  # (N,) bps, 0 где невалидно
            feature[valid] = sig[valid] / sigma_bps[valid]

        feature = np.clip(feature, -20.0, 20.0).astype(np.float32).reshape((-1, 1))
        # max_used_ts: берём максимум окна снапшота и окна волатильности
        mu_snap = _max_used_from_window(trades_ts, bbo_ts, ctx["snap_idx"] + 1, ctx["snap_idx"])
        mu_vol = _max_used_from_window(trades_ts, bbo_ts, vright, vleft)
        max_used_ts = np.maximum(mu_snap, mu_vol)
        return feature, trades_ts, max_used_ts


class BboMicroPricePremiumVolNorm(_VolNormalizedBboBps):
    """(micro - mid)/mid в bps, делённое на realized vol. Сигнал Stoikov, нормированный."""
    def __init__(self, name: str = "bbo_micro_price_premium_volnorm"):
        super().__init__(name)

    def _signal_bps(self, ctx) -> np.ndarray:
        out = np.zeros_like(ctx["trades_ts"], dtype=np.float64)
        valid = ctx["snap_valid"]
        idx = ctx["snap_idx"][valid]
        bid = ctx["bid_price"][idx]; ask = ctx["ask_price"][idx]
        bid_a = ctx["bid_amount"][idx]; ask_a = ctx["ask_amount"][idx]
        denom = bid_a + ask_a
        micro = np.divide(ask * bid_a + bid * ask_a, denom, out=(bid + ask) / 2.0, where=denom > 0)
        mid = ctx["mid_price"][idx]
        out[valid] = np.divide(micro - mid, mid, out=np.zeros_like(mid), where=mid != 0) * 1e4
        return out


class TradeSideBboMicroPricePremiumVolNorm(_VolNormalizedBboBps):
    """То же, но в системе координат мейкера: domножено на trade_side."""
    def __init__(self, name: str = "trade_side_bbo_micro_price_premium_volnorm"):
        super().__init__(name)

    def calculate(self, **data):
        feat, ts, mu = BboMicroPricePremiumVolNorm().calculate(**data)
        sign = _trade_side_sign(data["trades"]).astype(np.float32)
        return (feat[:, 0] * sign).reshape((-1, 1)), ts, mu


class BboMidDeltaVolNorm(_VolNormalizedBboBps):
    """Недавний дрейф mid (mid_now - mid_past)/mid в bps, нормированный на vol = z-score моментума."""
    def __init__(self, name: str = "bbo_mid_delta_volnorm"):
        super().__init__(name)

    def _signal_bps(self, ctx) -> np.ndarray:
        out = np.zeros_like(ctx["trades_ts"], dtype=np.float64)
        past_idx = ctx["left"] - 1
        valid = ctx["snap_valid"] & (past_idx >= 0)
        if np.any(valid):
            mid_now = ctx["mid_price"][ctx["snap_idx"][valid]]
            mid_past = ctx["mid_price"][past_idx[valid]]
            out[valid] = np.divide(mid_now - mid_past, mid_past,
                                   out=np.zeros_like(mid_now), where=mid_past != 0) * 1e4
        return out


class TradeSideBboMidDeltaVolNorm(_VolNormalizedBboBps):
    """Дрейф mid в координатах мейкера, нормированный. Высокий = цена уже ушла против мейкера -> токсично."""
    def __init__(self, name: str = "trade_side_bbo_mid_delta_volnorm"):
        super().__init__(name)

    def calculate(self, **data):
        feat, ts, mu = BboMidDeltaVolNorm().calculate(**data)
        sign = _trade_side_sign(data["trades"]).astype(np.float32)
        return (feat[:, 0] * sign).reshape((-1, 1)), ts, mu


# =============================================================================
# БЛОК 3. OFI, НОРМИРОВАННЫЙ НА VOL (Cont-Kukanov-Stoikov).
# Теория: dMid_bps ~= (OFI / depth) * const. Чтобы фича предсказывала markout
# в "сигмах", делим уже нормированный на depth OFI на realized vol.
# =============================================================================

class BboOrderFlowImbalanceVolNorm(BboFeature):
    """OFI / depth / realized_vol. Безразмерный предиктор будущего движения mid."""
    def __init__(self, name: str = "bbo_order_flow_imbalance_volnorm"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx = self._prepare_bbo_window(**data)
        bbo = data["bbo"]
        trades_ts = ctx["trades_ts"]
        window_us = int(data["window_sec"])
        bbo_ts = ctx["bbo_ts"]

        bid_price = ctx["bid_price"]; ask_price = ctx["ask_price"]
        bid_amount = ctx["bid_amount"]; ask_amount = ctx["ask_amount"]
        n = len(bbo_ts)
        e = np.zeros(n, dtype=np.float64)
        if n > 0:
            e[0] = bid_amount[0] - ask_amount[0]
        if n > 1:
            bid_up = bid_price[1:] > bid_price[:-1]
            bid_same = bid_price[1:] == bid_price[:-1]
            ask_dn = ask_price[1:] < ask_price[:-1]
            ask_same = ask_price[1:] == ask_price[:-1]
            e[1:] += np.where(bid_up, bid_amount[1:],
                              np.where(bid_same, bid_amount[1:] - bid_amount[:-1], -bid_amount[:-1]))
            e[1:] += np.where(ask_dn, ask_amount[1:],
                              np.where(ask_same, ask_amount[1:] - ask_amount[:-1], -ask_amount[:-1])) * (-1.0)
        e_cum = np.r_[0.0, np.cumsum(e, dtype=np.float64)]
        ofi = e_cum[ctx["right"]] - e_cum[ctx["left"]]

        sigma_bps, vleft, vright, _ = _rolling_mid_vol_bps(bbo, trades_ts, window_us)

        feature = np.zeros_like(trades_ts, dtype=np.float64)
        valid = ctx["snap_valid"]
        if np.any(valid):
            idx = ctx["snap_idx"][valid]
            depth = bid_amount[idx] + ask_amount[idx]
            ofi_n = np.divide(ofi[valid], depth, out=np.zeros_like(depth), where=depth > 0)
            feature[valid] = ofi_n / sigma_bps[valid]

        feature = np.clip(feature, -50.0, 50.0).astype(np.float32).reshape((-1, 1))
        mu_ofi = _max_used_from_window(trades_ts, bbo_ts, ctx["right"], ctx["left"])
        mu_vol = _max_used_from_window(trades_ts, bbo_ts, vright, vleft)
        max_used_ts = np.maximum(mu_ofi, mu_vol)
        return feature, trades_ts, max_used_ts


class TradeSideBboOrderFlowImbalanceVolNorm(BboFeature):
    """OFI/depth/vol в координатах мейкера. Сильнейший toxicity-сигнал из book."""
    def __init__(self, name: str = "trade_side_bbo_order_flow_imbalance_volnorm"):
        super().__init__(name)

    def calculate(self, **data):
        feat, ts, mu = BboOrderFlowImbalanceVolNorm().calculate(**data)
        sign = _trade_side_sign(data["trades"]).astype(np.float32)
        return (feat[:, 0] * sign).reshape((-1, 1)), ts, mu


# =============================================================================
# БЛОК 4. VPIN / ORDER-FLOW TOXICITY (Easley, Lopez de Prado, O'Hara).
# Главная отсутствующая фича. Прямой прокси вероятности адверс-отбора мейкера.
#
# У нас нет L2 и нет volume-clock инфраструктуры, поэтому считаем
# time-bucket приближение VPIN на окне:
#   - bulk volume classification: каждой trade-notional приписываем долю buy
#     через Z((mid_after - mid_before)/sigma_dMid). На практике у нас есть
#     taker side, поэтому делаем ДВА варианта (см. ниже): по знаку тейкера и
#     по bulk-classification. Знак тейкера точнее, чем BVC, т.к. он известен.
#   VPIN_window = |sum buy_notional - sum sell_notional| / sum total_notional
# Это в [0,1]; высокий = токсичный односторонний поток = плохо для мейкера.
# =============================================================================

class TradeVPIN(TradeFeature):
    """
    VPIN-подобный toxicity на окне по ИЗВЕСТНОМУ знаку тейкера.
    |buy_notional - sell_notional| / (buy+sell). В [0,1].
    Отличие от trade_flow_toxicity: тот же числитель, но это абсолютная
    несбалансированность объёма — основа VPIN. Держим как отдельную фичу,
    т.к. лучше всего работает на средних/длинных окнах (VPIN — про bucket'ы).
    """
    def __init__(self, name: str = "trade_vpin"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        window_us = int(data["window_sec"])
        trades_ts = trades["timestamp"].to_numpy()
        price = trades["price"].to_numpy().astype(np.float64)
        amount = trades["amount"].to_numpy().astype(np.float64)
        sign = _trade_side_sign(trades)
        notional = price * amount

        buy_n = np.where(sign > 0, notional, 0.0)
        sell_n = np.where(sign < 0, notional, 0.0)
        buy_cum = np.r_[0.0, np.cumsum(buy_n, dtype=np.float64)]
        sell_cum = np.r_[0.0, np.cumsum(sell_n, dtype=np.float64)]

        left = np.searchsorted(trades_ts, trades_ts - window_us, side="left")
        right = np.arange(1, len(trades_ts) + 1)
        bw = buy_cum[right] - buy_cum[left]
        sw = sell_cum[right] - sell_cum[left]
        denom = bw + sw
        vpin = np.divide(np.abs(bw - sw), denom, out=np.zeros_like(denom), where=denom > 0)

        feature = vpin.astype(np.float32).reshape((-1, 1))
        return feature, trades_ts, trades_ts.copy()


class TradeSignedVPIN(TradeFeature):
    """
    Знаковый VPIN: (buy_notional - sell_notional)/(buy+sell), domножено на сторону мейкера.
    >0 => односторонний поток давит против мейкера => высокий риск markout.
    Это направленный toxicity — обычно сильнее, чем абсолютный VPIN, для PnL-таргета.
    """
    def __init__(self, name: str = "trade_side_signed_vpin"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        window_us = int(data["window_sec"])
        trades_ts = trades["timestamp"].to_numpy()
        price = trades["price"].to_numpy().astype(np.float64)
        amount = trades["amount"].to_numpy().astype(np.float64)
        sign = _trade_side_sign(trades)
        notional = price * amount

        buy_n = np.where(sign > 0, notional, 0.0)
        sell_n = np.where(sign < 0, notional, 0.0)
        buy_cum = np.r_[0.0, np.cumsum(buy_n, dtype=np.float64)]
        sell_cum = np.r_[0.0, np.cumsum(sell_n, dtype=np.float64)]

        left = np.searchsorted(trades_ts, trades_ts - window_us, side="left")
        right = np.arange(1, len(trades_ts) + 1)
        bw = buy_cum[right] - buy_cum[left]
        sw = sell_cum[right] - sell_cum[left]
        denom = bw + sw
        signed = np.divide(bw - sw, denom, out=np.zeros_like(denom), where=denom > 0)

        feature = (sign * signed).astype(np.float32).reshape((-1, 1))
        return feature, trades_ts, trades_ts.copy()


class TradeBVCVPIN(TradeFeature):
    """
    "Истинный" VPIN с Bulk Volume Classification (Easley-LdP-O'Hara), для случаев
    где знак тейкера может быть зашумлён/недоступен на hidden test.
    Доля buy в каждой trade = Z((p_i - p_{i-1}) / sigma_dP), где Z = CDF N(0,1).
    sigma_dP — std приращений цены сделок за окно.
    VPIN = |sum(2*Vbuy - V)| / sum(V) на окне = |sum V*(2Z-1)| / sum V.
    """
    def __init__(self, name: str = "trade_bvc_vpin"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        trades = data["trades"]
        window_us = int(data["window_sec"])
        trades_ts = trades["timestamp"].to_numpy()
        price = trades["price"].to_numpy().astype(np.float64)
        amount = trades["amount"].to_numpy().astype(np.float64)
        notional = price * amount
        n = len(trades_ts)

        dlog = np.zeros(n, dtype=np.float64)
        if n > 1:
            dlog[1:] = np.diff(np.log(np.where(price > 0, price, np.nan)))
        dlog = np.nan_to_num(dlog, nan=0.0, posinf=0.0, neginf=0.0)

        # rolling std приращений за окно
        d2 = dlog * dlog
        d_cum = np.r_[0.0, np.cumsum(dlog, dtype=np.float64)]
        d2_cum = np.r_[0.0, np.cumsum(d2, dtype=np.float64)]
        left = np.searchsorted(trades_ts, trades_ts - window_us, side="left")
        right = np.arange(1, n + 1)
        cnt = right - left
        mean = np.divide(d_cum[right] - d_cum[left], np.maximum(cnt, 1),
                         out=np.zeros(n), where=cnt > 0)
        var = np.divide(d2_cum[right] - d2_cum[left], np.maximum(cnt, 1),
                        out=np.zeros(n), where=cnt > 0) - mean * mean
        sigma = np.sqrt(np.maximum(var, 0.0))
        floor = np.maximum(np.median(sigma[sigma > 0]) * 0.1 if np.any(sigma > 0) else 1e-9, 1e-9)
        sigma = np.maximum(sigma, floor)

        z = _erf_cdf(dlog / sigma)          # доля buy для каждой сделки
        signed_vol = notional * (2.0 * z - 1.0)  # = Vbuy - Vsell для сделки
        sv_cum = np.r_[0.0, np.cumsum(signed_vol, dtype=np.float64)]
        v_cum = np.r_[0.0, np.cumsum(notional, dtype=np.float64)]

        net = sv_cum[right] - sv_cum[left]
        tot = v_cum[right] - v_cum[left]
        vpin = np.divide(np.abs(net), tot, out=np.zeros(n), where=tot > 0)

        feature = vpin.astype(np.float32).reshape((-1, 1))
        return feature, trades_ts, trades_ts.copy()


# --- быстрый векторный CDF нормали без scipy ---
def _erf_cdf(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26, векторно
    x = np.asarray(x, dtype=np.float64) / np.sqrt(2.0)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    erf = sign * y
    return 0.5 * (1.0 + erf)


def _erf_scalar(x):  # на случай если где-то нужен скаляр
    return float(_erf_cdf(np.array([x]))[0] * 2.0 - 1.0)


# =============================================================================
# БЛОК 5. ЛИКВИДАЦИИ, НОРМИРОВАННЫЕ НА ДНЕВНОЙ МАСШТАБ.
# liquidation notional в логах не переносится BTC<->ETH (у BTC ликвидации
# в разы крупнее). Нормируем cluster notional на rolling-медиану trade-flow
# notional за то же окно -> "во сколько раз ликвидации крупнее обычного потока".
# =============================================================================

class LiquidationToTradeFlowRatio(LiquidationFeature):
    """
    (liq_buy + liq_sell) / (trade_flow_notional за окно).
    Безразмерно, переносимо между ассетами. Большое = всплеск ликвидаций
    относительно нормального объёма => высокий риск резкого движения.
    """
    def __init__(self, name: str = "liquidation_to_trade_flow_ratio_log"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        buy_n, sell_n, trades_ts, liq_ts, right, left = self._prepare_window_notionals(**data)
        liq_total = buy_n + sell_n

        trades = data["trades"]
        window_us = int(data["window_sec"])
        t_ts = trades["timestamp"].to_numpy()
        t_not = (trades["price"] * trades["amount"]).to_numpy().astype(np.float64)
        t_cum = np.r_[0.0, np.cumsum(t_not, dtype=np.float64)]
        tleft = np.searchsorted(t_ts, t_ts - window_us, side="left")
        tright = np.arange(1, len(t_ts) + 1)
        trade_flow = t_cum[tright] - t_cum[tleft]

        ratio = np.divide(liq_total, trade_flow, out=np.zeros_like(liq_total),
                          where=trade_flow > 0)
        feature = np.log1p(ratio).astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=trades_ts, liq_ts=liq_ts, most_recent=right, least_recent=left)
        return feature, trades_ts, max_used_ts


class TradeSideLiquidationToTradeFlowRatio(LiquidationFeature):
    """Знаковая версия: ratio * sign(liq_imbalance) * trade_side. Направленный liq-стресс для мейкера."""
    def __init__(self, name: str = "trade_side_liquidation_to_trade_flow_ratio"):
        super().__init__(name)

    def calculate(self, **data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        buy_n, sell_n, trades_ts, liq_ts, right, left = self._prepare_window_notionals(**data)
        liq_total = buy_n + sell_n
        liq_dir = np.sign(buy_n - sell_n)  # +1 forced buy (давление вверх)

        trades = data["trades"]
        window_us = int(data["window_sec"])
        t_ts = trades["timestamp"].to_numpy()
        t_not = (trades["price"] * trades["amount"]).to_numpy().astype(np.float64)
        t_cum = np.r_[0.0, np.cumsum(t_not, dtype=np.float64)]
        tleft = np.searchsorted(t_ts, t_ts - window_us, side="left")
        tright = np.arange(1, len(t_ts) + 1)
        trade_flow = t_cum[tright] - t_cum[tleft]

        ratio = np.divide(liq_total, trade_flow, out=np.zeros_like(liq_total),
                          where=trade_flow > 0)
        sign = _trade_side_sign(trades)
        feature = (np.log1p(ratio) * liq_dir * sign).astype(np.float32).reshape((-1, 1))
        max_used_ts = self.calculate_max_used_ts(
            trades_ts=trades_ts, liq_ts=liq_ts, most_recent=right, least_recent=left)
        return feature, trades_ts, max_used_ts
