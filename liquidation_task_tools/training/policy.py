from __future__ import annotations

from dataclasses import dataclass

from .experiment import HORIZONS_SEC, INSTRUMENT_BY_NAME


@dataclass(frozen=True)
class SegmentPolicy:
    """A ranker and a row-fraction cutoff for one instrument/target pair."""

    ranker_horizon_sec: int
    filter_fraction: float

    @property
    def keep_fraction(self) -> float:
        return round(1.0 - self.filter_fraction, 12)


# The policy deliberately targets the stable middle of the 2--3 bps region on
# every individual BTC/ETH segment instead of maximizing the aggregate
# validation tail.  Each target uses its own tiny ranker, which avoids both
# cross-horizon coupling and an extra validation pass.
FINAL_POLICY: dict[int, dict[str, SegmentPolicy]] = {
    30: {
        "btcusdt": SegmentPolicy(ranker_horizon_sec=30, filter_fraction=0.970),
        "ethusdt": SegmentPolicy(ranker_horizon_sec=30, filter_fraction=0.895),
    },
    120: {
        "btcusdt": SegmentPolicy(ranker_horizon_sec=120, filter_fraction=0.940),
        "ethusdt": SegmentPolicy(ranker_horizon_sec=120, filter_fraction=0.860),
    },
    300: {
        "btcusdt": SegmentPolicy(ranker_horizon_sec=300, filter_fraction=0.920),
        "ethusdt": SegmentPolicy(ranker_horizon_sec=300, filter_fraction=0.715),
    },
}


def validate_final_policy() -> None:
    if set(FINAL_POLICY) != set(HORIZONS_SEC):
        raise ValueError("final policy must define every target horizon")
    expected_instruments = set(INSTRUMENT_BY_NAME)
    for target_horizon_sec, by_instrument in FINAL_POLICY.items():
        if set(by_instrument) != expected_instruments:
            raise ValueError(
                f"{target_horizon_sec}s policy must define every instrument"
            )
        for instrument_name, rule in by_instrument.items():
            if rule.ranker_horizon_sec not in HORIZONS_SEC:
                raise ValueError(
                    f"unsupported ranker for {instrument_name}/{target_horizon_sec}s"
                )
            if rule.ranker_horizon_sec != target_horizon_sec:
                raise ValueError(
                    "lightweight policy requires a dedicated ranker for "
                    f"{instrument_name}/{target_horizon_sec}s"
                )
            if not 0.0 <= rule.filter_fraction < 1.0:
                raise ValueError(
                    f"invalid filter fraction for "
                    f"{instrument_name}/{target_horizon_sec}s"
                )


validate_final_policy()


__all__ = ["FINAL_POLICY", "SegmentPolicy"]
