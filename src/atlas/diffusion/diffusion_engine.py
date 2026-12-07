"""Information propagation research engine.

Investigates how information travels between news publishers, social media,
countries, industries, commodity markets, equity markets, and derivatives
markets.

Identifies:
- Initial information appearance
- Publication acceleration
- Social discussion acceleration
- Market reaction
- Cross-market transmission
- Time delays
- Information decay

Uses strict point-in-time data alignment to prevent look-ahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from atlas.data.storage import ResearchStore
from atlas.statistics.information_theoretic import transfer_entropy
from atlas.temporal.alignment import TemporalAlignment


@dataclass
class DiffusionPattern:
    """A detected information diffusion pattern."""

    diffusion_id: str
    source_entity: str
    source_type: str  # "news", "social", "macro", "commodity", "equity", "fx"
    destination_entity: str
    destination_type: str
    diffusion_type: str  # "publisher_to_market", "social_to_market",
                         # "cross_market", "country_to_industry"
    initial_appearance: datetime | None
    publication_acceleration: float | None
    social_discussion_acceleration: float | None
    market_reaction_time_seconds: float | None
    cross_market_transmission_delay_seconds: float | None
    information_decay_half_life_seconds: float | None
    time_delay_seconds: float | None
    strength: float
    confidence: float
    supporting_experiments: int = 0


@dataclass
class DiffusionEvent:
    """A single information diffusion event."""

    event_id: str
    event_type: str
    entity: str
    timestamp: datetime
    source_type: str
    magnitude: float  # signal strength
    publication_lag_seconds: float | None


class DiffusionEngine:
    """Research engine for information propagation analysis.

    Analyzes how information flows from alternative data sources into
    financial markets, measuring time delays, acceleration, and decay.
    All analyses use point-in-time data alignment.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.temporal = TemporalAlignment(store)

    # ------------------------------------------------------------------ main analysis
    def analyse_diffusion(
        self,
        source_entity: str,
        source_type: str,
        destination_entity: str,
        destination_type: str,
        start: datetime,
        end: datetime,
    ) -> DiffusionPattern:
        """Analyse information diffusion from source to destination.

        Parameters
        ----------
        source_entity, source_type: origin of information (e.g. news publisher,
            social narrative, macro announcement).
        destination_entity, destination_type: market affected (e.g. equity,
            commodity, FX).
        start, end: historical window.

        Returns a DiffusionPattern with measured time delays, acceleration,
        and decay characteristics.
        """
        # Load source events.
        source_events = self._load_source_events(
            source_entity, source_type, start, end
        )
        # Load destination market data.
        dest_df = self._load_market_panel(
            destination_entity, start, end
        )

        if not source_events or dest_df.empty:
            return DiffusionPattern(
                diffusion_id="",
                source_entity=source_entity,
                source_type=source_type,
                destination_entity=destination_entity,
                destination_type=destination_type,
                diffusion_type=f"{source_type}_to_{destination_type}",
                initial_appearance=None,
                publication_acceleration=None,
                social_discussion_acceleration=None,
                market_reaction_time_seconds=None,
                cross_market_transmission_delay_seconds=None,
                information_decay_half_life_seconds=None,
                time_delay_seconds=None,
                strength=0.0,
                confidence=0.0,
            )

        # Align source events to market reaction windows.
        aligned = self._align_events_to_market(
            source_events, dest_df
        )

        if aligned.empty:
            return DiffusionPattern(
                diffusion_id="",
                source_entity=source_entity,
                source_type=source_type,
                destination_entity=destination_entity,
                destination_type=destination_type,
                diffusion_type=f"{source_type}_to_{destination_type}",
                initial_appearance=None,
                publication_acceleration=None,
                social_discussion_acceleration=None,
                market_reaction_time_seconds=None,
                cross_market_transmission_delay_seconds=None,
                information_decay_half_life_seconds=None,
                time_delay_seconds=None,
                strength=0.0,
                confidence=0.0,
            )

        # Measure publication lag (event -> market reaction).
        publication_lags = aligned["publication_lag_seconds"].dropna()
        market_reaction_times = aligned["market_reaction_seconds"].dropna()

        # Information decay: how quickly the predictive signal fades.
        decay_half_life = self._measure_decay(aligned)

        # Cross-market transmission delay.
        transmission_delay = self._measure_transmission_delay(aligned)

        # Acceleration: does the rate of information publication increase
        # before market moves?
        pub_accel = self._measure_acceleration(source_events)

        # Social discussion acceleration.
        social_accel = self._measure_social_acceleration(source_events)

        # Strength: correlation between information intensity and market move.
        strength = self._measure_diffusion_strength(aligned)

        # Confidence from statistical significance.
        confidence = self._measure_diffusion_confidence(aligned)

        pattern = DiffusionPattern(
            diffusion_id="",  # set on persist
            source_entity=source_entity,
            source_type=source_type,
            destination_entity=destination_entity,
            destination_type=destination_type,
            diffusion_type=f"{source_type}_to_{destination_type}",
            initial_appearance=min(
                e["timestamp"] for e in source_events
            ) if source_events else None,
            publication_acceleration=pub_accel,
            social_discussion_acceleration=social_accel,
            market_reaction_time_seconds=(
                float(market_reaction_times.median())
                if len(market_reaction_times) > 0 else None
            ),
            cross_market_transmission_delay_seconds=transmission_delay,
            information_decay_half_life_seconds=decay_half_life,
            time_delay_seconds=(
                float(publication_lags.median())
                if len(publication_lags) > 0 else None
            ),
            strength=strength,
            confidence=confidence,
            supporting_experiments=0,
        )

        self._persist_diffusion(pattern)
        return pattern

    # ------------------------------------------------------------------ event loading
    def _load_source_events(
        self,
        entity: str,
        source_type: str,
        start: datetime,
        end: datetime,
    ) -> list[DiffusionEvent]:
        """Load alternative data events for an entity."""
        events: list[DiffusionEvent] = []

        # Map source_type to data source in store.
        source_map = {
            "news": "newsdata",
            "social": "twscrape",
            "macro": "lse",
            "commodity": "lse",
            "equity": "lse",
            "fx": "lse",
        }
        source = source_map.get(source_type, "synthetic")

        df = self.store.query_records(
            source=source,
            symbols=[entity],
            start=start,
            end=end,
            limit=100_000,
        )
        if df.empty:
            return events

        for _, row in df.iterrows():
            ts = pd.to_datetime(row["original_timestamp"])
            pub_ts = pd.to_datetime(row["publication_timestamp"]) \
                if pd.notna(row.get("publication_timestamp")) else None
            lag = None
            if pub_ts is not None:
                lag = (pub_ts - ts).total_seconds()

            magnitude = self._extract_event_magnitude(row.get("payload"))

            events.append(DiffusionEvent(
                event_id=str(row["record_id"]),
                event_type=source_type,
                entity=entity,
                timestamp=ts.to_pydatetime(),
                source_type=source,
                magnitude=magnitude,
                publication_lag_seconds=lag,
            ))

        events.sort(key=lambda e: e.timestamp)
        return events

    def _load_market_panel(
        self,
        entity: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Load price panel for a market entity."""
        df = self.store.query_records(
            source="lse",
            symbols=[entity],
            start=start,
            end=end,
            limit=100_000,
        )
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")

        closes = []
        for p in df["payload"]:
            try:
                d = __import__("json").loads(p) if isinstance(p, str) else p
                closes.append(float(d.get("close", float("nan"))))
            except Exception:
                closes.append(float("nan"))
        df["close"] = closes
        df = df.dropna(subset=["close"])
        if len(df) < 10:
            return pd.DataFrame()

        df["ret"] = df["close"].pct_change()
        df["abs_ret"] = df["ret"].abs()
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------ alignment
    def _align_events_to_market(
        self,
        events: list[DiffusionEvent],
        dest_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Align information events to subsequent market reactions.

        For each event, finds the market reaction in the following window,
        using only information available at each point in time.
        """
        records: list[dict[str, Any]] = []
        dest_df = dest_df.sort_values("date").reset_index(drop=True)

        for event in events:
            # Find market data after the event timestamp.
            event_ts = event.timestamp
            future_mask = dest_df["date"] >= event_ts
            future_df = dest_df[future_mask]

            if future_df.empty:
                continue

            # Market reaction in the next 1-5 days.
            reaction_window = future_df.head(5)
            if reaction_window.empty:
                continue

            max_abs_ret = float(reaction_window["abs_ret"].max())
            reaction_idx = int(reaction_window["abs_ret"].idxmax())
            reaction_time = (
                (reaction_window.loc[reaction_idx, "date"] - event_ts)
                .total_seconds()
            )

            # Publication lag.
            pub_lag = event.publication_lag_seconds

            records.append({
                "event_id": event.event_id,
                "event_timestamp": event_ts,
                "magnitude": event.magnitude,
                "publication_lag_seconds": pub_lag,
                "market_reaction_seconds": reaction_time,
                "max_abs_return": max_abs_ret,
                "future_abs_return_mean": float(reaction_window["abs_ret"].mean()),
            })

        if not records:
            return pd.DataFrame()

        return pd.DataFrame(records)

    # ------------------------------------------------------------------ measurements
    def _measure_decay(self, aligned: pd.DataFrame) -> float | None:
        """Measure information decay half-life.

        Fits an exponential decay to predictive strength vs time delay.
        Returns half-life in seconds, or None if insufficient data.
        """
        if aligned.empty or aligned["magnitude"].isna().all():
            return None

        delays = aligned["publication_lag_seconds"].dropna()
        strengths = aligned["max_abs_return"].dropna()

        if len(delays) < 5:
            return None

        # Align by index.
        valid = delays.index.intersection(strengths.index)
        if len(valid) < 5:
            return None

        delays = delays.loc[valid].values
        strengths = strengths.loc[valid].values

        # Sort by delay.
        order = np.argsort(delays)
        delays = delays[order]
        strengths = strengths[order]

        # Fit log(strength) ~ -delay / half_life.
        valid_str = strengths[strengths > 0]
        if len(valid_str) < 3:
            return None

        valid_delays = delays[strengths > 0]
        try:
            log_str = np.log(valid_str)
            # Linear fit: log(strength) = log(strength0) - delay / half_life
            coeffs = np.polyfit(valid_delays, log_str, 1)
            slope = coeffs[0]
            if slope >= 0:
                return None
            half_life = -np.log(2) / slope
            return float(half_life) if half_life > 0 else None
        except Exception:  # pragma: no cover
            return None

    def _measure_transmission_delay(self, aligned: pd.DataFrame) -> float | None:
        """Measure cross-market transmission delay."""
        if aligned.empty:
            return None
        delays = aligned["market_reaction_seconds"].dropna()
        if len(delays) == 0:
            return None
        return float(delays.median())

    def _measure_acceleration(self, events: list[DiffusionEvent]) -> float | None:
        """Measure publication acceleration (rate of change in event frequency)."""
        if len(events) < 10:
            return None

        # Split events into early and late halves.
        mid = len(events) // 2
        early = events[:mid]
        late = events[mid:]

        early_span = (events[mid - 1].timestamp - events[0].timestamp).total_seconds()
        late_span = (events[-1].timestamp - events[mid].timestamp).total_seconds()

        if early_span <= 0 or late_span <= 0:
            return None

        early_rate = len(early) / early_span
        late_rate = len(late) / late_span

        if early_rate == 0:
            return None

        return float((late_rate - early_rate) / early_rate)

    def _measure_social_acceleration(self, events: list[DiffusionEvent]) -> float | None:
        """Measure social discussion acceleration."""
        # Same as publication acceleration but for social-type events.
        social_events = [e for e in events if e.source_type in ("twscrape", "social")]
        return self._measure_acceleration(social_events) if social_events else None

    def _measure_diffusion_strength(self, aligned: pd.DataFrame) -> float:
        """Measure correlation between information magnitude and market reaction."""
        if aligned.empty:
            return 0.0
        mag = aligned["magnitude"].dropna()
        ret = aligned["max_abs_return"].dropna()
        valid = mag.index.intersection(ret.index)
        if len(valid) < 3:
            return 0.0
        try:
            c = float(np.corrcoef(mag.loc[valid], ret.loc[valid])[0, 1])
            return float(min(abs(c), 1.0)) if np.isfinite(c) else 0.0
        except Exception:  # pragma: no cover
            return 0.0

    def _measure_diffusion_confidence(self, aligned: pd.DataFrame) -> float:
        """Measure statistical confidence in the diffusion pattern."""
        if aligned.empty:
            return 0.0
        n = len(aligned)
        if n < 5:
            return 0.0
        # Simple confidence based on sample size and effect consistency.
        strength = aligned["max_abs_return"].dropna()
        if len(strength) < 3:
            return 0.0
        cv = float(strength.std() / max(abs(strength.mean()), 1e-12))
        confidence = float(min(1.0, np.sqrt(n) / 10.0 * (1.0 / max(cv, 0.1))))
        return confidence

    def _extract_event_magnitude(self, payload: Any) -> float:
        """Extract signal magnitude from a payload."""
        if isinstance(payload, str):
            try:
                payload = __import__("json").loads(payload)
            except Exception:
                return 0.0
        if not isinstance(payload, dict):
            return 0.0
        for key in ("sentiment", "sentiment_score", "value", "magnitude", "importance"):
            if key in payload:
                try:
                    return abs(float(payload[key]))
                except (TypeError, ValueError):
                    continue
        return 0.0

    # ------------------------------------------------------------------ persistence
    def _persist_diffusion(self, pattern: DiffusionPattern) -> None:
        did = self.store.insert_information_diffusion({
            "source_entity": pattern.source_entity,
            "source_type": pattern.source_type,
            "destination_entity": pattern.destination_entity,
            "destination_type": pattern.destination_type,
            "diffusion_type": pattern.diffusion_type,
            "initial_appearance": pattern.initial_appearance,
            "publication_acceleration": pattern.publication_acceleration,
            "social_discussion_acceleration": pattern.social_discussion_acceleration,
            "market_reaction_time_seconds": pattern.market_reaction_time_seconds,
            "cross_market_transmission_delay_seconds": (
                pattern.cross_market_transmission_delay_seconds
            ),
            "information_decay_half_life_seconds": (
                pattern.information_decay_half_life_seconds
            ),
            "time_delay_seconds": pattern.time_delay_seconds,
            "strength": pattern.strength,
            "confidence": pattern.confidence,
        })
        pattern.diffusion_id = str(did)

    # ------------------------------------------------------------------ cross-market experiments
    def run_cross_market_experiment(
        self,
        source_entity: str,
        source_type: str,
        dest_entity: str,
        dest_type: str,
        start: datetime,
        end: datetime,
    ) -> dict[str, Any]:
        """Run a transfer entropy / Granger causality experiment between markets.

        Tests whether information in the source market predicts subsequent
        movement in the destination market, using information-theoretic
        methods beyond simple correlation.
        """
        src_df = self._load_market_panel(source_entity, start, end)
        dest_df = self._load_market_panel(dest_entity, start, end)

        if src_df.empty or dest_df.empty:
            return {"error": "Insufficient data for cross-market experiment"}

        # Align on date.
        merged = pd.merge(
            src_df[["date", "ret", "abs_ret"]],
            dest_df[["date", "ret", "abs_ret"]],
            on="date",
            suffixes=("_src", "_dest"),
            how="inner",
        )
        if len(merged) < 20:
            return {"error": "Insufficient aligned observations"}

        src_ret = merged["ret_src"].to_numpy(dtype=float)
        dest_ret = merged["ret_dest"].to_numpy(dtype=float)

        # Transfer entropy: source -> dest.
        te, te_p = transfer_entropy(src_ret, dest_ret, lag=1, k=1)

        # Directed information.
        di = float(__import__("atlas.statistics.information_theoretic", fromlist=["directed_information"]).directed_information(src_ret, dest_ret, max_lag=5))

        # Granger causality.
        gr = __import__("atlas.statistics.tests", fromlist=["granger_causality"]).granger_causality(src_ret, dest_ret, max_lag=5)

        # Information coefficient.
        ic = __import__("atlas.statistics.tests", fromlist=["information_coefficient"]).information_coefficient(src_ret, dest_ret)

        # Conditional MI: does source predict dest beyond dest's own past?
        dest_lag1 = np.roll(dest_ret, 1)
        dest_lag1[0] = 0.0
        cmi, cmi_p = __import__("atlas.statistics.information_theoretic", fromlist=["conditional_mutual_information"]).conditional_mutual_information(
            src_ret, dest_ret, dest_lag1, k=1
        )

        return {
            "source": source_entity,
            "destination": dest_entity,
            "n_samples": int(len(merged)),
            "transfer_entropy": float(te),
            "te_p_value": te_p,
            "directed_information": di,
            "granger_p_value": float(gr.min_p_value),
            "granger_best_lag": int(gr.best_lag),
            "information_coefficient": float(ic.statistic),
            "ic_p_value": float(ic.p_value),
            "conditional_mi": float(cmi),
            "cmi_p_value": cmi_p,
            "is_significant": bool(
                (te_p is not None and te_p < 0.05)
                or (cmi_p is not None and cmi_p < 0.05)
                or (gr.min_p_value < 0.05)
            ),
        }


__all__ = [
    "DiffusionEngine",
    "DiffusionPattern",
    "DiffusionEvent",
]
