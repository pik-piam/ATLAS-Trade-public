"""Decision rules for climate-club join/leave choices.

DecisionRule is the extension point for moving from myopic (v1) to more
sophisticated expectations later: belief-based, within-round best-response
iteration, or short-horizon lookahead each become a new DecisionRule subclass
here, without touching club_game.py's round loop.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

from club.club_payoff import PAYOFF_INDICATORS


class DecisionRule(ABC):
    """Interface every decision rule implements."""

    @abstractmethod
    def probability(self, payoff_in: float, payoff_out: float) -> float:
        """Probability of choosing the 'in' option (join, or stay in), in [0, 1]."""
        raise NotImplementedError

    def decide(self, region: str, payoff_in: float, payoff_out: float, rng: random.Random) -> bool:
        """Draw a join/stay-in (True) vs. stay-out/leave (False) decision.

        `region` is unused by the rules defined here but is part of the interface
        so belief-based rules (level 1) can look up per-region state without
        changing the call signature.
        """
        p = self.probability(payoff_in, payoff_out)
        return rng.random() < p

    name = "custom"

    def describe(self) -> dict:
        """Rule settings for the run summary."""
        return {"decision_rule": self.name}

    def choose(self, scores: list[float], rng: random.Random) -> int:
        """Pick one of several options (--game price / levers) by score; returns its index.

        Default: the best score (ties -> the first listed option). Draws from `rng` only
        in rules that randomize (LogitDecisionRule: softmax).
        """
        return max(range(len(scores)), key=lambda k: (scores[k], -k))


class LogitDecisionRule(DecisionRule):
    """Stochastic best-response (the v1 default; the CLI default is now deterministic --
    with absolute EUR payoffs, temperature 0.5 was deterministic in effect anyway).

        P(in) = 1 / (1 + exp(-(payoff_in - payoff_out) / temperature))

    temperature -> 0 recovers deterministic best-response (join iff
    payoff_in > payoff_out); higher temperature makes decisions noisier (more
    bounded-rational / less sensitive to the payoff gap), avoiding the knife-edge
    flipping a purely deterministic rule produces near-zero payoff differences.
    """

    def __init__(self, temperature: float = 0.5):
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        self.temperature = temperature

    name = "logit"

    def describe(self) -> dict:
        return {"decision_rule": self.name, "temperature": self.temperature}

    def choose(self, scores: list[float], rng: random.Random) -> int:
        """Softmax: P(k) = exp(s_k / T) / sum_j exp(s_j / T) -- the many-option form of
        probability() (for two options it is exactly the logistic above). T = 0: best score."""
        if len(scores) == 1:
            return 0
        if self.temperature <= 0:
            return super().choose(scores, rng)
        top = max(scores)
        weights = [math.exp((s - top) / self.temperature) for s in scores]
        draw = rng.random() * sum(weights)
        for k, w in enumerate(weights):
            draw -= w
            if draw < 0:
                return k
        return len(scores) - 1

    def probability(self, payoff_in: float, payoff_out: float) -> float:
        diff = payoff_in - payoff_out
        if self.temperature <= 0:
            if diff > 0:
                return 1.0
            if diff < 0:
                return 0.0
            return 0.5
        # Numerically stable logistic: avoid overflow for large |diff| / temperature.
        x = diff / self.temperature
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        z = math.exp(x)
        return z / (1.0 + z)


class DeterministicDecisionRule(DecisionRule):
    """Pure best-response, no randomness: in iff payoff_in > payoff_out (ties -> out)."""

    name = "deterministic"

    def probability(self, payoff_in: float, payoff_out: float) -> float:
        return 1.0 if payoff_in > payoff_out else 0.0


def build_decision_rule(name: str, *, temperature: float = 0.5) -> DecisionRule:
    """CLI-facing factory: --decision-rule {logit, deterministic}."""
    key = name.strip().lower()
    if key == "logit":
        return LogitDecisionRule(temperature=temperature)
    if key == "deterministic":
        return DeterministicDecisionRule()
    raise ValueError(f"Unknown decision rule '{name}'. Use 'logit' or 'deterministic'.")


# --- Multi-indicator decision criteria -------------------------------------------------

AGGREGATIONS = ("all", "majority", "at_least")
NORMALIZATIONS = ("absolute", "relative")
_INDICATOR_SHORT = {"total": "tot", "sales_revenue": "sr", "producer_surplus": "ps", "production": "prod",
                    "consumer_surplus": "cs", "welfare": "w", "ps_plus_carbon_revenue": "pscr",
                    "production_incl_hbi": "prodh"}
# Indicators whose level is arbitrary (only differences are meaningful), so a tolerance
# expressed as a share of the OUT level has no meaning for them.
_ARBITRARY_LEVEL = ("consumer_surplus", "welfare")


@dataclass(frozen=True)
class DecisionCriteria:
    """Which payoff indicators a region's join/stay decision is based on, and how they
    combine (run_climate_club.py --payoff-indicators / --indicator-aggregation /
    --min-indicators / --payoff-normalization).

    Each indicator k yields its own probability p_k = rule.probability(...) of favoring
    the IN option; the decision probability combines them, treating indicators as
    independent:
        all       -- every indicator must favor IN: P = prod p_k
        majority  -- strictly more than half: at least floor(n/2)+1 of n
        at_least  -- at least `min_k` of n
    With the deterministic rule (or logit at temperature 0) every p_k is 0/1, so this
    reduces to counting indicators with a positive in-vs-out difference.

    normalization: "absolute" feeds raw in/out values to the rule (v1 behaviour);
    "relative" feeds (in - out) / |out| instead, so one logit temperature means the
    same thing for indicators of very different magnitudes.

    in_tolerance: share t of |OUT| by which the IN option (joining, or staying in) may be
    worse and still count as favoured: IN is compared against OUT - t * |OUT| (relative
    normalization: (in - out)/|out| + t against 0). Applies symmetrically in the join and
    the leave phase -- a join-only allowance would make a region join at -3% and leave
    again one phase later. Not allowed for consumer_surplus/welfare (arbitrary levels).
    """

    indicators: tuple[str, ...] = ("total",)
    aggregation: str = "all"
    min_k: int | None = None
    normalization: str = "absolute"
    in_tolerance: float = 0.0

    def __post_init__(self):
        if not self.indicators:
            raise ValueError("DecisionCriteria needs at least one indicator.")
        unknown = [i for i in self.indicators if i not in PAYOFF_INDICATORS]
        if unknown:
            raise ValueError(f"Unknown payoff indicator(s) {unknown}. Use any of {list(PAYOFF_INDICATORS)}.")
        if len(set(self.indicators)) != len(self.indicators):
            raise ValueError(f"Duplicate payoff indicators: {list(self.indicators)}.")
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"Unknown aggregation '{self.aggregation}'. Use any of {list(AGGREGATIONS)}.")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"Unknown normalization '{self.normalization}'. Use any of {list(NORMALIZATIONS)}.")
        if self.aggregation == "at_least":
            if self.min_k is None or not 1 <= self.min_k <= len(self.indicators):
                raise ValueError(
                    f"aggregation='at_least' needs 1 <= min_k <= {len(self.indicators)} "
                    f"(number of indicators), got min_k={self.min_k}."
                )
        elif self.min_k is not None:
            raise ValueError(f"min_k is only used with aggregation='at_least' (got aggregation='{self.aggregation}').")
        if not 0.0 <= self.in_tolerance < 1.0:
            raise ValueError(f"in_tolerance must be in [0, 1), got {self.in_tolerance}.")
        if self.in_tolerance > 0:
            bad = [i for i in self.indicators if i in _ARBITRARY_LEVEL]
            if bad:
                raise ValueError(f"in_tolerance is a share of the OUT level, which is arbitrary for {bad}; "
                                 "use it with the other indicators only.")

    def required(self) -> int:
        """Number of indicators that must favor IN."""
        n = len(self.indicators)
        if self.aggregation == "all":
            return n
        if self.aggregation == "majority":
            return n // 2 + 1
        return int(self.min_k)

    def tag(self) -> str:
        """Short tag for run ids/filenames, e.g. 'ind-ps-sr_maj_rel' or 'ind-tot'."""
        parts = ["ind-" + "-".join(_INDICATOR_SHORT[i] for i in self.indicators)]
        if len(self.indicators) > 1:
            parts.append({"all": "all", "majority": "maj"}.get(self.aggregation, f"atl{self.min_k}"))
        if self.normalization == "relative":
            parts.append("rel")
        if self.in_tolerance > 0:
            parts.append(f"tol{round(self.in_tolerance * 100):d}")
        return "_".join(parts)

    def as_dict(self) -> dict:
        return {
            "indicators": list(self.indicators),
            "aggregation": self.aggregation,
            "min_k": self.min_k,
            "required": self.required(),
            "normalization": self.normalization,
            "in_tolerance": self.in_tolerance,
        }


def at_least_k_probability(probs: list[float], k: int) -> float:
    """P(at least k of len(probs) independent events occur) -- Poisson-binomial tail."""
    dist = [1.0]  # dist[m] = P(exactly m successes so far)
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for m, q in enumerate(dist):
            nxt[m] += q * (1.0 - p)
            nxt[m + 1] += q * p
        dist = nxt
    return float(min(1.0, max(0.0, sum(dist[k:]))))


def evaluate_decision(rule: DecisionRule, criteria: DecisionCriteria, region: str,
                      payoffs_in: dict, payoffs_out: dict, rng: random.Random) -> dict:
    """Combine `criteria.indicators` into one IN/OUT decision for `region`.

    payoffs_in / payoffs_out: that region's compute_regional_payoffs() dict in the IN
    state (joined / stayed in) and the OUT state (status quo / left).

    Draws exactly one rng.random() per call, so a single-indicator, absolute-normalized
    run consumes the RNG stream identically to the v1 rule.decide() -- seeded v1
    trajectories reproduce exactly under DecisionCriteria().

    Returns a dict: "decision", "probability", "n_favoring_in" (indicators where IN beats
    OUT - tolerance), and per indicator k: "{k}_in", "{k}_out", "{k}_diff" (raw),
    "{k}_rel_diff", "{k}_prob".
    """
    out: dict = {}
    probs = []
    n_favoring = 0
    for ind in criteria.indicators:
        v_in = float(payoffs_in[ind])
        v_out = float(payoffs_out[ind])
        if math.isnan(v_in) or math.isnan(v_out):
            raise ValueError(
                f"Payoff indicator '{ind}' is NaN for region {region} -- for 'producer_surplus'/"
                "'welfare' this means no supply curve was available for one of its technologies; "
                "for 'consumer_surplus'/'welfare' that the solve result has no money_flows."
            )
        diff = v_in - v_out
        rel_diff = diff / abs(v_out) if v_out != 0 else diff
        tol = criteria.in_tolerance
        if criteria.normalization == "relative":
            p = rule.probability(rel_diff + tol, 0.0)
        else:
            p = rule.probability(v_in, v_out - tol * abs(v_out))
        probs.append(p)
        n_favoring += diff + tol * abs(v_out) > 0
        out.update({
            f"{ind}_in": v_in, f"{ind}_out": v_out, f"{ind}_diff": diff,
            f"{ind}_rel_diff": rel_diff, f"{ind}_prob": p,
        })

    probability = at_least_k_probability(probs, criteria.required()) if len(probs) > 1 else probs[0]
    out["probability"] = probability
    out["decision"] = rng.random() < probability
    out["n_favoring_in"] = int(n_favoring)
    return out
