"""Climate-club membership state.

A ClubState is the ABM's state variable: which candidate regions currently adopt
EUR's carbon-price bundle ("members"), and which optional policy levers (CBAM,
export rebate) are part of that bundle for this run. EUR itself is not tracked as a
member -- it is the fixed anchor every state implicitly includes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Recognized optional policy levers, in the fixed order used for cache-key/log tags.
# Carbon price itself is not a "lever" here -- it's what club membership means.
KNOWN_LEVERS = ("cbam", "export_subsidy")


@dataclass(frozen=True)
class ClubState:
    """Immutable climate-club configuration.

    Parameters
        members: candidate regions currently in the club (adopting EUR's carbon price).
        cbam_enabled: whether the CBAM/border-adjustment lever applies to this scenario.
        export_subsidy_enabled: whether the export-rebate lever applies to this scenario.
    """

    members: frozenset[str] = field(default_factory=frozenset)
    cbam_enabled: bool = True
    export_subsidy_enabled: bool = False

    def sorted_members(self) -> tuple[str, ...]:
        return tuple(sorted(self.members))

    def lever_names(self) -> tuple[str, ...]:
        levers = []
        if self.cbam_enabled:
            levers.append("cbam")
        if self.export_subsidy_enabled:
            levers.append("export_subsidy")
        return tuple(levers)

    def lever_tag(self) -> str:
        """Short tag for cache keys/logs, e.g. 'cbam-subsidy' or 'none'."""
        names = self.lever_names()
        if not names:
            return "none"
        # "export_subsidy" -> "subsidy" to keep the tag compact, matching the plan's
        # worked example ("lvl-cbam-subsidy").
        short = {"cbam": "cbam", "export_subsidy": "subsidy"}
        return "-".join(short[n] for n in names)

    def with_joined(self, region: str) -> "ClubState":
        return ClubState(
            members=self.members | {region},
            cbam_enabled=self.cbam_enabled,
            export_subsidy_enabled=self.export_subsidy_enabled,
        )

    def with_left(self, region: str) -> "ClubState":
        return ClubState(
            members=self.members - {region},
            cbam_enabled=self.cbam_enabled,
            export_subsidy_enabled=self.export_subsidy_enabled,
        )

    def as_dict(self) -> dict:
        """JSON/pickle-meta-friendly representation (frozenset isn't directly serializable)."""
        return {
            "members": list(self.sorted_members()),
            "cbam_enabled": self.cbam_enabled,
            "export_subsidy_enabled": self.export_subsidy_enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ClubState":
        return cls(
            members=frozenset(d.get("members", [])),
            cbam_enabled=bool(d.get("cbam_enabled", True)),
            export_subsidy_enabled=bool(d.get("export_subsidy_enabled", False)),
        )


# --- Per-region policy state (--game price / --game levers) -----------------------------

@dataclass(frozen=True)
class RegionPolicy:
    """One region's carbon policy: CO2 price (EUR/tCO2) and which border levers it applies.

    cbam: the region charges a CBAM on imports from less carbon-priced regions, on the gap
    to its own price. rebate: it pays an export rebate on exports to less carbon-priced
    regions, on the same gap.
    """

    price: float
    cbam: bool = True
    rebate: bool = False

    def tag(self) -> str:
        """Compact tag, e.g. 'p120c', 'p161.4cr', 'p60r' (price, c = CBAM, r = rebate)."""
        return f"p{self.price:g}" + ("c" if self.cbam else "") + ("r" if self.rebate else "")

    def lever_tag(self) -> str:
        """Same convention as ClubState.lever_tag(): 'cbam', 'subsidy', 'cbam-subsidy', 'none'."""
        names = [n for n, on in (("cbam", self.cbam), ("subsidy", self.rebate)) if on]
        return "-".join(names) or "none"

    def as_dict(self) -> dict:
        return {"price": self.price, "cbam": self.cbam, "rebate": self.rebate}


@dataclass(frozen=True)
class PolicyState:
    """Climate-club state where every member has its own policy (price and/or levers).

    anchor: EUR's fixed policy. policies: (region, RegionPolicy) for every member, sorted by
    region. A region not listed is out: no carbon price, no CBAM, no rebate.

    A state in which every member has exactly the anchor's policy is the same scenario as
    the ClubState with those members (see is_uniform / to_club_state): it gets the same
    drivers and the same cache key, so such solves are shared with the membership game.
    """

    anchor: RegionPolicy
    policies: tuple[tuple[str, RegionPolicy], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "policies", tuple(sorted(self.policies, key=lambda rp: rp[0])))

    @property
    def members(self) -> frozenset[str]:
        return frozenset(r for r, _ in self.policies)

    # Lever flags of the anchor -- what the cache meta/manifest record as "lever_flags".
    @property
    def cbam_enabled(self) -> bool:
        return self.anchor.cbam

    @property
    def export_subsidy_enabled(self) -> bool:
        return self.anchor.rebate

    def sorted_members(self) -> tuple[str, ...]:
        return tuple(r for r, _ in self.policies)

    def policy_of(self, region: str) -> RegionPolicy | None:
        return dict(self.policies).get(region)

    def with_policy(self, region: str, policy: RegionPolicy | None) -> "PolicyState":
        """This state with `region` set to `policy` (None = out)."""
        others = tuple((r, p) for r, p in self.policies if r != region)
        if policy is not None:
            others = others + ((region, policy),)
        return PolicyState(anchor=self.anchor, policies=others)

    def is_uniform(self) -> bool:
        return all(p == self.anchor for _, p in self.policies)

    def to_club_state(self) -> ClubState:
        """The equivalent ClubState; only valid for a uniform state."""
        if not self.is_uniform():
            raise ValueError("Only a uniform PolicyState (every member at the anchor's policy) is a ClubState.")
        return ClubState(members=self.members, cbam_enabled=self.anchor.cbam,
                         export_subsidy_enabled=self.anchor.rebate)

    def lever_tag(self) -> str:
        return self.anchor.lever_tag()

    def policy_tag(self) -> str:
        """Cache-key segment for the members whose policy differs from the anchor's, e.g.
        'pol-CHAp120c-INDp60c'; '' for a uniform state (whose key is the ClubState key)."""
        deviating = [f"{r}{p.tag()}" for r, p in self.policies if p != self.anchor]
        return "pol-" + "-".join(deviating) if deviating else ""

    def describe(self) -> str:
        """Human-readable state, e.g. 'CHA:p120c IND:p60c' or '(none)'."""
        return " ".join(f"{r}:{p.tag()}" for r, p in self.policies) or "(none)"

    def as_dict(self) -> dict:
        return {
            "anchor": self.anchor.as_dict(),
            "members": list(self.sorted_members()),
            "policies": {r: p.as_dict() for r, p in self.policies},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PolicyState":
        return cls(
            anchor=RegionPolicy(**d["anchor"]),
            policies=tuple((r, RegionPolicy(**p)) for r, p in d.get("policies", {}).items()),
        )
