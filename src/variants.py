"""Variant registry for the steel trade model.

This module is the single switch-point between model variants (`cet` and
`no_cet`). It exposes `resolve_variant(...)`, which returns a `VariantSpec`
object with the correct solver, calibration, plotting hooks, and tuple
index conventions for that variant.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import core_equation
import parameters

ModelVariant = Literal["cet", "no_cet"]


@dataclass(frozen=True)
class VariantSpec:
    """Container for one model variant's callable surface and tuple conventions."""

    name: ModelVariant
    levels_idx: int

    def solve_trade_model(self, year, regions, params, drivers, elasticities, **kwargs):
        return core_equation.solve_trade_model(
            year, regions, params, drivers, elasticities, variant=self.name, **kwargs
        )

    def compute_yearly_params_and_avg(self, data_dict, years, elasticities, avg_window=3):
        return parameters.compute_yearly_params_and_avg(
            data_dict, years, elasticities, avg_window=avg_window, variant=self.name
        )

    def plot_regional_parameters_comparison(
        self, yearly_params, averaged_params, years, data_dict, output_dir
    ):
        return parameters.plot_regional_parameters_comparison(
            yearly_params, averaged_params, years, data_dict, output_dir, variant=self.name
        )


def resolve_variant(variant: str) -> VariantSpec:
    """
    Resolve a model variant to its implementation modules.

    Args:
        variant: "cet" or "no_cet" (case-insensitive).
    """
    variant_normalized = variant.lower().strip()
    if variant_normalized not in {"cet", "no_cet"}:
        raise ValueError(f"Unsupported MODEL_VARIANT='{variant}'. Use 'cet' or 'no_cet'.")

    return VariantSpec(
        name=variant_normalized,  # type: ignore[arg-type]
        levels_idx=3 if variant_normalized == "cet" else 2,
    )
