# ATLAS-Trade

An Armington-CES trade model for green and grey steel, and for primary plastics. It solves
bilateral trade flows, production and prices between world regions under carbon pricing,
CBAM and export-rebate scenarios, with technology-specific supply curves for fossil, green
(RES) and scrap-EAF steel. The model is written in Python and solved as a mixed
complementarity problem with GAMSPy.

## Before you start

- **[Pixi](https://pixi.sh)** is the only supported package manager.
- A **GAMS license** is required: the solver is built on [GAMSPy](https://gamspy.readthedocs.io/).
- **Model input data** is not included in this repository. It is produced by
  [ATLAS-Trade_data-pipeline](https://github.com/pik-piam/ATLAS-Trade_data-pipeline-public),
  which writes it to `data/model_inputs/`.

## Quickstart

```bash
pixi install
pixi shell
python run/run_history_validation.py          # calibration cache (once per setup)
python run/run_future_scenarios.py --model    # 2-tech steel projection
```

## Documentation

- **[User Guide](docs/user_guide.md)**: installation, workflow, all options of the run scripts, outputs
- **[Visualization CLI Guide](docs/viz_cli_guide.md)**: CO2 waterfalls and resource-shuffling reports
- **[Model Documentation](docs/model_documentation.md)**: mathematical formulation
- **[Calibration Price Basis](docs/calibration_price_basis.md)**: how base-year prices are set in calibration

To browse the docs as a site: `pixi run -e docs python -m mkdocs serve` (opens at `http://127.0.0.1:8000`).

## Repository layout

```
config/    model settings (config/model_settings.py) and region/product definitions
src/       model: solver (core_equation.py), calibration, projection inputs, policy, plots
run/       entry-point scripts: calibration, validation, projections, plotting
tests/     pytest suite
docs/      documentation
```
