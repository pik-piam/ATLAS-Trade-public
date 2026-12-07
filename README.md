# ATLAS-Trade

An Armington-CES green-vs-grey steel trade model: solves bilateral trade flows, prices, and production between regions under different carbon-pricing (CBAM) and technology-share scenarios. Includes the data pre-processing pipeline (BACI, UNCTAD, WorldSteel, GEM/OECD) that builds its inputs.

## Before you start

Three things commonly trip people up on first setup — worth knowing before you install:

- **[Pixi](https://pixi.sh)** is the only supported package manager (not pip/venv/uv).
- A **GAMS license** is required — the solver is built on [GAMSPy](https://gamspy.readthedocs.io/).
- **Model input data** is not included in this repo. It's produced by [ATLAS-Trade_data-pipeline](https://github.com/pik-piam/ATLAS-Trade_data-pipeline-public), which writes it to `data/model_inputs/`.

## Quickstart

```bash
pixi install
pixi shell
python run/run_future_scenarios.py
```

## Documentation

- **[User Guide](docs/user_guide.md)** — installation, CLI reference, model variants, outputs, troubleshooting
- **[Model Documentation](docs/model_documentation.md)** — mathematical formulation (Armington-CES, green/grey CES nesting, CET)
- **[API Reference](docs/reference.md)** — data pre-processing pipeline modules and functions

Or browse the full docs site locally: `pixi run -e docs python -m mkdocs serve` (opens at `http://127.0.0.1:8000`). If that hangs or errors, try `pixi run -e docs mkdocs serve` instead — behavior varies by shell/OS.
