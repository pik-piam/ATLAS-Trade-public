# ATLAS-Trade

ATLAS-Trade is an Armington-CES trade model for green and grey steel, and for primary
plastics. It solves bilateral trade flows, production and prices between world regions
(REMIND's 12 or ATLAS's 27 regions) and is solved as a mixed complementarity problem with
GAMSPy.

## What the model does

- **Calibration** to historical trade (CEPII-BACI), production (worldsteel) and trade costs,
  for every year from 1995 to 2024, and validation against the observed years.
- **Projections** with demand from REMIND-MFA, technology-specific supply curves (Steel-IQ for
  fossil and scrap-EAF steel, TRACE for green steel) and EU carbon-price trajectories.
- **Policy scenarios**: no CO2 price, a domestic CO2 price, a CBAM, and an export rebate, with
  the CBAM charged per technology or on average emission intensities.
- **Steel setups**: 2 technologies (fossil, green), 3 technologies (with scrap-EAF and a
  global scrap cap), or fossil only (for the MIC3 cost tracks).
- **Plastics**: the same Armington core for a primary-plastics composite good.

## Documentation

- **[User Guide](user_guide.md)**: installation, workflow and every option of the run scripts
- **[Visualization CLI Guide](viz_cli_guide.md)**: CO2 waterfalls and resource-shuffling reports
- **[Model Documentation](model_documentation.md)**: mathematical formulation
- **[Calibration Price Basis](calibration_price_basis.md)**: how base-year prices are set in calibration

Model inputs are produced by
[ATLAS-Trade_data-pipeline](https://github.com/philouhawi/ATLAS-Trade_data-pipeline) (private).
