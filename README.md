# EWG3.0 Formulator Lite

EWG30 Lite is a command-line tool for formulating high-level waste (HLW) glass
from one or more waste-oxide compositions. It maximizes waste loading subject
to the EWG3.0 property and model-validity constraints described in
PNNL-38953. Input and output are Excel workbooks; the application has no GUI.

## Install

From the project directory:

```bash
python -m pip install -e .
```

This installs the `ewg30-lite` command and the standard dependencies: NumPy,
SciPy, and openpyxl. Use `python3 -m pip` if your system uses `python3` as the
Python command. Python 3.10 or newer is required.

## Quick start

```bash
# Create the default input workbook.
ewg30-lite template

# Edit Waste_Vector and Settings in the workbook, then formulate it.
ewg30-lite run waste_vector_template.xlsx -o result.xlsx
```

The default template is prefilled with the report's Table 3.4 “High Al2O3”
example waste. The default solver is SLSQP. The run prints a summary and writes
a result workbook; by default its name is derived from the input filename.

## Commands and options

Use `ewg30-lite --help`, `ewg30-lite template --help`, or
`ewg30-lite run --help` for command-line help.

### `template`

```text
ewg30-lite template [-o FILE] [--extended] [--batch N]
```

Creates an Excel input workbook.

| Option | Default | Description |
|---|---|---|
| `-o FILE`, `--output FILE` | `waste_vector_template.xlsx` | Path for the generated template. |
| `--extended` | Off | Include the extended 60-oxide input list and explanatory notes. Follow the notes for lumped lanthanides/actinides and diluent-only species. Enter a modeled lanthanide/actinide total on the `RE2O3` row; individual lumped oxide rows are not substituted for it. |
| `--batch N` | `1` | Create a template for 1–12 waste vectors (`N` is clamped to this range). `N` is the number of waste columns, including the primary waste in column B. `N=1` creates the ordinary single-waste template. For `N>1`, columns C onward are additional wastes; column C is prefilled with the “High F” example, while later columns are blank. |

Examples:

```bash
ewg30-lite template -o my_input.xlsx
ewg30-lite template --extended -o extended_input.xlsx
ewg30-lite template --batch 4 -o batch_input.xlsx
ewg30-lite template --batch 4 --extended -o extended_batch.xlsx
```

For batch templates, column B is the first waste and each additional data
column must have a non-empty row-1 header to be considered. The header names
the waste and its output sheets. Blank or unpopulated extra columns are
ignored, so you can leave spare columns in the template.

### `run`

```text
ewg30-lite run INPUT.xlsx [-o FILE] [--engine {slsqp,apopt}]
```

Reads a completed template, formulates every populated waste column, and writes
the results.

| Argument / option | Default | Description |
|---|---|---|
| `INPUT.xlsx` | Required | Input workbook containing `Waste_Vector` and `Settings` sheets. |
| `-o FILE`, `--output FILE` | Derived from input name | Result workbook path. For one waste, the default is `<input>_formulation.xlsx`; for multiple wastes it is `<input>_batch.xlsx`. |
| `--engine {slsqp,apopt}` | `slsqp` | Optimization engine. `slsqp` is the standard reference solver and is the recommended default. `apopt` selects the optional local GEKKO/APOPT implementation, available on the `gekko-optimizer` branch when its runtime dependencies are installed. |

Examples:

```bash
ewg30-lite run waste_vector_template.xlsx
ewg30-lite run waste_vector_template.xlsx -o result.xlsx
ewg30-lite run batch_input.xlsx --engine slsqp -o batch_result.xlsx
ewg30-lite run batch_input.xlsx --engine apopt
```

The `apopt` engine is not part of the base dependency set and may not be
available on every branch or installation. Use `slsqp` if APOPT or its
dependencies are unavailable.

## Preparing the input workbook

Generate a template with `ewg30-lite template` rather than building a workbook
from scratch. It contains:

* **`README`** — workbook-specific instructions.
* **`Waste_Vector`** — oxide names and mass fractions. The ordinary template
  has one waste vector in column B; batch templates use additional labeled
  columns to the right.
* **`Settings`** — batch sizing and prediction-confidence settings.

Enter non-negative numeric values for recognized oxide names. Values do not
have to sum to 1; they are normalized for formulation. Blank cells and zero
values are ignored. Misspelled or unknown oxide names, negative or
non-numeric values, and the internal `Others` residual-basis label are
rejected rather than silently ignored.

In the `Settings` sheet:

| Setting | Default | Meaning |
|---|---:|---|
| `waste_mass_kg` | `1000` | Waste mass used to calculate glass output and as-fired glass-forming-chemical (GFC) quantities. Set to `0` to omit mass-scaled quantities. |
| `confidence` | `0.90` | Upred prediction-confidence level used in constraint margins. Must be strictly between 0 and 1; `0.90` is recommended for formulation. |

The confidence setting affects the uncertainty margins used to evaluate
constraints; changing it can change the feasible maximum waste loading.

## Results

For a single-waste SLSQP run, the workbook contains:

| Sheet | Contents |
|---|---|
| `Summary` | Solver status, physical waste loading, glass and GFC quantities (when sized), confidence, and overall constraint status. |
| `Input_Waste` | The entered vector normalized to mass fractions and wt%. |
| `GFC_Recipe` | As-fired GFC quantities and their contribution to the glass. |
| `Glass_Composition` | Modeled glass-oxide mass fractions and wt%. The total can be below 100% because volatile components leave the melt. |
| `Glass_Properties` | Predicted properties, including viscosity, conductivity, PCT, TCLP, sulfate, K-3, nepheline, and related validity metrics, with Upred where applicable. |
| `Constraints` | Constraint values, limits, and individual plus overall PASS/FAIL results. |

Batch runs, and single-waste runs using APOPT, produce a `Batch_Summary` sheet
and per-waste Recipe and Constraints sheets. The Constraints sheet also
contains the glass composition. Batch processing continues after an
individual waste fails; the summary reports its status or error alongside the
other results.

`PASS` requires a successful solver result and a passing constraint
evaluation. A `FAIL` result should not be treated as an approved formulation.
The terminal output includes solve time and the output workbook path.

## Engine and project layout

The default SLSQP engine uses the EWG3.0 formulation implementation in
`ewg30lite/ewg/`. It assembles waste and GFC oxide contributions, maximizes
waste loading, and checks the resulting glass against the property and
constraint models. Coefficients and related EWG3.0 data are bundled under
`ewg30lite/ewg/data/ewg30/`. The source commit for the vendored formulation
stack is recorded in `VENDORED_SOURCE_COMMIT.txt`.

```text
ewg30lite/
  cli.py          Command-line parser and run orchestration
  batch.py        Multi-waste template, parsing, solving, and output
  io_excel.py     Single-waste template and workbook I/O
  ewg/            Formulation, properties, GFC data, and solver backends
    data/ewg30/   EWG3.0 model coefficients and example data
scripts/          QA and comparison utilities
tests/            Unit and end-to-end tests
```
