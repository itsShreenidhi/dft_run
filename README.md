# MatScope

**An auditable, local-first workspace for materials data, machine-learning screening, and planning DFT follow-up.**

MatScope is an undergraduate research prototype built around a practical question: *which candidates are worth investigating next, and what evidence supports that choice?* It brings materials data, model evaluation, composition screening, and calculation planning into one small dashboard.

> **Research scope:** MatScope helps rank and review candidates. It does not certify engineering properties, create Quantum ESPRESSO inputs, or execute DFT calculations. Mechanical-property predictions require relevant, labeled data with consistent units and conditions.

## Research workflow

![MatScope researcher-in-the-loop workflow](docs/assets/matscope-workflow.svg)

1. **Curate** records from the bundled Materials Project and OQMD snapshots, fetch additional records, or upload a labeled CSV.
2. **Evaluate** composition-based models with formula-grouped holdout and cross-validation; compare errors with a simple training-mean baseline.
3. **Screen** a composition or search the loaded candidate pool against one or more target-property constraints.
4. **Prioritize** a small, diverse candidate batch for possible follow-up calculations using prediction spread and composition novelty.
5. **Validate and learn** by reviewing structures and calculation settings, then adding converged results with their provenance.

![MatScope data and model architecture](docs/assets/matscope-architecture.svg)

## What the dashboard includes

| Area | Current capabilities |
| --- | --- |
| Data | Materials Project and OQMD fetch controls, bundled summary snapshots, labeled CSV upload, source IDs, and provenance summaries |
| ML | Random Forest and Extra Trees comparison, formula-grouped validation, baseline comparison, uncertainty/spread cues, and saved runs |
| Evaluation | R², MAE, median absolute error, RMSE, explained variance, sMAPE, grouped CV, parity and residual plots |
| Screening | Direct composition prediction, reverse search over loaded candidates, application profiles, multi-property constraints, and element filters |
| Research outputs | Run history, CSV exports, DFT shortlist, and JSON request manifests |
| Interface | Simple mode for the main workflow and Researcher mode for diagnostics, provenance, and split controls |

The application profiles (Aerospace, Defense, Formula 1, and Healthcare) organize screening priorities. They do not imply that the bundled data contains valid strength, hardness, stiffness, biocompatibility, or other application-specific labels.

## Start on Windows

### Run from source

1. Install Python 3.10 or newer with the Python launcher (`py`).
2. Double-click `start_matscope.bat`.
3. On first launch, the script creates a project-local `.venv`, installs dependencies there, and opens the dashboard in your browser.

The app binds to `127.0.0.1` and is accessible only from your computer. Keep the terminal window open while using it; closing it stops the local server. The setup does not modify the system Python installation.

To repair the local environment, run `setup_matscope.bat`. To launch manually from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

### Run the packaged app

A prebuilt Windows one-folder package is produced at `release-dist/MatScope/MatScope.exe` after running `build_matscope_exe.bat`. Keep the complete `MatScope` folder together; the executable depends on the bundled `_internal` files. The target computer does not need Python installed.

The packaged app stores datasets, saved runs, and DFT request manifests under `%LOCALAPPDATA%\MatScope`, separate from the program files. The EXE is not code-signed, so Windows may display its standard warning when the folder is downloaded from another computer.

## Materials Project API key

In the dashboard, open **Materials Project key** and paste your key. You can keep it for the current session or save it in Windows Credential Manager. The application does not write the key to the repository. Never place credentials in source files, CSVs, screenshots, or commits.

OQMD can be queried without an API key. Database availability and result counts depend on the upstream services and query limits.

## Use your own labeled data

Upload a CSV with a `formula`, `composition`, or `material_formula` column and one or more numeric target columns. Keep the units and measurement or calculation conditions explicit and consistent. Useful provenance fields include source, material ID, structure or prototype, method, temperature, processing, and test method.

The app cannot learn a mechanical target that is absent from the labels. Materials Project and OQMD descriptors such as density, band gap, formation energy, and energy above hull are not substitutes for yield strength, Young's modulus, hardness, fatigue, toughness, corrosion, or biocompatibility measurements.

See [data/README.md](data/README.md) for the CSV schema, source notes, and data-quality guidance.

## Modeling and scientific limitations

- Features currently describe elemental composition. They do not encode crystal structure, phase, defects, magnetism, processing, heat treatment, microstructure, or test conditions.
- Grouping equivalent normalized formulas prevents duplicate compositions crossing validation folds. It does not prove generalization to unseen elements or alloy families.
- R² depends on target spread and split. Read errors in target units, compare with the baseline, and inspect held-out plots before using rankings.
- Tree-to-tree spread and candidate priority are uncalibrated heuristics, not confidence intervals, DFT wall-time estimates, or guaranteed compute savings.
- The DFT shortlist creates a reviewable request manifest. A researcher still needs to select and inspect structures, choose pseudopotentials and convergence settings, run the DFT code, and validate results.

Read the [research review](docs/RESEARCH_REVIEW.md) for the project assessment and a recommended undergraduate scope.

## Development

Install or refresh runtime dependencies in the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Build the Windows package:

```powershell
build_matscope_exe.bat
```

Run the existing checks:

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py ml_core.py tests\test_ml_core.py matscope_launcher.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Project layout:

```text
app.py                         Streamlit dashboard
ml_core.py                     Composition features and model evaluation
data/                          Bundled database snapshots and data guidance
docs/                          Research review and README illustrations
tests/                         ML core tests
MatScope.spec                  PyInstaller one-folder build definition
start_matscope.bat             Local source launcher
build_matscope_exe.bat          Windows executable build
```

## License

This project is distributed under the [Apache License 2.0](LICENSE).
