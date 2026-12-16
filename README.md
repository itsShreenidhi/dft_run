# MatScope

A local materials-screening dashboard for an undergraduate DFT/ML project. It helps organize public materials data, compare composition-based ML baselines, screen a finite candidate pool, and prepare a small, reviewable follow-up DFT queue.

MatScope is a research prototype. Its predictions do not certify engineering performance, and it does not currently launch Quantum ESPRESSO calculations.

## Launch as a local app on Windows

1. Install Python 3.10 or newer and enable the Python launcher (`py`).
2. Double-click `start_matscope.bat`.
3. The first launch creates a project-local `.venv`, installs dependencies, and opens the dashboard in your browser. Later launches reuse that environment.
4. The app binds to `127.0.0.1` and is accessible only on your computer. Keep the terminal window open while using it; close it to stop the server.

To refresh or repair the project environment, run `setup_matscope.bat`. To launch manually from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The launcher does not modify the system Python installation. It creates `.venv` inside this project folder.

## Workflow

1. **Load data:** use the bundled MP/OQMD summary snapshots, fetch more records from either source, or upload a labeled CSV. The Materials Project fetch requires an API key.
2. **Train:** select one or more numeric property labels. MatScope excludes database IDs and groups scaled-equivalent formulas by normalized composition before splitting.
3. **Review:** compare Random Forest and Extra Trees using grouped cross-validation, then inspect held-out R², MAE, median absolute error, RMSE, explained variance, sMAPE, and a training-mean baseline. Researcher view adds parity/residual plots, split controls, external validation and exports.
4. **Screen:** predict a composition or reverse-search the loaded candidate pool using one or more trained property constraints. Element filters are available in Researcher view.
5. **Queue DFT follow-up:** rank a small batch using model spread across selected targets and composition novelty. Export or save the queue, check structures/phases, and prepare JSON calculation requests from the DFT shortlist view.
6. **Iterate:** append converged results with consistent units, structures, calculation settings and provenance; retrain and compare against a frozen holdout.

The default **Simple** view hides diagnostics and researcher controls. Choose **Researcher** in the sidebar to see data provenance, the raw dataset preview, model diagnostics, split controls and candidate element filters.

## Materials Project API key

Open **Materials Project key** in the app and paste your key. Choose session-only use or Windows Credential Manager storage. The app never puts the key in the repository. Do not paste API keys into source files, CSVs, screenshots or Git commits.

To rotate dependencies from PowerShell, run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements-mp-api.txt` remains as a compatibility alias; MP API support is included in the main requirements so the fetch UI works after the normal setup.

## Data and scientific limits

- The bundled summary snapshots are small public-database pulls and remain unchanged by this packaging work. Their source IDs and database names are retained. Future user uploads are ignored by Git by default; commit only data you have the right to redistribute.
- MP/OQMD density, formation energy, energy above hull and band gap are not strength, Young's modulus, stiffness, hardness, fatigue or toughness measurements. Those predictions require real, consistently measured or calculated target labels and units.
- The current features use elemental composition only. Crystal structure, polymorph, defects, magnetic state, processing, heat treatment, microstructure, temperature and test method are not encoded.
- Grouped holdout/CV prevents equivalent normalized compositions from crossing folds, but does not prove generalization to new element systems. R² depends on target spread and split; MAE/RMSE are in target units. Percentage metrics may mislead near zero.
- Tree-to-tree spread and DFT queue priority are uncalibrated triage signals, not confidence intervals or guaranteed compute savings. Formula-only novelty does not distinguish structures or orderings.
- The DFT view saves a request manifest; it does not create input files or run QE. Actual calculation needs QE, a selected crystal structure, compatible pseudopotential files and validated convergence settings. Formula-unit atom count is not a wall-time estimate.

See [data/README.md](data/README.md) for dataset guidance and [docs/RESEARCH_REVIEW.md](docs/RESEARCH_REVIEW.md) for the project critique and recommended compute-aware research loop.

## Verify locally

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py ml_core.py tests\test_ml_core.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Git preparation

`.gitignore` excludes virtual environments, secrets, model runs, DFT job requests, backups and user-uploaded CSVs. It permits the two existing source database snapshots. Review `git status` before committing and never commit credentials or data you cannot redistribute. No remote, commit or push is configured by the launcher.
