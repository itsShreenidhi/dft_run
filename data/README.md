# Property datasets

The dashboard accepts CSVs with a `formula` (or `composition` / `material_formula`) column and one or more numeric property columns. Include units and consistent conditions in column names or metadata. Preserve provenance such as material ID, database, structure/prototype, method, temperature, processing and test method.

The bundled `materials_project_summary.csv` and `oqmd_summary.csv` are the existing public-database snapshots. They are retained as separate source files and are not harmonized. The app excludes numeric database IDs from trainable targets.

Materials Project and OQMD records contain computed descriptors. Density, formation energy, energy above hull and band gap are not experimental strength, Young's modulus, hardness, toughness, fatigue, corrosion or biocompatibility labels. Those properties require appropriate labeled data with units and consistent conditions.

Composition-only features omit phase, structure, defects, magnetic state, processing, microstructure and test conditions. Grouped splits keep normalized equivalent compositions together; they do not establish performance on unseen element systems. Uncertainty and active-learning priority are heuristic signals, not calibrated intervals.

Uploaded private/proprietary CSVs and generated outputs are ignored by Git by default. Commit data only when redistribution rights and provenance are clear. Upload and save operations create new files or append by source ID; avoid treating mismatched database calculations as one target without a documented harmonization step.
