# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path.cwd()

def keep_runtime_module(name):
    return not any(part in name for part in (".tests", ".testing", ".hello", ".conftest"))

datas = [
    (str(ROOT / "app.py"), "project"),
    (str(ROOT / "ml_core.py"), "project"),
    (str(ROOT / "data"), "project/data"),
    (str(ROOT / ".streamlit"), "project/.streamlit"),
]
binaries = []
hiddenimports = ["app", "ml_core", "streamlit.web.cli", "mp_api.client"]
# Collect Streamlit's frontend/static assets and runtime-imported modules, but
# omit bundled demos and test suites. Scientific packages use PyInstaller's
# maintained hooks instead of collecting their large test trees.
for package in ("streamlit", "mp_api", "keyring"):
    datas += collect_data_files(package)
    hiddenimports += collect_submodules(package, filter=keep_runtime_module)
for package in ("streamlit", "mp-api", "numpy", "pandas", "scikit-learn", "plotly", "requests", "keyring"):
    try:
        datas += copy_metadata(package)
    except Exception:
        pass

analysis = Analysis(
    [str(ROOT / "matscope_launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "IPython", "notebook", "torch", "tensorflow"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="MatScope",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="MatScope",
)
