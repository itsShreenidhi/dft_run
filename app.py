"""Materials screening dashboard: dataset-first ML, with a future DFT seam."""
from __future__ import annotations

import os
import re
import json
from datetime import datetime, timezone
import joblib
import requests
import time
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ml_core import FEATURE_COLUMNS, composition_features, dft_batch_priority, evaluate_target, formula_elements, parse_formula, predict_spread, property_target_columns

APP_DIR = Path(__file__).parent
STATE_DIR = Path(os.environ.get("MATSCOPE_STATE_DIR", APP_DIR))
DATA_DIR = STATE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
if STATE_DIR.resolve() != APP_DIR.resolve():
    for seed_file in (APP_DIR / "data").glob("*.csv"):
        destination = DATA_DIR / seed_file.name
        if not destination.exists():
            shutil.copy2(seed_file, destination)
PROFILES = {
    "Aerospace": {"Yield strength": "max", "Specific strength": "max", "Density": "min", "Elastic modulus": "max", "Operating temperature": "max"},
    "Defense": {"Yield strength": "max", "Hardness": "max", "Fracture toughness": "max", "Density": "min", "Specific strength": "max"},
    "Formula 1": {"Specific strength": "max", "Density": "min", "Elastic modulus": "max", "Fatigue strength": "max", "Thermal conductivity": "max"},
    "Healthcare": {"Elastic modulus": "target", "Yield strength": "max", "Corrosion resistance": "max", "Biocompatibility": "max", "Density": "min"},
}
KEYRING_SERVICE = "MatScope.MaterialsProject"

st.set_page_config(page_title="MatScope | Materials Screening", page_icon="◈", layout="wide")
st.markdown("""
<style>
.stApp{background:#f4f6f9;color:#192a3a;font-family:'DM Sans',Arial,sans-serif}.block-container{padding:1.35rem 2rem 3rem;max-width:1500px}
h1,h2,h3{font-family:Arial,sans-serif!important;letter-spacing:-.035em;color:#15263a}.hero{background:#fff;border:1px solid #e7ebf0;color:#192a3a;padding:23px 28px;border-radius:17px;margin-bottom:18px;box-shadow:0 3px 14px #1a2b3a08}.hero h1{color:#15263a!important;font-size:1.8rem;margin:8px 0 0}.hero p{color:#647587;margin:6px 0 0}.pill{display:inline-block;background:#edf2ff;border:0;border-radius:99px;padding:5px 10px;font-size:11px;font-weight:700;letter-spacing:.045em;color:#4769c1;margin-right:6px}.card{background:white;border:1px solid #e5eaf0;border-radius:14px;padding:18px 19px;margin-bottom:13px;box-shadow:0 3px 13px #1a2b3a08}.muted{color:#657587;font-size:.9rem}.smallcaps{font-size:.7rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#718396}.step{border-radius:11px;background:#eff4f8;padding:13px;color:#234457;font-size:.87rem}
div[data-testid="stMetric"]{background:#fff;border:1px solid #e5eaf0;padding:13px 15px;border-radius:13px;box-shadow:0 3px 13px #1a2b3a08}section[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e5eaf0}section[data-testid="stSidebar"] *{color:#26384b} [data-testid="stSidebar"] [data-testid="stRadio"] label{color:#34485a!important}
</style>
""", unsafe_allow_html=True)

def get_mp_key() -> str | None:
    """Prefer an in-session value, then Windows Credential Manager."""
    key = st.session_state.get("mp_api_key")
    if key:
        return key
    try:
        import keyring
        return keyring.get_password(KEYRING_SERVICE, "default")
    except Exception:
        return None

def features(formula: str) -> dict[str, float]:
    """Composition features; supports parenthesized chemical groups."""
    return composition_features(formula)

FEATURE_COLS = FEATURE_COLUMNS

def _valid_formula(value) -> bool:
    try:
        formula_elements(value)
        return True
    except (TypeError, ValueError):
        return False

@st.cache_data(show_spinner=False)
def load_local():
    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(p).assign(_source=p.name) for p in files], ignore_index=True)

def app():
    with st.sidebar:
        st.markdown("### ◈ MatScope")
        st.caption("Materials discovery workspace")
        page = st.radio("Workspace", ["Screen materials", "DFT shortlist"], label_visibility="collapsed")
        st.divider()
        st.markdown("**Research track**")
        application = st.selectbox("Application", list(PROFILES))
        view_mode=st.radio("View",["Simple","Researcher"],horizontal=True,help="Simple keeps the core path visible. Researcher view adds diagnostics and split controls.")
        st.caption("Targets are suggested for this application. Change them to match the dataset and use case.")
        st.divider()
        st.caption("Dataset-first ML · DFT validation planned")

    st.markdown(f'<div class="hero"><span class="pill">{application.upper()} MATERIALS</span><span class="pill">DATASET-FIRST ML</span><h1>Screen materials with evidence.</h1><p>Explore candidates, compare property predictions, and trace every result to its data and validation.</p></div>', unsafe_allow_html=True)
    raw = load_local()
    uploaded = st.session_state.get("uploaded_df")
    if uploaded is not None:
        raw = pd.concat([raw, uploaded], ignore_index=True)

    if page == "Screen materials":
        st.markdown("**Workflow**　① Data　→　② Train　→　③ Shortlist　→　④ DFT request")
        st.header("1 · Load data and train a model")
        with st.expander("Materials Project key (optional)", expanded=False):
            st.caption("Paste a key for this session or store it in Windows Credential Manager. It is never shown after saving.")
            try:
                import keyring
                saved_key = bool(keyring.get_password(KEYRING_SERVICE, "default"))
            except Exception:
                keyring = None
                saved_key = False
            if saved_key: st.success("Key securely saved in Windows Credential Manager.")
            pasted = st.text_input("MP API key", type="password", key="mp_key_input", placeholder="Paste API key")
            persistence = st.radio("Store key", ["This session only", "Securely in Windows Credential Manager"], horizontal=True)
            ka,kb=st.columns(2)
            with ka:
                if st.button("Use API key", type="primary", disabled=not bool(pasted)):
                    st.session_state.mp_api_key=pasted
                    if persistence.startswith("Securely"):
                        if keyring is None: st.error("Windows Credential Manager is unavailable in this environment.")
                        else:
                            try: keyring.set_password(KEYRING_SERVICE,"default",pasted); st.success("Saved securely in Windows Credential Manager.")
                            except Exception as e: st.error(f"Could not save the key: {e}")
                    else: st.success("Key set for this session.")
            with kb:
                if st.button("Remove saved key", disabled=not saved_key):
                    try: keyring.delete_password(KEYRING_SERVICE,"default"); st.success("Saved key removed.")
                    except Exception as e: st.error(f"Could not remove the key: {e}")
        st.subheader("Add or retrieve data")
        st.caption("Upload a labeled property CSV, or fetch Materials Project descriptors. A larger pull is not automatically better: useful labels and distinct formulas matter.")
        with st.expander("Fetch from an open materials database", expanded=False):
            source=st.selectbox("Database",["Materials Project","OQMD (open REST API)","Both sources"])
            q1,q2=st.columns([2,1])
            with q1: elements=st.text_input("Elements", "Ti,Al", help="Comma-separated symbols, e.g. Ti,Al")
            with q2: limit=st.number_input("Records to fetch",1,20000,1000,step=500,help="Up to 20,000; returned in database pages.")
            if st.button("Fetch records",type="primary"):
                symbols=[e.strip() for e in elements.split(",") if e.strip()]
                if source in ("Materials Project","Both sources") and not get_mp_key(): st.error("Add an MP key in the key expander above first.")
                else:
                    try:
                        records=[]
                        with st.spinner(f"Fetching up to {int(limit):,} records from {source}…"):
                            if source in ("Materials Project","Both sources"):
                                from mp_api.client import MPRester
                                with MPRester(get_mp_key()) as mpr:
                                    chunk_size=250
                                    docs=mpr.materials.summary.search(elements=symbols, fields=["material_id","formula_pretty","density","formation_energy_per_atom","energy_above_hull","band_gap"], num_chunks=int(np.ceil((int(limit)//2 if source=="Both sources" else int(limit))/chunk_size)), chunk_size=chunk_size)
                                records=[{"material_id":str(d.material_id),"formula":d.formula_pretty,"density":d.density,"formation_energy_per_atom":d.formation_energy_per_atom,"energy_above_hull":d.energy_above_hull,"band_gap":d.band_gap,"source":"Materials Project API"} for d in docs[:(int(limit)//2 if source=="Both sources" else int(limit))]]
                                out=DATA_DIR/"materials_project_summary.csv"; key="material_id"
                            if source in ("OQMD (open REST API)","Both sources"):
                                offset=0; page_size=50; oqmd_started=time.monotonic(); oqmd_budget=30
                                while sum(r.get("source")=="OQMD REST API" for r in records)<(int(limit)//2 if source=="Both sources" else int(limit)):
                                    if time.monotonic()-oqmd_started>=oqmd_budget: break
                                    # OQMD documents `composition` for phase-space requests (e.g. Fe-O).
                                    # Use that instead of constructing a custom element_set filter.
                                    params={"fields":"entry_id,name,band_gap,delta_e,stability,spacegroup,prototype","limit":min(page_size,(int(limit)//2 if source=="Both sources" else int(limit))-sum(r.get("source")=="OQMD REST API" for r in records)),"offset":offset,"format":"json","composition":"-".join(symbols)}
                                    response=None
                                    for attempt in range(2):
                                        try:
                                            response=requests.get("http://oqmd.org/oqmdapi/formationenergy",params=params,timeout=(3,7))
                                            if response.status_code in (429,500,502,503,504):
                                                if attempt<1: time.sleep(.5); continue
                                            response.raise_for_status(); break
                                        except requests.RequestException:
                                            if attempt==1: raise
                                            time.sleep(.5)
                                    payload=response.json(); batch=payload.get("data",[])
                                    if not batch: break
                                    records.extend({"material_id":str(d.get("entry_id")),"formula":d.get("name"),"band_gap":d.get("band_gap"),"formation_energy_per_atom":d.get("delta_e"),"energy_above_hull":d.get("stability"),"density":np.nan,"spacegroup":d.get("spacegroup"),"prototype":d.get("prototype"),"source":"OQMD REST API"} for d in batch)
                                    offset+=len(batch)
                                    st.progress(min(len(records)/int(limit),1.0),text=f"OQMD records received: {len(records):,} / {int(limit):,} · 30-second time limit")
                                    if len(batch)<page_size: break
                                out=DATA_DIR/"oqmd_summary.csv"; key="material_id"
                        if records:
                            # Keep independent source files so unlike IDs and property conventions are not conflated.
                            grouped={"materials_project_summary.csv":[r for r in records if r.get("source")=="Materials Project API"],"oqmd_summary.csv":[r for r in records if r.get("source")=="OQMD REST API"]}
                            saved=0
                            for filename, batch in grouped.items():
                                if not batch: continue
                                dest=DATA_DIR/filename; new=pd.DataFrame(batch)
                                if dest.exists(): new=pd.concat([pd.read_csv(dest),new],ignore_index=True).drop_duplicates(subset=["material_id"],keep="last")
                                new.to_csv(dest,index=False); saved+=len(batch)
                            load_local.clear()
                            st.success(f"Fetched {saved:,} records across selected source(s); saved without replacing prior entries.")
                            if source=="Both sources": st.caption("Each database query uses the requested element set as a phase space; the sources remain separate with distinct provenance.")
                        else: st.warning("No records found for those elements.")
                    except requests.Timeout:
                        st.warning(f"{source} did not respond within the 10-second read timeout. The request was stopped; try again later or use another source.")
                    except requests.HTTPError as e:
                        status=e.response.status_code if e.response is not None else "HTTP error"
                        if status in (500,502,503,504): st.error(f"{source} is temporarily unavailable (server returned {status}) after retries. The request uses OQMD's documented composition query. Try again later or select Materials Project / upload a dataset.")
                        else: st.error(f"{source} rejected the request ({status}). Check the requested elements and API response.")
                    except Exception as e: st.error(f"{source} query failed: {e}")
        up = st.file_uploader("Upload labeled property CSV", type=["csv"], help="Needs a formula/composition column and numeric property columns.")
        if up:
            try:
                st.session_state.uploaded_df = pd.read_csv(up)
                st.session_state.uploaded_df["_source"] = up.name
                st.session_state.uploaded_filename = Path(up.name).stem
                st.success(f"Loaded {len(st.session_state.uploaded_df):,} rows from {up.name} for this session.")
                raw = st.session_state.uploaded_df
            except Exception as e: st.error(f"Could not read CSV: {e}")
        if st.session_state.get("uploaded_df") is not None:
            if st.button("Save uploaded dataset to project data folder"):
                base=re.sub(r"[^A-Za-z0-9_-]+","_",st.session_state.get("uploaded_filename","uploaded_dataset"))[:60] or "uploaded_dataset"
                out=DATA_DIR/f"{base}.csv"; idx=2
                while out.exists(): out=DATA_DIR/f"{base}_{idx}.csv"; idx+=1
                st.session_state.uploaded_df.to_csv(out,index=False)
                load_local.clear(); st.success(f"Saved as data/{out.name}; existing files were left unchanged.")
        if not raw.empty:
            unique_count=raw[next((c for c in raw.columns if c.lower() in ("formula","composition","material_formula")),raw.columns[0])].nunique()
            x1,x2=st.columns(2); x1.metric("Records",f"{len(raw):,}"); x2.metric("Distinct formulas",f"{unique_count:,}")
            if view_mode=="Researcher":
                with st.expander("Data quality and provenance"):
                    formula_field=next((c for c in raw.columns if c.lower() in ("formula","composition","material_formula")),None)
                    st.write(f"Duplicate rows: {int(raw.duplicated().sum()):,} · Missing cells: {int(raw.isna().sum().sum()):,}")
                    if formula_field:
                        st.write(f"Missing formulas: {int(raw[formula_field].isna().sum()):,} · Distinct formulas: {raw[formula_field].nunique():,}")
                    if "_source" in raw: st.dataframe(raw["_source"].value_counts().rename_axis("Source").reset_index(name="Rows"),hide_index=True,width="stretch")
                    elif "source" in raw: st.dataframe(raw["source"].value_counts().rename_axis("Source").reset_index(name="Rows"),hide_index=True,width="stretch")
                    st.caption("Check that target units and test/calculation conditions match before combining sources. The app does not automatically harmonize them.")
        st.caption("MP records provide calculated structure/properties; training application targets like strength still needs labeled measurements.")
        st.subheader("2 · Train and evaluate")
        if not raw.empty:
            if view_mode=="Researcher":
                st.subheader("Dataset preview")
                st.dataframe(raw.head(12), width="stretch", hide_index=True)
            targets = property_target_columns(raw)
            if targets:
                profile=PROFILES[application]
                ranked_targets=[c for name in profile for c in targets if name.lower() in c.lower()]
                ordered_targets=list(dict.fromkeys(ranked_targets + targets))
                target = st.multiselect("Properties to model", ordered_targets, default=ordered_targets[:1], help=f"Suggested priorities for {application}: " + ", ".join(profile))
                test_size=0.2; seed=42
                if view_mode=="Researcher":
                    c1,c2,c3=st.columns([1,1,2])
                    with c1: test_size=st.slider("Held-out test fraction",0.15,0.4,0.2,0.05)
                    with c2: seed=st.number_input("Split seed",0,10000,42)
                    with c3: st.markdown('<div class="step">Grouped split keeps duplicate formulas out of both train and test. Use distinct, labeled records for credible estimates.</div>',unsafe_allow_html=True)
                else: st.caption("Default evaluation: 20% formula-grouped holdout; grouped cross-validation compares the models.")
                if st.button("Train & evaluate selected properties", type="primary", width="stretch", disabled=not target):
                    fcol=next((c for c in raw.columns if c.lower() in ("formula","composition","material_formula")),None)
                    if not fcol: st.error("Dataset needs a formula/composition column.")
                    else:
                        models=st.session_state.get("model_bundles", {})
                        for prop in target:
                            try:
                                result=evaluate_target(raw, fcol, prop, float(test_size), int(seed))
                                m=result["metrics"]
                                models[prop]={**result,"r2":m["r2"],"mae":m["mae"],"rmse":m["rmse"],"mape":m["mape_percent"],"baseline_mae":m["baseline_mae"],"cv_mae":[v["cv_mae_mean"] for v in m["model_comparison"].values()],"uncertainty":result["spread"],"test_formulas":result["formulas"],"n_train":m["train_rows"],"n_test":m["test_rows"],"data_source":"loaded datasets","application":application,"objective":profile.get(prop,"custom"),"trained_at":datetime.now(timezone.utc).isoformat(),"unit":"dataset units","external_validation":None}
                            except Exception as e: st.error(f"{prop}: {e}")
                        st.session_state.model_bundles=models
                        if models:
                            st.session_state.model_bundle=models.get(target[0], next(iter(models.values())))
                            st.success("Selected property models trained. Metrics use formula-grouped validation; none of these scores guarantee performance on new chemistries.")
            else: st.info("No numeric property target found yet. Import a labeled dataset with property values to train models.")
        else:
            st.info("No labeled dataset loaded. Upload a CSV to build the first model. See `data/README.md` for the expected format and free-data sources.")
        bundle=st.session_state.get("model_bundle")
        if bundle:
            st.subheader(f"Evaluation · {bundle['target']}")
            a,b,c,d=st.columns(4); a.metric("R²",f"{bundle['r2']:.3f}"); b.metric("MAE",f"{bundle['mae']:.3g}"); c.metric("RMSE",f"{bundle['rmse']:.3g}"); d.metric("Baseline MAE",f"{bundle['baseline_mae']:.3g}")
            if bundle["baseline_mae"]>0:
                relative=(bundle["baseline_mae"]-bundle["mae"])/bundle["baseline_mae"]*100
                if relative>0: st.caption(f"Held-out MAE is {relative:.1f}% lower than a training-mean baseline. Check the held-out R² and errors in dataset units before using this model to choose DFT work.")
                else: st.warning(f"The model did not beat the training-mean baseline on held-out MAE ({relative:.1f}% change). Do not use its ranking to select engineering candidates yet.")
            if bundle["r2"]<0: st.warning("Negative held-out R² means this model predicts the held-out set worse than predicting its mean. Collect more consistent labels or improve the features before relying on its candidate ranking.")
            if view_mode=="Researcher":
                metrics=bundle.get("metrics",{})
                if metrics:
                    st.caption(f"Median AE {metrics.get('median_absolute_error',float('nan')):.4g} · Explained variance {metrics.get('explained_variance',float('nan')):.3f} · sMAPE {metrics.get('smape_percent',float('nan')):.2f}% · baseline RMSE {metrics.get('baseline_rmse',float('nan')):.4g}")
                    st.dataframe(pd.DataFrame([{"Model":k,"Grouped CV MAE":v["cv_mae_mean"],"CV SD":v["cv_mae_sd"]} for k,v in metrics.get("model_comparison",{}).items()]),hide_index=True,width="stretch")
                if bundle["cv_mae"]: st.caption(f"Model: {metrics.get('selected_model','Random forest')} · CV MAE average across comparison: {np.mean(bundle['cv_mae']):.4g}")
                st.caption(f"Held out {bundle['n_test']} rows · trained on {bundle['n_train']} rows · formula-grouped split. Percentage errors may mislead near zero; compare against dataset units and baseline.")
                parity=pd.DataFrame({"Measured / reference":bundle["actual"],"Predicted":bundle["predicted"],"Formula":bundle["test_formulas"],"Tree spread":bundle["uncertainty"]})
                g1,g2=st.columns(2)
                with g1:
                    fig=px.scatter(parity,x="Measured / reference",y="Predicted",hover_name="Formula",title="Held-out parity plot")
                    lo=min(parity["Measured / reference"].min(),parity["Predicted"].min()); hi=max(parity["Measured / reference"].max(),parity["Predicted"].max())
                    fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line={"dash":"dash","color":"#d17b42"}); fig.update_layout(margin=dict(l=8,r=8,t=45,b=8),height=340); st.plotly_chart(fig,width="stretch")
                with g2:
                    resid=np.array(bundle["predicted"])-np.array(bundle["actual"])
                    fig=px.histogram(x=resid,title="Held-out prediction errors",labels={"x":"Predicted − reference"}); fig.update_layout(margin=dict(l=8,r=8,t=45,b=8),height=340); st.plotly_chart(fig,width="stretch")
                st.info("Treat this as a screening baseline. Structure, processing, temperature, and test conditions also affect measured properties.")
                st.caption("Tree-to-tree spread is a rough uncertainty signal, not a calibrated prediction interval.")
                if bundle["cv_mae"]:
                    st.write("Grouped CV MAE by fold:", ", ".join(f"{v:.3g}" for v in bundle["cv_mae"]))
                with st.expander("Independent validation dataset"):
                    ext=st.file_uploader("Upload separate validation CSV",type=["csv"],key="external_validation_csv",help="Same formula and target columns; keep this dataset independent from training.")
                    if ext and st.button("Evaluate independent data"):
                        try:
                            val=pd.read_csv(ext); vf=next(c for c in val.columns if c.lower() in ("formula","composition","material_formula")); ve=val.dropna(subset=[bundle["target"]]).copy()
                            Xv=pd.DataFrame([features(f) for f in ve[vf]])[FEATURE_COLS]; yv=ve[bundle["target"]].astype(float).to_numpy(); pv=bundle["model"].predict(Xv)
                            ext_result={"rows":len(ve),"mae":float(mean_absolute_error(yv,pv)),"rmse":float(np.sqrt(mean_squared_error(yv,pv))),"r2":float(r2_score(yv,pv)) if len(yv)>1 else float("nan")}
                            bundle["external_validation"]=ext_result; st.session_state.model_bundle=bundle
                        except Exception as e: st.error(f"Independent validation failed: {e}")
                    if bundle.get("external_validation"):
                        er=bundle["external_validation"]; st.write(f"Independent set · {er['rows']} rows · MAE {er['mae']:.4g} · RMSE {er['rmse']:.4g} · R² {er['r2']:.3f}")
                st.download_button("Export evaluation report",pd.DataFrame([{"application":bundle["application"],"target":bundle["target"],"objective":bundle["objective"],"n_train":bundle["n_train"],"n_test":bundle["n_test"],"heldout_MAE":bundle["mae"],"baseline_MAE":bundle["baseline_mae"],"heldout_RMSE":bundle["rmse"],"heldout_R2":bundle["r2"],"grouped_CV_MAE_mean":float(np.mean(bundle["cv_mae"])) if bundle["cv_mae"] else None,"trained_at":bundle["trained_at"]}]).to_csv(index=False),file_name="matscope_evaluation.csv",mime="text/csv")
                if st.button("Save model and run to project"):
                    models_dir=STATE_DIR/"runs"; models_dir.mkdir(exist_ok=True)
                    stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
                    run_path=models_dir/f"{stamp}_{re.sub(r'[^A-Za-z0-9_-]+','_',bundle['target'])}.joblib"
                    joblib.dump(bundle,run_path)
                    manifest={k:v for k,v in bundle.items() if k not in ("model","actual","predicted","uncertainty")}
                    (run_path.with_suffix(".json")).write_text(json.dumps(manifest,indent=2,allow_nan=True),encoding="utf-8")
                    st.success(f"Saved model and metrics to runs/{run_path.name}")
            else: st.caption("Open Researcher view for parity/residual plots, cross-validation details, external validation and exports.")

    if page == "DFT shortlist":
        st.header("DFT shortlist and validation")
        st.markdown("Use a small, diverse follow-up batch to test the ML model and add informative labels. Queue ranking favors model disagreement and chemistry-space novelty; it does not rank the most promising performance candidates.")
        queue=st.session_state.get("dft_queue",pd.DataFrame())
        if not queue.empty:
            st.subheader(f"Queued candidates · {len(queue)}")
            st.dataframe(queue,width="stretch",hide_index=True)
            st.download_button("Download DFT shortlist",queue.to_csv(index=False),"dft_shortlist.csv","text/csv")
            if st.button("Save shortlist to project"):
                runs=STATE_DIR/"runs"; runs.mkdir(exist_ok=True)
                queue.to_csv(runs/f"dft_shortlist_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",index=False)
                st.success("Shortlist saved under runs/.")
        else:
            st.info("No candidates queued yet. Screen candidates, then add a small batch for follow-up DFT.")
        st.divider()
        st.markdown("A formula-only queue is a triage aid. Before calculating, confirm the crystal structure, phase, magnetic state, and whether the composition is a realizable ordered or disordered model.")
        with st.expander("A compute-aware DFT sequence"):
            st.markdown("1. Relax structures and screen energies for a small candidate batch.\n2. Check phase stability and compare against relevant competing phases.\n3. Spend elastic-constant runs only on a few structurally plausible finalists.\n4. Reserve defects, larger supercells, phonons or finite-temperature work for a specific research question.\n5. Feed converged results back as labeled data, then retrain and compare on a frozen holdout.")
            st.caption("This sequence helps allocate calculations. It does not replace convergence tests or establish that a predicted alloy is synthesizable.")
        left,right=st.columns([1,1])
        with left:
            with st.container(border=True):
                st.subheader("Calculation request")
                queue_formulas=queue["formula"].astype(str).tolist() if not queue.empty and "formula" in queue else []
                selected_formula=st.selectbox("Queued candidate (optional)",["Enter manually",*queue_formulas])
                default_formula=selected_formula if selected_formula!="Enter manually" else "TiAl"
                formula=st.text_input("Candidate formula", default_formula,key=f"dft_formula_{selected_formula}")
                xc=st.selectbox("Exchange–correlation functional",["PBE","PBEsol"])
                pseudo=st.selectbox("Pseudopotential family",["SSSP (recommended)","PseudoDojo"])
                stage=st.select_slider("Calculation stage",["Structure relaxation","SCF energy","Elastic constants"],value="Structure relaxation",key="dft_stage")
                compute_profile=st.select_slider("Compute profile",["Laptop · small cells","Research workstation","HPC cluster"],value="Laptop · small cells",key="dft_profile")
                try:
                    n_fu=sum(parse_formula(formula).values())
                    st.caption(f"Formula-unit size: {n_fu:g} atoms. Actual cell size and compute time depend on the selected structure, symmetry, k-mesh, cutoffs, and hardware; this is not a wall-time estimate.")
                except ValueError:
                    st.warning("Enter a supported chemical formula before preparing a request.")
                qe_path=shutil.which("pw.x") or shutil.which("pw")
                st.caption(f"Quantum ESPRESSO executable: {qe_path or 'not found on PATH'}")
                if st.button("Prepare DFT request",type="primary",width="stretch",disabled=not _valid_formula(formula)):
                    jobs=STATE_DIR/"dft_jobs"; jobs.mkdir(exist_ok=True)
                    queued_row=queue[queue["formula"].astype(str)==formula].head(1).to_dict("records") if not queue.empty and "formula" in queue else []
                    request={"formula":formula,"xc":xc,"pseudopotential_family":pseudo,"stage":stage,"compute_profile":compute_profile,"queue_metadata":queued_row[0] if queued_row else None,"created_at":datetime.now(timezone.utc).isoformat(),"status":"prepared; execution requires a crystal structure, compatible pseudopotentials, and Quantum ESPRESSO"}
                    out=jobs/f"request_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    out.write_text(json.dumps(request,indent=2),encoding="utf-8")
                    st.success(f"Request saved to dft_jobs/{out.name}. No calculation was run.")
        with right:
            st.subheader("Integration checklist")
            for t in ["Structure and phase selection from known crystal data","Functional-matched pseudopotentials","Converged plane-wave and charge-density cutoffs","k-mesh, smearing, and stress convergence","Input/output provenance linked to ML candidate","DFT result used for validation and future model updates"]:
                st.markdown(f"☐ {t}")
            st.warning("This button records a request only. Actual DFT execution is unavailable until QE is installed, a crystal structure and compatible pseudopotentials are provided, and convergence settings are defined. No compute-hour savings are claimed from this heuristic.")
        return

        st.subheader("3 · Screen or reverse-search")
    bundles=st.session_state.get("model_bundles",{})
    if bundles:
        chosen=st.selectbox("Model property",list(bundles),key="screen_model_property")
        bundle=bundles[chosen]
    else: bundle=st.session_state.get("model_bundle")
    if raw is not None and not raw.empty:
        fcol_ui=next((c for c in raw.columns if c.lower() in ("formula","composition","material_formula")),None)
        chosen_elements=[]
        if fcol_ui and view_mode=="Researcher":
            all_elements=sorted(set().union(*(formula_elements(f) for f in raw[fcol_ui].dropna().astype(str) if _valid_formula(f))))
            with st.expander("Narrow the candidate pool by elements",expanded=False):
                st.caption("Choose one or more elements; candidates containing every selected element are retained.")
                chosen_elements=st.multiselect("Elements to include",all_elements,key="candidate_elements")
    mode=st.radio("What do you want to do?",["Find compositions for a property","Predict properties for a composition"],horizontal=True)
    if mode.startswith("Predict"):
        c1,c2=st.columns([1,1])
        with c1: formula=st.text_input("Composition formula", "TiAl", key="screen_formula", help="Examples: TiAl, Ti3Al, Al2O3")
        with c2:
            if bundle: st.caption(f"Trained property: {bundle['target']} · {bundle['application']} profile · held-out MAE {bundle['mae']:.3g}")
            else: st.info("Train a model above first. Select the property and application context there.")
        if st.button("Predict composition",type="primary",disabled=not bool(bundle)):
            try:
                xx=pd.DataFrame([features(formula)])[FEATURE_COLS]; value=float(bundle["model"].predict(xx)[0]); rf=bundle["model"][-1]; tx=bundle["model"][:-1].transform(xx)
                spread=float(np.std([tree.predict(tx)[0] for tree in rf.estimators_]))
                st.session_state.last_prediction={"formula":formula,"target":bundle["target"],"value":value,"spread":spread,"metrics":bundle}
            except Exception as e: st.error(f"Prediction unavailable: {e}")
    else:
        if (bundles or bundle) and not raw.empty:
            fcol=next((c for c in raw.columns if c.lower() in ("formula","composition","material_formula")),None)
            if fcol:
                active_bundles=bundles or {bundle["target"]:bundle}
                properties=st.multiselect("Properties and constraints",list(active_bundles),default=[bundle["target"]] if bundle and bundle["target"] in active_bundles else [],help="Train labeled target models first. Common mechanical targets include Young’s modulus, yield/tensile strength and hardness, if your imported data contains them with units.")
                st.caption("Mechanics predictions require actual labeled mechanical-property data; MP/OQMD energy and stability fields are not strength, modulus or hardness labels.")
                constraints={}
                for prop in properties:
                    prop_bundle=active_bundles[prop]
                    lower_prop=prop.lower()
                    objective=next((v for profile in PROFILES.values() for name,v in profile.items() if name.lower() in lower_prop),"max")
                    cols=st.columns([1.3,1,1,1])
                    cols[0].markdown(f"**{prop}** · dataset units")
                    mode_options=["Near this value"] if objective=="target" else ["At least this value","At most this value"]
                    default_mode=1 if objective=="min" and len(mode_options)>1 else 0
                    goal=cols[1].selectbox("Goal",mode_options,index=default_mode,key=f"goal_{prop}")
                    required=cols[2].number_input("Required value",key=f"required_{prop}")
                    tolerance=cols[3].number_input("Tolerance / buffer",min_value=0.0,value=float(max(prop_bundle.get("mae",0),0)),key=f"tolerance_{prop}")
                    constraints[prop]=(goal,required,tolerance)
                if st.button("Search candidate compositions",type="primary"):
                    try:
                        provenance_cols=[c for c in ("material_id","source","_source","spacegroup","prototype") if c in raw.columns]
                        candidates=raw[[fcol,*provenance_cols]].dropna(subset=[fcol]).drop_duplicates(subset=[fcol]).copy()
                        if chosen_elements:
                            candidates=candidates[candidates[fcol].astype(str).map(lambda f: _valid_formula(f) and set(chosen_elements).issubset(formula_elements(f)))]
                        candidates=candidates[candidates[fcol].astype(str).map(_valid_formula)].copy()
                        if candidates.empty: st.warning("No valid formula candidates remain after element filtering."); st.stop()
                        feature_frame=pd.DataFrame([features(f) for f in candidates[fcol]])[FEATURE_COLS]
                        if not constraints: st.warning("Select at least one trained property constraint."); st.stop()
                        for prop,(goal,required,tolerance) in constraints.items():
                            prop_bundle=active_bundles[prop]
                            values,spreads=predict_spread(prop_bundle["model"],feature_frame)
                            col="Predicted "+prop; spread_col="Tree spread · "+prop
                            candidates[col]=values; candidates[spread_col]=spreads
                            if goal=="Near this value": candidates=candidates[np.abs(candidates[col]-required)<=tolerance]
                            elif goal=="At least this value": candidates=candidates[candidates[col]-np.nan_to_num(candidates[spread_col],nan=0)>=required-tolerance]
                            else: candidates=candidates[candidates[col]+np.nan_to_num(candidates[spread_col],nan=0)<=required+tolerance]
                        if not candidates.empty:
                            score_cols=["Predicted "+p for p in constraints]
                            candidates["Screening score"]=candidates[score_cols].rank(pct=True).mean(axis=1)
                            candidates=candidates.sort_values("Screening score",ascending=False)
                        candidates.insert(0,"Rank",range(1,len(candidates)+1)); st.session_state.reverse_results=candidates
                    except Exception as e: st.error(f"Reverse search failed: {e}")
                found=st.session_state.get("reverse_results")
                if found is not None:
                    if found.empty: st.warning("No candidates in the currently loaded datasets meet all selected constraints. Fetch/import a broader candidate pool or relax a target/tolerance.")
                    else:
                        st.success(f"Found {len(found):,} candidates in the currently loaded dataset pool.")
                        st.dataframe(found.head(50).rename(columns={fcol:"Formula"}),width="stretch",hide_index=True)
                        st.download_button("Export reverse-search results",found.to_csv(index=False),file_name="matscope_reverse_search.csv",mime="text/csv")
                        max_batch=min(50,len(found))
                        batch_size=st.slider("DFT follow-up batch size",1,max_batch,min(10,max_batch),help="A small diverse batch is usually more informative than submitting every candidate.")
                        if st.button("Queue informative candidates for DFT",type="primary"):
                            ranks=[]
                            for prop in constraints:
                                prop_bundle=active_bundles[prop]
                                rank=dft_batch_priority(found[fcol],prop_bundle.get("train_formulas",[]),prop_bundle["model"])
                                rank[f"spread_rank_{prop}"]=rank["tree_spread"].rank(pct=True)
                                ranks.append(rank)
                            combined=ranks[0][["formula","predicted","tree_spread","composition_novelty"]].copy()
                            combined["mean_model_spread_rank"]=pd.concat([r.set_index("formula")[f"spread_rank_{prop}"] for prop,r in zip(constraints,ranks)],axis=1).mean(axis=1).reindex(combined["formula"]).to_numpy()
                            combined["priority"]=(combined["mean_model_spread_rank"]+combined["composition_novelty"].rank(pct=True))/2
                            ranked=combined.sort_values("priority",ascending=False)
                            selected=ranked.head(batch_size).rename(columns={"predicted":"Acquisition-model prediction","tree_spread":"Model spread (uncalibrated)","composition_novelty":"Composition novelty","priority":"DFT batch priority","mean_model_spread_rank":"Mean uncertainty rank across selected properties"})
                            screen_meta=found.rename(columns={fcol:"formula"}).drop_duplicates(subset=["formula"])
                            selected=selected.merge(screen_meta,on="formula",how="left",suffixes=("","_screen"))
                            selected["Priority basis"]="Higher mean model spread across selected targets + greater composition novelty"
                            existing=st.session_state.get("dft_queue",pd.DataFrame())
                            st.session_state.dft_queue=pd.concat([existing,selected],ignore_index=True).drop_duplicates(subset=["formula"],keep="last")
                            st.success(f"Queued {len(selected):,} candidate(s). Review structures and phases before calculating.")
                        st.caption("This searches formulas already in your loaded dataset pool; it does not invent or guarantee new stable compounds. Tree spread is a rough uncertainty signal.")
            else: st.info("Loaded data needs a formula/composition column to search candidate compositions.")
        else: st.info("Train a model and load a candidate pool first. Reverse search ranks only compositions present in your data.")
    pred=st.session_state.get("last_prediction")
    if pred:
        st.subheader("Prediction result")
        x,y,z,w=st.columns(4); x.metric(pred["target"],f"{pred['value']:.4g}",help="Units follow the training dataset"); y.metric("Tree spread",f"±{pred['spread']:.3g}",help="Rough, uncalibrated model spread"); z.metric("Held-out R²",f"{pred['metrics']['r2']:.3f}"); w.metric("Held-out MAE",f"{pred['metrics']['mae']:.4g}")
        st.caption(f"Candidate: {pred['formula']} · Model: random forest · Source: {pred['metrics']['data_source']} · Composition-only baseline · No DFT validation yet")
        st.warning("Screening estimate only. This model does not account for crystal structure, processing, microstructure, or application test conditions.")
    with st.expander("Application target guide"):
        st.markdown("| Application | Typical screening properties |\n|---|---|\n| Aerospace | Specific strength, modulus, density, oxidation/temperature capability |\n| Defense | Strength, hardness, toughness, density, temperature capability |\n| Formula 1 | Specific strength, stiffness, fatigue, thermal conductivity, density |\n| Healthcare | Biocompatibility, corrosion, modulus, fatigue, sterilization compatibility |")
        st.caption("These are screening considerations, not certification criteria. Actual limits depend on component, environment, standards, and test method.")

if __name__ == "__main__":
    app()




