"""Small, auditable composition baseline utilities for MatScope."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error, median_absolute_error,
                             r2_score, explained_variance_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline

ELEMENTS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
ATOMIC_NUMBER = {e: i + 1 for i, e in enumerate(ELEMENTS)}
FEATURE_COLUMNS = [*(f"frac_{e}" for e in ELEMENTS), "mean_atomic_number", "max_atomic_number", "element_count"]

def property_target_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric labels while excluding identifiers and composition features."""
    targets=[]
    for col in df.select_dtypes(include=np.number).columns:
        name=str(col).strip().lower()
        compact=re.sub(r"[^a-z0-9]+","_",name).strip("_")
        if compact in {"id","material_id","entry_id","mp_id","oqmd_id","index","row_number","mean_atomic_number","max_atomic_number","element_count","spacegroup","space_group"}:
            continue
        if compact.endswith("_id") or compact.startswith("id_"):
            continue
        if compact.startswith("frac_"):
            continue
        targets.append(col)
    return targets

TOKEN = re.compile(r"([A-Z][a-z]?|\(|\)|(?:\d+(?:\.\d*)?|\.\d+))")

def parse_formula(formula: str) -> dict[str, float]:
    """Parse elemental formulae, including nested parentheses and fractional amounts."""
    text = re.sub(r"\s+", "", str(formula))
    tokens = TOKEN.findall(text)
    if not text or "".join(tokens) != text:
        raise ValueError(f"Invalid or unsupported formula: {formula!r}")
    pos = 0
    def group(nested: bool = False) -> dict[str, float]:
        nonlocal pos
        result: dict[str, float] = {}
        consumed = False
        while pos < len(tokens):
            tok = tokens[pos]
            if tok == ")":
                if not nested: raise ValueError(f"Unmatched ')' in {formula!r}")
                break
            if tok == "(":
                pos += 1
                sub = group(True)
                if pos >= len(tokens) or tokens[pos] != ")": raise ValueError(f"Unclosed group in {formula!r}")
                pos += 1
                mult = 1.0
                if pos < len(tokens) and re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", tokens[pos]):
                    mult = float(tokens[pos]); pos += 1
                for el, amount in sub.items(): result[el] = result.get(el, 0.0) + amount * mult
                consumed = True
            elif re.fullmatch(r"[A-Z][a-z]?", tok):
                el = tok; pos += 1
                if el not in ATOMIC_NUMBER: raise ValueError(f"Unknown element {el!r} in {formula!r}")
                amount = 1.0
                if pos < len(tokens) and re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", tokens[pos]):
                    amount = float(tokens[pos]); pos += 1
                if amount <= 0: raise ValueError("Stoichiometric amounts must be positive")
                result[el] = result.get(el, 0.0) + amount; consumed = True
            else:
                raise ValueError(f"Unexpected token {tok!r} in {formula!r}")
        if not consumed: raise ValueError(f"Empty formula group in {formula!r}")
        return result
    amounts = group()
    if pos != len(tokens): raise ValueError(f"Unexpected closing group in {formula!r}")
    return amounts

def composition_features(formula: str) -> dict[str, float]:
    amounts = parse_formula(formula)
    total = sum(amounts.values())
    out = {f"frac_{e}": amounts.get(e, 0.0) / total for e in ELEMENTS}
    out["mean_atomic_number"] = sum(ATOMIC_NUMBER[e] * n for e, n in amounts.items()) / total
    out["max_atomic_number"] = max(ATOMIC_NUMBER[e] for e in amounts)
    out["element_count"] = len(amounts)
    return out

def formula_elements(formula: str) -> set[str]:
    return set(parse_formula(formula))

def composition_signature(formula: str, precision: int = 6) -> str:
    """Canonical normalized composition key, independent of formula scaling/order."""
    amounts=parse_formula(formula)
    total=sum(amounts.values())
    return "|".join(f"{el}:{amounts[el]/total:.{precision}f}" for el in sorted(amounts))

def _is_valid_formula(formula: str) -> bool:
    try:
        parse_formula(formula)
        return True
    except (TypeError, ValueError):
        return False

def predict_spread(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    estimator = pipeline[-1]
    Xt = pipeline[:-1].transform(X)
    trees = getattr(estimator, "estimators_", None)
    if trees is None:
        pred = pipeline.predict(X)
        return pred, np.full(len(pred), np.nan)
    tree_pred = np.asarray([tree.predict(Xt) for tree in trees])
    return tree_pred.mean(axis=0), tree_pred.std(axis=0, ddof=1)

def dft_batch_priority(candidate_formulas, training_formulas, pipeline) -> pd.DataFrame:
    """Rank a small follow-up DFT batch by model disagreement and composition novelty.

    The score prioritizes information gain, not predicted property quality. It is
    a heuristic for choosing the next calculations, not calibrated uncertainty.
    """
    formulas = pd.Series(candidate_formulas, dtype="string").dropna().drop_duplicates().astype(str)
    train = pd.Series(training_formulas, dtype="string").dropna().drop_duplicates().astype(str)
    if formulas.empty:
        return pd.DataFrame(columns=["formula", "predicted", "tree_spread", "composition_novelty", "priority"])
    X_all = pd.DataFrame([composition_features(f) for f in formulas])[FEATURE_COLUMNS]
    prediction_all, spread_all = predict_spread(pipeline, X_all)
    # Bound novelty calculations for large fetched pools. Keep the most
    # uncertain candidates plus a deterministic chemistry-wide sample.
    if len(formulas) > 1000:
        uncertain_idx=np.argsort(np.nan_to_num(spread_all,nan=-np.inf))[-500:]
        diverse_idx=np.linspace(0,len(formulas)-1,500,dtype=int)
        keep=np.unique(np.concatenate([uncertain_idx,diverse_idx]))
        X=X_all.iloc[keep].reset_index(drop=True)
        formulas=formulas.iloc[keep].reset_index(drop=True)
        prediction=prediction_all[keep]; spread=spread_all[keep]
    else:
        X=X_all; prediction=prediction_all; spread=spread_all
    if train.empty:
        novelty = np.ones(len(formulas))
    else:
        Xt = pd.DataFrame([composition_features(f) for f in train])[FEATURE_COLUMNS]
        if len(Xt)>256: Xt=Xt.iloc[np.linspace(0,len(Xt)-1,256,dtype=int)]
        # L1 distance between elemental-fraction vectors is in [0, 2].
        novelty = np.asarray([np.min(np.abs(Xt.iloc[:, :len(ELEMENTS)].to_numpy() - row[:len(ELEMENTS)].to_numpy()).sum(axis=1))/2 for _, row in X.iterrows()])
    uncertainty = np.nan_to_num(spread, nan=0.0, posinf=0.0, neginf=0.0)
    u_rank = pd.Series(uncertainty).rank(pct=True).to_numpy()
    n_rank = pd.Series(novelty).rank(pct=True).to_numpy()
    return pd.DataFrame({"formula": formulas.to_numpy(), "predicted": prediction,
                         "tree_spread": spread, "composition_novelty": novelty,
                         "priority": (u_rank+n_rank)/2}).sort_values("priority", ascending=False).reset_index(drop=True)

def evaluate_target(df: pd.DataFrame, formula_col: str, target: str,
                    test_fraction: float = 0.2, seed: int = 42) -> dict[str, Any]:
    """Compare simple regressors with group-aware CV and a held-out formula split."""
    clean = df.dropna(subset=[formula_col, target]).copy()
    clean[target] = pd.to_numeric(clean[target], errors="coerce")
    clean = clean.dropna(subset=[target])
    valid=clean[formula_col].astype(str).map(lambda f: _is_valid_formula(f))
    clean=clean.loc[valid].copy()
    groups = np.asarray([composition_signature(f) for f in clean[formula_col].astype(str)])
    uniq = np.unique(groups)
    if len(uniq) < 8: raise ValueError("Need at least 8 distinct formulas for grouped train/test evaluation")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    tr_idx, te_idx = next(splitter.split(clean, groups=groups))
    train, test = clean.iloc[tr_idx], clean.iloc[te_idx]
    Xtr = pd.DataFrame([composition_features(f) for f in train[formula_col]])[FEATURE_COLUMNS]
    Xte = pd.DataFrame([composition_features(f) for f in test[formula_col]])[FEATURE_COLUMNS]
    ytr, yte = train[target].to_numpy(float), test[target].to_numpy(float)
    candidates = {
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.8, random_state=seed, n_jobs=-1),
        "Extra trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.8, random_state=seed, n_jobs=-1),
    }
    nfold = min(5, len(np.unique(groups[tr_idx])))
    if nfold < 2: raise ValueError("Not enough distinct training formulas for grouped cross-validation")
    cv = GroupKFold(n_splits=nfold)
    model_scores = {}
    for name, est in candidates.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), est)
        scores = cross_val_score(pipe, Xtr, ytr, groups=groups[tr_idx], cv=cv,
                                 scoring="neg_mean_absolute_error", n_jobs=1)
        model_scores[name] = {"cv_mae_mean": float((-scores).mean()), "cv_mae_sd": float(scores.std(ddof=1)) if len(scores)>1 else 0.0}
    winner = min(model_scores, key=lambda k: model_scores[k]["cv_mae_mean"])
    pipe = make_pipeline(SimpleImputer(strategy="median"), candidates[winner])
    pipe.fit(Xtr, ytr)
    pred, spread = predict_spread(pipe, Xte)
    baseline = make_pipeline(SimpleImputer(strategy="median"), DummyRegressor(strategy="mean")); baseline.fit(Xtr,ytr)
    abs_err = np.abs(yte-pred); nonzero = np.abs(yte)>1e-12
    denom = np.abs(yte)+np.abs(pred); smape_mask=denom>1e-12
    metrics = {
        "r2": float(r2_score(yte,pred)) if len(yte)>1 else float("nan"),
        "explained_variance": float(explained_variance_score(yte,pred)),
        "mae": float(mean_absolute_error(yte,pred)),
        "median_absolute_error": float(median_absolute_error(yte,pred)),
        "rmse": float(np.sqrt(mean_squared_error(yte,pred))),
        "mape_percent": float(np.mean(abs_err[nonzero]/np.abs(yte[nonzero]))*100) if nonzero.any() else float("nan"),
        "smape_percent": float(np.mean(2*abs_err[smape_mask]/denom[smape_mask])*100) if smape_mask.any() else float("nan"),
        "baseline_mae": float(mean_absolute_error(yte,baseline.predict(Xte))),
        "baseline_rmse": float(np.sqrt(mean_squared_error(yte,baseline.predict(Xte)))),
        "train_rows": len(train), "test_rows": len(test),
        "train_unique_formulas": int(len(np.unique(groups[tr_idx]))),
        "test_unique_formulas": int(len(np.unique(groups[te_idx]))),
        "model_comparison": model_scores, "selected_model": winner,
    }
    return {"model":pipe,"target":target,"metrics":metrics,"actual":yte.tolist(),"predicted":pred.tolist(),
            "spread":spread.tolist(),"formulas":test[formula_col].astype(str).tolist(),
            "train_formulas":train[formula_col].astype(str).drop_duplicates().tolist()}
