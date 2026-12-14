"""
audit_tool.py -- structural audit of long-format (repeated-record) clinical datasets before modelling.

A dataset-agnostic implementation of the ten checks in Table 2 of the manuscript, mapped to REFORMS items (Kapoor et al.,
Sci Adv 2024). It needs a table with one row per record, a subject identifier and a binary outcome column; an ordering
column (visit number, date, duration) is optional. Each check returns a finding and a prompt ("Inspect", "No", "Info").
A prompt is a reason to look at the data, not a verdict: whether a finding matters depends on the analysis planned.


Command line:
    python audit_tool.py data.csv --id "Patient ID" --outcome "CKD (1-yes, 0-no)" --order "Diabetic Year"
Python:
    from audit_tool import audit, CHECK_SPEC
    rep = audit(df, id_col="pid", outcome_col="ckd", order_col="rec")
    print(rep["checklist"])
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REFORMS = {"C1": "3e, 6b", "C2": "3d", "C3": "3d, 6c", "C4": "3a, 6c", "C5": "4c, 6c", "C6": "6b", "C7": "4b",
           "C8": "3b, 6c", "C9": "5c, 6b", "C10": "5f, 7a"}

# statistic, denominator and prompt rule of each check (thresholds are heuristics chosen when the tool was written)
CHECK_SPEC = pd.DataFrame([
    ["C1", "Unit of analysis", "Rows per subject (median, range); share of subjects with more than one row",
     "All subjects", "Inspect if >5% of subjects have more than one row", REFORMS["C1"]],
    ["C2", "Outcome level", "Share of subjects whose outcome changes between rows; share with a non-decreasing outcome",
     "All subjects", "Inspect if the outcome changes within any subject (row-level label)", REFORMS["C2"]],
    ["C3", "Label timing", "Share of ever-positive subjects whose first positive row is their last row; number with rows after the first positive row",
     "Ever-positive subjects", "Inspect if >30% are first positive at the last row, or any subject has rows after the first positive row", REFORMS["C3"]],
    ["C4", "Single-report variables", "Per predictor: share of subjects whose value ever changes between rows",
     "Subjects with ≥2 rows", "Inspect if any predictor never changes, or changes in <10% of subjects", REFORMS["C4"]],
    ["C5", "Whole-window summaries", "Subject-constant numeric columns equal (within tolerance) to the subject mean, minimum, maximum, first or last value of a time-varying column",
     "Subjects with ≥2 rows", "Inspect if any such column is found (look-ahead summary)", REFORMS["C5"]],
    ["C6", "Subject identifiability", "Share of subjects uniquely identified by the combination of their subject-constant columns; median ICC(1) of time-varying numeric predictors, also without clock variables (columns that change by the same amount at every row, such as age)",
     "Subjects with ≥2 rows", "Inspect if >50% are uniquely identified or the median ICC is ≥0.70", REFORMS["C6"]],
    ["C7", "Digit preference and heaping", "One value per subject: share of terminal digits 0 or 5 (expected 0.20 if digits are uniform; columns with range ≥50 and ≥15 distinct values); share of multiples of 100 (columns with median ≥300)",
     "Subjects (first row)", "Inspect if the 0/5 share is ≥0.30 or >50% of values are multiples of 100; the χ² P value is reported but not used", REFORMS["C7"]],
    ["C8", "Window–outcome coupling", "(a) AUROC of the ordering variable's value at each subject's last row for the subject outcome; (b) AUROC of the row's position within its subject for the row-level outcome; (c) AUROC of the number of rows for the subject outcome; all folded to ≥0.5",
     "(a, c) Subjects; (b) rows", "Inspect if any of the three AUROCs is ≥0.65", REFORMS["C8"]],
    ["C9", "Validation gap", "Cross-validated AUROC with rows versus whole subjects assigned to folds (random forest and logistic regression; 5 folds, 3 repeats by default)",
     "Rows (subjects sampled if >60,000 rows)", "Inspect if row-wise minus subject-wise AUROC is ≥0.05", REFORMS["C9"]],
    ["C10", "Baseline", "No-information (majority-class) accuracy at row level", "Rows", "Always reported", REFORMS["C10"]],
], columns=["Code", "Check", "Statistic", "Denominator", "Prompt rule", "REFORMS item"])


def _numeric(df, cols):
    out = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        if s.dtype == object or str(s.dtype) == "category":
            if s.nunique() <= 30:
                out = out.join(pd.get_dummies(s.astype(str), prefix=str(c), drop_first=True).astype(float))
            continue
        out[c] = pd.to_numeric(s, errors="coerce")
    return out.fillna(out.median())


def _cv_auc(X, y, groups, model, grouped, k=5, repeats=3, seed=1):
    aucs = []
    ug = np.unique(groups)
    for r in range(repeats):
        P = np.zeros(len(y))
        if grouped:
            rng = np.random.default_rng(seed + r)
            fold_of = dict(zip(rng.permutation(ug), np.arange(len(ug)) % k))
            fold = np.array([fold_of[g] for g in groups])
            splits = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]
        else:
            splits = StratifiedKFold(k, shuffle=True, random_state=seed + r).split(X, y)
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                continue
            P[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, P))
    return float(np.mean(aucs)), float(np.min(aucs)), float(np.max(aucs))


def icc1(values, groups):
    """One-way random-effects ICC(1) (ANOVA estimator, unbalanced groups), truncated to [0, 1]."""
    d = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "g": groups}).dropna()
    gs = d.groupby("g").v
    n_i, m_i = gs.size(), gs.mean()
    N, k = len(d), len(n_i)
    if k < 2 or N <= k:
        return np.nan
    ssb = float((n_i * (m_i - d.v.mean()) ** 2).sum())
    ssw = float(((d.v - d.g.map(m_i)) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return float(np.clip((msb - msw) / den, 0, 1)) if den > 0 else np.nan


def heaping(values):
    """Terminal-digit heaping for one value per subject: share of digits 0 or 5 and chi-square P against uniform digits."""
    v = pd.Series(values).dropna()
    v = v[v.abs() >= 10]
    if len(v) < 50:
        return np.nan, np.nan
    d = (v.round().astype(int).abs() % 10).value_counts().reindex(range(10), fill_value=0)
    return float((d[0] + d[5]) / d.sum()), float(stats.chisquare(d.values).pvalue)


def audit(df, id_col, outcome_col, order_col=None, predictors=None, run_models=True, max_rows_models=60000, seed=1,
          repeats=3, k=5, labels=None, exclude=(), order_is_time=False):
    """order_is_time: the ordering column is a recorded time (such as days since enrolment) whose value at the last row is
    examined in C8 even when it is excluded from the predictors.
    labels: optional {column: readable name} used in the findings text. exclude: columns that are not predictors (for
    example a constructed record counter); the ordering column is otherwise treated as a predictor, as analysts would."""
    lab = (lambda c: (labels or {}).get(c, str(c)))
    d = df.copy()
    if order_col is None:
        d["_order"] = d.groupby(id_col).cumcount() + 1
        order_col = "_order"
    d = d.sort_values([id_col, order_col], kind="stable")
    d["_pos"] = d.groupby(id_col).cumcount() + 1
    d["_n"] = d.groupby(id_col)[id_col].transform("size")
    d["_y"] = pd.to_numeric(d[outcome_col], errors="coerce").astype(int).values
    g = d.groupby(id_col)
    preds = predictors or [c for c in d.columns if c not in (id_col, outcome_col, *exclude) and not str(c).startswith("_")]
    preds = [c for c in preds if d[c].nunique(dropna=False) > 1]          # drop columns constant across the whole file
    res, rows = {}, []
    st = res["stats"] = {}

    def add(code, finding, prompt):
        rows.append({"Code": code, "Check": CHECK_SPEC.set_index("Code").loc[code, "Check"], "REFORMS": REFORMS[code],
                     "Finding": finding, "Prompt": prompt})

    # C1 unit
    rps = g.size()
    res["records_per_subject"] = rps.describe()
    multi = float((rps > 1).mean())
    res["multi_share"], res["rows_per_subject_mean"] = multi, float(rps.mean())
    st["C1"] = {"rows": len(d), "subjects": len(rps), "median": float(rps.median()), "min": int(rps.min()), "max": int(rps.max()), "multi": multi}
    rng_txt = f"all subjects have {rps.min()} rows" if rps.min() == rps.max() else f"median {rps.median():.0f} row{'s' if rps.median() != 1 else ''} per subject (range {rps.min()}–{rps.max()})"
    add("C1", f"{len(d):,} rows from {len(rps):,} subjects; {rng_txt}; {100*multi:.0f}% of subjects have >1 row",
        "Inspect" if multi > 0.05 else "No")
    # C2 outcome level
    varies = (g._y.nunique() > 1)
    mono = g._y.apply(lambda s: bool((np.diff(s.values) >= 0).all()))
    res["outcome_varies_share"] = float(varies.mean())
    st["C2"] = {"varies": float(varies.mean()), "nondecreasing": float(mono.mean()), "pos_subjects": float(g._y.max().mean()), "pos_rows": float(d._y.mean())}
    add("C2", f"outcome changes within {100*varies.mean():.0f}% of subjects and never decreases in {100*mono.mean():.0f}%; "
        f"{100*g._y.max().mean():.1f}% of subjects and {100*d._y.mean():.1f}% of rows are positive",
        "Inspect" if varies.any() else "No")
    # C3 label timing
    pos = d[d._y == 1].groupby(id_col).agg(first=("_pos", "min"), n=("_n", "first"))
    if len(pos) and varies.any():
        at_last = float((pos["first"] == pos["n"]).mean())
        after = (pos["n"] - pos["first"]).clip(lower=0)
        res["first_positive_at_last"] = at_last
        st["C3"] = {"at_last": at_last, "n_after": int((after > 0).sum()), "max_after": int(after.max())}
        add("C3", f"first positive row is the subject's last row in {100*at_last:.0f}% of ever-positive subjects; "
            f"{int((after > 0).sum()):,} subjects have 1–{int(after.max())} rows after their first positive row",
            "Inspect" if at_last > 0.3 or (after > 0).any() else "No")
    else:
        add("C3", "outcome constant within subjects (subject-level label)", "No")
    # C4 within-subject variation, among subjects with >=2 rows
    multi_ids = rps[rps > 1].index
    gm = d[d[id_col].isin(multi_ids)].groupby(id_col)
    wv = pd.Series({c: float((gm[c].nunique(dropna=False) > 1).mean()) for c in preds}) if len(multi_ids) else pd.Series(dtype=float)
    res["within_subject_variation"] = wv.sort_values()
    const = list(wv[wv == 0].index)
    rare = list(wv[(wv > 0) & (wv < 0.10)].index)
    res["const"], res["rare"] = const, rare
    st["C4"] = {"n_pred": len(preds), "const": [lab(c) for c in const], "rare": [lab(c) for c in rare], "n_multi": len(multi_ids)}
    if len(multi_ids):
        ctxt = (f"{len(const)} never change ({', '.join(lab(c) for c in const[:6])}{', …' if len(const) > 6 else ''})" if const
                else "none never changes")
        add("C4", f"of {len(preds)} predictors, among {len(multi_ids):,} subjects with ≥2 rows: {ctxt}; {len(rare)} change in <10% of subjects",
            "Inspect" if const or rare else "No")
    else:
        add("C4", "no subject has more than one row", "No")
    # C5 whole-window summaries
    summ = []
    num = [c for c in preds if pd.api.types.is_numeric_dtype(d[c])]
    tv = [c for c in num if wv.get(c, 0) > 0.10]
    for c in [c for c in num if c in const]:
        cv_ = gm[c].first()
        for t in tv:
            for fn in ("mean", "min", "max", "first", "last"):
                s = getattr(gm[t], fn)()
                tol = max(0.51, 0.01 * float(np.nanstd(cv_)))
                if np.nanmax(np.abs(cv_.values - s.loc[cv_.index].values)) <= tol and cv_.nunique() > 5:
                    summ.append(f"{lab(c)} ≈ subject {fn} of {lab(t)}")
    res["window_summaries"] = summ
    st["C5"] = {"columns": sorted({x.split(" ≈ ")[0] for x in summ}), "matches": summ}
    add("C5", "; ".join(summ) if summ else "none detected", "Inspect" if summ else "No")
    # C6 subject identifiability: unique constant-column combinations and ICC of time-varying predictors
    sub = d[d[id_col].isin(multi_ids)]
    tvn = [c for c in num if wv.get(c, 0) > 0]
    iccs = pd.Series({c: icc1(sub[c], sub[id_col]) for c in tvn}, dtype=float).dropna()
    res["icc"] = iccs.sort_values()
    res["icc_median"] = float(iccs.median()) if len(iccs) else np.nan
    clock = []                                      # columns changing by the same non-zero amount at every row in >=95% of subjects
    for c in tvn:
        dif = sub.groupby(id_col)[c].diff().dropna()
        per = dif.groupby(sub.loc[dif.index, id_col]).agg(["nunique", "first"])
        if len(per) and float(((per["nunique"] == 1) & (per["first"] != 0)).mean()) >= 0.95:
            clock.append(c)
    rest = iccs.drop(clock, errors="ignore")
    res["clock"], res["icc_median_noclock"] = [lab(c) for c in clock], (float(rest.median()) if len(rest) else np.nan)
    if const and len(multi_ids):
        tup = gm[const].first().astype(str).agg("|".join, axis=1)
        uniq = float((tup.map(tup.value_counts()) == 1).mean())
    else:
        uniq = 0.0
    res["fingerprint_unique"] = uniq
    st["C6"] = {"n_const": len(const), "unique": uniq, "icc": res["icc_median"], "icc_noclock": res["icc_median_noclock"],
                "clock": res["clock"], "n_icc": len(iccs)}
    icc_txt = f"median ICC of {len(iccs)} time-varying numeric predictors {res['icc_median']:.2f}" if len(iccs) else "no time-varying numeric predictors"
    if clock and len(rest):
        icc_txt += f" ({res['icc_median_noclock']:.2f} without {' and '.join(lab(c) for c in clock)}, which change by the same amount at every row)"
    add("C6", (f"{100*uniq:.{1 if 0 < 100*uniq < 100 and round(100*uniq) in (0, 100) else 0}f}% of subjects uniquely identified by their {len(const)} subject-constant columns" if const
               else "no subject-constant columns") + f"; {icc_txt}",
        "Inspect" if uniq > 0.5 or (len(iccs) and res["icc_median"] >= 0.70) else "No")
    # C7 digit preference / heaping (one value per subject; effect-size rule)
    dig = []
    first = d.drop_duplicates(id_col)
    for c in num:
        v = first[c]
        if v.nunique() < 3:
            continue
        ok = (v.max() - v.min() >= 50) and v.nunique() >= 15          # narrow ranges give non-uniform digits by construction
        h05, p = heaping(v) if ok else (np.nan, np.nan)
        m100 = float((np.isclose(v % 1, 0) & (v.round() % 100 == 0)).mean()) if v.abs().median() >= 300 else np.nan
        dig.append({"Column": c, "Label": lab(c), "Subjects": int(v.notna().sum()), "Distinct values": int(v.nunique()),
                    "Share of terminal digits 0 or 5": h05, "χ² P (uniform digits)": p, "Share multiples of 100": m100})
    dig = pd.DataFrame(dig)
    res["digits"] = dig
    heaped = (dig[(dig["Share of terminal digits 0 or 5"] >= 0.30) | (dig["Share multiples of 100"] > 0.5)] if len(dig) else dig)
    txt = []
    for _, r in heaped.iterrows():
        txt.append(f"{r.Label} ({100*r['Share multiples of 100']:.0f}% multiples of 100)" if r["Share multiples of 100"] > 0.5
                   else f"{r.Label} ({100*r['Share of terminal digits 0 or 5']:.0f}% end in 0 or 5)")
    st["C7"] = {"columns": list(heaped.Label) if len(heaped) else []}
    add("C7", ("heaping in: " + "; ".join(txt)) if txt else "no heaping above the prompt thresholds", "Inspect" if txt else "No")
    # C8 window-outcome coupling
    last = d.groupby(id_col).tail(1)
    ysub = g._y.max().loc[last[id_col]].values
    coup = {}
    if (order_col != "_order" and (order_col not in exclude or order_is_time) and pd.api.types.is_numeric_dtype(d[order_col])
            and len(np.unique(ysub)) == 2):
        a = roc_auc_score(ysub, last[order_col].values)
        coup["ordering variable at last row → subject outcome"] = max(a, 1 - a)
    if len(np.unique(ysub)) == 2:
        a = roc_auc_score(ysub, last["_n"].values)
        coup["number of rows → subject outcome"] = max(a, 1 - a)
    if varies.any():
        a = roc_auc_score(d._y, d._pos)
        coup["row position → row outcome"] = max(a, 1 - a)
    res["coupling"] = coup
    st["C8"] = dict(coup)
    add("C8", "; ".join(f"AUROC {k_} {v:.2f}" for k_, v in coup.items()) or "n/a",
        "Inspect" if any(v >= 0.65 for v in coup.values()) else "No")
    # C9 validation gap
    if run_models:
        dd = d if len(d) <= max_rows_models else d[d[id_col].isin(pd.Series(d[id_col].unique()).sample(
            frac=max_rows_models / len(d), random_state=seed))]
        X = _numeric(dd, preds).values
        grp = dd[id_col].values
        targets = {"subject outcome on every row": dd.groupby(id_col)._y.transform("max").values}
        if varies.any():
            targets["row-level outcome"] = dd._y.values
        models = {"random forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
                  "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))}
        gap = []
        for tname, yy in targets.items():
            for mname, m in models.items():
                rw = _cv_auc(X, yy, grp, m, grouped=False, k=k, seed=seed, repeats=repeats)
                sw = _cv_auc(X, yy, grp, m, grouped=True, k=k, seed=seed, repeats=repeats)
                gap.append({"Target": tname, "Model": mname, "Row-wise AUROC": rw[0], "Subject-wise AUROC": sw[0], "Gap": rw[0] - sw[0]})
        gap = pd.DataFrame(gap)
        res["validation_gap"] = gap
        worst = gap.loc[gap.Gap.idxmax()]
        st["C9"] = {"gap": float(worst.Gap), "model": worst.Model, "target": worst.Target, "row": float(worst["Row-wise AUROC"]),
                    "subject": float(worst["Subject-wise AUROC"])}
        add("C9", f"largest gap {worst.Gap:+.2f} ({worst.Model}, {worst.Target}: {worst['Row-wise AUROC']:.2f} vs "
            f"{worst['Subject-wise AUROC']:.2f}; {k}-fold, {repeats} repeat{'s' if repeats > 1 else ''})", "Inspect" if worst.Gap >= 0.05 else "No")
    else:
        add("C9", "not run (run_models=False)", "n/a")
    # C10 baseline
    p = d._y.mean()
    st["C10"] = {"noinfo": float(max(p, 1 - p))}
    add("C10", f"always predicting the majority class gives {100*max(p, 1-p):.1f}% accuracy at row level", "Info")
    res["checklist"] = pd.DataFrame(rows)
    return res


# lenient, default and strict values of every numeric prompt threshold (sensitivity analysis of the heuristics)
THRESHOLDS = {
    "C1": ("Share of subjects with >1 row above", (0.01, 0.05, 0.20)),
    "C3": ("Share first positive at the last row above", (0.15, 0.30, 0.60)),
    "C4": ("Predictor changes in fewer subjects than", (0.20, 0.10, 0.05)),
    "C6u": ("Share uniquely identified above", (0.25, 0.50, 0.75)),
    "C6i": ("Median ICC at least", (0.50, 0.70, 0.90)),
    "C7a": ("Share of terminal digits 0 or 5 at least", (0.25, 0.30, 0.40)),
    "C7b": ("Share of multiples of 100 above", (0.25, 0.50, 0.75)),
    "C8": ("Coupling AUROC at least", (0.60, 0.65, 0.75)),
    "C9": ("Validation gap at least", (0.02, 0.05, 0.10)),
}


def prompts_at(res, level, gap=None):
    """Prompt (True/False) of each check with a numeric threshold, at threshold level 0 (lenient), 1 (default) or 2 (strict).
    Rules without a numeric threshold (any change of the outcome, any row after the first positive row, any whole-window
    summary) are held fixed. gap: validation gap to use when the tool did not fit models."""
    t = {k: v[1][level] for k, v in THRESHOLDS.items()}
    st, out = res["stats"], {}
    out["C1"] = st["C1"]["multi"] > t["C1"]
    out["C3"] = ("C3" in st) and (st["C3"]["at_last"] > t["C3"] or st["C3"]["n_after"] > 0)
    wv = res["within_subject_variation"]
    out["C4"] = bool(len(wv)) and bool((wv < t["C4"]).any())
    c6 = st["C6"]
    out["C6"] = (c6["n_const"] > 0 and c6["unique"] > t["C6u"]) or (c6["n_icc"] > 0 and c6["icc"] >= t["C6i"])
    dg = res["digits"]
    out["C7"] = bool(len(dg)) and bool(((dg["Share of terminal digits 0 or 5"] >= t["C7a"]) | (dg["Share multiples of 100"] > t["C7b"])).any())
    out["C8"] = any(v >= t["C8"] for v in res["coupling"].values())
    g = st["C9"]["gap"] if "C9" in st else gap
    out["C9"] = g is not None and g >= t["C9"]
    return out


def threshold_sensitivity(results, gaps=None):
    """Prompts of every dataset at lenient, default and strict thresholds. results: {name: audit result}; gaps: {name: gap}
    for datasets audited without models. Returns one row per check and dataset."""
    rows = []
    for name, res in results.items():
        P = [prompts_at(res, lv, (gaps or {}).get(name)) for lv in range(3)]
        for c in P[0]:
            rows.append({"Dataset": name, "Code": c, "Lenient": P[0][c], "Default": P[1][c], "Strict": P[2][c]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Structural audit of a long-format clinical dataset")
    ap.add_argument("csv")
    ap.add_argument("--id", required=True)
    ap.add_argument("--outcome", required=True)
    ap.add_argument("--order", default=None)
    ap.add_argument("--no-models", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    rep = audit(df, a.id, a.outcome, a.order, run_models=not a.no_models)
    pd.set_option("display.width", 200, "display.max_colwidth", 120)
    print(rep["checklist"].to_string(index=False))
    if "validation_gap" in rep:
        print("\n", rep["validation_gap"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
