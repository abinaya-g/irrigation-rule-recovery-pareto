"""
Rule identification, calibration, Pareto and optimizer analyses. Builds on irrigation_analysis.py (imported as `ia`).
Stages: rule (held-out rule identification), calib (calibration incl. CatBoost),
        moo (corrected Pareto analysis + benchmark + uncertainty), retune (CatBoost tuned without the 150 scenarios).
"""
import os, sys, json, time, itertools, argparse
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import irrigation_analysis as ia

TD, FD, JD = ia.TD, ia.FD, ia.JD
SEED, ORDER, TARGET = ia.SEED, ia.ORDER, ia.TARGET
NJOBS = ia.NJOBS
BEST = json.load(open(os.environ.get("BEST_PARAMS", os.path.join(JD, "C_best_params.json"))))["best_params"]
SEL = "CatBoost"
LO, HI = ia.D_BOUNDS
RULE_NUM = ["Soil_Moisture", "Rainfall_mm", "Temperature_C", "Wind_Speed_kmh"]


def save(obj, name):
    ia.save_json(obj, name)


def split():
    from sklearn.model_selection import train_test_split
    df, num, cat = ia.load()
    X = df.drop(columns=TARGET); y = df[TARGET].map({c: i for i, c in enumerate(ORDER)}).values
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)
    X_tv = pd.concat([X_tr, X_va]); y_tv = np.concatenate([y_tr, y_va])
    return df, num, cat, X_tv, y_tv, X_te, y_te


# ------------------------------------------------------------------ 1. rule identification with a hold-out
def stage_rule():
    from sklearn.tree import DecisionTreeClassifier
    df, num, cat, X_tv, y_tv, X_te, y_te = split()
    out = {"n_identification": len(y_tv), "n_holdout": len(y_te)}
    # step 1: feature screening on identification records only
    p, names = [], []
    for c in num:
        p.append(stats.f_oneway(*[X_tv[c][y_tv == k] for k in range(3)]).pvalue); names.append(c)
    for c in cat:
        p.append(stats.chi2_contingency(pd.crosstab(X_tv[c], y_tv))[1]); names.append(c)
    adj = ia.holm(p)
    sel = [n for n, a in zip(names, adj) if a < 0.05]
    out["screened_features"] = sel
    # step 2: numeric cut points from a fully grown tree on the screened features
    Z = X_tv[sel].copy()
    for c in Z.columns:
        if c in cat:
            d = pd.get_dummies(Z.pop(c), prefix=c); Z = pd.concat([Z, d], axis=1)
    t = DecisionTreeClassifier(random_state=SEED).fit(Z.astype(float), y_tv)
    out["tree_training_accuracy"] = float(t.score(Z.astype(float), y_tv)); out["tree_depth"] = int(t.get_depth())
    cuts = {}
    for c in [s for s in sel if s in num]:
        j = list(Z.columns).index(c)
        th = t.tree_.threshold[t.tree_.feature == j]
        cuts[c] = {"median": float(np.median(th)), "min": float(th.min()), "max": float(th.max()), "n_splits": int(len(th))}
    out["tree_cut_points"] = cuts
    # step 3: exhaustive search over growth-stage subsets and integer weights
    def binar(X, stage_set):
        B = []
        for c in sel:
            if c in num:
                v = round(cuts[c]["median"])
                B.append((X[c] < v) if c in ("Soil_Moisture", "Rainfall_mm") else (X[c] > v))
            elif c == "Crop_Growth_Stage":
                B.append(X[c].isin(stage_set))
            else:
                B.append(X[c] == "No")
        return np.column_stack([b.values.astype(int) for b in B])
    stages = ["Sowing", "Vegetative", "Flowering", "Harvest"]
    subsets = [s for r in (1, 2, 3) for s in itertools.combinations(stages, r)]
    n_tried, sols = 0, []
    for ss in subsets:
        Btv = binar(X_tv, ss)
        for w in itertools.product((1, 2, 3), repeat=len(sel)):
            n_tried += 1
            sc = Btv @ np.array(w)
            mx = [sc[y_tv == k].max() for k in range(3)]; mn = [sc[y_tv == k].min() for k in range(3)]
            if mx[0] < mn[1] and mx[1] < mn[2]:
                sols.append(dict(stage_set=list(ss), weights=list(w), cut_low_medium=int(mx[0]), cut_medium_high=int(mx[1]), total=int(sum(w))))
    out["n_candidates"] = n_tried
    out["features_order"] = sel
    out["n_exact_solutions"] = len(sols)
    for s in sols:
        sc = binar(X_te, s["stage_set"]) @ np.array(s["weights"])
        pred = np.where(sc > s["cut_medium_high"], 2, np.where(sc > s["cut_low_medium"], 1, 0))
        s["holdout_accuracy"] = float((pred == y_te).mean())
    sols.sort(key=lambda s: (s["total"], s["weights"]))
    out["solutions"] = sols[:20]
    save(out, "R1_rule_holdout.json")
    print(json.dumps(out, indent=1, default=str)[:4000])


# ------------------------------------------------------------------ 2. calibration including CatBoost
def stage_calib():
    df, num, cat, X_tv, y_tv, X_te, y_te = split()
    X_tv = X_tv.reset_index(drop=True); X_te = X_te.reset_index(drop=True)
    models = ["CatBoost", "XGBoost", "LightGBM", "RandomForest", "MLP_ANN", "LogisticRegression"]
    edges = np.linspace(0, 1, 16)
    rows, summ = [], []
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 7.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3]})
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    for i, name in enumerate(models):
        m = ia.fit_pipe(name, BEST[name], X_tv, y_tv, num, cat, threads=NJOBS, proba=True)
        pr = m.predict_proba(X_te); conf = pr.max(1); acc = (pr.argmax(1) == y_te)
        onehot = np.eye(3)[y_te]
        summ.append(dict(model=name, accuracy=acc.mean(), brier=np.mean(((pr - onehot) ** 2).sum(1)), ece=ia.ece_top(pr, y_te)))
        xs, ys, counts, mids = [], [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            mm = (conf > a) & (conf <= b); n = int(mm.sum())
            rows.append(dict(model=name, bin_low=a, bin_high=b, n=n, mean_confidence=conf[mm].mean() if n else np.nan,
                             accuracy=acc[mm].mean() if n else np.nan))
            counts.append(n); mids.append((a + b) / 2)
            if n:
                xs.append(conf[mm].mean()); ys.append(acc[mm].mean())
        big = [k for k, n in enumerate([c for c in counts if c > 0]) if n >= 10]
        line, = ax[0].plot([xs[k] for k in big], [ys[k] for k in big], marker="o", ms=4, lw=1.1, label=ia.PRETTY[name])
        small = [k for k in range(len(xs)) if k not in big]
        ax[0].scatter([xs[k] for k in small], [ys[k] for k in small], marker="o", s=16, facecolors="none", edgecolors=line.get_color(), alpha=0.7)
        counts = np.array(counts, float); counts[counts == 0] = np.nan
        ax[1].bar(np.array(mids) + (i - 2.5) * 0.0095, counts, width=0.0095, label=ia.PRETTY[name])
    ax[0].set_ylabel("Observed accuracy"); ax[0].set_title("Lines: bins with 10 or more records; hollow markers: fewer than 10", fontsize=8); ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_yscale("log"); ax[1].set_ylabel("Records per bin (log)"); ax[1].set_xlabel("Top-label confidence (15 equal-width bins)")
    ax[1].set_xlim(0.3, 1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FD, "fig_calibration.png"), dpi=300); plt.close()
    pd.DataFrame(rows).to_csv(os.path.join(TD, "R2_reliability_bins.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(TD, "R2_calibration_summary.csv"), index=False)
    print(pd.DataFrame(summ).round(5).to_string())
    print(pd.DataFrame(rows).pivot(index="bin_high", columns="model", values="n").to_string())


# ------------------------------------------------------------------ 3. corrected Pareto analysis
def d_sat(s):
    """Largest depth up to which the clipped index stays at R = 1 (0 if the clip never binds)."""
    if s["ky"] <= 1:
        return 0.0
    dr_sat = s["taw"] - (1 - s["p"]) * s["taw"] * (1 - 1 / s["ky"])
    return max(0.0, (s["dr0"] - dr_sat) / s["ea"])


def front_parts(s, lo=LO, hi=HI):
    """Closed form: (d1, d2) such that F* = {lo} U (d1, d2]; d2 <= d1 means F* = {lo}."""
    d2 = float(np.clip(ia.d_star(s), lo, hi))
    d1 = max(lo, d_sat(s))
    return min(d1, hi), d2


def nondegenerate(s, lo=LO, hi=HI):
    d1, d2 = front_parts(s, lo, hi)
    return d2 > d1 + 1e-9


def least_water_min_risk(s, lo=LO, hi=HI):
    d1, d2 = front_parts(s, lo, hi)
    return d2 if d2 > d1 + 1e-9 else lo


def class_status(s, dc, lo=LO, hi=HI):
    """'front', 'excess' (beyond the least-water minimum-risk depth) or 'saturated' (R = 1 plateau)."""
    d1, d2 = front_parts(s, lo, hi)
    end = least_water_min_risk(s, lo, hi)
    if dc > end + 1e-9:
        return "excess"
    if dc > lo + 1e-9 and dc <= d1 + 1e-9 and d_sat(s) > lo:
        return "saturated"
    return "front"


def hv_exact(s, lo=LO, hi=HI, ref=1.1):
    """Analytic hypervolume of the continuous front in ideal/nadir-normalised space."""
    d1, d2 = front_parts(s, lo, hi)
    x1 = (d1 - lo) / (d2 - lo)          # V is linear in d
    return (ref - 1) * x1 + (1 - x1) * (ref - 0.5) + (ref - 1) * ref


def ref_front(s, lo=LO, hi=HI, n=4001):
    """Points lying exactly on the closed-form front: {lo} U [d1, d2]."""
    d1, d2 = front_parts(s, lo, hi)
    d = np.linspace(d1, d2, n)
    if d1 > lo + 1e-9:
        d = np.concatenate([[lo], d[1:]])
    V, R = ia.objectives(d, s)[:2]
    return d, np.column_stack([V, R])


def crowd_truncate(F, k):
    F = np.asarray(F, float)
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    while len(F) > k:
        rng_ = np.ptp(F, axis=0); rng_[rng_ == 0] = 1
        cd = np.full(len(F), np.inf)
        cd[1:-1] = (np.abs(F[2:] - F[:-2]) / rng_).sum(1)
        F = np.delete(F, int(np.argmin(cd)), 0)
    return F


def scenarios():
    df, num, cat = ia.load()
    sc, pool, rep = ia.select_scenarios(df, 150)
    y = df[TARGET].map({c: i for i, c in enumerate(ORDER)}).values
    trn = ~df.index.isin(sc.record_id)
    clf = ia.fit_pipe(SEL, BEST[SEL], df.loc[trn].drop(columns=TARGET), y[trn], num, cat, threads=NJOBS)
    sc["pred_class"] = ia.predict(clf, sc[df.drop(columns=TARGET).columns])
    sc["true_class"] = sc[TARGET].map({c: i for i, c in enumerate(ORDER)})
    return sc


def moea_job(i, s, algo, seed):
    F, t, ne = ia.run_moea(s, algo, seed, LO, HI)
    return dict(scenario=i, algorithm=algo, seed=seed, F=F, runtime_s=t, n_eval=ne)


def stage_moo(n_seeds=10, n_mc=2000):
    from joblib import Parallel, delayed
    sc = scenarios()
    rows, S_, closed_err = [], {}, []
    for i, r in sc.iterrows():
        s = ia.scen_params(r); S_[i] = s
        d1, d2 = front_parts(s); ds = ia.d_star(s); dend = least_water_min_risk(s)
        dgrid, F = ia.exact_front(s, LO, HI)
        # verify the closed form against the 4,001-point enumeration
        step = (HI - LO) / 4000
        expect_hi = dend
        closed_err.append(abs(dgrid.max() - expect_hi) / step)
        dc = ia.DEPTH_BY_CLASS[int(r.pred_class)]
        Vc, Rc, Ec, _, drc = ia.objectives(dc, s)
        Vend = ia.objectives(dend, s)[0]
        status = class_status(s, dc)
        wlo, whi = max(LO, 0.5 * dc), min(HI, 1.5 * dc)
        d_drain = s["dr0"] / s["ea"]
        if status == "excess":
            excess = float(Vc - Vend)
        elif status == "saturated":
            excess = float(Vc - ia.objectives(LO, s)[0])
        else:
            excess = 0.0
        rows.append(dict(scenario=i, record_id=r.record_id, crop=r.Crop_Type, soil=r.Soil_Type, stage=r.Crop_Growth_Stage,
                         irrigation_type=r.Irrigation_Type, water_source=r.Water_Source, area_ha=r.Field_Area_hectare,
                         soil_moisture=r.Soil_Moisture, true_class=r.true_class, pred_class=r.pred_class, Ky=s["ky"],
                         d_star_mm=ds, d_sat_mm=d_sat(s), d_drain_mm=d_drain, d_end_mm=dend,
                         disconnected=bool(nondegenerate(s) and d1 > LO + 1e-9),
                         plateau_only=bool(d_sat(s) >= min(HI, max(ds, LO)) - 1e-9 and d_sat(s) > LO),
                         nondegenerate=nondegenerate(s), d_class=dc, R_class=float(Rc), class_status=status,
                         class_dominated=status != "front", excess_water_class_m3=excess,
                         class_drains=bool(dc > d_drain + 1e-9), drain_class_mm=float(drc),
                         window_contains_end=bool(wlo - 1e-9 <= dend <= whi + 1e-9),
                         window_contains_front=bool(nondegenerate(s) is False and wlo <= LO) or bool(wlo <= d1 and whi >= dend),
                         kWh_per_m3=1000 * 9.81 * s["H"] / (s["eta"] * 3.6e6)))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(TD, "R3_scenario_results.csv"), index=False)
    nd = [i for i in S.index if S.nondegenerate[i]]
    summ = {
        "n": len(S), "max_closed_form_vs_grid_error_in_grid_steps": float(max(closed_err)),
        "n_front_single_point": int((~S.nondegenerate).sum()), "n_front_segment": int((S.nondegenerate & ~S.disconnected).sum()),
        "n_front_point_plus_segment": int(S.disconnected.sum()), "n_nondegenerate": len(nd),
        "n_saturation_affected": int((S.d_sat_mm > LO).sum()), "n_truncated_at_upper": int((S.d_star_mm > HI).sum()),
        "n_dstar_below_lower": int((S.d_star_mm < LO).sum()),
        "share_class_dominated": float(S.class_dominated.mean()), "class_status_counts": S.class_status.value_counts().to_dict(),
        "share_class_residual_risk": float((S.R_class > 1e-9).mean()), "mean_R_class": float(S.R_class.mean()),
        "mean_excess_water_m3": float(S.excess_water_class_m3.mean()),
        "share_class_causes_drainage": float(S.class_drains.mean()),
        "share_window_contains_end": float(S.window_contains_end.mean()),
        "share_window_contains_whole_front": float(S.window_contains_front.mean()),
        "median_dstar": float(S.d_star_mm.median()), "median_dend": float(S.d_end_mm.median()),
        "median_ddrain": float(S.d_drain_mm.median()),
        "spearman_class_dstar": list(stats.spearmanr(S.pred_class, S.d_star_mm)),
        "classifier_acc_on_150": float((S.pred_class == S.true_class).mean()),
        "kWh_range": [float(S.kWh_per_m3.min()), float(S.kWh_per_m3.max())],
    }
    by = []
    for k, g in list(S.groupby("pred_class")) + [("All", S)]:
        by.append(dict(cls=k, n=len(g), d_class=ia.DEPTH_BY_CLASS.get(k) if k != "All" else None, median_dstar=g.d_star_mm.median(),
                       median_ddrain=g.d_drain_mm.median(), dominated=g.class_dominated.mean(),
                       excess=(g.class_status == "excess").mean(), saturated=(g.class_status == "saturated").mean(),
                       drains=g.class_drains.mean(), mean_R=g.R_class.mean(), mean_excess_m3=g.excess_water_class_m3.mean(),
                       window_end=g.window_contains_end.mean()))
    pd.DataFrame(by).to_csv(os.path.join(TD, "R3_table_class_by_prediction.csv"), index=False)
    nr = S[S.crop != "Rice"]
    summ["excluding_rice"] = dict(n=len(nr), dominated=float(nr.class_dominated.mean()), window_end=float(nr.window_contains_end.mean()),
                                  n_nondegenerate=int(nr.nondegenerate.sum()))
    # bounds sensitivity
    brow = []
    for a, b in [(5, 80), (0, 60), (0, 100), (5, 120)]:
        st_ = [class_status(S_[i], ia.DEPTH_BY_CLASS[int(sc.pred_class[i])], a, b) for i in S.index]
        brow.append(dict(bounds=f"[{a}, {b}]", dstar_inside=((S.d_star_mm >= a) & (S.d_star_mm <= b)).mean(),
                         truncated=(S.d_star_mm > b).mean(), nondegenerate=np.mean([nondegenerate(S_[i], a, b) for i in S.index]),
                         class_dominated=np.mean([x != "front" for x in st_])))
    pd.DataFrame(brow).to_csv(os.path.join(TD, "R3_bounds_sensitivity.csv"), index=False)
    # flowering-maize example
    ex = S[(S.disconnected) & (S.crop == "Maize") & (S.stage == "Flowering")]
    if len(ex):
        e = ex.iloc[0]; s = S_[int(e.scenario)]
        summ["example"] = dict(scenario=int(e.scenario), d_sat=float(e.d_sat_mm), d_star=float(e.d_star_mm), d_drain=float(e.d_drain_mm),
                               soil=e.soil, irrigation=e.irrigation_type, source=e.water_source, area=float(e.area_ha),
                               sm=float(e.soil_moisture), taw=s["taw"], raw=s["raw"], dr0=s["dr0"], R_at_5=float(ia.objectives(LO, s)[1]),
                               R_at_dsat=float(ia.objectives(e.d_sat_mm, s)[1]))
    save(summ, "R3_summary.json")
    print(json.dumps(summ, indent=1, default=str)); print(pd.DataFrame(by).to_string()); print(pd.DataFrame(brow).to_string())

    # ---------------- benchmark on non-degenerate scenarios only
    t0 = time.time()
    res = Parallel(n_jobs=NJOBS)(delayed(moea_job)(i, S_[i], a, SEED + k) for i in nd for a in ("NSGA-II", "MOPSO-CD") for k in range(n_seeds))
    wall = time.time() - t0
    R = {(r["scenario"], r["algorithm"], r["seed"]): r for r in res}
    recs = []
    for i in nd:
        s = S_[i]; _, Fref = ref_front(s); ideal, nadir = Fref.min(0), Fref.max(0)
        hvx = hv_exact(s)
        for k in range(n_seeds):
            a, b = R[(i, "NSGA-II", SEED + k)], R[(i, "MOPSO-CD", SEED + k)]
            m = min(len(a["F"]), len(b["F"]))
            for r in (a, b):
                for setting, F in (("as returned", r["F"]), ("equal size", crowd_truncate(r["F"], m))):
                    d = ia.indicators(F, Fref, ideal, nadir)
                    d.update(hv_ratio=d["hv"] / hvx, setting=setting, scenario=i, algorithm=r["algorithm"], seed=SEED + k,
                             runtime_s=r["runtime_s"], n_eval=r["n_eval"],
                             has_lower_point=bool(np.min(F[:, 0]) <= Fref[:, 0].min() * 1.02),
                             disconnected=bool(S.disconnected[i]))
                    recs.append(d)
    B = pd.DataFrame(recs); B.to_csv(os.path.join(TD, "R4_moea_runs.csv"), index=False)
    tests, pers = [], {}
    for setting, G in B.groupby("setting"):
        per = G.groupby(["scenario", "algorithm"])[["hv_ratio", "gd", "igd", "igdp", "runtime_s", "n_sol"]].median().unstack("algorithm")
        pers[setting] = per
        metrics = ["hv_ratio", "gd", "igd", "igdp"] + (["runtime_s"] if setting == "as returned" else [])
        tr = []
        for m in metrics:
            a, b = per[(m, "NSGA-II")].values, per[(m, "MOPSO-CD")].values; dl = a - b
            p = stats.wilcoxon(a, b, zero_method="zsplit").pvalue if np.any(dl != 0) else 1.0
            nz = dl[dl != 0]; rk = stats.rankdata(np.abs(nz))
            tr.append(dict(setting=setting, metric=m, nsga2=np.median(a), mopso=np.median(b), diff=np.median(dl), p=p,
                           rbc=float(np.sum(np.sign(nz) * rk) / rk.sum()) if len(nz) else 0.0, n=len(a)))
        adj = ia.holm([t["p"] for t in tr])
        for t, q in zip(tr, adj):
            t["p_holm"] = q
        tests += tr
    T = pd.DataFrame(tests); T.to_csv(os.path.join(TD, "R4_moea_tests.csv"), index=False)
    nsol = B.groupby(["setting", "algorithm"])["n_sol"].agg(["median", "mean", "min", "max"])
    nsol.to_csv(os.path.join(TD, "R4_moea_set_sizes.csv"))
    low = B[B.disconnected].groupby(["setting", "algorithm"])["has_lower_point"].mean()
    bsum = dict(n_scenarios=len(nd), n_seeds=n_seeds, runs_per_optimizer=len(nd) * n_seeds, wallclock_s=wall,
                max_hv_ratio=float(B.hv_ratio.max()), min_front_length_mm=float(min(front_parts(S_[i])[1] - front_parts(S_[i])[0] for i in nd)), cpu_count=os.cpu_count(),
                lower_point_recovery={f"{a}|{b}": float(v) for (a, b), v in low.items()},
                runtime_median=B[B.setting == "as returned"].groupby("algorithm").runtime_s.median().to_dict())
    t0 = time.time()
    for i in S.index:
        ia.exact_front(S_[i], LO, HI)
    bsum["exact_enumeration_total_s"] = time.time() - t0
    save(bsum, "R4_benchmark_summary.json")
    print(T.to_string()); print(nsol.to_string()); print(json.dumps(bsum, indent=1))

    # ---------------- joint Monte-Carlo (same draws as before, corrected dominance)
    rng = np.random.default_rng(SEED)
    maps = [{0: 15, 1: 30, 2: 50}, {0: 20, 1: 40, 2: 65}, {0: 25, 1: 50, 2: 80}]
    draws = []
    for k in range(n_mc):
        P = dict(lift_mult=rng.uniform(0.5, 1.5), op_mult=rng.uniform(0.5, 1.5), eta=rng.uniform(0.45, 0.80),
                 ea_add=rng.uniform(-0.10, 0.10), zr_mult=rng.uniform(0.75, 1.25), p_add=rng.uniform(-0.10, 0.10),
                 fc_mult=rng.uniform(0.85, 1.15), wp_mult=rng.uniform(0.85, 1.15), ky_mult=rng.uniform(0.75, 1.25),
                 sm_mode=("pct_taw" if rng.random() < 0.5 else "minmax"), map_id=int(rng.integers(0, 3)))
        i = int(rng.integers(0, len(S))); s = ia.scen_params(sc.iloc[i], P); ds = ia.d_star(s)
        dc = maps[P["map_id"]][int(S.pred_class.iloc[i])]
        Rc = ia.objectives(dc, s)[1]
        draws.append(dict(**{a: b for a, b in P.items() if a != "sm_mode"}, sm_mode_pct=int(P["sm_mode"] == "pct_taw"), scenario=i,
                          d_star=ds, R_class=float(Rc), class_dominated=int(class_status(s, dc) != "front"),
                          kwh_per_m3=1000 * 9.81 * s["H"] / (s["eta"] * 3.6e6)))
    MC = pd.DataFrame(draws); MC.to_csv(os.path.join(TD, "R5_joint_draws.csv"), index=False)
    inputs = ["lift_mult", "op_mult", "eta", "ea_add", "zr_mult", "p_add", "fc_mult", "wp_mult", "ky_mult", "sm_mode_pct", "map_id"]
    sr = []
    for o in ["d_star", "kwh_per_m3", "R_class", "class_dominated"]:
        resid = MC[o] - MC.groupby("scenario")[o].transform("mean")
        for inp in inputs:
            sr.append(dict(output=o, assumption=inp, rho2=stats.spearmanr(MC[inp], resid).statistic ** 2))
    SA = pd.DataFrame(sr); SA.to_csv(os.path.join(TD, "R5_sensitivity.csv"), index=False)
    dev = MC.d_star.values - S.d_star_mm.values[MC.scenario.values]
    mcs = dict(share_dominated=float(MC.class_dominated.mean()), by_map=MC.groupby("map_id").class_dominated.mean().to_dict(),
               dev_p5_p50_p95=np.percentile(dev, [5, 50, 95]).tolist(), median_abs_dev=float(np.median(np.abs(dev))),
               share_more_than_10mm=float((np.abs(dev) > 10).mean()))
    save(mcs, "R5_summary.json"); print(json.dumps(mcs, indent=1))
    print(SA.pivot(index="assumption", columns="output", values="rho2").round(3).to_string())
    figures(sc, S, S_, SA, pers["as returned"], n_seeds, len(nd))


def figures(sc, S, S_, SA, per, n_seeds, n_nd):
    # example scenario: flowering maize with a point-plus-segment front
    cand = S[(S.disconnected) & (S.crop == "Maize") & (S.stage == "Flowering")]
    i0 = int(cand.scenario.iloc[0]) if len(cand) else int(S[S.nondegenerate].scenario.iloc[0])
    s0 = S_[i0]; dc = ia.DEPTH_BY_CLASS[int(S.pred_class[i0])]
    d1, d2 = front_parts(s0)
    dgrid = np.linspace(LO, HI, 2000); Vg, Rg, Eg, _, _ = ia.objectives(dgrid, s0)
    Fn, _, _ = ia.run_moea(s0, "NSGA-II", SEED, LO, HI); Fm, _, _ = ia.run_moea(s0, "MOPSO-CD", SEED, LO, HI)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].plot(dgrid, Rg, c="#2E5E8C")
    ax[0].axvline(d1, ls="-.", c="0.4", lw=0.9, label=f"end of R = 1 plateau ({d1:.2f} mm)")
    ax[0].axvline(ia.d_star(s0), ls="--", c="#C0392B", lw=0.9, label=f"d* stress removed ({ia.d_star(s0):.2f} mm)")
    if s0["dr0"] / s0["ea"] <= HI:
        ax[0].axvline(s0["dr0"] / s0["ea"], ls="--", c="#7D3C98", lw=0.9, label=f"drainage onset ({s0['dr0']/s0['ea']:.2f} mm)")
    ax[0].axvline(dc, ls=":", c="k", lw=1.1, label=f"class-anchored depth ({dc:.0f} mm)")
    ax[0].set_xlabel("Gross depth d (mm)"); ax[0].set_ylabel("Risk index R"); ax[0].set_ylim(-0.05, 1.3)
    ax[0].legend(frameon=False, fontsize=7, loc="upper right")
    ax[1].plot(Vg, Rg, c="0.8", lw=4, label="all depths in [5, 80] mm")
    seg = (dgrid > d1) & (dgrid <= d2)
    ax[1].plot(Vg[seg], Rg[seg], c="#2E5E8C", lw=1.5, label="exact Pareto front")
    ax[1].scatter([Vg[0]], [Rg[0]], s=45, c="#2E5E8C", zorder=4, label="isolated Pareto point (5 mm)")
    ax[1].scatter(Fn[:, 0], Fn[:, 1], s=12, c="#E0A030", label="NSGA-II", zorder=3)
    ax[1].scatter(Fm[:, 0], Fm[:, 1], s=8, marker="x", c="#4C9F70", label="MOPSO-CD", zorder=3)
    ax[1].set_xlabel("Gross water V (m³)"); ax[1].set_ylabel("Risk index R"); ax[1].legend(frameon=False, fontsize=7)
    ax[2].plot(Vg, Eg, c="#7D3C98"); ax[2].set_xlabel("Gross water V (m³)"); ax[2].set_ylabel("Pumping energy E (kWh)")
    ax[2].set_title(f"E = {1000*9.81*s0['H']/(s0['eta']*3.6e6):.3f} kWh/m³ × V", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FD, "fig_exact_front_example.png"), dpi=300); plt.close()

    cols = ["#4C9F70", "#E0A030", "#C0392B"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for k in range(3):
        ss = S[S.pred_class == k]; ax[0].scatter(ss.soil_moisture, ss.d_star_mm, s=14, c=cols[k], label=f"predicted {ORDER[k]}")
        ax[0].axhline(ia.DEPTH_BY_CLASS[k], ls=":", c=cols[k], lw=0.9)
    ax[0].axhspan(LO, HI, color="0.93", zorder=-1); ax[0].set_xlabel("Soil_Moisture (%)"); ax[0].set_ylabel("Stress-removal depth d* (mm)")
    ax[0].legend(frameon=False, fontsize=8)
    lab = {"lift_mult": "Static lift", "op_mult": "Operating head", "eta": "Pump efficiency", "ea_add": "Application efficiency",
           "zr_mult": "Root depth", "p_add": "Depletion fraction p", "fc_mult": "Field capacity", "wp_mult": "Wilting point",
           "ky_mult": "Ky", "sm_mode_pct": "Soil_Moisture reading", "map_id": "Class-to-depth map"}
    sa = SA[SA.output == "d_star"].set_index("assumption").rho2.sort_values()
    ax[1].barh([lab[i] for i in sa.index], sa.values, color="#2E5E8C"); ax[1].set_xlabel("ρ² with d* (within scenario)")
    plt.tight_layout(); plt.savefig(os.path.join(FD, "fig_classifier_vs_dstar_and_sensitivity.png"), dpi=300); plt.close()

    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    for a_, m, t in zip(ax, ["hv_ratio", "gd", "igd", "runtime_s"],
                        ["HV / analytic HV (higher is better)", "GD, normalised (lower)", "IGD, normalised (lower)", "Runtime, s (lower)"]):
        a_.boxplot([per[(m, "NSGA-II")].values, per[(m, "MOPSO-CD")].values])
        a_.set_xticks([1, 2]); a_.set_xticklabels(["NSGA-II", "MOPSO-CD"]); a_.set_title(t, fontsize=10)
    fig.suptitle(f"{n_nd} non-degenerate scenarios × {n_seeds} seeds, 2,400 evaluations per run (per-scenario medians)", fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(FD, "fig_moea_benchmark.png"), dpi=300); plt.close()


# ------------------------------------------------------------------ 4. tuning that excludes the 150 scenario records
def stage_retune(n_trials=30):
    import optuna
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    df, num, cat, X_tv, y_tv, X_te, y_te = split()
    sc = scenarios()
    keep = ~X_tv.index.isin(sc.record_id)
    n_in_tv = int((~keep).sum()); n_in_test = int(X_te.index.isin(sc.record_id).sum())
    X_r = X_tv[keep].reset_index(drop=True); y_r = y_tv[keep]
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_r, y_r))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: ia.cv_scores(SEL, ia.suggest(SEL, t), X_r, y_r, splits, num, cat).macro_f1.mean(),
                   n_trials=n_trials, n_jobs=int(os.environ.get("TRIAL_JOBS", 1)))
    bp = ia.suggest(SEL, optuna.trial.FixedTrial(study.best_params))
    m = ia.fit_pipe(SEL, bp, X_r, y_r, num, cat, threads=NJOBS)
    pred = ia.predict(m, sc[df.drop(columns=TARGET).columns])
    test_only = ~X_te.index.isin(sc.record_id)
    out = dict(scenarios_in_train_val=n_in_tv, scenarios_in_test=n_in_test, n_tuning=len(y_r), best_params=bp, cv_macro_f1=study.best_value,
               test_macro_f1=f1_score(y_te, ia.predict(m, X_te), average="macro"),
               scenario_predictions_changed=int((pred != sc.pred_class.values).sum()),
               scenario_accuracy=float((pred == sc.true_class.values).mean()))
    save(out, "R6_retune_without_scenarios.json"); print(json.dumps(out, indent=1, default=str))


# ------------------------------------------------------------------ 5. cases in which the clip R = min(1, .) binds
def stage_sat(n_seeds=10):
    from joblib import Parallel, delayed
    df, num, cat = ia.load()
    pool = df[df.Irrigation_Type != "Rainfed"]
    S_ = {i: ia.scen_params(r) for i, r in pool.iterrows()}
    binds = [i for i in S_ if d_sat(S_[i]) > LO]
    disc = [i for i in binds if nondegenerate(S_[i]) and front_parts(S_[i])[0] > LO + 1e-9]
    single = [i for i in binds if not nondegenerate(S_[i])]
    res = Parallel(n_jobs=NJOBS)(delayed(moea_job)(i, S_[i], a, SEED + k) for i in disc for a in ("NSGA-II", "MOPSO-CD") for k in range(n_seeds))
    recs = []
    for r in res:
        s = S_[r["scenario"]]; _, Fref = ref_front(s)
        d = ia.indicators(r["F"], Fref, Fref.min(0), Fref.max(0))
        d.update(hv_ratio=d["hv"] / hv_exact(s), algorithm=r["algorithm"], scenario=r["scenario"],
                 has_lower_point=bool(r["F"][:, 0].min() <= Fref[:, 0].min() * 1.02))
        recs.append(d)
    B = pd.DataFrame(recs); B.to_csv(os.path.join(TD, "R7_disconnected_front_runs.csv"), index=False)
    # worked example: flowering maize on clay, surface irrigation, lowest observed Soil_Moisture
    ex = dict(Soil_Type="Clay", Crop_Type="Maize", Crop_Growth_Stage="Flowering", Irrigation_Type="Canal",
              Water_Source="Groundwater", Field_Area_hectare=1.0, Soil_Moisture=float(df.Soil_Moisture.min()))
    s = ia.scen_params(ex)
    out = dict(pool=len(pool), n_clip_binds=len(binds), n_point_plus_segment=len(disc), n_single_point_due_to_clip=len(single),
               crops_affected=pool.loc[binds, "Crop_Type"].value_counts().to_dict(),
               max_soil_moisture_affected=float(pool.loc[binds, "Soil_Moisture"].max()) if binds else None,
               example=dict(sm=ex["Soil_Moisture"], taw=s["taw"], raw=s["raw"], dr0=s["dr0"], d_sat=d_sat(s), d_star=ia.d_star(s),
                            d_drain=s["dr0"] / s["ea"], R5=float(ia.objectives(5, s)[1]), R_sat=float(ia.objectives(d_sat(s), s)[1]),
                            R_end=float(ia.objectives(min(ia.d_star(s), HI), s)[1])),
               benchmark=B.groupby("algorithm")[["hv_ratio", "igd", "has_lower_point"]].mean().to_dict() if len(B) else None)
    save(out, "R7_saturation.json"); print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="rule,calib,moo,sat,retune")
    a, _ = ap.parse_known_args()
    st = a.stage.split(",")
    for name, f in (("rule", stage_rule), ("calib", stage_calib), ("moo", stage_moo), ("sat", stage_sat), ("retune", stage_retune)):
        if name in st:
            t0 = time.time(); print("=== STAGE", name, flush=True); f(); print("stage", name, round(time.time() - t0), "s", flush=True)
    save(ia.versions(), "versions_pareto_rule.json")
