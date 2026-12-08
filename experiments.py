
import sys, json, time, os
os.environ["MPLBACKEND"] = "Agg"
proj, out = sys.argv[1], sys.argv[2]
do_timing = len(sys.argv) > 3 and sys.argv[3] == "timing"
sys.path.insert(0, proj)

import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import norm
import shap
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

from data_generator import generate_samples, classes, features
from expert_system import expert_system, rules, get_matching_rules
from model import train_model
from comparison import compare_models

R = {}
K = list(classes.keys())

def expert_pred(X):
    return X.apply(lambda x: expert_system(x), axis=1)

data = generate_samples(2000)
res = train_model(data)
Xt, Yt = res["X_test"], res["Y_test"]
ep = expert_pred(Xt)
cmp_ = compare_models(res, ep)
c = cmp_["comparison"]
R["A_counts_all"] = data["fault"].value_counts().sort_index().tolist()
R["A_counts_test"] = Yt.value_counts().sort_index().tolist()
R["A_ml_acc"] = cmp_["ml_accuracy"]; R["A_exp_acc"] = cmp_["expert_accuracy"]; R["A_agree"] = cmp_["agreement"]
R["A_n_test"] = len(c); R["A_n_disagree"] = int((~c["agreement"]).sum())
for name, (a, b) in {"actual_ml": ("actual", "ml_prediction"), "actual_exp": ("actual", "expert"), "exp_ml": ("expert", "ml_prediction")}.items():
    R["A_cm_" + name] = confusion_matrix(c[a], c[b], labels=K).tolist()
for name, col in {"ml": "ml_prediction", "exp": "expert"}.items():
    p, r, f, s = precision_recall_fscore_support(c["actual"], c[col], labels=K, zero_division=0)
    R["A_prf_" + name] = {"p": p.tolist(), "r": r.tolist(), "f": f.tolist(), "s": s.tolist()}
    pm, rm, fm, _ = precision_recall_fscore_support(c["actual"], c[col], labels=K, average="macro", zero_division=0)
    R["A_macro_" + name] = [pm, rm, fm]
ml_ok = c["ml_prediction"] == c["actual"]; ex_ok = c["expert"] == c["actual"]
R["A_both_ok"] = int((ml_ok & ex_ok).sum()); R["A_only_ml"] = int((ml_ok & ~ex_ok).sum())
R["A_only_exp"] = int((~ml_ok & ex_ok).sum()); R["A_both_wrong"] = int((~ml_ok & ~ex_ok).sum())
R["A_both_wrong_same"] = int((~ml_ok & ~ex_ok & c["agreement"]).sum())
# liczba aktywowanych regul
nm = Xt.apply(lambda x: len(get_matching_rules(x)), axis=1)
R["A_nmatch_hist"] = nm.value_counts().sort_index().to_dict()
R["A_nmatch_hist"] = {int(k): int(v) for k, v in R["A_nmatch_hist"].items()}
# zgodnosc per klasa prawdziwa
R["A_agree_by_actual"] = {int(k): float(v) for k, v in c.groupby("actual")["agreement"].mean().items()}
# rozbieznosci: pary (ekspert, ML)
dis = c[~c["agreement"]]
R["A_dis_pairs"] = {f"{int(a)}->{int(b)}": int(n) for (a, b), n in dis.groupby(["expert", "ml_prediction"]).size().items()}
# kto ma racje wsrod rozbieznosci
R["A_dis_ml_right"] = int((dis["ml_prediction"] == dis["actual"]).sum())
R["A_dis_exp_right"] = int((dis["expert"] == dis["actual"]).sum())
R["A_dis_none_right"] = int(((dis["ml_prediction"] != dis["actual"]) & (dis["expert"] != dis["actual"])).sum())


prior = [0.4, 0.15, 0.15, 0.15, 0.15]
# kazda klasa: lista (waga, T(mu,s), P, V, I)
spec = {
    0: [(1.0, (54, 6), (5.8, .6), (2.6, .8), (14.5, 1.8))],
    1: [(.4, (85, 4.5), (5.6, .6), (2.8, .8), (16, 1.8)),
        (.4, (66, 6), (5.6, .6), (2.8, .8), (21.5, 1.8)),
        (.2, (86, 4.5), (5.6, .6), (2.8, .8), (21.5, 1.8))],
    2: [(1.0, (73, 3.8), (5.5, .6), (7.1, 1.1), (15.5, 1.7))],
    3: [(1.0, (55, 6), (2.3, .45), (2.5, .8), (14, 1.8))],
    4: [(1.0, (56, 4.5), (3.6, .55), (6.3, 1.0), (13.5, 1.8))],
}
cdf = lambda x, ms: norm.cdf(x, ms[0], ms[1])
sf = lambda x, ms: norm.sf(x, ms[0], ms[1])
def decision_probs(T, P, V, I):
    """P(decyzja = k | podklasa) -- wzory domkniete (cechy niezalezne)"""
    A4 = sf(4.8, V) * cdf(4.5, P)
    p4 = A4
    p1 = (1 - A4) * (1 - cdf(80, T) * cdf(19, I))
    p2 = sf(5.5, V) * sf(4.5, P) * (cdf(80, T) - cdf(65, T)) * cdf(19, I)
    p3 = cdf(4.8, V) * cdf(3, P) * cdf(80, T) * cdf(19, I)
    p0 = 1 - p1 - p2 - p3 - p4
    return np.array([p0, p1, p2, p3, p4])
M = np.zeros((5, 5))   # M[c][k] = P(ekspert = k | klasa c)
for cl, comps in spec.items():
    for w, T, P, V, I in comps:
        M[cl] += w * decision_probs(T, P, V, I)
R["B_M"] = M.tolist()
R["B_expert_acc"] = float(sum(prior[i] * M[i, i] for i in range(5)))
R["B_recall"] = [float(M[i, i]) for i in range(5)]

joint = np.array([[prior[i] * M[i, k] for k in range(5)] for i in range(5)])
R["B_precision"] = [float(joint[k, k] / joint[:, k].sum()) for k in range(5)]
R["B_pred_marginal"] = joint.sum(axis=0).tolist()

big = generate_samples(200000, random_state=7)
bp = expert_pred(big[features])
R["B_mc_expert_acc"] = float(accuracy_score(big["fault"], bp))
Mmc = confusion_matrix(big["fault"], bp, labels=K, normalize="true")
R["B_mc_M"] = Mmc.tolist()
R["B_max_abs_err"] = float(np.abs(Mmc - M).max())

def logpdf_class(df, cl):
    comps = []
    for w, T, P, V, I in spec[cl]:
        lp = (norm.logpdf(df["temperature"], *T) + norm.logpdf(df["pressure"], *P)
              + norm.logpdf(df["vibration"], *V) + norm.logpdf(df["current"], *I) + np.log(w))
        comps.append(lp)
    return np.logaddexp.reduce(np.vstack(comps), axis=0) + np.log(prior[cl])
post = np.column_stack([logpdf_class(big, cl) for cl in K])
bayes_pred = post.argmax(axis=1)
R["B_bayes_acc"] = float(accuracy_score(big["fault"], bayes_pred))
Mb = confusion_matrix(big["fault"], bayes_pred, labels=K, normalize="true")
R["B_bayes_recall"] = np.diag(Mb).tolist()
# ML wytrenowany na duzym zbiorze (granica uczenia)
resb = train_model(big)
R["B_ml_big_acc"] = float(resb["accuracy"])
R["B_ml_big_agree_with_expert"] = float((resb["predictions"] == expert_pred(resb["X_test"]).values).mean())


rows = []
for s in range(30):
    d = generate_samples(2000, random_state=s)
    r = train_model(d)
    e = expert_pred(r["X_test"]).values
    rows.append([s, r["accuracy"], accuracy_score(r["Y_test"], e), float((e == r["predictions"]).mean())])
rows = np.array(rows)
def ci(v):
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    return [float(m), float(sd), float(m - h), float(m + h), float(v.min()), float(v.max())]
R["C_ml"] = ci(rows[:, 1]); R["C_exp"] = ci(rows[:, 2]); R["C_agree"] = ci(rows[:, 3])
diff = rows[:, 1] - rows[:, 2]
R["C_diff"] = ci(diff)
R["C_ttest_p"] = float(stats.ttest_rel(rows[:, 1], rows[:, 2]).pvalue)
R["C_wilcoxon_p"] = float(stats.wilcoxon(rows[:, 1], rows[:, 2]).pvalue)
R["C_raw"] = rows.tolist()


model = res["model"]
expl = shap.TreeExplainer(model)
sv = expl(Xt)
V3 = sv.values                       # (n, 4, 5)
R["D_shape"] = list(V3.shape)
R["D_global"] = np.abs(V3).mean(axis=(0, 2)).tolist()          # jak w explain_model
R["D_per_class"] = np.abs(V3).mean(axis=0).tolist()            # [cecha][klasa]
R["D_mdi"] = dict(zip(features, model.feature_importances_.tolist()))

base = np.array(expl.expected_value)
recon = V3.sum(axis=1) + base
proba = model.predict_proba(Xt)
R["D_additivity_max_err"] = float(np.abs(recon - proba).max())
R["D_base"] = base.tolist()

corr = {}
for ci_, cl in enumerate(model.classes_):
    for fi, f in enumerate(features):
        rho = stats.spearmanr(Xt[f].values, V3[:, fi, ci_]).correlation
        corr[f"{cl}|{f}"] = float(rho)
R["D_spearman"] = corr

rule_feats = {}
for r_ in rules:
    rule_feats.setdefault(r_.fault, set()).update(r_.important_features)
R["D_rule_feats_original"] = {int(k): sorted(v) for k, v in rule_feats.items()}
cond_feats = {1: {"temperature", "current"}, 2: {"temperature", "vibration"}, 3: {"vibration", "pressure"}, 4: {"vibration", "pressure"}}
R["D_rule_feats_condition"] = {int(k): sorted(v) for k, v in cond_feats.items()}
pred_ml = model.predict(Xt)
cls_idx = {cl: i for i, cl in enumerate(model.classes_)}
overlap = {}
for cl in [1, 2, 3, 4]:
    mask = pred_ml == cl
    n = int(mask.sum()); hits_cond = hits_orig = 0; top1_in = 0; full = 0
    for j in np.where(mask)[0]:
        vals = np.abs(V3[j, :, cls_idx[cl]]) if False else V3[j, :, cls_idx[cl]]
        top2 = set(np.array(features)[np.argsort(-vals)[:2]])
        hits_cond += len(top2 & cond_feats[cl]) / 2
        hits_orig += len(top2 & (rule_feats.get(cl, set()) - {""})) / 2
        full += int(top2 == cond_feats[cl])
        top1_in += int(np.array(features)[np.argmax(vals)] in cond_feats[cl])
    overlap[cl] = {"n": n, "p_at2_cond": hits_cond / n if n else None, "p_at2_orig": hits_orig / n if n else None,
                   "exact_top2": full / n if n else None, "top1_in_rule": top1_in / n if n else None}
R["D_overlap"] = overlap

pc = np.abs(V3).mean(axis=0)
R["D_class_top2"] = {int(cl): [features[i] for i in np.argsort(-pc[:, cls_idx[cl]])[:2]] for cl in K}

j = 30
samp = Xt.iloc[[j]]
pj = int(model.predict(samp)[0])
R["D_ex_idx"] = j
R["D_ex_sample"] = samp.iloc[0].to_dict()
R["D_ex_pred"] = pj
R["D_ex_actual"] = int(Yt.iloc[j])
R["D_ex_expert"] = int(expert_system(samp.iloc[0]))
R["D_ex_matching"] = [(int(r_.fault), r_.certainty) for r_ in get_matching_rules(samp.iloc[0])]
R["D_ex_shap"] = dict(zip(features, V3[j, :, cls_idx[pj]].tolist()))
R["D_ex_base"] = float(base[cls_idx[pj]])
R["D_ex_proba"] = float(proba[j, cls_idx[pj]])
R["D_ex_proba_all"] = proba[j].tolist()

#odkrywanie progow
Xtr, Ytr = res["X_train"], res["Y_train"]
E = {}
for cl in [1, 2, 3, 4]:
    dt = DecisionTreeClassifier(max_depth=2, random_state=42).fit(Xtr, (Ytr == cl).astype(int))
    t = dt.tree_
    splits = []
    for node in range(t.node_count):
        if t.children_left[node] != -1:
            splits.append((int(node), features[t.feature[node]], round(float(t.threshold[node]), 2)))
    E[cl] = {"splits": splits, "acc": float(dt.score(Xt, (Yt == cl).astype(int)))}
R["E_trees"] = E
# progi z SHAP
def sign_change(fv, sv_):
    o = np.argsort(fv); fv_, sv__ = fv[o], sv_[o]

    k = max(5, len(fv_) // 25)
    sm = np.convolve(sv__, np.ones(k) / k, mode="valid"); fm = np.convolve(fv_, np.ones(k) / k, mode="valid")
    idx = np.where(np.diff(np.sign(sm)) != 0)[0]
    return [round(float(fm[i]), 2) for i in idx][:4]
sc = {}
for cl, fl in [(1, ["temperature", "current"]), (2, ["vibration", "temperature"]), (3, ["vibration", "pressure"]), (4, ["vibration", "pressure"])]:
    for f in fl:
        fi = features.index(f)
        sc[f"{cl}|{f}"] = sign_change(Xt[f].values, V3[:, fi, cls_idx[cl]])
R["E_shap_zero_cross"] = sc


if do_timing:
    F = []
    for n in [250, 500, 1000, 2000, 4000, 8000]:
        tg, tt, te, ts = [], [], [], []
        for rep in range(3):
            t0 = time.perf_counter(); d = generate_samples(n, random_state=rep); tg.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); r = train_model(d); tt.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); expert_pred(r["X_test"]); te.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); shap.TreeExplainer(r["model"])(r["X_test"]); ts.append(time.perf_counter() - t0)
        F.append({"n": n, "n_test": int(n * .25), "gen": float(np.median(tg)), "train": float(np.median(tt)),
                  "expert": float(np.median(te)), "shap": float(np.median(ts)),
                  "gen_sd": float(np.std(tg, ddof=1)), "train_sd": float(np.std(tt, ddof=1)),
                  "expert_sd": float(np.std(te, ddof=1)), "shap_sd": float(np.std(ts, ddof=1))})
        print("timing", F[-1], flush=True)
    R["F_timing"] = F

    smp = res["X_test"].iloc[0]
    t0 = time.perf_counter()
    for _ in range(2000): expert_system(smp)
    R["F_expert_single_us"] = (time.perf_counter() - t0) / 2000 * 1e6
    one = res["X_test"].iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(100): res["model"].predict(one)
    R["F_ml_single_us"] = (time.perf_counter() - t0) / 100 * 1e6

json.dump(R, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("OK")