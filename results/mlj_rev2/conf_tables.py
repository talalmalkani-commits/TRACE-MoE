import pandas as pd, sys
pref, name = sys.argv[1], sys.argv[2]
A = pd.read_csv(f"{pref}_conformal_per_finding.csv")
t = A[(A.model == "trace")]
rows = ["| Finding | Cal. pos. | Test pos. | Coverage α=0.10 [95% CI] | Automated | Missed pos. | Coverage α=0.05 | Missed pos. α=0.05 | Coverage α=0.20 | Automated α=0.20 |", "|:---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|"]
for l in t.label.unique():
    g = {a: t[(t.label == l) & (t.alpha == a)].iloc[0] for a in [0.05, 0.10, 0.20]}
    r = g[0.10]
    fin = "" if r.finite_in_seeds == r.n_seeds else f" (∞ in {int(r.n_seeds - r.finite_in_seeds)} seeds)"
    rows.append(f"| {l} | {r.n_cal_pos:.0f} | {r.n_test_pos:.0f} | {r.coverage_pos:.2f} [{r.cov_lo:.2f}, {r.cov_hi:.2f}]{fin} | {r.automation:.2f} | {r.missed_pos_rate:.3f} | {g[0.05].coverage_pos:.2f} | {g[0.05].missed_pos_rate:.3f} | {g[0.20].coverage_pos:.2f} | {g[0.20].automation:.2f} |")
G = pd.read_csv(f"{pref}_conformal_alpha_grid.csv", header=[0, 1], index_col=[0, 1])
for a in [0.05, 0.10, 0.20]:
    for mdl, mn in [("trace", "TRACE-MoE"), ("baseline", "ConvNeXt-T")]:
        r = G.loc[(mdl, a)]
        rows.append(f"| *Mean, {mn}, α={a:.2f}* | | | {r[('coverage_pos','mean')]:.3f} (SD {r[('coverage_pos','std')]:.3f}) | {r[('automation','mean')]:.3f} | {r[('missed_pos_rate','mean')]:.3f} | | | | |")
open(f"/tmp/rev2/table_conf_{name}.md", "w").write("\n".join(rows)); print("\n".join(rows))
S = pd.read_csv(f"{pref}_equal_deferral.csv")
lab = {"margin": "Distance to threshold", "entropy": "Predictive entropy", "aleatoric": "Aleatoric", "epistemic": "Epistemic (MC dropout)", "conflict": "Expert conflict", "random": "Random"}
rows = ["| Model | Deferral score | Error, 5% deferred | Error, 10% | Error, 20% | Missed pos., 10% deferred |", "|:---|:---|:-:|:-:|:-:|:-:|"]
for mdl, mn in [("trace", "TRACE-MoE"), ("baseline", "ConvNeXt-T")]:
    for sc in ["margin", "entropy", "aleatoric", "epistemic", "conflict", "random"]:
        g = S[(S.model == mdl) & (S.score == sc)]
        if not len(g):
            continue
        e = {d: g[g.defer == d].iloc[0] for d in [0.05, 0.10, 0.20]}
        rows.append(f"| {mn} | {lab[sc]} | {e[0.05].sel_error_mean:.3f} | {e[0.10].sel_error_mean:.3f} | {e[0.20].sel_error_mean:.3f} | {e[0.10].sel_missed_pos_mean:.2f} |")
open(f"/tmp/rev2/table_defer_{name}.md", "w").write("\n".join(rows)); print("\n".join(rows))
