"""CelebA: does the conformal coverage failure follow the calibration-vs-test prevalence shift?
usage: python analysis/celeba_prevalence_shift.py <FigData_celeba_prevalence.csv> results/celeba/conformal_per_attribute.csv <out.csv>"""
import sys
import pandas as pd
from scipy.stats import mannwhitneyu

prev = pd.read_csv(sys.argv[1], index_col=0)
prev.index = [i.replace(" ", "_") for i in prev.index]
conf = pd.read_csv(sys.argv[2]).set_index("attribute")
conf["outside_beta_range"] = (conf.coverage_mean < conf.beta_low) | (conf.coverage_mean > conf.beta_high)
j = prev.join(conf[["coverage_mean", "beta_low", "beta_high", "outside_beta_range"]])
j["abs_diff"] = j["diff"].abs()
j = j.sort_values("abs_diff", ascending=False)
j.to_csv(sys.argv[3])
out, ins = j[j.outside_beta_range].abs_diff, j[~j.outside_beta_range].abs_diff
print("outside:", len(out), "median |diff|", round(out.median(), 4), "inside median", round(ins.median(), 4))
print("Mann-Whitney", mannwhitneyu(out, ins, alternative="two-sided"))
print("top-7 by |diff| all outside:", bool(j.head(7).outside_beta_range.all()))
