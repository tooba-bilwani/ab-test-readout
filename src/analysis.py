"""A/B test read on the Hillstrom e-mail dataset, start to finish.

Run from the repo root:  python src/analysis.py
Writes results/metrics.json, results/effects.png and results/segments.png.
"""

import json
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; we only write files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chisquare, norm, ttest_ind
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

# ---------------------------------------------------------------- constants
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "hillstrom.csv"
RESULTS_DIR = REPO_ROOT / "results"
DATA_URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"

ALPHA, POWER, N_BOOT, SEED = 0.05, 0.80, 5000, 42
ALPHA_PER_COMPARISON = ALPHA / 2  # two e-mails: 97.5% CIs, Holm for p-values
EXPECTED_ROWS = 64_000
MIN_CONVERSIONS = 30  # below this in either arm, a segment cell is flagged
SRM_ALPHA = 0.001  # strict threshold for a sample-ratio alarm
SMD_FLAG = 0.1  # conventional "meaningful imbalance" threshold

CONTROL_ARM, MENS_ARM, WOMENS_ARM = "No E-Mail", "Mens E-Mail", "Womens E-Mail"
EMAIL_ARMS = (MENS_ARM, WOMENS_ARM)
ARM_KEY = {CONTROL_ARM: "control", MENS_ARM: "mens_email", WOMENS_ARM: "womens_email"}
ARM_LABEL = {MENS_ARM: "Mens e-mail", WOMENS_ARM: "Womens e-mail"}
RATE_METRICS = ("conversion", "visit")  # 0/1 outcomes; spend is the third, continuous metric
COLORS = {MENS_ARM: "#0072B2", WOMENS_ARM: "#D55E00"}  # colour-blind safe, one per e-mail

# Segments and interaction contrasts were chosen before looking at outcomes: (family, level, query).
SEGMENTS = (
    ("past_purchase", "mens-only", "mens == 1 and womens == 0"),
    ("past_purchase", "womens-only", "mens == 0 and womens == 1"),
    ("past_purchase", "both", "mens == 1 and womens == 1"),
    ("newbie", "new customer", "newbie == 1"),
    ("newbie", "existing customer", "newbie == 0"),
)
FAMILY_LABEL = {"past_purchase": "Past purchase", "newbie": "Customer tenure"}
# (family, level A, level B): the interaction asks whether lift(A) differs from lift(B).
INTERACTION_PAIRS = (("past_purchase", "mens-only", "womens-only"), ("newbie", "new customer", "existing customer"))

# ---------------------------------------------------------------- helpers
def power_two_proportions(p_base, delta, n_per_arm, alpha):
    """Power of a two-sided two-sample z-test: pooled variance under the null, unpooled under the alternative."""
    p_alt = p_base + delta
    p_bar = (p_base + p_alt) / 2
    se_null = np.sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
    se_alt = np.sqrt((p_base * (1 - p_base) + p_alt * (1 - p_alt)) / n_per_arm)
    return norm.cdf((abs(delta) - norm.ppf(1 - alpha / 2) * se_null) / se_alt)

def mde_two_proportions(p_base, n_per_arm, alpha, power):
    """Smallest absolute lift over p_base that reaches the requested power (solved numerically)."""
    eps = 1e-9
    return brentq(lambda d: power_two_proportions(p_base, d, n_per_arm, alpha) - power, eps, 1 - p_base - eps)

def compare_rate(treated, control, metric, alpha):
    """Treated minus control rate: Newcombe CI, pooled z-test p-value, unpooled SE, relative lift."""
    x_t, n_t = int(treated[metric].sum()), len(treated)
    x_c, n_c = int(control[metric].sum()), len(control)
    p_t, p_c = x_t / n_t, x_c / n_c
    ci_low, ci_high = confint_proportions_2indep(x_t, n_t, x_c, n_c, method="newcomb", compare="diff", alpha=alpha)
    return {
        "rate_t": p_t, "rate_c": p_c, "diff": p_t - p_c,
        "se": np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c),  # unpooled; used by the interaction tests
        "ci_low": ci_low, "ci_high": ci_high, "ci_level": 1 - alpha,
        "p_value": proportions_ztest([x_t, x_c], [n_t, n_c])[1],  # pooled variance
        "rel_lift": p_t / p_c - 1,
    }

def bootstrap_means(y, n_boot, rng):
    """Means of n_boot with-replacement resamples of y, built in chunks to bound memory."""
    rows_per_chunk = max(1, 5_000_000 // y.size)
    means = np.empty(n_boot)
    for start in range(0, n_boot, rows_per_chunk):
        stop = min(start + rows_per_chunk, n_boot)
        means[start:stop] = y[rng.integers(0, y.size, size=(stop - start, y.size))].mean(axis=1)
    return means

def bootstrap_diff(y_t, y_c, alpha):
    """Percentile bootstrap for mean(y_t) - mean(y_c); each arm is resampled independently at its own size."""
    rng = np.random.default_rng(SEED)
    diffs = bootstrap_means(y_t, N_BOOT, rng) - bootstrap_means(y_c, N_BOOT, rng)
    ci_low, ci_high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": y_t.mean() - y_c.mean(), "se": diffs.std(ddof=1), "ci_low": ci_low, "ci_high": ci_high,
            "ci_level": 1 - alpha}

# One-line formatting and selection helpers.
def arm(frame, name): return frame[frame["segment"] == name]
def pp(value): return f"{100 * value:+.2f} pp"
def ci_text(res): return f"[{100 * res['ci_low']:+.2f}, {100 * res['ci_high']:+.2f}] pp, {100 * res['ci_level']:g}% CI"
def holm(pvalues): return multipletests(pvalues, method="holm")[1]  # Holm-adjusted p-values, in input order

print("\n=== 0. Load and sanity-check ===")
if not DATA_PATH.exists():
    print(f"{DATA_PATH} not found, downloading {DATA_URL}")
    try:
        raw = urllib.request.urlopen(DATA_URL, timeout=60).read()
    except OSError as err:  # URLError and timeouts are both OSError
        raise SystemExit(f"Could not download {DATA_URL}: {err}\nSave the CSV as {DATA_PATH} and re-run.")
    DATA_PATH.parent.mkdir(exist_ok=True)
    DATA_PATH.write_bytes(raw)
df = pd.read_csv(DATA_PATH)

n_nulls = int(df.isna().sum().sum())
if len(df) != EXPECTED_ROWS or n_nulls:
    raise ValueError(f"Expected {EXPECTED_ROWS} rows and no nulls, got {len(df)} rows and {n_nulls} nulls")
# "Bought" is defined as conversion == 1, so spend must be positive exactly when conversion is 1.
mismatch = int(((df["spend"] > 0) != (df["conversion"] == 1)).sum())
if mismatch:
    raise ValueError(f"{mismatch} rows have spend > 0 disagreeing with conversion == 1")
arm_counts = df["segment"].value_counts()
# No customer id, so identical rows cannot be told apart from repeat customers. Count them, drop nothing.
dupes = df[df.duplicated()]
min_history = df["history"].min()
duplicates = {"duplicate_rows": len(dupes), "duplicate_rows_with_purchase": int((dupes["conversion"] != 0).sum()),
              "duplicate_rows_at_minimum_history": int((dupes["history"] == min_history).sum()),
              "minimum_history": min_history,
              "share_of_all_rows_with_minimum_history": (df["history"] == min_history).mean()}
print(f"Rows {len(df):,}, nulls {n_nulls}, rows where (spend > 0) disagrees with (conversion = 1): {mismatch}. "
      "Arms: " + ", ".join(f"{a} {n:,}" for a, n in arm_counts.items()))
print(f"Exact duplicate rows: {len(dupes):,}, with a purchase: {duplicates['duplicate_rows_with_purchase']:,}, "
      f"at the minimum history value ({min_history}): {duplicates['duplicate_rows_at_minimum_history']:,}. None are dropped.")
data_block = {"rows": len(df), "nulls": n_nulls, "arm_counts": {ARM_KEY[a]: int(n) for a, n in arm_counts.items()},
              "rows_spend_positive_disagrees_with_conversion": mismatch, "duplicates": duplicates,
              "grain": "one row per customer; randomised at customer level; no customer id in the file"}
groups = {name: arm(df, name) for name in ARM_KEY}  # control first, then the two e-mails
control = groups[CONTROL_ARM]

print("\n=== 1. Design ===")
n_per_arm = int(arm_counts.min())  # smallest arm: conservative
design = {
    "primary_metric": "conversion", "secondary_metrics": ["visit", "spend"],
    "comparisons": [f"{a} vs {CONTROL_ARM}" for a in EMAIL_ARMS], "family_size": 2,
    "alpha_family": ALPHA, "alpha_per_comparison": ALPHA_PER_COMPARISON, "ci_level_per_comparison": 1 - ALPHA_PER_COMPARISON,
    "p_value_adjustment": "Holm across the two e-mail arms, within each metric",
    "power": POWER, "n_per_arm_used": n_per_arm, "mde": {},
}
for metric in RATE_METRICS:  # the control group stands in for the pre-launch baseline
    baseline = control[metric].mean()
    mde = mde_two_proportions(baseline, n_per_arm, ALPHA_PER_COMPARISON, POWER)
    design["mde"][metric] = {"baseline_rate": baseline, "mde_abs": mde, "mde_relative": mde / baseline}
    print(f"MDE for {metric}: {pp(mde)} on a {100 * baseline:.2f}% baseline "
          f"({100 * mde / baseline:.0f}% relative), {POWER:.0%} power, n = {n_per_arm:,} per arm.")

print("\n=== 2. Was the split fair? ===")
chi2, srm_p = chisquare([len(g) for g in groups.values()])  # default expectation: equal thirds
print(f"Sample ratio vs equal thirds: chi2 = {chi2:.2f}, p = {srm_p:.3f}")
# Pre-treatment columns; the two categorical ones become one 0/1 column per level.
pre = pd.concat([df[["recency", "history", "mens", "womens", "newbie"]],
                 pd.get_dummies(df[["zip_code", "channel"]], dtype=float)], axis=1)
smd = {}  # standardised mean difference: gap in means over the pooled SD
for name in EMAIL_ARMS:
    t, c = pre[df["segment"] == name], pre[df["segment"] == CONTROL_ARM]
    smd[ARM_KEY[name]] = ((t.mean() - c.mean()) / np.sqrt((t.var() + c.var()) / 2)).to_dict()
worst, worst_col, worst_arm = 0.0, None, None  # the largest gap across every column and both e-mails
for a, cols in smd.items():
    for col, v in cols.items():
        if abs(v) > worst:
            worst, worst_col, worst_arm = abs(v), col, a
print(f"Balance on {pre.shape[1]} pre-treatment columns: max |SMD| = {worst:.3f} ({worst_col}, {worst_arm}); "
      f"flag threshold {SMD_FLAG}.")
fairness = {
    "srm": {"chi2": chi2, "df": 2, "p_value": srm_p, "alarm_threshold": SRM_ALPHA, "alarm": srm_p < SRM_ALPHA},
    "smd": smd, "max_abs_smd": worst, "max_abs_smd_covariate": worst_col, "max_abs_smd_arm": worst_arm,
    "smd_flag_threshold": SMD_FLAG, "any_smd_above_threshold": worst > SMD_FLAG,
}

print("\n=== 3. Effects versus no e-mail ===")
effects = {"ci_level": 1 - ALPHA_PER_COMPARISON, "comparison_family_size": 2,
           "family_definition": "two e-mails, within one metric"}
for metric in RATE_METRICS:
    per_arm = {ARM_KEY[a]: compare_rate(groups[a], control, metric, ALPHA_PER_COMPARISON) for a in EMAIL_ARMS}
    for res, p_adj in zip(per_arm.values(), holm([r["p_value"] for r in per_arm.values()])):
        res["p_value_holm"] = p_adj
        if metric == "conversion":  # incremental conversions per 10,000 e-mails sent
            res["incremental_conversions_per_10k_emails"] = {
                "estimate": 10_000 * res["diff"], "ci_low": 10_000 * res["ci_low"],
                "ci_high": 10_000 * res["ci_high"], "ci_level": res["ci_level"]}
    effects[metric] = per_arm
    for a in EMAIL_ARMS:
        res = per_arm[ARM_KEY[a]]
        print(f"{metric:>10}  {ARM_LABEL[a]:<14} {pp(res['diff'])} {ci_text(res)}; relative {100 * res['rel_lift']:+.0f}%; "
              f"p = {res['p_value']:.2g}, Holm p = {res['p_value_holm']:.2g}")

# Spend is zero for 99% of customers and heavy-tailed for the rest, so the interval is a bootstrap.
per_arm = {}
for a in EMAIL_ARMS:
    y_t, y_c = groups[a]["spend"].to_numpy(dtype=float), control["spend"].to_numpy(dtype=float)
    per_arm[ARM_KEY[a]] = {"bootstrap": bootstrap_diff(y_t, y_c, ALPHA_PER_COMPARISON),
                           "welch": {"p_value": ttest_ind(y_t, y_c, equal_var=False).pvalue}, "n_boot": N_BOOT}
for res, p_adj in zip(per_arm.values(), holm([r["welch"]["p_value"] for r in per_arm.values()])):
    res["p_value_welch_holm"] = p_adj
    res["incremental_spend_per_email_sent"] = {k: res["bootstrap"][k] for k in ("diff", "ci_low", "ci_high", "ci_level")}
effects["spend"] = per_arm
for a in EMAIL_ARMS:
    res = per_arm[ARM_KEY[a]]
    b = res["bootstrap"]
    print(f"{'spend':>10}  {ARM_LABEL[a]:<14} ${b['diff']:+.3f} per customer [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}] $, "
          f"bootstrap CI; Welch p = {res['welch']['p_value']:.2g}, Holm p = {res['p_value_welch_holm']:.2g}")
print("Spend is revenue per e-mail sent, before any cost of sending or of goods.")

print("\n=== 4. Where the spend lift comes from (descriptive) ===")
buyers = df[df["conversion"] == 1].groupby("segment")["spend"].agg(["count", "mean"])
spend_among_buyers = {
    "caveat": "This conditions on a post-treatment outcome (who chose to buy), so it is a description of "
              "the spend lift, not a causal estimate.",
    "per_arm": {ARM_KEY[name]: {"customers": len(frame), "buyers": int(buyers.loc[name, "count"]),
                                "conversion_rate": frame["conversion"].mean(),
                                "mean_spend_among_buyers": buyers.loc[name, "mean"]} for name, frame in groups.items()},
}
print(pd.DataFrame(spend_among_buyers["per_arm"]).T.astype({"customers": int, "buyers": int}).round(4))
print("Caveat:", spend_among_buyers["caveat"])

print("\n=== 5. Pre-specified segments ===")
cells = {}
for family, level, query in SEGMENTS:
    sub = df.query(query)
    cells.setdefault(family, {})[level] = {}
    for a in EMAIL_ARMS:
        treated, ctrl = arm(sub, a), arm(sub, CONTROL_ARM)
        cell = {"n_email": len(treated), "n_control": len(ctrl),
                "conversions_email": int(treated["conversion"].sum()), "conversions_control": int(ctrl["conversion"].sum())}
        # The 30-conversion rule is about conversions; visit counts are far larger and are not flagged.
        cell["conversion_too_few_to_read"] = min(cell["conversions_email"], cell["conversions_control"]) < MIN_CONVERSIONS
        for metric in RATE_METRICS:
            cell[metric] = compare_rate(treated, ctrl, metric, ALPHA_PER_COMPARISON)
        cells[family][level][ARM_KEY[a]] = cell
        print(f"{level:<18} {ARM_LABEL[a]:<14} n = {cell['n_email']:>6,} vs {cell['n_control']:>6,}; "
              f"conversion {pp(cell['conversion']['diff'])} {ci_text(cell['conversion'])}; "
              f"visit {pp(cell['visit']['diff'])}" + ("  <- too few conversions to read" if cell["conversion_too_few_to_read"] else ""))

# Interaction: does the absolute lift differ between two segments? z-test on the difference, unpooled SEs.
# Each metric is one Holm family of four tests; the CI on the difference is at 1 - ALPHA / 4.
interactions = {}
for metric in RATE_METRICS:
    tests = []
    for a in EMAIL_ARMS:
        for family, level_a, level_b in INTERACTION_PAIRS:
            ca, cb = cells[family][level_a][ARM_KEY[a]], cells[family][level_b][ARM_KEY[a]]
            lift_a, lift_b = ca[metric]["diff"], cb[metric]["diff"]
            se_diff = np.hypot(ca[metric]["se"], cb[metric]["se"])
            z = (lift_a - lift_b) / se_diff
            tests.append({
                "se_difference": se_diff, "email": ARM_KEY[a], "contrast": f"{level_a} vs {level_b}",
                "lift_a": lift_a, "lift_b": lift_b, "difference_in_lift": lift_a - lift_b,
                "z": z, "p_value": 2 * norm.sf(abs(z)),
                "involves_too_few_conversions": ca["conversion_too_few_to_read"] or cb["conversion_too_few_to_read"],
            })
    ci_level = 1 - ALPHA / len(tests)
    z_crit = norm.isf((1 - ci_level) / 2)
    print(f"Interaction tests on {metric} (Holm across {len(tests)}):")
    for t, p_adj in zip(tests, holm([t["p_value"] for t in tests])):
        t["p_value_holm"] = p_adj
        t["ci_low"] = t["difference_in_lift"] - z_crit * t["se_difference"]
        t["ci_high"] = t["difference_in_lift"] + z_crit * t["se_difference"]
        t["ci_level"] = ci_level
        print(f"  {t['email']:<13} {t['contrast']:<34} difference {pp(t['difference_in_lift'])} {ci_text(t)}; "
              f"p = {t['p_value']:.3f}, Holm p = {t['p_value_holm']:.3f}")
    interactions[metric] = {"family_size": len(tests),
                            "family_definition": "two e-mails × two contrasts, within one metric", "tests": tests}
segments = {
    "ci_level": 1 - ALPHA_PER_COMPARISON,
    "ci_note": "Cell CIs use the per-comparison level and are not corrected for the number of segments; "
               "the interaction tests below are the formal heterogeneity check.",
    "min_conversions_per_arm": MIN_CONVERSIONS,
    "interaction_family_note": "The 'both' segment (bought mens and womens last year) is reported as a cell but is in "
                               "no interaction contrast because it is too small to test.",
    "definitions": {f"{family}/{level}": query for family, level, query in SEGMENTS},
    "cells": cells,
    "interactions": interactions,
}

print("\n=== 6. Mens e-mail vs Womens e-mail (secondary, exploratory) ===")
head_to_head = {"label": "Secondary and exploratory: not part of the Holm family, no multiplicity correction",
                "direction": f"{MENS_ARM} minus {WOMENS_ARM}", "ci_level": 1 - ALPHA}
for metric in RATE_METRICS:
    res = head_to_head[metric] = compare_rate(groups[MENS_ARM], groups[WOMENS_ARM], metric, ALPHA)
    print(f"{metric:>10}  {pp(res['diff'])} {ci_text(res)}; p = {res['p_value']:.2g}")

RESULTS_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11})

def label(value, unit):
    """Axis label text; '$' is escaped because a pair of them would render as math."""
    return f"{'+' if value >= 0 else '-'}\\${abs(value):.2f}" if unit == "$" else f"{value:+.2f}"

# Chart 1: lift versus no e-mail, one panel per metric.
panels = (  # (metric, title, axis label, unit, scale)
    ("conversion", "Conversion (primary)", "Lift vs no e-mail (percentage points)", "pp", 100),
    ("visit", "Site visit", "Lift vs no e-mail (percentage points)", "pp", 100),
    ("spend", "Spend per customer", "Lift vs no e-mail ($ per customer)", "$", 1),
)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), facecolor="white")
for ax, (metric, title, ylabel, unit, scale) in zip(axes, panels):
    ax.spines[["top", "right"]].set_visible(False)
    bounds = [0.0]  # every CI end, so the axis fits them all
    for i, a in enumerate(EMAIL_ARMS):
        res = effects[metric][ARM_KEY[a]]
        res = res.get("bootstrap", res)  # spend keeps its CI under "bootstrap"
        est, lo, hi = scale * res["diff"], scale * res["ci_low"], scale * res["ci_high"]
        bounds += [lo, hi]
        ax.errorbar(i * 2.2, est, yerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[a], capsize=5, markersize=8, lw=2)
        suffix = " pp" if unit == "pp" else ""
        ax.annotate(f"{label(est, unit)}{suffix}\n[{label(lo, unit)}, {label(hi, unit)}]{suffix}", (i * 2.2, est),
                    xytext=(12, 0), textcoords="offset points", va="center", color=COLORS[a])
    ax.axhline(0, color="#444444", lw=1)
    pad = 0.12 * (max(bounds) - min(bounds))
    ax.set_ylim(min(bounds) - pad, max(bounds) + pad)
    ax.set_xlim(-0.6, 5.0)
    ax.set_xticks([0, 2.2], [ARM_LABEL[a] for a in EMAIL_ARMS])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
fig.suptitle(f"Lift versus no e-mail, by metric (bars show {100 * effects['ci_level']:g}% confidence intervals)",
             x=0.01, ha="left")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "effects.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Chart 2: conversion lift by segment; hollow markers = fewer than 30 conversions in an arm.
fig, ax = plt.subplots(figsize=(10, 5.6), facecolor="white")
ax.spines[["top", "right"]].set_visible(False)
any_flagged = False
bounds = [0.0]
for row, (family, level, _) in enumerate(SEGMENTS):
    for k, a in enumerate(EMAIL_ARMS):
        cell = cells[family][level][ARM_KEY[a]]
        conv = cell["conversion"]
        est, lo, hi = 100 * conv["diff"], 100 * conv["ci_low"], 100 * conv["ci_high"]
        bounds += [lo, hi]
        flagged = cell["conversion_too_few_to_read"]
        any_flagged |= flagged
        y = row + (k - 0.5) * 0.36
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color=COLORS[a], capsize=4, markersize=8, lw=2,
                    markerfacecolor="white" if flagged else COLORS[a])
        ax.annotate(f"{est:+.2f} pp" + ("  (under 30 conversions)" if flagged else ""), (hi, y), xytext=(8, 0),
                    textcoords="offset points", va="center", color=COLORS[a], fontsize=10)
ax.axvline(0, color="#444444", lw=1)
span = max(bounds) - min(bounds)
ax.set_xlim(min(bounds) - 0.08 * span, max(bounds) + 0.45 * span)
ax.set_ylim(len(SEGMENTS) - 0.5, -0.5)  # first segment at the top
ytick_labels = []
for family, level, _ in SEGMENTS:
    n_control = cells[family][level]["mens_email"]["n_control"]
    ytick_labels.append(f"{FAMILY_LABEL[family]}: {level}\n(no e-mail group n = {n_control:,})")
ax.set_yticks(range(len(SEGMENTS)), ytick_labels)
ax.set_xlabel("Conversion lift vs no e-mail (percentage points)")
handles = [plt.Line2D([], [], marker="o", color=COLORS[a], lw=2, label=ARM_LABEL[a]) for a in EMAIL_ARMS]
if any_flagged:
    handles.append(plt.Line2D([], [], marker="o", color="#444444", markerfacecolor="white", lw=2,
                              label=f"fewer than {MIN_CONVERSIONS} conversions in an arm"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(handles), frameon=False)
ax.set_title(f"Conversion lift by pre-specified segment (bars show {100 * segments['ci_level']:g}% confidence intervals)",
             loc="left")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "segments.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

results = {
    "constants": {
        "alpha": ALPHA, "alpha_per_comparison": ALPHA_PER_COMPARISON, "power": POWER, "n_boot": N_BOOT, "seed": SEED,
        "primary_metric": "conversion", "arms": {"control": CONTROL_ARM, "emails": list(EMAIL_ARMS)},
        "min_conversions_per_arm_in_segment": MIN_CONVERSIONS, "srm_alarm_p": SRM_ALPHA, "smd_flag": SMD_FLAG,
        "units": "rates and differences in rates are fractions (0.01 = 1 percentage point); spend in dollars",
    },
    "data": data_block, "design": design, "fairness": fairness, "effects": effects,
    "spend_among_buyers": spend_among_buyers, "segments": segments, "head_to_head": head_to_head,
}
# numpy numbers become plain Python ones, and every float is rounded to 6 significant digits.
as_text = json.dumps(results, default=lambda x: x.item())
rounded = json.loads(as_text, parse_float=lambda text: float(f"{float(text):.6g}"))
with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(rounded, f, indent=2)
print(f"Wrote {RESULTS_DIR / 'metrics.json'}, effects.png, segments.png")
