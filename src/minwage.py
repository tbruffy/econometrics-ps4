#!/usr/bin/env python3
"""Reproduce Problem 4 using the supplied Card--Krueger restaurant data.

From the repository root, run
    python src/minwage.py

All models use the same complete-case, balanced sample. Results are written
under results/; the original data are read without alteration.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATADIR = ROOT / "data"
OUTDIR = ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)
source = pd.read_csv(DATADIR / "minwage.txt", sep=r"\s+", na_values=".")
required = ["wagest", "empft", "emppt", "nmgrs",
            "wagest2", "empft2", "emppt2", "nmgrs2"]
assert source.shape == (410, 11)
assert set(source["state"].unique()) == {0, 1}
assert set(source["chain"].unique()) == {1, 2, 3, 4}
assert source[["chain", "own", "state"]].notna().all().all()
data = source.dropna(subset=required).copy()
data.insert(0, "restaurant_id", data.index + 1)
assert len(data) == 351
assert (data[["wagest", "wagest2"]] > 0).all().all()
data["fte"] = data["empft"] + data["nmgrs"] + 0.5 * data["emppt"]
data["fte2"] = data["empft2"] + data["nmgrs2"] + 0.5 * data["emppt2"]
data["change_fte"] = data["fte2"] - data["fte"]
# Card and Krueger (1994), AER p.779: proportional initial wage shortfall,
# measured against the new $5.05 minimum; Pennsylvania is always assigned 0.
data["gap"] = data["state"] * np.maximum((5.05-data["wagest"])/data["wagest"], 0)
assert (data.loc[data["state"] == 0, "gap"] == 0).all()

means = data.groupby("state").agg(
    restaurants=("state", "size"), fte_before=("fte", "mean"),
    fte_after=("fte2", "mean"), change_fte=("change_fte", "mean"),
    mean_gap=("gap", "mean"))
means.index = pd.Index(["PA", "NJ"], name="state")
means.to_csv(OUTDIR / "minwage_means.csv", float_format="%.12g")
pa, nj = means.loc["PA"], means.loc["NJ"]
dd = float(nj["change_fte"] - pa["change_fte"])
box = pd.DataFrame({
    "row": ["Before", "After", "After minus before"],
    "PA": [pa["fte_before"], pa["fte_after"], pa["change_fte"]],
    "NJ": [nj["fte_before"], nj["fte_after"], nj["change_fte"]],
    "NJ minus PA": [nj["fte_before"]-pa["fte_before"],
                     nj["fte_after"]-pa["fte_after"], dd]})
box.to_csv(OUTDIR / "minwage_did_box.csv", index=False, float_format="%.12g")

def design(frame, terms, controls=False):
    X = pd.DataFrame({"constant": np.ones(len(frame))}, index=frame.index)
    for term in terms:
        X[term] = frame[term].astype(float)
    if controls:
        for chain in (2, 3, 4):
            X[f"chain_{chain}"] = (frame["chain"] == chain).astype(float)
        X["own"] = frame["own"].astype(float)
    return X

records = []
fits = {}
def fit_model(name, response, X, groups=None):
    fit = sm.OLS(response, X).fit()
    if groups is None:
        alternative = fit.get_robustcov_results(cov_type="HC1", use_t=True)
        alt_covariance = "HC1"
    else:
        alternative = fit.get_robustcov_results(
            cov_type="cluster", groups=groups, use_correction=True, use_t=True)
        alt_covariance = "Restaurant cluster CR1"
    # Independent coefficient and classical covariance checks.
    xx, yy = np.asarray(X), np.asarray(response)
    b = np.linalg.lstsq(xx, yy, rcond=None)[0]
    np.testing.assert_allclose(fit.params, b, rtol=1e-9, atol=1e-9)
    u = yy - xx @ b
    direct_cov = (u @ u / fit.df_resid) * np.linalg.inv(xx.T @ xx)
    np.testing.assert_allclose(fit.cov_params(), direct_cov,
                               rtol=1e-8, atol=1e-9)
    for result, covariance in [(fit, "Classical OLS"),
                               (alternative, alt_covariance)]:
        params, bse = np.asarray(result.params), np.asarray(result.bse)
        tvalues, pvalues = np.asarray(result.tvalues), np.asarray(result.pvalues)
        for j, term in enumerate(X.columns):
            records.append({
                "model": name, "term": term, "coefficient": float(params[j]),
                "standard_error": float(bse[j]),
                "t_statistic": float(tvalues[j]),
                "p_value_two_sided": float(pvalues[j]),
                "covariance": covariance, "observations": len(yy),
                "residual_df": int(fit.df_resid),
                "r_squared": float(fit.rsquared)})
    fits[name] = (fit, alternative)
    return fit, alternative

dd_fit, dd_hc1 = fit_model(
    "difference_DD", data["change_fte"], design(data, ["state"]))
np.testing.assert_allclose(dd_fit.params["state"], dd, atol=1e-12)

# A saturated two-period pooled DD gives the identical interaction estimate.
before = data[["restaurant_id", "state", "chain", "own"]].copy()
before["post"] = 0
before["employment"] = data["fte"]
after = data[["restaurant_id", "state", "chain", "own"]].copy()
after["post"] = 1
after["employment"] = data["fte2"]
long = pd.concat([before, after], ignore_index=True)
long["state_post"] = long["state"] * long["post"]
pooled, pooled_cluster = fit_model(
    "pooled_DD", long["employment"],
    design(long, ["state", "post", "state_post"]), long["restaurant_id"])
pooled_controls, _ = fit_model(
    "pooled_DD_level_controls", long["employment"],
    design(long, ["state", "post", "state_post"], controls=True),
    long["restaurant_id"])
np.testing.assert_allclose(pooled.params["state_post"], dd, atol=1e-11)
np.testing.assert_allclose(pooled_controls.params["state_post"], dd, atol=1e-11)
change_controls, change_controls_hc1 = fit_model(
    "difference_DD_controls", data["change_fte"],
    design(data, ["state"], controls=True))

gap_fit, gap_hc1 = fit_model(
    "gap", data["change_fte"], design(data, ["gap"]))
full_fit, full_hc1 = fit_model(
    "gap_state_controls", data["change_fte"],
    design(data, ["gap", "state"], controls=True))
gap_mean = float(nj["mean_gap"])
implied = gap_mean * gap_fit.params["gap"]
# Because GAP is zero in PA, this is the NJ--PA difference in fitted changes.
gap_prediction = gap_fit.predict(design(data, ["gap"]))
np.testing.assert_allclose(
    implied, gap_prediction[data["state"] == 1].mean()
    - gap_prediction[data["state"] == 0].mean(), atol=1e-12)

state_position = list(full_fit.params.index).index("state")
t_state = float(full_fit.tvalues["state"])
p_state = float(full_fit.pvalues["state"])
np.testing.assert_allclose(
    p_state, 2*stats.t.sf(abs(t_state), full_fit.df_resid), atol=1e-14)
summary = {
    "source_rows": len(source), "complete_cases": len(data),
    "dropped_rows": len(source)-len(data), "PA_restaurants": int(pa["restaurants"]),
    "NJ_restaurants": int(nj["restaurants"]), "DD": dd,
    "DD_classical_SE": float(dd_fit.bse["state"]),
    "DD_HC1_SE": float(dd_hc1.bse[1]),
    "pooled_level_controls_DD": float(pooled_controls.params["state_post"]),
    "change_controls_DD": float(change_controls.params["state"]),
    "change_controls_classical_SE": float(change_controls.bse["state"]),
    "NJ_mean_gap": gap_mean,
    "gap_slope": float(gap_fit.params["gap"]),
    "gap_slope_classical_SE": float(gap_fit.bse["gap"]),
    "gap_slope_HC1_SE": float(gap_hc1.bse[1]),
    "gap_implied_NJ_PA_difference": float(implied),
    "conditional_state_coefficient": float(full_fit.params["state"]),
    "conditional_state_classical_SE": float(full_fit.bse["state"]),
    "conditional_state_t": t_state, "conditional_state_df": int(full_fit.df_resid),
    "conditional_state_p": p_state,
    "conditional_state_95_CI": full_fit.conf_int().loc["state"].tolist(),
    "conditional_state_HC1_SE": float(full_hc1.bse[state_position]),
    "conditional_state_HC1_p": float(full_hc1.pvalues[state_position]),
}
pd.DataFrame(records).to_csv(OUTDIR / "minwage_regressions.csv", index=False,
                          float_format="%.12g")
pd.DataFrame([summary]).to_csv(OUTDIR / "minwage_summary.csv", index=False,
                            float_format="%.12g")
data.to_csv(OUTDIR / "minwage_prepared.csv", index=False, float_format="%.12g")
print(json.dumps(summary, indent=2))
