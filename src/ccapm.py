#!/usr/bin/env python3
"""Two-step CCAPM GMM: independent moments and Bartlett HAC(5).

From the repository root, run
    python src/ccapm.py
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
import statsmodels
from statsmodels.sandbox.regression.gmm import GMM

ROOT = Path(__file__).resolve().parents[1]
SCALE = 10000.0  # A common scalar preserves both GMM criteria's minimizers.


def moment_covariance(moments, lag=0):
    """Centered covariance or Bartlett long-run covariance, divided by n."""
    u = moments - moments.mean(axis=0)
    n = len(u)
    S = u.T @ u / n
    for j in range(1, lag + 1):
        Gamma = u[j:].T @ u[:-j] / n
        S += (1 - j / (lag + 1)) * (Gamma + Gamma.T)
    return (S + S.T) / 2


class CCAPM(GMM):
    def __init__(self, consumption, returns, instruments):
        self.log_c = np.log(consumption)
        self.returns = returns
        self.Z = instruments
        self.stages = []
        super().__init__(returns, consumption[:, None], instruments,
                         k_moms=4, k_params=2)
        self.set_param_names(["beta", "gamma"])

    def momcond(self, params):
        beta, gamma = params
        error = beta * self.returns * np.exp(-gamma * self.log_c) - 1
        return SCALE * error[:, None] * self.Z

    def gradient_momcond(self, params, **kwargs):
        beta, gamma = params
        marginal = self.returns * np.exp(-gamma * self.log_c)
        return SCALE * np.column_stack([
            (marginal[:, None] * self.Z).mean(axis=0),
            ((-beta * marginal * self.log_c)[:, None]
             * self.Z).mean(axis=0)])

    def score(self, params, weights, **kwargs):
        return (2 * self.gradient_momcond(params).T @ weights
                @ self.momcond(params).mean(axis=0))

    def calc_weightmatrix(self, moms, weights_method="cov", wargs=(),
                          params=None):
        # GMM's inherited centering uses a scalar grand mean in v0.15.0.
        # Center each of the four moments separately instead.
        lag = 0 if weights_method == "cov" else dict(wargs)["maxlag"]
        return moment_covariance(moms, lag)

    def fitgmm(self, start, weights=None, **kwargs):
        fitted = super().fitgmm(start, weights=weights, **kwargs)
        self.stages.append((np.array(fitted), np.array(weights)))
        return fitted


def profile_solution(model, W):
    """Independent scalar optimization: analytically minimize over beta."""
    target = SCALE * model.Z.mean(axis=0)

    def profile(gamma, return_params=False):
        marginal = model.returns * np.exp(-gamma * model.log_c)
        a = SCALE * (marginal[:, None] * model.Z).mean(axis=0)
        beta = (a @ W @ target) / (a @ W @ a)
        params = np.array([beta, gamma])
        return params if return_params else model.gmmobjective(params, W)

    grid = np.linspace(-200, 200, 801)
    values = np.array([profile(gamma) for gamma in grid])
    i = int(values.argmin())
    assert 0 < i < len(grid)-1, "Profile minimum lies outside audit grid"
    scalar = optimize.minimize_scalar(
        profile, bracket=tuple(grid[i-1:i+2]), method="brent",
        options={"xtol": 1e-11, "maxiter": 1000})
    assert scalar.success
    return profile(scalar.x, return_params=True)


def fit_model(consumption, returns, Z, lag):
    model = CCAPM(consumption, returns, Z)
    result = model.fit(
        start_params=np.array([1.0, 1.0]), maxiter=2,
        weights_method="cov" if lag == 0 else "hac",
        wargs={"maxlag": lag}, has_optimal_weights=False,
        optim_method="bfgs",
        optim_args={"gtol": 1e-10, "maxiter": 5000, "disp": False})
    assert len(model.stages) == 2
    audit = []
    for params, weight in model.stages:
        independent = profile_solution(model, weight)
        np.testing.assert_allclose(params, independent, rtol=0, atol=3e-5)
        audit.append(independent.tolist())

    beta, gamma = result.params
    G = model.gradient_momcond(result.params)
    S = moment_covariance(model.momcond(result.params), lag)
    W = result.weights
    bread = np.linalg.inv(G.T @ W @ G)
    V = bread @ G.T @ W @ S @ W @ G @ bread / len(consumption)
    V = (V + V.T) / 2
    np.testing.assert_allclose(result.cov_params(), V, rtol=1e-7, atol=1e-10)
    assert np.linalg.matrix_rank(G) == 2
    se = np.sqrt(np.diag(V))
    z = (beta - 0.98) / se[0]
    return {
        "method": "HC0" if lag == 0 else "HAC Bartlett lag 5",
        "n": len(consumption), "beta": float(beta), "gamma": float(gamma),
        "se_beta": float(se[0]), "se_gamma": float(se[1]),
        "covariance": V.tolist(),
        "stage_one": model.stages[0][0].tolist(),
        "profile_checks": audit,
        "criterion": float(result.q), "J": float(result.jval),
        "J_p": float(stats.chi2.sf(result.jval, 2)),
        "beta_null": 0.98, "beta_z": float(z), "beta_Wald": float(z*z),
        "beta_p": float(2*stats.norm.sf(abs(z))),
        "beta_ci_lower": float(beta-stats.norm.ppf(.975)*se[0]),
        "beta_ci_upper": float(beta+stats.norm.ppf(.975)*se[0]),
        "score_max_abs": float(np.max(np.abs(
            model.score(result.params, W)))),
    }


def literal_defaults(consumption, returns, Z):
    """Diagnostic only: unchanged, unscaled library numerical defaults."""
    class Literal(GMM):
        def momcond(self, params):
            beta, gamma = params
            u = beta * returns * consumption**(-gamma) - 1
            return u[:, None] * Z

        def fitgmm(self, start, weights=None, **kwargs):
            fitted = super().fitgmm(start, weights=weights, **kwargs)
            self.stages.append(np.array(fitted))
            return fitted

    model = Literal(returns, consumption[:, None], Z, k_moms=4, k_params=2)
    model.stages = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(start_params=np.array([1., 1.]), maxiter=2,
                        optim_args={"disp": False})
    return {"beta": float(fit.params[0]), "gamma": float(fit.params[1]),
            "first_step": model.stages[0].tolist()}


def main():
    raw = pd.read_excel(ROOT / "data/ccapm.xlsx", header=None,
                        names=["cratio", "rrate", "e"])
    assert raw.shape == (238, 3) and raw.notna().all().all()
    assert (raw[["cratio", "rrate"]] > 0).all().all()
    a = raw.to_numpy(float)
    consumption, returns = a[1:, 0], a[1:, 1]
    Z = np.column_stack([np.ones(len(consumption)), a[:-1]])
    assert len(consumption) == 237 and np.linalg.matrix_rank(Z) == 4
    results = [fit_model(consumption, returns, Z, lag) for lag in (0, 5)]
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    pd.DataFrame([{k: v for k, v in row.items()
                   if not isinstance(v, list)} for row in results]).to_csv(
        output / "ccapm.csv", index=False)
    detailed = {"statsmodels_version": statsmodels.__version__,
                "two_step_results": results,
                "literal_library_defaults": literal_defaults(
                    consumption, returns, Z)}
    (output / "ccapm.json").write_text(
        json.dumps(detailed, indent=2, allow_nan=False) + "\n")
    rows = [r"\begin{tabular}{lrrrr}", r"\toprule",
            r"Weight & $\widehat\beta$ & SE($\widehat\beta$) & "
            r"$\widehat\gamma$ & SE($\widehat\gamma$) \\", r"\midrule"]
    for label, row in zip(["Two-step HC0", "Bartlett HAC(5)"], results):
        rows.append(f"{label} & {row['beta']:.6f} & {row['se_beta']:.6f} & "
                    f"{row['gamma']:.6f} & {row['se_gamma']:.6f}" + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (output / "ccapm_table.tex").write_text("\n".join(rows) + "\n")
    print(json.dumps(detailed, indent=2))


if __name__ == "__main__":
    main()
