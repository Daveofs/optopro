"""
AR-IRLS, the GLM fit of cedalion's glm.fit(noise_model="ar_irls"), made fast.
Method: Barker, Aarabi, Huppert (2013), Biomedical Optics Express 4(8):1366,
        https://doi.org/10.1364/BOE.4.001366
Original: cedalion.math.ar_irls.ar_irls_GLM and cedalion.math.ar_model.bic_arfit,
          https://github.com/ibs-lab/cedalion
          Copyright 2024-2025 The Cedalion Developers, MIT License: adapted from it,
          under that license (its text in THIRD_PARTY_NOTICES.md)

Algorithm, per channel and chromophore (as in ar_irls_GLM):
  1. a robust fit of the design to the data: iteratively reweighted least squares
     with Tukey's bisquare (c = 4.685), the scale estimated by the MAD
  2. four times: fit an AR model to the residuals, its order chosen by BIC up to
     `pmax`; filter data and design with it, which whitens the noise; robust fit
     again, leaving out the first p samples, where the filter has not settled

Same algorithm and results, several times faster. cedalion's version spends its time on:
  - statsmodels' RLM, which solves each of its ~25 reweighting steps with a
    pseudo-inverse, an SVD of the whole design (11578 x 79 on the test recording).
    Here they are solved from the normal equations by Cholesky, ~35 times cheaper.
    Only the last robust fit runs through statsmodels, started from the converged
    parameters, so that it returns the result object cedalion's `results.sm` reads
    (covariance, standard errors, ...); it settles within two steps.
  - bic_arfit, which builds and fits a statsmodels AutoReg per candidate order. Here
    all orders share one matrix of lags, ~15 times faster.

Kept as in the original, although questionable: the AR order search stops at the
first order whose BIC is higher than the one before, so a local minimum wins; if
there is none up to `pmax`, it takes pmax - 1.

Agreement with cedalion: with its development version's ar_irls_GLM (Tukey's norm, the
first p samples left out after whitening; cedalion 25.1, vendored, still has Huber's
norm and keeps them), to ~1e-9 wherever the robust fits converge (tested against a copy
of it, tests/cedalion_ar_irls.py). Where one
stops at statsmodels' 50 steps unconverged, as for some channels with tCCA's
regressors, the two stop at different points of the same slow approach: on the test
recording up to 0.4% of the largest weight apart, while each is still ~2% from
where the fit converges (after 125 steps).
"""

import warnings

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.signal
import statsmodels.api as sm
import xarray as xr
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

import optopro._cedalion.xrutils as xrutils

from .regressors import spatial_dimension

TUKEY = sm.robust.norms.TukeyBiweight(c=4.685)  # ar_irls_GLM's default norm


def bic_ar_coefficients(x: np.ndarray, pmax: int) -> np.ndarray:
    """AR coefficients [phi_1 .. phi_p] of `x`, the order p chosen by BIC, as
    cedalion's bic_arfit (see the module notes for its stopping rule).

    Each order p is a least-squares fit with a constant on the samples from p on,
    as statsmodels' AutoReg, so each order sees a slightly shorter series. All
    orders share one matrix of lags, and one Gram matrix of it, from which each
    order drops the rows before its first sample.
    """
    x = x - x.mean()
    n = len(x)
    # row t: [1, x[t-1], ..., x[t-pmax]], zero before the start; order p reads its
    # first p + 1 columns from row p on, where none of them is padding
    lags = np.zeros((n, pmax + 1))
    lags[:, 0] = 1
    for k in range(1, pmax + 1):
        lags[k:, k] = x[: n - k]
    gram, cross = lags.T @ lags, lags.T @ x

    def fit(p):
        if p > 0:  # drop row p - 1, the last that order p - 1 still used
            gram[...] -= np.outer(lags[p - 1], lags[p - 1])
            cross[...] -= lags[p - 1] * x[p - 1]
        a, b = gram[: p + 1, : p + 1], cross[: p + 1]
        try:
            params = scipy.linalg.cho_solve(scipy.linalg.cho_factor(a), b)
        except np.linalg.LinAlgError:  # collinear lags
            params = scipy.linalg.lstsq(lags[p:, : p + 1], x[p:], check_finite=False)[0]
        resid = x[p:] - lags[p:, : p + 1] @ params
        nobs = n - p
        # AutoReg's -2 llf + log(nobs) (number of parameters + 1)
        bic = nobs * (np.log(2 * np.pi) + np.log(resid @ resid / nobs) + 1) + np.log(nobs) * (p + 2)
        return params, bic

    last_params, last_bic = None, np.inf
    for p in range(pmax + 1):
        params, bic = fit(p)
        if bic > last_bic:
            return last_params[1:]
        last_params, last_bic = params, bic
    warnings.warn("pmax was reached before finding the optimal BIC.")
    return scipy.linalg.lstsq(lags[pmax - 1 :, :pmax], x[pmax - 1 :], check_finite=False)[0][1:]


def _wls(X: np.ndarray, y: np.ndarray, weights: np.ndarray, out: np.ndarray):
    """Weighted least squares: (parameters, rank of the design).

    From the normal equations, whose matrix X'WX is symmetric, so BLAS's syrk
    computes only half of it. If they fail, by lstsq, which copes with a
    rank-deficient design as statsmodels' pseudo-inverse does. `out`: a buffer
    like X, so the steps do not allocate a new one each.
    """
    sw = np.sqrt(weights)
    Xw = np.multiply(X, sw[:, None], out=out)
    try:
        factor = scipy.linalg.cho_factor(scipy.linalg.blas.dsyrk(1.0, Xw.T), check_finite=False)
        return scipy.linalg.cho_solve(factor, Xw.T @ (sw * y)), X.shape[1]
    except np.linalg.LinAlgError:
        params, _, rank, _ = scipy.linalg.lstsq(Xw, sw * y, check_finite=False)
        return params, rank


def robust_fit(
    X: np.ndarray, y: np.ndarray, norm=TUKEY, maxiter: int = 50, tol: float = 1e-8
) -> np.ndarray:
    """Weights of statsmodels' RLM(y, X, M=norm).fit(), step for step.

    Including its convergence test, which compares sum(norm(resid / s)) between
    steps, s being the weighted least squares' residual variance (not the MAD scale
    the reweighting uses).
    """
    X = np.ascontiguousarray(X)  # a transposed view would halve BLAS's speed, or worse
    n, k = X.shape
    buffer = np.empty_like(X)
    params, rank = _wls(X, y, np.ones(n), buffer)  # the unweighted start
    resid = y - X @ params
    deviance = norm(resid / (resid @ resid / (n - rank))).sum()
    scale = sm.robust.scale.mad(resid, center=0)
    for iteration in range(2, maxiter + 1):
        if scale == 0:  # a perfect fit; statsmodels stops here too, with a warning
            break
        weights = norm.weights(resid / scale)
        params, _ = _wls(X, y, weights, buffer)
        resid = y - X @ params
        scale = sm.robust.scale.mad(resid, center=0)
        last, deviance = deviance, norm(resid / (weights * resid @ resid / (n - k))).sum()
        if abs(deviance - last) <= tol:
            break
    return params


def spectral_covariance(X0, y0, Xf, params, weights, whiten, columns) -> dict:
    """The covariance of the betas in `columns` (the responses'), from the spectrum of the
    fit's residuals: {"bands": (band, k, k), "bins": per band}.

    The fit's own covariance assumes the whitened residuals are white. The AR model reaches
    a few seconds, and what is slower stays, exactly where a block's response lies: with it
    the mean response over a block had a standard error about a quarter too small. Here
    nothing is assumed about the noise but that it is stationary. The last step of the fit
    is linear in the data, β = B y (weighted least squares on the whitened data, weights
    and whitening held), so if the noise has the residuals' spectrum P with random phases,

        cov(β) = 2 / n² Σ_f P(f) Re(B(f) B(f)ᴴ),

    B(f) the Fourier transform of B's rows. Kept per frequency band (single bins at the
    low end, wider ones above), so that a contrast's degrees of freedom can be estimated
    from how many frequencies carry its variance (see contrast).
    """
    p, n = len(whiten) - 1, len(y0)
    Xw = Xf * weights[:, None]
    B = (np.linalg.pinv(Xw.T @ Xf) @ Xw.T)[columns]  # β = B yf
    B = np.hstack([np.zeros((len(B), p)), B])
    B = scipy.signal.lfilter(whiten, 1, B[:, ::-1], axis=1)[:, ::-1]  # β = B y
    Bf = np.fft.rfft(B, axis=1)[:, 1:]
    resid = y0 - X0 @ params
    power = np.abs(np.fft.rfft(resid - resid.mean())[1:]) ** 2
    edges = np.unique(np.round(np.geomspace(1, len(power) + 1, 64)).astype(int)) - 1
    bands = np.array(
        [
            2 / n**2 * np.real((Bf[:, a:b] * power[a:b]) @ Bf[:, a:b].conj().T)
            for a, b in zip(edges[:-1], edges[1:])
        ]
    )
    return dict(bands=bands.astype("float32"), bins=np.diff(edges))


def contrast(spectral: dict, K: np.ndarray) -> tuple[float, float]:
    """(variance, degrees of freedom) of K β from a fit's spectral_covariance: the bands'
    variances added up, and Satterthwaite's degrees of freedom, (Σ v)² / Σ (v² / bins): few
    where few frequencies carry the variance, as for a slow contrast."""
    v = np.einsum("i,bij,j->b", K, spectral["bands"].astype(float), K).clip(min=0)
    total = v.sum()
    return total, (total**2 / (v**2 / spectral["bins"]).sum() if total > 0 else np.nan)


def ar_irls(y: np.ndarray, x: pd.DataFrame, pmax: int = 30, norm=TUKEY):
    """cedalion's ar_irls_GLM(y, x, pmax, norm): the statsmodels RLM result of the
    last, prewhitened robust fit, with `spectral`, the covariance of the response betas
    (regressors named "HRF ...") from the residuals' spectrum (see spectral_covariance).
    Samples where y is NaN are left out."""
    mask = np.isfinite(y)
    y0, X0 = y[mask], x.values[mask]

    params = robust_fit(X0, y0, norm)
    for i in range(4):
        # prewhiten data and design with the AR model of the residuals
        whiten = np.hstack([1, -bic_ar_coefficients(y0 - X0 @ params, pmax)])
        p = len(whiten) - 1
        yf = scipy.signal.lfilter(whiten, 1, y0)[p:]
        Xf = scipy.signal.lfilter(whiten, 1, X0, axis=0)[p:]
        if i < 3:
            params = robust_fit(Xf, yf, norm)
        else:  # the last through statsmodels, for the result object
            model = sm.RLM(pd.Series(yf), pd.DataFrame(Xf, columns=x.columns), M=norm)
            result = model.fit(start_params=robust_fit(Xf, yf, norm))
            responses = [k for k, name in enumerate(x.columns) if str(name).startswith("HRF")]
            spectral = spectral_covariance(
                X0, y0, Xf, np.asarray(result.params), np.asarray(result.weights), whiten, responses
            )
            spectral["regressors"] = [str(x.columns[k]) for k in responses]
            return result, spectral


def _fit_channel(y, x, ar_order, keep_data):
    result, spectral = ar_irls(y, x, ar_order)
    result.spectral = spectral
    if not keep_data:
        # the regressor names are otherwise read from the design, which goes too
        result.model.data.param_names = list(x.columns)
        result.remove_data()
    return result


def fit(
    ts: xr.DataArray, design_matrix, ar_order: int = 30, max_jobs: int = -1, keep_data: bool = False
):
    """cedalion's glm.fit(ts, design_matrix, noise_model="ar_irls", ar_order), faster.

    Returns the same (channel, chromo) array of statsmodels results, for `.sm`.
    max_jobs: channels fitted in parallel threads; -1 for one per core, 1 for none.
        The fits share the CPU's matrix unit, so more threads add little.
    keep_data: keep each result's data: residuals, weights, the whitened design and
        its pseudo-inverse, ~20 MB per channel and chromophore (3 GB on the test
        recording). Without, a result keeps params, cov_params(), bse, t_test() and
        the like, ~0.1 MB.
    """
    ts = ts.pint.dequantify()
    spatial_dim = spatial_dimension(ts)
    dim3_name = xrutils.other_dim(design_matrix.common, "time", "regressor")

    jobs = []
    for dim3, channels, group_design in design_matrix.iter_computational_groups(ts):
        y = ts.sel({spatial_dim: channels, dim3_name: dim3}).transpose("time", spatial_dim)
        x = pd.DataFrame(group_design.values, columns=group_design.regressor.values)
        jobs += [(chan, dim3, y.loc[:, chan].values, x) for chan in y[spatial_dim].values]

    # One BLAS thread per fit: with OpenBLAS (Intel Macs, Linux, Windows) each of the
    # fitting threads would otherwise start a BLAS thread per core, and they would
    # all compete for the cores. Apple's Accelerate is not affected either way.
    with threadpool_limits(limits=1, user_api="blas"):
        fits = Parallel(n_jobs=max_jobs, prefer="threads")(
            delayed(_fit_channel)(y, x, ar_order, keep_data) for _, _, y, x in jobs
        )

    results = xr.DataArray(
        np.empty((ts.sizes[spatial_dim], ts.sizes[dim3_name]), dtype=object),
        dims=(spatial_dim, dim3_name),
        coords=xrutils.coords_from_other(ts.isel(time=0), dims=(spatial_dim, dim3_name)),
    )
    for (chan, dim3, _, _), result in zip(jobs, fits):
        results.loc[chan, dim3] = result
    results.attrs["description"] = "AR_IRLS"
    return results
