"""The reference for test_ar_irls_as_cedalion: cedalion's AR-IRLS from its development
version (cedalion.math.ar_irls.ar_irls_GLM and cedalion.math.ar_model.bic_arfit, as on
its main branch in 2026), which optopro.fnirs.ar_irls reproduces faster. The vendored
cedalion 25.1 runs an older one (Huber's norm, no samples dropped after whitening).

Copyright 2024-2025 The Cedalion Developers, MIT License (its text in
THIRD_PARTY_NOTICES.md); unchanged but for the imports and the units-based pmax default.
"""

from warnings import warn

import numpy as np
import pandas as pd
import scipy.signal
import statsmodels.api as sm


def bic_arfit(dd, pmax=30):
    dd = dd - dd.mean()

    last_bic = np.inf
    for p in range(pmax + 1):
        model = sm.tsa.AutoReg(dd, lags=p).fit()
        if model.bic > last_bic:
            break
        else:
            last_bic = model.bic
    else:
        warn("pmax was reached before finding the optimal BIC.")

    best_p = p - 1
    return sm.tsa.AutoReg(dd, lags=best_p).fit()


def ar_irls_GLM(y, x, pmax=40, M=sm.robust.norms.TukeyBiweight(c=4.685)):
    mask = np.isfinite(y.values)

    yorg: pd.Series = pd.Series(y.values[mask].copy())
    xorg: pd.DataFrame = x[mask].reset_index(drop=True)

    y = yorg.copy()
    x = xorg.copy()

    rlm_model = sm.RLM(y, x, M=M)
    params = rlm_model.fit()

    resid = pd.Series(y - x @ params.params)
    for _ in range(4):
        y = yorg.copy()
        x = xorg.copy()

        arcoef = bic_arfit(resid, pmax=pmax)
        wf = np.hstack([1, -arcoef.params[1:]])
        p = len(wf) - 1

        yf = pd.Series(scipy.signal.lfilter(wf, 1, y))

        xf = np.zeros(x.shape)
        xx = x.to_numpy()
        for i in range(xx.shape[1]):
            xf[:, i] = scipy.signal.lfilter(wf, 1, xx[:, i])

        xf = pd.DataFrame(xf)
        xf.columns = x.columns

        rlm_model = sm.RLM(yf[p:], xf.iloc[p:], M=M)
        params = rlm_model.fit()

        resid = pd.Series(yorg - xorg @ params.params)

    return params
