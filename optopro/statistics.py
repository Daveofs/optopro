"""Per-channel tests: whether a response differs from 0, or between two sets of values,
for every channel at once, corrected for testing them all."""

import numpy as np
import pandas as pd
import scipy.stats
from statsmodels.stats.multitest import multipletests


class StatisticsTable(pd.DataFrame):
    """A table of per-channel tests, as statistics() returns it: a pandas DataFrame,
    shown in Jupyter with the significant rows (q < 0.05) in bold."""

    ALPHA = 0.05

    @property
    def _constructor(self):
        return StatisticsTable

    def _repr_html_(self):
        def bold(row):
            significant = "q (FDR)" in row and row["q (FDR)"] < self.ALPHA
            return ["font-weight: bold" if significant else ""] * len(row)

        def small(v):  # p and q: three decimals, tiny ones in scientific notation
            return "" if pd.isna(v) else f"{v:.3f}" if v >= 0.001 else f"{v:.1e}"

        floats = [c for c in self.columns if pd.api.types.is_float_dtype(self[c])]
        return (
            pd.DataFrame(self)
            .style.apply(bold, axis=1)
            .format(precision=3, subset=floats, na_rep="")
            .format(small, subset=[c for c in ("p", "q (FDR)") if c in self.columns])
            .to_html()
        )


def channel_tests(
    first: pd.DataFrame,
    second: pd.DataFrame | None = None,
    paired: bool = False,
    names: tuple = ("first", "second"),
    min_n=2,
) -> pd.DataFrame:
    """A t-test per channel (column) of the rows' values, e.g. subjects or blocks:

        arguments                     test                           scipy.stats
        second None                   one-sample, first against 0    ttest_1samp
        second, paired=True           paired: rows matched by their  ttest_rel
                                      index (e.g. subject), only
                                      rows both have
        second (paired=False)         unpaired, Welch: first and     ttest_ind(...,
                                      second as independent sets      equal_var=False)


    p is corrected across the channels for the false-discovery rate (Benjamini-Hochberg,
    statsmodels' multipletests): q. A channel with fewer than min_n values (one number,
    or one per side) is listed without a test. Sorted by p, smallest first.

    names: what to call first and second in the column names.
    """
    least_first, least_second = (min_n, min_n) if np.isscalar(min_n) else min_n
    a_name, b_name = distinct(*names)
    channels = list(dict.fromkeys(list(first) + ([] if second is None else list(second))))
    rows = {}
    for c in channels:
        a = first[c].dropna() if c in first else pd.Series(dtype=float)
        if second is None:
            test = scipy.stats.ttest_1samp(a, 0) if len(a) >= least_first else None
            rows[c] = {"n": len(a), "mean": a.mean(), "sd": a.std(ddof=1), **_result(test)}
            continue
        b = second[c].dropna() if c in second else pd.Series(dtype=float)
        if paired:
            both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            difference = both["a"] - both["b"]
            test = scipy.stats.ttest_rel(both["a"], both["b"]) if len(both) >= least_first else None
            rows[c] = {
                "n": len(both),
                f"mean {a_name}": both["a"].mean(),
                f"mean {b_name}": both["b"].mean(),
                "mean difference": difference.mean(),
                "sd difference": difference.std(ddof=1),
                **_result(test),
            }
        else:
            test = (
                scipy.stats.ttest_ind(a, b, equal_var=False)
                if len(a) >= least_first and len(b) >= least_second
                else None
            )
            rows[c] = {
                f"n {a_name}": len(a),
                f"n {b_name}": len(b),
                f"mean {a_name}": a.mean(),
                f"mean {b_name}": b.mean(),
                "difference": a.mean() - b.mean(),
                **_result(test),
            }
    table = _with_q(pd.DataFrame.from_dict(rows, orient="index"))
    table.index.name = first.columns.name or "channel"  # e.g. "region"
    return StatisticsTable(
        table.sort_values("p", na_position="last").astype(
            {c: int for c in table if c == "n" or c.startswith("n ")}
        )
    )


def estimate_tests(
    estimate: pd.Series,
    se: pd.Series,
    df: pd.Series,
    sides: tuple[pd.Series, pd.Series] | None = None,
    names: tuple = ("first", "second"),
) -> pd.DataFrame:
    """A t-test per channel of an estimate against its standard error, e.g. a GLM's
    contrast: t = estimate / se, p from the t-distribution with df degrees of freedom,
    two-sided, q corrected across the channels (Benjamini-Hochberg). Sorted by p.

    sides: the two values the estimate is the difference of, listed under `names`.
    """
    t = estimate / se
    names = distinct(*names)
    columns = (
        {"mean": estimate}
        if sides is None
        else {f"mean {names[0]}": sides[0], f"mean {names[1]}": sides[1], "difference": estimate}
    )
    table = _with_q(
        pd.DataFrame(
            {
                **columns,
                "se": se,
                "t": t,
                "p": 2 * scipy.stats.t.sf(np.abs(t.astype(float)), df.astype(float)),
            },
            index=estimate.index,
        )
    )
    table.index.name = estimate.index.name or "channel"
    return StatisticsTable(table.sort_values("p", na_position="last"))


def distinct(first: str, second: str) -> tuple[str, str]:
    """The two sides' labels, told apart where they are the same (two groups of one
    name, two pipelines with the same steps): "patients (first)", "patients (second)".
    The same label twice would leave a table with one side's columns only."""
    if first == second:
        return f"{first} (first)", f"{second} (second)"
    return first, second


def _with_q(table: pd.DataFrame) -> pd.DataFrame:
    """The table with its "p" corrected across the rows tested: "q (FDR)"."""
    table["q (FDR)"] = fdr_bh(table["p"].astype(float))
    return table


def _result(test) -> dict:
    """A scipy t-test's statistic and p, or NaN where no test was run."""
    return (
        {"t": np.nan, "p": np.nan}
        if test is None
        else {"t": float(test.statistic), "p": float(test.pvalue)}
    )


def correlation_tests(
    first: pd.DataFrame, second: pd.DataFrame, method: str = "spearman", min_n: int = 5
) -> pd.DataFrame:
    """A correlation per channel (column) between two tables of the same rows (e.g.
    subjects) and columns: Spearman's rank correlation by default
    (scipy.stats.spearmanr), or method="pearson" (scipy.stats.pearsonr). Only rows
    with both values count; a channel with fewer than min_n is listed without a test
    (with 3 or 4 points, r is easily ±1, and p meaningless).
    p is corrected across the channels for the false-discovery rate (Benjamini-
    Hochberg): q. Sorted by p, smallest first."""
    test = {"spearman": scipy.stats.spearmanr, "pearson": scipy.stats.pearsonr}.get(method)
    if test is None:
        raise ValueError(f'method: "spearman" or "pearson", not {method!r}')
    rows = {}
    for c in first:
        both = pd.concat([first[c], second[c]], axis=1, keys=["a", "b"]).dropna()
        result = test(both["a"], both["b"]) if len(both) >= min_n else None
        rows[c] = {
            "n": len(both),
            "r": np.nan if result is None else float(result.statistic),
            "p": np.nan if result is None else float(result.pvalue),
        }
    table = _with_q(pd.DataFrame.from_dict(rows, orient="index"))
    table.index.name = "channel"
    return StatisticsTable(table.sort_values("p", na_position="last").astype({"n": int}))


# --- plain-array statistical primitives ---------------------------------------------


def _constant(arr: np.ndarray) -> bool:
    """True when all entries are identical up to floating-point subtraction noise."""
    return bool(arr.size < 2 or np.ptp(arr) <= 1e-12 * max(1.0, float(np.max(np.abs(arr)))))


def fdr_bh(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q) on a 1-D array, preserving NaNs."""
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    if finite.any():
        out[finite] = multipletests(p[finite], method="fdr_bh")[1]
    return out


def bonferroni(p_values) -> np.ndarray:
    """Bonferroni adjusted p-values on a 1-D array, preserving NaNs."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return p.copy()
    out = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    n = int(finite.sum())
    if n > 0:
        out[finite] = np.minimum(1.0, p[finite] * n)
    return out


def estimate_t_p(value: float, se: float, dof: float) -> tuple[float, float]:
    """Two-sided t-statistic and p-value for a fitted estimate against its standard error.
    Returns (0.0, 1.0) when non-finite or when se or dof is not positive."""
    value, se, dof = float(value), float(se), float(dof)
    if not (np.isfinite(value) and np.isfinite(se) and np.isfinite(dof) and se > 0 and dof > 0):
        return 0.0, 1.0
    t = value / se
    p = float(2.0 * scipy.stats.t.sf(abs(t), dof))
    return t, p


def normality(
    values,
    *,
    min_n: int = 3,
    lilliefors_samples: int = 2000,
    seed: int = 0,
) -> dict[str, float | int] | None:
    """Shapiro-Wilk and seeded Monte Carlo Lilliefors normality tests on finite values.
    Returns None below `min_n` samples or when all values are identical."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_n or _constant(arr):
        return None
    w, w_p = scipy.stats.shapiro(arr)
    lilliefors = scipy.stats.goodness_of_fit(
        scipy.stats.norm,
        arr,
        statistic="ks",
        n_mc_samples=lilliefors_samples,
        rng=np.random.default_rng(seed),
    )
    return {
        "n": int(arr.size),
        "shapiro_w": float(w),
        "shapiro_p": float(w_p),
        "lilliefors_d": float(lilliefors.statistic),
        "lilliefors_p": float(lilliefors.pvalue),
    }


def welch_estimate_diff(
    a_value: float,
    a_se: float,
    a_dof: float,
    b_value: float,
    b_se: float,
    b_dof: float,
) -> dict[str, float] | None:
    """Fixed-effects Welch-Satterthwaite comparison `a - b` of two independent fitted
    estimates. Returns None when inputs are non-finite or non-positive."""
    if a_dof <= 0 or b_dof <= 0:
        return None
    variance = a_se**2 + b_se**2
    if not np.isfinite([a_value, b_value, variance]).all() or variance <= 0:
        return None
    beta = float(a_value - b_value)
    se = float(np.sqrt(variance))
    t = beta / se
    dof = float(variance**2 / (a_se**4 / a_dof + b_se**4 / b_dof))
    p = float(2.0 * scipy.stats.t.sf(abs(t), dof))
    return {"beta": beta, "se": se, "t": t, "dof": dof, "p": p}


def crawford_howell(case_value: float, group_values) -> dict[str, float | int] | None:
    """Crawford & Howell (1998) single-case t-test of one observation against a small
    control group (`n - 1` degrees of freedom). Returns None for non-finite inputs,
    `n < 2`, or zero spread in the group."""
    betas = np.asarray(group_values, dtype=np.float64)
    betas = betas[np.isfinite(betas)]
    if not np.isfinite(case_value) or betas.size < 2 or _constant(betas):
        return None
    sd = float(betas.std(ddof=1))
    n = int(betas.size)
    mean = float(betas.mean())
    diff = float(case_value - mean)
    t = float(diff / (sd * np.sqrt((n + 1) / n)))
    dof = float(n - 1)
    p = float(2.0 * scipy.stats.t.sf(abs(t), dof))
    return {"mean": mean, "sd": sd, "n": n, "beta": diff, "t": t, "dof": dof, "p": p}


def cochran_q(values, ses) -> dict[str, float] | None:
    """Inverse-variance weighted Cochran's Q heterogeneity test across estimates.
    Returns None below two valid estimates with positive standard errors."""
    vals = np.asarray(values, dtype=np.float64)
    errs = np.asarray(ses, dtype=np.float64)
    valid = np.isfinite(vals) & np.isfinite(errs) & (errs > 0)
    vals, errs = vals[valid], errs[valid]
    if vals.size < 2:
        return None
    weights = 1.0 / (errs**2)
    weighted_mean = float((weights * vals).sum() / weights.sum())
    same = _constant(vals)
    q = 0.0 if same else float((weights * (vals - weighted_mean) ** 2).sum())
    dof = float(vals.size - 1)
    p = float(scipy.stats.chi2.sf(q, dof))
    return {"q": q, "dof": dof, "p": p, "weighted_mean": weighted_mean}


def one_sample_t(values, *, min_n: int = 2) -> dict[str, float | int | None] | None:
    """One-sample t-test of finite values against 0 (summary-statistics second level).
    When all values are identical, `t` and `p` are None (zero variance)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_n:
        return None
    n = int(arr.size)
    mean = float(arr.mean())
    if _constant(arr):
        return {"n": n, "mean": mean, "sd": 0.0, "t": None, "dof": float(n - 1), "p": None}
    sd = float(arr.std(ddof=1))
    res = scipy.stats.ttest_1samp(arr, 0.0)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t": float(res.statistic),
        "dof": float(n - 1),
        "p": float(res.pvalue),
    }


def paired_t(first, second, *, min_n: int = 2) -> dict[str, float | int | None] | None:
    """Paired two-sided t-test (`first - second`) across matched observations."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if a.size < min_n:
        return None
    diff = a - b
    n = int(diff.size)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    mean_diff = float(diff.mean())
    if _constant(diff):
        return {
            "n": n,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "diff": mean_diff,
            "sd_diff": 0.0,
            "t": None,
            "dof": float(n - 1),
            "p": None,
        }
    sd_diff = float(diff.std(ddof=1))
    res = scipy.stats.ttest_rel(a, b)
    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": mean_diff,
        "sd_diff": sd_diff,
        "t": float(res.statistic),
        "dof": float(n - 1),
        "p": float(res.pvalue),
    }


def welch_two_sample_t(first, second, *, min_n: int = 2) -> dict[str, float | int | None] | None:
    """Unpaired two-sided Welch's t-test (`first - second`, unequal variances)."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < min_n or b.size < min_n:
        return None
    n_a, n_b = int(a.size), int(b.size)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    sd_a = 0.0 if _constant(a) else float(a.std(ddof=1))
    sd_b = 0.0 if _constant(b) else float(b.std(ddof=1))
    diff = mean_a - mean_b
    se_sq = (sd_a**2) / n_a + (sd_b**2) / n_b
    if se_sq <= 0:
        return {
            "n_a": n_a,
            "n_b": n_b,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "sd_a": sd_a,
            "sd_b": sd_b,
            "diff": diff,
            "se": 0.0,
            "t": None,
            "dof": None,
            "p": None,
        }
    t = float(diff / np.sqrt(se_sq))
    var_a_n = (sd_a**2) / n_a
    var_b_n = (sd_b**2) / n_b
    denom = (var_a_n**2 / (n_a - 1) if sd_a > 0 else 0.0) + (
        var_b_n**2 / (n_b - 1) if sd_b > 0 else 0.0
    )
    dof = float(se_sq**2 / denom)
    p = float(2.0 * scipy.stats.t.sf(abs(t), dof))
    return {
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "sd_a": sd_a,
        "sd_b": sd_b,
        "diff": diff,
        "se": float(np.sqrt(se_sq)),
        "t": t,
        "dof": dof,
        "p": p,
    }


def pattern_correlation(
    first, second, *, min_n: int = 3, method: str = "pearson"
) -> float | None:
    """Correlation of two spatial activation patterns over finite matched channels."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if a.size < min_n or _constant(a) or _constant(b):
        return None
    if method == "pearson":
        return float(scipy.stats.pearsonr(a, b).statistic)
    if method == "spearman":
        return float(scipy.stats.spearmanr(a, b).statistic)
    raise ValueError(f'method: "pearson" or "spearman", not {method!r}')
