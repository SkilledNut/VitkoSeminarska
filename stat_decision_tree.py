"""
stat_decision_tree.py
=====================
Avtomat (odločitveno drevo) za izbiro statističnega testa.

Implementira CELOTNI diagram iz zapiskov Vaje 4:
  * resources/vaja4/Diagram izbiraTesta.png                  (neodvisne skupine / korelacije / χ²)
  * resources/vaja4/Izbira testa za ponavljajoče meritve.png (parne in ponavljajoče meritve)
  * resources/vaja4/IzbiraStatističnihTestov.pptx             (predpostavke, post hoc, zapis rezultatov)

Drevo (vozlišča = vprašanja, listi = testi)::

    Tip spremenljivk
    ├─ 2 nominalni
    │    └─ vse pričakovane frekvence ≥ 5 ?
    │         ├─ DA → χ² test neodvisnosti
    │         └─ NE → Fisherjev eksaktni test (zlasti 2×2)
    ├─ 1 nominalna + 1 numerična
    │    ├─ 2 skupini
    │    │    ├─ neodvisni
    │    │    │    └─ normalna porazdelitev v obeh skupinah ?
    │    │    │         ├─ DA → enakost varianc (Levene, p ≥ 0,05) ?
    │    │    │         │        ├─ DA → Studentov t-test
    │    │    │         │        └─ NE → Welchov t-test
    │    │    │         └─ NE → Mann–Whitney U
    │    │    └─ parni (pred–po)
    │    │         └─ normalne razlike ?  DA → parni t-test | NE → Wilcoxon (predznačenih rangov)
    │    ├─ > 2 skupini
    │    │    └─ normalnost v vseh skupinah ?
    │    │         ├─ DA → Levene ?  DA → ANOVA (post hoc Tukey HSD)
    │    │         │                 NE → Welchova ANOVA (post hoc Games–Howell)
    │    │         └─ NE → Kruskal–Wallis H (post hoc Dunn + Holm)
    │    └─ ≥ 3 ponavljajoče meritve na istih enotah
    │         └─ normalnost ?  DA → ANOVA za ponovljene meritve | NE → Friedmanov test
    │            (post hoc: parni t / Wilcoxon + Holmova korekcija)
    └─ 2 numerični
         └─ normalna porazdelitev obeh ?  DA → Pearson | NE → Spearman

Uporaba::

    from stat_decision_tree import select_and_run, format_result
    res = select_and_run(df["studytime"], df["G3"], x_type="numeric", y_type="numeric")
    print(res.trace)            # pot po drevesu
    print(format_result(res))   # zapis v obliki iz zapiskov (t(df) = …, p = …)

Opomba o pragovih: normalnost = Shapiro–Wilk p ≥ 0,05 IN |asimetrija| < 1
(pri velikih n Shapiro zavrne že zaradi majhnih odstopanj, pri diskretnih/ordinalnih
spremenljivkah pa je normalnost praktično nikoli ne drži – zato dodatni pogoj
»približno simetrična«). Enakost varianc: Levene (sredina = mediana), p ≥ 0,05.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05


# --------------------------------------------------------------------------- #
# Rezultat
# --------------------------------------------------------------------------- #
@dataclass
class TestResult:
    test: str                       # ime izbranega testa (list drevesa)
    statistic: float | None = None
    p_value: float | None = None
    df: float | tuple | None = None
    effect_size: float | None = None
    effect_name: str = ""
    estimate: float | None = None   # razlika povprečij / OR ...
    ci: tuple | None = None         # 95 % IZ za estimate
    posthoc: pd.DataFrame | None = None
    posthoc_name: str = ""
    trace: list[str] = field(default_factory=list)   # pot po drevesu
    notes: list[str] = field(default_factory=list)
    parametric: bool = False        # True -> primerjava povprečij; False -> mediane/rangi
    n: int | None = None

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < ALPHA

    def as_row(self) -> dict:
        return {
            "test": self.test,
            "statistika": self.statistic,
            "df": self.df,
            "p": self.p_value,
            "učinek": self.effect_size,
            "mera učinka": self.effect_name,
        }


# --------------------------------------------------------------------------- #
# Vozlišča-vprašanja
# --------------------------------------------------------------------------- #
def is_normal(x: Sequence[float], alpha: float = ALPHA) -> bool:
    """Vprašanje »normalna porazdelitev?« – Shapiro–Wilk + simetričnost."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) < 3 or np.ptp(x) == 0:
        return False
    if len(x) > 5000:                                  # Shapiro je zanesljiv do ~5000
        x = np.random.default_rng(0).choice(x, 5000, replace=False)
    p = stats.shapiro(x).pvalue
    return bool(p >= alpha and abs(stats.skew(x)) < 1)


def equal_variances(groups: Sequence[Sequence[float]], alpha: float = ALPHA) -> bool:
    """Vprašanje »enakost varianc?« – Levenov test (p ≥ 0,05 → DA)."""
    return bool(stats.levene(*groups, center="median").pvalue >= alpha)


def expected_frequencies_ok(table: pd.DataFrame, minimum: float = 5) -> bool:
    """Vprašanje »frekvence v vseh celicah ≥ 5?« (pričakovane frekvence, slajd 24)."""
    expected = stats.contingency.expected_freq(table.values)
    return bool((expected >= minimum).all())


# --------------------------------------------------------------------------- #
# Pomožni izračuni učinkov
# --------------------------------------------------------------------------- #
def _cohen_d(a, b) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 0 else np.nan


def _mean_diff_ci(a, b, equal_var: bool):
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    diff = np.mean(a) - np.mean(b)
    if equal_var:
        dfree = na + nb - 2
        sp2 = ((na - 1) * va + (nb - 1) * vb) / dfree
        se = np.sqrt(sp2 * (1 / na + 1 / nb))
    else:
        se = np.sqrt(va / na + vb / nb)
        dfree = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(0.975, dfree)
    return float(diff), (float(diff - tcrit * se), float(diff + tcrit * se)), float(dfree)


def holm(pvals: Sequence[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


# --------------------------------------------------------------------------- #
# Veja 1: 2 nominalni  →  χ² / Fisher
# --------------------------------------------------------------------------- #
def test_two_nominal(x: pd.Series, y: pd.Series) -> TestResult:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    tab = pd.crosstab(d["x"], d["y"])
    res = TestResult(test="", n=len(d), trace=["2 nominalni spremenljivki"])
    ok = expected_frequencies_ok(tab)
    res.trace.append(f"pričakovane frekvence v vseh celicah ≥ 5? → {'DA' if ok else 'NE'}")
    if ok:
        chi2, p, dof, _ = stats.chi2_contingency(tab.values, correction=False)
        res.test, res.statistic, res.p_value, res.df = "χ² test neodvisnosti", chi2, p, dof
        k = min(tab.shape) - 1
        res.effect_size, res.effect_name = float(np.sqrt(chi2 / (len(d) * k))), "Cramér V"
    elif tab.shape == (2, 2):
        odds, p = stats.fisher_exact(tab.values)
        res.test, res.statistic, res.p_value = "Fisherjev eksaktni test", odds, p
        res.estimate, res.effect_size, res.effect_name = float(odds), float(odds), "OR"
    else:
        # Fisher–Freeman–Halton v scipy ni na voljo → χ² z opozorilom (odstopanje od drevesa)
        chi2, p, dof, _ = stats.chi2_contingency(tab.values, correction=False)
        res.test, res.statistic, res.p_value, res.df = "χ² test (opozorilo: nizke frekvence, tabela večja od 2×2)", chi2, p, dof
        k = min(tab.shape) - 1
        res.effect_size, res.effect_name = float(np.sqrt(chi2 / (len(d) * k))), "Cramér V"
        res.notes.append("Tabela večja od 2×2 z nizkimi pričakovanimi frekvencami; "
                         "Fisherjev eksaktni test za r×c ni na voljo – rezultat obravnavaj previdno.")
    res.trace.append(f"→ {res.test}")
    return res


# --------------------------------------------------------------------------- #
# Veja 2: 1 nominalna + 1 numerična, 2 neodvisni skupini
# --------------------------------------------------------------------------- #
def test_two_independent_groups(a: Sequence[float], b: Sequence[float]) -> TestResult:
    a = np.asarray(pd.Series(a).dropna(), float)
    b = np.asarray(pd.Series(b).dropna(), float)
    res = TestResult(test="", n=len(a) + len(b), trace=["1 nominalna + 1 numerična, 2 neodvisni skupini"])
    na, nb = is_normal(a), is_normal(b)
    res.trace.append(f"normalna porazdelitev v obeh skupinah? → {'DA' if na and nb else 'NE'}")
    if na and nb:
        ev = equal_variances([a, b])
        res.trace.append(f"enakost varianc (Levene)? → {'DA' if ev else 'NE'}")
        t, p = stats.ttest_ind(a, b, equal_var=ev)
        diff, ci, dfree = _mean_diff_ci(a, b, ev)
        res.test = "Studentov t-test" if ev else "Welchov t-test"
        res.statistic, res.p_value, res.df = float(t), float(p), float(dfree)
        res.estimate, res.ci = diff, ci
        res.effect_size, res.effect_name = _cohen_d(a, b), "Cohenov d"
        res.parametric = True
    else:
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        res.test, res.statistic, res.p_value = "Mann–Whitney U test", float(u), float(p)
        res.effect_size, res.effect_name = float(1 - 2 * u / (len(a) * len(b))), "rang-biserialna r"
        res.estimate = float(np.median(a) - np.median(b))
        res.notes.append("Primerja porazdelitve/range; razlika median je le opisna.")
    res.trace.append(f"→ {res.test}")
    return res


# --------------------------------------------------------------------------- #
# Veja 3: > 2 skupine
# --------------------------------------------------------------------------- #
def test_multi_groups(groups: dict[str, Sequence[float]]) -> TestResult:
    labels = list(groups)
    arrs = [np.asarray(pd.Series(groups[k]).dropna(), float) for k in labels]
    res = TestResult(test="", n=sum(map(len, arrs)), trace=[f"1 nominalna + 1 numerična, {len(arrs)} skupin (> 2)"])
    all_normal = all(is_normal(a) for a in arrs)
    res.trace.append(f"normalna porazdelitev v vseh skupinah? → {'DA' if all_normal else 'NE'}")
    long = pd.DataFrame({"g": np.repeat(labels, [len(a) for a in arrs]), "v": np.concatenate(arrs)})
    k, n = len(arrs), len(long)
    if all_normal:
        ev = equal_variances(arrs)
        res.trace.append(f"enakost varianc (Levene)? → {'DA' if ev else 'NE'}")
        res.parametric = True
        if ev:
            f, p = stats.f_oneway(*arrs)
            ssb = sum(len(a) * (a.mean() - long.v.mean()) ** 2 for a in arrs)
            sst = ((long.v - long.v.mean()) ** 2).sum()
            res.test, res.statistic, res.p_value = "ANOVA", float(f), float(p)
            res.df = (k - 1, n - k)
            res.effect_size, res.effect_name = float(ssb / sst), "η²"
            if p < ALPHA:
                tk = stats.tukey_hsd(*arrs)
                rows = [{"A": labels[i], "B": labels[j], "razlika (A−B)": arrs[i].mean() - arrs[j].mean(),
                         "p": tk.pvalue[i, j]} for i, j in combinations(range(k), 2)]
                res.posthoc, res.posthoc_name = pd.DataFrame(rows), "Tukey HSD"
        else:
            import pingouin as pg
            w = pg.welch_anova(data=long, dv="v", between="g").iloc[0]
            res.test, res.statistic, res.p_value = "Welchova ANOVA", float(w["F"]), float(w["p_unc"])
            res.df = (float(w["ddof1"]), float(w["ddof2"]))
            res.effect_size, res.effect_name = float(w["np2"]), "η²"
            if res.p_value < ALPHA:
                gh = pg.pairwise_gameshowell(data=long, dv="v", between="g")
                res.posthoc = gh.rename(columns={"diff": "razlika (A−B)", "pval": "p"})[["A", "B", "razlika (A−B)", "p"]]
                res.posthoc_name = "Games–Howell"
    else:
        h, p = stats.kruskal(*arrs)
        res.test, res.statistic, res.p_value, res.df = "Kruskal–Wallis H test", float(h), float(p), k - 1
        res.effect_size, res.effect_name = float((h - k + 1) / (n - k)), "ε²"
        if p < ALPHA:
            import scikit_posthocs as sp
            dn = sp.posthoc_dunn(long, val_col="v", group_col="g", p_adjust="holm")
            rows = [{"A": labels[i], "B": labels[j],
                     "razlika median": np.median(arrs[i]) - np.median(arrs[j]),
                     "p": dn.loc[labels[i], labels[j]]} for i, j in combinations(range(k), 2)]
            res.posthoc, res.posthoc_name = pd.DataFrame(rows), "Dunn (Holm)"
    res.trace.append(f"→ {res.test}")
    return res


# --------------------------------------------------------------------------- #
# Veja 4: 2 numerični
# --------------------------------------------------------------------------- #
def test_two_numeric(x: pd.Series, y: pd.Series) -> TestResult:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    res = TestResult(test="", n=len(d), trace=["2 numerični spremenljivki"])
    both = is_normal(d["x"]) and is_normal(d["y"])
    res.trace.append(f"normalna porazdelitev obeh? → {'DA' if both else 'NE'}")
    if both:
        r, p = stats.pearsonr(d["x"], d["y"])
        res.test, res.parametric = "Pearsonov korelacijski test", True
        res.df = len(d) - 2
        z = np.arctanh(r)
        se = 1 / np.sqrt(len(d) - 3)
        res.ci = (float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)))
        res.effect_name = "r"
    else:
        r, p = stats.spearmanr(d["x"], d["y"])
        res.test, res.effect_name = "Spearmanov korelacijski test", "ρ"
    res.statistic = res.effect_size = res.estimate = float(r)
    res.p_value = float(p)
    res.trace.append(f"→ {res.test}")
    return res


# --------------------------------------------------------------------------- #
# Parne / ponavljajoče meritve (drugi diagram)
# --------------------------------------------------------------------------- #
def test_paired(before: Sequence[float], after: Sequence[float]) -> TestResult:
    """2 meritvi na istih enotah: parni t-test / Wilcoxon (normalnost RAZLIK)."""
    b = np.asarray(before, float)
    a = np.asarray(after, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    diff = a - b
    res = TestResult(test="", n=len(diff), trace=["2 parni meritvi (iste enote)"])
    normal = is_normal(diff)
    res.trace.append(f"normalna porazdelitev razlik? → {'DA' if normal else 'NE'}")
    if np.allclose(diff, 0):
        res.test, res.statistic, res.p_value = "razlike so povsod 0", 0.0, 1.0
        res.notes.append("Vse razlike so 0 – test ni definiran.")
        return res
    if normal:
        t, p = stats.ttest_rel(a, b)
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        tc = stats.t.ppf(0.975, len(diff) - 1)
        res.test, res.statistic, res.p_value, res.df = "Parni t-test", float(t), float(p), len(diff) - 1
        res.estimate = float(diff.mean())
        res.ci = (float(diff.mean() - tc * se), float(diff.mean() + tc * se))
        res.effect_size, res.effect_name = float(diff.mean() / diff.std(ddof=1)), "Cohenov dz"
        res.parametric = True
    else:
        w, p = stats.wilcoxon(a, b)
        res.test, res.statistic, res.p_value = "Wilcoxonov test predznačenih rangov", float(w), float(p)
        res.estimate = float(np.median(diff))
        # rang-biserialna korelacija za parne podatke
        nz = diff[diff != 0]
        ranks = stats.rankdata(np.abs(nz))
        res.effect_size = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
        res.effect_name = "rang-biserialna r"
        # 95 % IZ mediane razlik (bootstrap)
        rng = np.random.default_rng(0)
        boots = [np.median(rng.choice(diff, len(diff))) for _ in range(2000)]
        res.ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    res.trace.append(f"→ {res.test}")
    return res


def test_paired_binary(before: Sequence[int], after: Sequence[int]) -> TestResult:
    """2 parni BINARNI meritvi (0/1) na istih enotah: McNemarjev test (slajd 5, MerjenjeUjemanja).
    Eksaktna različica (binomski test na diskordantnih parih) – primerna tudi za majhne n."""
    b = np.asarray(before, int)
    a = np.asarray(after, int)
    n01 = int(((b == 0) & (a == 1)).sum())      # 0 -> 1
    n10 = int(((b == 1) & (a == 0)).sum())      # 1 -> 0
    res = TestResult(test="McNemarjev test (eksaktni)", n=len(b),
                     trace=["2 parni binarni meritvi (iste enote)", "→ McNemarjev test"])
    disc = n01 + n10
    res.statistic = float(min(n01, n10))
    res.p_value = float(stats.binomtest(min(n01, n10), disc, 0.5).pvalue) if disc > 0 else 1.0
    res.estimate = float((a.mean() - b.mean()))          # sprememba deleža
    res.effect_size, res.effect_name = float(n01 - n10), "neto št. prehodov 0→1"
    res.notes.append(f"diskordantni pari: 0→1 = {n01}, 1→0 = {n10}")
    return res


def test_repeated(measurements: pd.DataFrame) -> TestResult:
    """≥ 3 ponavljajoče meritve (stolpci = meritve, vrstice = enote)."""
    m = measurements.dropna()
    k = m.shape[1]
    res = TestResult(test="", n=len(m), trace=[f"{k} ponavljajoče meritve na istih enotah"])
    normal = all(is_normal(m[c]) for c in m.columns)
    res.trace.append(f"približno normalna porazdelitev? → {'DA' if normal else 'NE'}")
    cols = list(m.columns)
    if normal:
        import pingouin as pg
        long = m.reset_index(drop=True).assign(unit=range(len(m))).melt(id_vars="unit", var_name="meritev", value_name="v")
        r = pg.rm_anova(data=long, dv="v", within="meritev", subject="unit", detailed=True).iloc[0]
        res.test, res.statistic, res.p_value = "ANOVA za ponovljene meritve", float(r["F"]), float(r["p_unc"])
        res.df = (float(r["DF"]), float(m.shape[0] - 1) * (k - 1))
        res.effect_size, res.effect_name, res.parametric = float(r["ng2"]), "η²G", True
        pair_test = lambda a, b: stats.ttest_rel(a, b).pvalue
        name = "parni t-test + Holm"
    else:
        f, p = stats.friedmanchisquare(*[m[c] for c in cols])
        res.test, res.statistic, res.p_value, res.df = "Friedmanov test", float(f), float(p), k - 1
        res.effect_size, res.effect_name = float(f / (len(m) * (k - 1))), "Kendallov W"
        pair_test = lambda a, b: stats.wilcoxon(a, b).pvalue
        name = "Wilcoxon po parih + Holm"
    if res.p_value < ALPHA:
        pairs = list(combinations(cols, 2))
        raw = [pair_test(m[a], m[b]) for a, b in pairs]
        res.posthoc = pd.DataFrame({"A": [a for a, _ in pairs], "B": [b for _, b in pairs],
                                    "p (surov)": raw, "p": holm(raw)})
        res.posthoc_name = name
    res.trace.append(f"→ {res.test}")
    return res


# --------------------------------------------------------------------------- #
# ANCOVA (oranžno polje v diagramu: skupine + kovariata, npr. baseline)
# --------------------------------------------------------------------------- #
def ancova(df: pd.DataFrame, outcome: str, group: str, covariate: str) -> pd.DataFrame:
    """ANCOVA = outcome ~ group + covariate; vrne ANOVA tabelo (tip II)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    model = smf.ols(f"Q('{outcome}') ~ C(Q('{group}')) + Q('{covariate}')", data=df).fit()
    return sm.stats.anova_lm(model, typ=2)


# --------------------------------------------------------------------------- #
# Glavni dispečer (koren drevesa: »Tip spremenljivk«)
# --------------------------------------------------------------------------- #
def select_and_run(x: pd.Series, y: pd.Series, x_type: str, y_type: str) -> TestResult:
    """
    Izbere in izvede test glede na tip spremenljivk (neodvisna opazovanja).

    x_type, y_type : 'nominal' | 'numeric'
    """
    kinds = {x_type, y_type}
    if kinds == {"nominal"}:
        return test_two_nominal(x, y)
    if kinds == {"numeric"}:
        return test_two_numeric(x, y)
    nom, num = (x, y) if x_type == "nominal" else (y, x)
    d = pd.DataFrame({"g": nom, "v": num}).dropna()
    groups = {str(k): v["v"].values for k, v in d.groupby("g", observed=True) if len(v) > 0}
    if len(groups) < 2:
        raise ValueError("Nominalna spremenljivka ima manj kot 2 skupini.")
    if len(groups) == 2:
        (ka, a), (kb, b) = groups.items()
        r = test_two_independent_groups(a, b)
        r.notes.append(f"razlika: {ka} − {kb}")
        return r
    return test_multi_groups(groups)


def select_paired(*measurements: Sequence[float], binary: bool = False) -> TestResult:
    """Koren drugega diagrama: 2 meritvi → test_paired (binarni izid → McNemar), ≥3 meritve → test_repeated."""
    if len(measurements) == 2 and binary:
        return test_paired_binary(*measurements)
    if len(measurements) == 2:
        return test_paired(*measurements)
    return test_repeated(pd.DataFrame(np.column_stack(measurements)).add_prefix("m"))


# --------------------------------------------------------------------------- #
# Zapis rezultata (slajd »Zapis rezultata«)
# --------------------------------------------------------------------------- #
def format_p(p: float | None) -> str:
    if p is None or np.isnan(p):
        return "p = n/a"
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}".replace(".", ",")


def _fmt(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


def format_result(r: TestResult) -> str:
    """Primer: 't(12,66) = −7,10, p < 0,001, d = 0,84 (95 % IZ …)'."""
    t = r.test
    p = format_p(r.p_value)
    if r.statistic is None:
        return t
    if "t-test" in t:
        dfree = r.df if r.df is not None else np.nan
        s = f"t({_fmt(dfree, 2)}) = {_fmt(r.statistic)}, {p}, {r.effect_name} = {_fmt(r.effect_size)}"
        if r.ci:
            s += f"; razlika = {_fmt(r.estimate)} [95 % IZ {_fmt(r.ci[0])}; {_fmt(r.ci[1])}]"
        return s
    if t.startswith("Mann"):
        return f"U = {_fmt(r.statistic, 0)}, {p}, r = {_fmt(r.effect_size)}"
    if t.startswith("Wilcoxon"):
        return f"W = {_fmt(r.statistic, 0)}, {p}, r = {_fmt(r.effect_size)}"
    if t.startswith("Kruskal"):
        return f"H({r.df}) = {_fmt(r.statistic)}, {p}, ε² = {_fmt(r.effect_size)}"
    if t.startswith("McNemar"):
        return f"McNemar (eksaktni): diskordantni pari = {int(r.statistic)} (manjši), {p}"
    if t.startswith("Friedman"):
        return f"χ²({r.df}) = {_fmt(r.statistic)}, {p}, W = {_fmt(r.effect_size)}"
    if "ANOVA" in t:
        d1, d2 = r.df
        return f"F({_fmt(d1, 0 if float(d1).is_integer() else 2)}; {_fmt(d2, 0 if float(d2).is_integer() else 2)}) = {_fmt(r.statistic)}, {p}, {r.effect_name} = {_fmt(r.effect_size)}"
    if t.startswith("χ²"):
        return f"χ²({r.df}) = {_fmt(r.statistic)}, {p}, V = {_fmt(r.effect_size)}"
    if t.startswith("Fisher"):
        return f"OR = {_fmt(r.estimate)}, {p}"
    if "Pearson" in t:
        return f"r = {_fmt(r.statistic)}, {p}"
    if "Spearman" in t:
        return f"ρ = {_fmt(r.statistic)}, {p}"
    return f"{t}: {_fmt(r.statistic)}, {p}"


def describe_tree() -> str:
    """Izpiše drevo (docstring modula) – uporabno v poročilu/notebooku."""
    return __doc__


# --------------------------------------------------------------------------- #
# Samotest:  python stat_decision_tree.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n = 60
    a, b, c = rng.normal(10, 2, n), rng.normal(12, 2, n), rng.normal(14, 5, n)
    print("--- 2 neodvisni (normalni, enake var.) ---")
    r = test_two_independent_groups(a, b); print(r.trace, format_result(r), sep="\n")
    print("--- 2 neodvisni (neenake var.) ---")
    r = test_two_independent_groups(a, c); print(r.trace, format_result(r), sep="\n")
    print("--- 2 neodvisni (nenormalni) ---")
    r = test_two_independent_groups(rng.exponential(2, n), rng.exponential(3, n)); print(r.trace, format_result(r), sep="\n")
    print("--- 3 skupine (normalne, neenake var.) ---")
    r = test_multi_groups({"A": a, "B": b, "C": c}); print(r.trace, format_result(r)); print(r.posthoc_name, r.posthoc, sep="\n")
    print("--- 3 skupine (nenormalne) ---")
    r = test_multi_groups({k: rng.exponential(s, n) for k, s in zip("ABC", (1, 2, 3))}); print(r.trace, format_result(r)); print(r.posthoc_name, r.posthoc, sep="\n")
    print("--- 2 nominalni ---")
    r = test_two_nominal(pd.Series(rng.choice(["a", "b"], n)), pd.Series(rng.choice(["x", "y"], n))); print(r.trace, format_result(r), sep="\n")
    print("--- 2 numerični ---")
    xx = rng.normal(0, 1, n); r = test_two_numeric(pd.Series(xx), pd.Series(xx + rng.normal(0, 1, n))); print(r.trace, format_result(r), sep="\n")
    print("--- parni ---")
    r = test_paired(a, a + rng.normal(1, 1, n)); print(r.trace, format_result(r), sep="\n")
    print("--- 3 ponavljajoče (nenormalne) ---")
    r = test_repeated(pd.DataFrame({"t1": rng.exponential(1, n), "t2": rng.exponential(2, n), "t3": rng.exponential(3, n)}))
    print(r.trace, format_result(r), r.posthoc, sep="\n")
