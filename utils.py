"""
utils.py – pomožne funkcije za seminarsko nalogo (študentska uspešnost pri matematiki).

* meta podatkov (opis, tip spremenljivke)
* opisna statistika: mean ± SD za normalne, mediana (Q1–Q3) za nenormalne spremenljivke
* grafi: pri nenormalnih spremenljivkah se NIKJER ne prikazuje povprečje, ampak mediana (+ IQR)
* ocenjevanje modelov (metrike), Six Sigma (DPMO, sigma nivo)
* gradnja predprocesiranja (ColumnTransformer) – uporablja tudi Streamlit aplikacija

Vse poti so relativne glede na mapo projekta (brez ../).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stat_decision_tree import is_normal

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "raw" / "student-mat.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
MODEL_DIR = ROOT / "models"
for _d in (FIG_DIR, TAB_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
PASS_MARK = 10          # G3 >= 10 -> uspešno opravljen predmet (portugalska lestvica 0–20)

# --------------------------------------------------------------------------- #
# Meta spremenljivk: (opis, tip)   tip: 'nominal' | 'numeric'  (ordinalne 1–5 = numeric)
# --------------------------------------------------------------------------- #
META = {
    "school":     ("Šola (GP / MS)", "nominal"),
    "sex":        ("Spol (F / M)", "nominal"),
    "age":        ("Starost (15–22)", "numeric"),
    "address":    ("Tip bivališča (U urbano / R podeželje)", "nominal"),
    "famsize":    ("Velikost družine (LE3 ≤3 / GT3 >3)", "nominal"),
    "Pstatus":    ("Skupno bivanje staršev (T / A)", "nominal"),
    "Medu":       ("Izobrazba matere (0–4, ordinalna)", "numeric"),
    "Fedu":       ("Izobrazba očeta (0–4, ordinalna)", "numeric"),
    "Mjob":       ("Poklic matere", "nominal"),
    "Fjob":       ("Poklic očeta", "nominal"),
    "reason":     ("Razlog za izbiro šole", "nominal"),
    "guardian":   ("Skrbnik", "nominal"),
    "traveltime": ("Čas poti v šolo (1 <15 min … 4 >1 h, ordinalna)", "numeric"),
    "studytime":  ("Tedenski čas učenja (1 <2 h, 2: 2–5 h, 3: 5–10 h, 4 >10 h, ordinalna)", "numeric"),
    "failures":   ("Št. prejšnjih padcev (0–3)", "numeric"),
    "schoolsup":  ("Dodatna šolska podpora (yes/no)", "nominal"),
    "famsup":     ("Podpora družine pri učenju (yes/no)", "nominal"),
    "paid":       ("Plačane inštrukcije iz matematike (yes/no)", "nominal"),
    "activities": ("Obšolske dejavnosti (yes/no)", "nominal"),
    "nursery":    ("Obiskoval vrtec (yes/no)", "nominal"),
    "higher":     ("Želi nadaljevati v visokošolsko izobraževanje (yes/no)", "nominal"),
    "internet":   ("Internet doma (yes/no)", "nominal"),
    "romantic":   ("V partnerskem odnosu (yes/no)", "nominal"),
    "famrel":     ("Kakovost družinskih odnosov (1–5)", "numeric"),
    "freetime":   ("Prosti čas po pouku (1–5)", "numeric"),
    "goout":      ("Druženje s prijatelji (1–5)", "numeric"),
    "Dalc":       ("Alkohol med tednom (1–5)", "numeric"),
    "Walc":       ("Alkohol ob koncih tedna (1–5)", "numeric"),
    "health":     ("Zdravstveno stanje (1–5)", "numeric"),
    "absences":   ("Št. izostankov od pouka (0–93)", "numeric"),
    "G1":         ("Ocena 1. obdobja (0–20) – IZKLJUČENA iz modelov", "numeric"),
    "G2":         ("Ocena 2. obdobja (0–20) – IZKLJUČENA iz modelov", "numeric"),
    "G3":         ("Končna ocena (0–20) – CILJ (regresija)", "numeric"),
    "pass":       ("G3 ≥ 10 (1 = opravil, 0 = ni opravil) – CILJ (klasifikacija)", "nominal"),
}
EXCLUDED = ["G1", "G2"]                       # niso procesno vplivne in "pojasnijo" G3 (r = 0,80 / 0,90)
FEATURES = [c for c in META if c not in EXCLUDED + ["G3", "pass"]]
NUMERIC_FEATURES = [c for c in FEATURES if META[c][1] == "numeric"]
NOMINAL_FEATURES = [c for c in FEATURES if META[c][1] == "nominal"]

# kontrolne (procesno vplivne) spremenljivke – za simulacije sprememb
CONTROLLABLE = {
    "studytime": "Tedenski čas učenja",
    "absences": "Št. izostankov",
    "Dalc": "Alkohol med tednom",
    "Walc": "Alkohol ob koncih tedna",
    "goout": "Druženje s prijatelji",
    "freetime": "Prosti čas",
    "paid": "Plačane inštrukcije",
    "schoolsup": "Dodatna šolska podpora",
    "famsup": "Podpora družine",
    "activities": "Obšolske dejavnosti",
    "internet": "Internet doma",
    "romantic": "Partnerski odnos",
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE, sep=";")
    df["pass"] = (df["G3"] >= PASS_MARK).astype(int)
    return df


# --------------------------------------------------------------------------- #
# Opisna statistika
# --------------------------------------------------------------------------- #
def _fmt(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


def describe_numeric(s: pd.Series) -> dict:
    """mean ± SD če je spremenljivka normalna, sicer mediana (Q1–Q3)."""
    s = s.dropna()
    normal = is_normal(s)
    q1, med, q3 = s.quantile([.25, .5, .75])
    p = stats.shapiro(s).pvalue if len(s) >= 3 else np.nan
    return {
        "normalna": "DA" if normal else "NE",
        "Shapiro p": p,
        "asimetrija": stats.skew(s),
        "povzetek": f"{_fmt(s.mean())} ± {_fmt(s.std())}" if normal else f"{_fmt(med)} ({_fmt(q1)}–{_fmt(q3)})",
        "oblika": "mean ± SD" if normal else "mediana (Q1–Q3)",
        "min–max": f"{_fmt(s.min(), 0)}–{_fmt(s.max(), 0)}",
        "n manjkajočih": int(s.isna().sum()),
    }


def describe_nominal(s: pd.Series) -> dict:
    vc = s.value_counts()
    txt = "; ".join(f"{k}: {v} ({_fmt(100 * v / len(s), 1)} %)" for k, v in vc.items())
    return {"normalna": "–", "Shapiro p": np.nan, "asimetrija": np.nan, "povzetek": txt,
            "oblika": "n (%)", "min–max": f"{len(vc)} kategorij", "n manjkajočih": int(s.isna().sum())}


def descriptive_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        d = describe_numeric(df[c]) if META[c][1] == "numeric" else describe_nominal(df[c])
        rows.append({"spremenljivka": c, "opis": META[c][0], "tip": META[c][1], **d})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Grafi – središče vedno ustrezno porazdelitvi (mean če normalna, sicer mediana)
# --------------------------------------------------------------------------- #
def style():
    matplotlib.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .25, "axes.titlesize": 11, "axes.labelsize": 10,
        "font.size": 9, "axes.prop_cycle": plt.cycler(color=["#2a6f97", "#e07a5f", "#3d9970", "#8d6e97", "#bc8f2c"]),
    })


def center_of(s: pd.Series) -> tuple[str, float]:
    """('povprečje', mean) za normalne, ('mediana', median) za nenormalne."""
    s = s.dropna()
    return ("povprečje", s.mean()) if is_normal(s) else ("mediana", s.median())


def plot_hist(ax, s: pd.Series, title: str | None = None, bins: int | None = None):
    s = s.dropna()
    discrete = s.nunique() <= 12
    if discrete:
        vc = s.value_counts().sort_index()
        ax.bar(vc.index.astype(str), vc.values, color="#2a6f97", alpha=.85)
        ax.set_ylabel("število")
        label, val = center_of(s)
        # središče označimo s položajem v kategorijah (najbližja kategorija)
        idx = list(vc.index)
        pos = np.interp(val, idx, range(len(idx))) if len(idx) > 1 else 0
        ax.axvline(pos, color="#e07a5f", ls="--", lw=1.6, label=f"{label} = {_fmt(val)}")
    else:
        ax.hist(s, bins=bins or "fd", color="#2a6f97", alpha=.85, edgecolor="white")
        ax.set_ylabel("število")
        label, val = center_of(s)
        ax.axvline(val, color="#e07a5f", ls="--", lw=1.6, label=f"{label} = {_fmt(val)}")
        if label == "mediana":      # IQR kot pas, ker je mediana središče
            q1, q3 = s.quantile([.25, .75])
            ax.axvspan(q1, q3, color="#e07a5f", alpha=.12, label=f"IQR {_fmt(q1)}–{_fmt(q3)}")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title or "")


def plot_bar_counts(ax, s: pd.Series, title: str | None = None):
    vc = s.value_counts()
    ax.bar(vc.index.astype(str), vc.values, color="#2a6f97", alpha=.85)
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v}\n({100 * v / len(s):.0f} %)", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, vc.max() * 1.25)
    ax.set_ylabel("število")
    ax.set_title(title or "")


def plot_by_group(ax, df: pd.DataFrame, x: str, y: str, title: str | None = None):
    """Boxplot po skupinah; odvisno od normalnosti v VSEH skupinah označi povprečje ali mediano."""
    order = sorted(df[x].dropna().unique())
    data = [df.loc[df[x] == g, y].dropna().values for g in order]
    all_normal = all(is_normal(d) for d in data)
    bp = ax.boxplot(data, tick_labels=[str(o) for o in order], patch_artist=True, showfliers=True,
                    medianprops=dict(color="#e07a5f", lw=2))
    for patch in bp["boxes"]:
        patch.set(facecolor="#cfe3f1", edgecolor="#2a6f97")
    if all_normal:            # normalno -> kažemo povprečje
        ax.scatter(range(1, len(order) + 1), [d.mean() for d in data], marker="D", color="black", zorder=5,
                   label="povprečje")
        ax.legend(frameon=False, fontsize=8)
    for i, d in enumerate(data, 1):
        ax.text(i, ax.get_ylim()[0], f"n={len(d)}", ha="center", va="bottom", fontsize=7, color="#555")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title or ("mediana (črta) – " + ("povprečje (◆) dodano, ker je normalno" if all_normal else "porazdelitve niso normalne, zato mediana")))


def plot_median_iqr_bars(ax, df: pd.DataFrame, x: str, y: str, title: str | None = None):
    """Stolpčni graf središča po skupinah: mediana + IQR, če katera skupina ni normalna; sicer povprečje ± SD."""
    order = sorted(df[x].dropna().unique())
    data = [df.loc[df[x] == g, y].dropna() for g in order]
    all_normal = all(is_normal(d) for d in data)
    if all_normal:
        c = [d.mean() for d in data]
        err = [d.std() for d in data]
        ax.bar([str(o) for o in order], c, yerr=err, capsize=4, color="#2a6f97", alpha=.85)
        ax.set_ylabel(f"{y}: povprečje ± SD")
    else:
        c = [d.median() for d in data]
        lo = [d.median() - d.quantile(.25) for d in data]
        hi = [d.quantile(.75) - d.median() for d in data]
        ax.bar([str(o) for o in order], c, yerr=[lo, hi], capsize=4, color="#2a6f97", alpha=.85)
        ax.set_ylabel(f"{y}: mediana (Q1–Q3)")
    ax.set_xlabel(x)
    ax.set_title(title or "")


def plot_scatter(ax, df: pd.DataFrame, x: str, y: str, title: str | None = None):
    """Razsevni diagram; trend = LOWESS (neodvisen od normalnosti); jitter za diskretne x."""
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    xv = df[x].astype(float).values
    jit = rng.normal(0, .08, len(df)) if df[x].nunique() <= 12 else 0
    ax.scatter(xv + jit, df[y] + rng.normal(0, .12, len(df)), s=14, alpha=.4, color="#2a6f97")
    lo = sm.nonparametric.lowess(df[y].values, xv, frac=.6)
    ax.plot(lo[:, 0], lo[:, 1], color="#e07a5f", lw=2, label="LOWESS trend")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title or "")


def savefig(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


# --------------------------------------------------------------------------- #
# Predprocesiranje (uporablja ga tudi aplikacija)
# --------------------------------------------------------------------------- #
def make_preprocessor(features: list[str]) -> ColumnTransformer:
    num = [f for f in features if META[f][1] == "numeric"]
    nom = [f for f in features if META[f][1] == "nominal"]
    return ColumnTransformer(
        [("num", StandardScaler(), num),
         ("nom", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), nom)],
        remainder="drop", verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------- #
# Metrike
# --------------------------------------------------------------------------- #
def mape(y, p):
    """MAPE samo za y > 0 (G3 = 0 bi povzročil deljenje z 0)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)


def reg_metrics(y, p) -> dict:
    return {"R2": r2_score(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": mean_absolute_error(y, p), "MAPE": mape(y, p)}


def clf_metrics(y, proba, thr: float = .5) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    d = lambda a, b: a / b if b else np.nan
    return {"AUC": roc_auc_score(y, proba), "Accuracy": accuracy_score(y, pred),
            "Sensitivity": d(tp, tp + fn), "Specificity": d(tn, tn + fp),
            "PPV": d(tp, tp + fp), "NPV": d(tn, tn + fn), "F1": f1_score(y, pred, zero_division=0),
            "Brier": brier_score_loss(y, proba)}


# --------------------------------------------------------------------------- #
# Six Sigma
# --------------------------------------------------------------------------- #
def dpmo(defects: int, units: int, opportunities: int = 1) -> float:
    return defects / (units * opportunities) * 1e6


def sigma_level(dpmo_value: float, shift: float = 1.5) -> float:
    """Sigma nivo z običajnim 1,5σ premikom: Z = Φ⁻¹(1 − DPMO/10⁶) + 1,5."""
    p_def = min(max(dpmo_value / 1e6, 1e-9), 1 - 1e-9)
    return float(stats.norm.ppf(1 - p_def) + shift)


# --------------------------------------------------------------------------- #
# Design matrix za statsmodels (OLS / Logit): AIC, BIC, koeficienti na izvirni lestvici
# --------------------------------------------------------------------------- #
def design_matrix(df: pd.DataFrame, features: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    import statsmodels.api as sm
    X = pd.get_dummies(df[features], drop_first=True, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return sm.add_constant(X, has_constant="add")


def central(values, kind: str | None = None):
    """Središče napovedi/razlik: kind = 'povprečje' | 'mediana'; če None, izbere glede na normalnost."""
    v = pd.Series(values).dropna()
    kind = kind or ("povprečje" if is_normal(v) else "mediana")
    return kind, (v.mean() if kind == "povprečje" else v.median())


def bland_altman(ax, a, b, label_a="dejansko", label_b="napovedano", title=None):
    """Bland–Altman (Giavarina 2015): razlika (b − a) proti povprečju obeh metod.
    Normalne razlike -> povprečje ± 1,96 SD; sicer mediana in 2,5.–97,5. percentil (brez povprečja)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff, avg = b - a, (a + b) / 2
    ax.scatter(avg, diff, s=16, alpha=.5, color="#2a6f97")
    if is_normal(diff):
        c, lo, hi = diff.mean(), diff.mean() - 1.96 * diff.std(ddof=1), diff.mean() + 1.96 * diff.std(ddof=1)
        names = ("povprečna razlika", "−1,96 SD", "+1,96 SD")
    else:
        c, lo, hi = np.median(diff), *np.percentile(diff, [2.5, 97.5])
        names = ("mediana razlike", "2,5. percentil", "97,5. percentil")
    for v, n, ls in ((c, names[0], "-"), (lo, names[1], "--"), (hi, names[2], "--")):
        ax.axhline(v, color="#e07a5f", ls=ls, lw=1.4)
        ax.text(ax.get_xlim()[1], v, f" {n}: {v:.2f}", va="center", fontsize=7)
    ax.set_xlabel(f"povprečje ({label_a}, {label_b})")
    ax.set_ylabel(f"razlika ({label_b} − {label_a})")
    ax.set_title(title or "Bland–Altman")
    return c, lo, hi
