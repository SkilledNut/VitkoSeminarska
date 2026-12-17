"""Celice notebooka – 1. del (priprava podatkov, opisna in bivariatna statistika, izbor spremenljivk)."""
from nb_helpers import md, code, interp

cells = []
A = cells.append

A(md("""# Seminarska naloga – Celovita podatkovna analiza in optimizacija procesa
## Uspešnost srednješolcev pri matematiki (UCI *Student Performance*)

**Predmet:** Vitko upravljanje (Lean Six Sigma) · **Regresijski primer:** končna ocena `G3` (0–20) · **Klasifikacijski primer:** opravil predmet (`G3 ≥ 10`) da/ne

Zagon: notebook uporablja izključno lokalne datoteke projekta (brez `../`) in virtualno okolje `venv`.
Struktura sledi navodilom seminarske naloge (točke 1–8). Statistični testi se izbirajo z *avtomatom* `stat_decision_tree.py`, ki implementira odločitveni diagram iz zapiskov Vaje 4."""))

A(code("""import sys, warnings, json
warnings.filterwarnings("ignore")
print("Python:", sys.executable)          # dokaz, da teče kernel iz venv

import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from scipy import stats
import statsmodels.api as sm
from IPython.display import display, Markdown

from utils import *                               # META, load_data, grafi, metrike, Six Sigma ...
from stat_decision_tree import (select_and_run, select_paired, format_result, format_p, holm,
                                is_normal, test_two_nominal, describe_tree)
style()
np.random.seed(SEED)
pd.set_option("display.max_columns", 50, "display.width", 200, "display.max_colwidth", 120)
RESULTS = {}                                      # zbiramo rezultate za poročilo in aplikacijo
print("SEED =", SEED)"""))

# ----------------------------------------------------------------------------- 1.1
A(md("""---
# 1. PRVI DEL: Priprava podatkov in osnovna analiza
## 1.1 Izbor podatkov, namen in cilji

**Baza:** *Student Performance* (Cortez & Silva, 2008; UCI Machine Learning Repository, id 320, https://archive.ics.uci.edu/dataset/320/student+performance). Uporabljamo datoteko `student-mat.csv` (predmet matematika, 395 dijakov dveh portugalskih srednjih šol).

**Proces:** šolski proces »od vstopnih lastnosti dijaka do končne ocene«. V Lean Six Sigma jeziku: *enota* = dijak, *Y* = končna ocena, *napaka (defect)* = ocena pod pragom 10 (predmet ni opravljen).
Šolska ocena je »izdelek« procesa; napake so *Defects* (preoblikovanje, ponavljanje – glej 8 Wastes iz Vaje 2), čakanje na popravni izpit in neizkoriščen talent.

**Namen in cilji analize**
1. Ugotoviti, kateri dejavniki (učni čas, izostanki, pretekli padci, alkohol, podpora …) so povezani s končno oceno.
2. Zgraditi najboljši napovedni model: *a)* **regresija** – napoved ocene `G3`, *b)* **klasifikacija** – napoved, ali dijak opravi (`G3 ≥ 10`).
3. Prek interaktivne aplikacije simulirati, kako bi se napoved spremenila ob spremembi *procesno vplivnih* spremenljivk (učni čas, izostanki, alkohol …), in to ovrednotiti s Six Sigma (DPMO, sigma nivo).

**Pomembna omejitev:** podatki so opazovalni (ne eksperiment). Simulacije so »kaj-če« izračuni na napovednem modelu in ne dokazujejo vzročnosti.

**Odločitev o ocenah `G1`, `G2`:** vmesni oceni sta z `G3` korelirani r = 0,80 oz. 0,90 in sta *posledica* istega procesa (ne vhodni dejavnik, na katerega bi lahko vplivali pred ocenjevanjem). Če ju vključimo, model samo »prepiše« preteklo oceno in ne pove nič o tem, kaj lahko procesno spremenimo. Zato ju izključimo (kot opisna spremenljivka ostaneta v tabelah)."""))

A(code("""vars_tbl = pd.DataFrame([{"spremenljivka": k, "opis / pomen": v[0], "tip": ("numerična/ordinalna" if v[1] == "numeric" else "nominalna"),
                          "vloga": ("CILJ (regresija)" if k == "G3" else "CILJ (klasifikacija)" if k == "pass"
                                    else "izključena" if k in EXCLUDED else "napovednik")} for k, v in META.items()])
display(vars_tbl)
vars_tbl.to_csv(TAB_DIR / "01_spremenljivke.csv", index=False)"""))

# ----------------------------------------------------------------------------- 1.2
A(md("""## 1.2 Pregled in čiščenje podatkov"""))
A(code("""raw = load_data()
print("Dimenzije:", raw.shape)
print("Manjkajoče vrednosti skupaj:", int(raw.isna().sum().sum()))
print("Podvojeni zapisi:", int(raw.duplicated().sum()))

# ekstremne vrednosti po pravilu 1,5·IQR (samo opisno – odločitev spodaj)
rows = []
for c in NUMERIC_FEATURES + ["G3"]:
    q1, q3 = raw[c].quantile([.25, .75]); iqr = q3 - q1
    n_out = int(((raw[c] < q1 - 1.5 * iqr) | (raw[c] > q3 + 1.5 * iqr)).sum())
    rows.append({"spremenljivka": c, "Q1": q1, "Q3": q3, "št. ekstremnih (1,5·IQR)": n_out, "max": raw[c].max()})
display(pd.DataFrame(rows))"""))

A(code("""zero = raw[raw["G3"] == 0]
print(f"Dijaki z G3 = 0: {len(zero)} ({100*len(zero)/len(raw):.1f} %)")
print("  od tega z absences = 0:", int((zero['absences'] == 0).sum()), "| z G2 = 0:", int((zero['G2'] == 0).sum()))
print("Mediana izostankov: G3 = 0 ->", zero['absences'].median(), "| G3 > 0 ->", raw.loc[raw['G3'] > 0, 'absences'].median())

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
plot_hist(ax[0], raw["G3"], "Končna ocena G3 (vsi, n = 395)")
tmp = raw.assign(**{"G3 = 0": np.where(raw["G3"] == 0, "da", "ne")})
plot_by_group(ax[1], tmp, "G3 = 0", "absences", "Izostanki glede na G3 = 0")
plot_hist(ax[2], raw.loc[raw["G3"] > 0, "G3"], "G3 brez ničel (n = 357)")
savefig(fig, "02_g3_nic"); plt.show()"""))

A(code("""# občutljivostna analiza: kako ničle vplivajo na napovedno moč (10-fold CV, hitra modela)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
sens = []
for name, d in [("z ničlami (n = 395)", raw), ("brez ničel (n = 357)", raw[raw['G3'] > 0])]:
    for mname, m in [("Ridge", Ridge(10)), ("Random forest", RandomForestRegressor(300, min_samples_leaf=5, random_state=SEED))]:
        p = make_pipeline(make_preprocessor(FEATURES), m)
        sc = cross_val_score(p, d[FEATURES], d["G3"], cv=KFold(10, shuffle=True, random_state=SEED), scoring="r2")
        sens.append({"podatki": name, "model": mname, "R² (10-fold, mean ± SD)": f"{sc.mean():.3f} ± {sc.std():.3f}"})
display(pd.DataFrame(sens))"""))

A(md("""**Odločitev (utemeljitev):**
* *Manjkajoče vrednosti:* ni jih → nadomeščanje ni potrebno. *Podvojeni zapisi:* ni jih.
* *Ekstremne vrednosti:* večina napovednikov je omejena ordinalna lestvica (1–5); edina prava dolga rep ima `absences` (do 75) – to so realni, procesno pomembni podatki (veliko odsotni dijaki), zato jih **ne brišemo**; modeli so robustni (drevesni/ranžirni), linearni pa uporabljajo regularizacijo.
* *`G3 = 0`:* 38 dijakov. **Vsi** imajo `absences = 0`, čeprav je za njih mediana izostankov sicer 4 – dijak, ki se je izpisal oz. ni pristopil k oceni, nima evidentiranih izostankov. To ni resnična ocena znanja, temveč **administrativna ničla** in povzroča umetno povezavo »0 izostankov → ocena 0« (v modelu bi imelo `absences` napačen, pozitiven predznak). Zato te dijake **izločimo** iz analize (n = 357). Občutljivostna analiza zgoraj pokaže, da ničle bistveno vplivajo na zaključke."""))

A(code("""df = raw[raw["G3"] > 0].reset_index(drop=True).copy()
df["pass"] = (df["G3"] >= PASS_MARK).astype(int)
print("Očiščena baza:", df.shape, "| delež opravljenih:", f"{100*df['pass'].mean():.1f} %")
RESULTS["n_raw"], RESULTS["n_clean"], RESULTS["n_zero"] = len(raw), len(df), len(zero)
RESULTS["pass_rate"] = float(df["pass"].mean())"""))

# ----------------------------------------------------------------------------- 1.3
A(md("""## 1.3 Deskriptivna statistika

Pravilo prikaza: spremenljivka je **normalna**, če Shapiro–Wilk *p* ≥ 0,05 **in** |asimetrija| < 1 → prikažemo *mean ± SD*. Sicer prikažemo **mediano (Q1–Q3)**. Enako pravilo velja za vse grafe: pri nenormalnih spremenljivkah se **ne prikazuje povprečje, ampak mediana** (rdeča črtkana črta, pas = IQR). Kategorialne spremenljivke: *n (%)*."""))
A(code("""desc = descriptive_table(df, FEATURES + ["G1", "G2", "G3", "pass"])
display(desc[["spremenljivka", "opis", "tip", "normalna", "oblika", "povzetek", "min–max"]])
desc.to_csv(TAB_DIR / "03_opisna_statistika.csv", index=False)
num_cols = [c for c in FEATURES + ["G3"] if META[c][1] == "numeric"]
print("Numerične spremenljivke:", len(num_cols), "| normalnih:", int((desc.set_index('spremenljivka').loc[num_cols, 'normalna'] == 'DA').sum()))"""))

A(code("""# numerične spremenljivke: histogrami (središče: mediana za nenormalne, povprečje za normalne)
n = len(num_cols); ncol = 4; nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.9 * nrow))
for ax, c in zip(axes.ravel(), num_cols):
    plot_hist(ax, df[c], c)
for ax in axes.ravel()[n:]: ax.axis("off")
savefig(fig, "03_hist_numericne"); plt.show()"""))
A(code("""# nominalne spremenljivke: stolpčni grafi frekvenc n (%)
nom_cols = NOMINAL_FEATURES + ["pass"]
n = len(nom_cols); ncol = 5; nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(16, 2.8 * nrow))
for ax, c in zip(axes.ravel(), nom_cols):
    plot_bar_counts(ax, df[c], c)
for ax in axes.ravel()[n:]: ax.axis("off")
savefig(fig, "03_bar_nominalne"); plt.show()"""))
A(interp("desc"))

# ----------------------------------------------------------------------------- 1.4
A(md("""## 1.4 Bivariatna analiza (avtomat za izbiro testa)

Za vsak par *napovednik – odvisna spremenljivka* izbere test funkcija `select_and_run()` iz [stat_decision_tree.py](stat_decision_tree.py). Ta v celoti implementira diagram iz Vaje 4 (tip spremenljivk → normalnost → enakost varianc → test → post hoc). Pot po drevesu se zapiše v `trace`. Zaradi številnih testov dodamo še **Holmovo korekcijo** (stolpec *p (Holm)*). Poročamo test, velikost učinka in *p* – ne samo *p* (zapis: Greenland idr., 2016; Wasserstein & Lazar, 2016).

Primer poti po drevesu:"""))
A(code("""r = select_and_run(df["studytime"], df["G3"], "numeric", "numeric")
print("studytime ~ G3:", *r.trace, sep="\\n  "); print("  =>", format_result(r))
r = select_and_run(df["Mjob"], df["G3"], "nominal", "numeric")
print("\\nMjob ~ G3:", *r.trace, sep="\\n  "); print("  =>", format_result(r))
r = select_and_run(df["higher"], df["pass"], "nominal", "nominal")
print("\\nhigher ~ pass:", *r.trace, sep="\\n  "); print("  =>", format_result(r))"""))

A(code("""def bivariate(target: str, target_type: str) -> pd.DataFrame:
    rows, objs = [], {}
    for c in FEATURES:
        r = select_and_run(df[c], df[target], META[c][1], target_type)
        objs[c] = r
        rows.append({"spremenljivka": c, "tip": META[c][1], "test": r.test, "rezultat": format_result(r),
                     "p": r.p_value, "mera učinka": r.effect_name,
                     "učinek": r.effect_size, "pot po drevesu": " > ".join(r.trace[-2:])})
    t = pd.DataFrame(rows)
    t["p (Holm)"] = holm(t["p"].tolist())
    t["značilno (Holm)"] = np.where(t["p (Holm)"] < .05, "DA", np.where(t["p"] < .05, "nominalno", "ne"))
    return t.sort_values("p").reset_index(drop=True), objs

biv_reg, biv_reg_obj = bivariate("G3", "numeric")
biv_cls, biv_cls_obj = bivariate("pass", "nominal")
show = ["spremenljivka", "test", "rezultat", "p", "p (Holm)", "značilno (Holm)"]
print("a) REGRESIJA: napovednik ~ G3"); display(biv_reg[show])
print("b) KLASIFIKACIJA: napovednik ~ pass"); display(biv_cls[show])
biv_reg.to_csv(TAB_DIR / "04_bivariatna_regresija.csv", index=False)
biv_cls.to_csv(TAB_DIR / "04_bivariatna_klasifikacija.csv", index=False)"""))

A(code("""# post hoc za večskupinske nominalne napovednike
for tgt, objs in [("G3", biv_reg_obj), ("pass", biv_cls_obj)]:
    for c, r in objs.items():
        if r.posthoc is not None:
            print(f"\\n{c} ~ {tgt}: {r.test}, post hoc: {r.posthoc_name}")
            display(r.posthoc.round(4))"""))

A(code("""# grafi: 6 najmočnejših povezav za G3. numerične → razsevni diagram + LOWESS; nominalne → boxplot (mediana)
top = biv_reg["spremenljivka"].head(6).tolist()
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, c in zip(axes.ravel(), top):
    if META[c][1] == "numeric": plot_scatter(ax, df, c, "G3", f"{c}: {biv_reg.set_index('spremenljivka').loc[c, 'rezultat']}")
    else: plot_by_group(ax, df, c, "G3", f"{c}: {biv_reg.set_index('spremenljivka').loc[c, 'rezultat']}")
    ax.title.set_fontsize(8)
savefig(fig, "04_biv_regresija"); plt.show()"""))

A(code("""# grafi: klasifikacija. numerični: boxplot po skupinah pass (mediana), nominalni: delež opravljenih (n v oklepaju)
top = biv_cls["spremenljivka"].head(6).tolist()
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, c in zip(axes.ravel(), top):
    t = biv_cls.set_index("spremenljivka").loc[c, "rezultat"]
    if META[c][1] == "numeric":
        plot_by_group(ax, df, "pass", c, f"{c}: {t}"); ax.set_xlabel("pass (0 = ni opravil, 1 = opravil)")
    else:
        g = df.groupby(c)["pass"].agg(["mean", "size"])
        ax.bar(g.index.astype(str), 100 * g["mean"], color="#2a6f97", alpha=.85)
        for i, (m, s) in enumerate(zip(g["mean"], g["size"])): ax.text(i, 100 * m, f"{100*m:.0f} %\\n(n={s})", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 115); ax.set_ylabel("delež opravljenih (%)"); ax.set_xlabel(c); ax.set_title(f"{c}: {t}")
    ax.title.set_fontsize(8)
savefig(fig, "04_biv_klasifikacija"); plt.show()"""))
A(interp("biv"))

# ----------------------------------------------------------------------------- split + 1.5
A(md("""## 2.1 Priprava podatkov za modeliranje – razdelitev 80 % / 20 % (izvedena *pred* izborom spremenljivk)

Izbor spremenljivk (1.5) je del *učenja* modela, zato ga izvedemo samo na učni množici – sicer bi podatki testne množice »uhajali« v model (data leakage). Podatki niso časovno odvisni → naključna razdelitev (seme 42), **stratificirana po `pass`**, enaka za regresijski in klasifikacijski primer. Testno množico ne uporabimo do točke 3."""))
A(code("""from sklearn.model_selection import train_test_split
tr_idx, te_idx = train_test_split(df.index, test_size=0.20, random_state=SEED, stratify=df["pass"])
train, test = df.loc[tr_idx].reset_index(drop=True), df.loc[te_idx].reset_index(drop=True)
print(f"učna množica: {len(train)} | testna množica: {len(test)}")
print("delež opravljenih – učna: %.1f %%, testna: %.1f %%" % (100*train['pass'].mean(), 100*test['pass'].mean()))
med = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})"
cmp = pd.DataFrame({"G3 učna: mediana (Q1–Q3)": [med(train['G3'])], "G3 testna: mediana (Q1–Q3)": [med(test['G3'])]})
display(cmp)
RESULTS["n_train"], RESULTS["n_test"] = len(train), len(test)"""))

A(md("""## 1.5 Izbor spremenljivk (Feature Selection) – samo na učni množici

Uporabimo tri metode in izbiramo po večini glasov (≥ 2 od 3). Ocene se izračunajo na kodiranih stolpcih (one-hot) in nato združijo na izvirno spremenljivko:
1. **Random forest – permutacijska pomembnost** (5-kratna križna validacija; pomembnost se računa na *izpuščenih* podatkih): spremenljivka je izbrana, če je povprečen padec kakovosti > 0,002 (0,2 odstotne točke R² oz. AUC; vse pod tem je šum).
2. **LASSO** (`LassoCV` / L1-logistična z 10-fold CV): izbrana, če je vsaj en njen koeficient ≠ 0.
3. **RFE** (`RFECV`, rekurzivno odstranjevanje s CV): izbrana, če je vsaj en njen stolpec ohranjen."""))

A(code("""from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV, LogisticRegressionCV, LogisticRegression
from sklearn.feature_selection import RFECV
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

def parent_of(col: str) -> str:
    for f in FEATURES:
        if col == f or col.startswith(f + "_"): return f
    raise KeyError(col)

def select_features(task: str):
    y = train["G3"] if task == "reg" else train["pass"]
    pre = make_preprocessor(FEATURES).fit(train[FEATURES])
    Xe = pd.DataFrame(pre.transform(train[FEATURES]), columns=pre.get_feature_names_out())
    parents = np.array([parent_of(c) for c in Xe.columns])
    cv10 = KFold(10, shuffle=True, random_state=SEED) if task == "reg" else StratifiedKFold(10, shuffle=True, random_state=SEED)
    cv5 = KFold(5, shuffle=True, random_state=SEED) if task == "reg" else StratifiedKFold(5, shuffle=True, random_state=SEED)

    # 1) random forest, permutacijska pomembnost na izpuščenih podatkih
    imp = pd.DataFrame(index=FEATURES, columns=range(5), dtype=float)
    for k, (a, b) in enumerate(cv5.split(train, y)):
        rf = (RandomForestRegressor(300, min_samples_leaf=5, max_features=.5, random_state=SEED) if task == "reg"
              else RandomForestClassifier(300, min_samples_leaf=5, max_features=.5, random_state=SEED))
        pipe = make_pipeline(make_preprocessor(FEATURES), rf).fit(train.loc[a, FEATURES], y[a])
        pi = permutation_importance(pipe, train.loc[b, FEATURES], y[b], n_repeats=10, random_state=SEED,
                                    scoring="r2" if task == "reg" else "roc_auc")
        imp[k] = pi.importances_mean
    rf_imp = imp.mean(axis=1)

    # 2) LASSO
    if task == "reg":
        las = LassoCV(cv=cv10, random_state=SEED, max_iter=20000).fit(Xe, y); coef = las.coef_
    else:
        las = LogisticRegressionCV(alphas=20, l1_ratios=(1.0,), cv=cv10, solver="saga", scoring="roc_auc", random_state=SEED, max_iter=5000).fit(Xe, y)
        coef = las.coef_.ravel()
    las_sel = pd.Series(np.abs(coef) > 1e-8, index=Xe.columns).groupby(parents).any().reindex(FEATURES)
    las_abs = pd.Series(np.abs(coef), index=Xe.columns).groupby(parents).sum().reindex(FEATURES)

    # 3) RFE s CV
    est = Ridge(10) if task == "reg" else LogisticRegression(alpha=30, max_iter=2000)
    rfe = RFECV(est, step=1, cv=cv5, scoring="r2" if task == "reg" else "roc_auc", min_features_to_select=3).fit(Xe, y)
    rfe_sel = pd.Series(rfe.support_, index=Xe.columns).groupby(parents).any().reindex(FEATURES)

    out = pd.DataFrame({"RF pomembnost": rf_imp, "RF izbrana": rf_imp > 0.002, "LASSO |koef|": las_abs, "LASSO izbrana": las_sel, "RFE izbrana": rfe_sel})
    out["glasovi"] = out[["RF izbrana", "LASSO izbrana", "RFE izbrana"]].sum(axis=1)
    out["VKLJUČENA"] = out["glasovi"] >= 2
    return out.sort_values(["glasovi", "RF pomembnost"], ascending=False)

fs_reg = select_features("reg"); fs_cls = select_features("cls")
print("a) REGRESIJA – izbor spremenljivk"); display(fs_reg.round(4))
print("b) KLASIFIKACIJA – izbor spremenljivk"); display(fs_cls.round(4))
SEL_REG = fs_reg.index[fs_reg["VKLJUČENA"]].tolist(); SEL_CLS = fs_cls.index[fs_cls["VKLJUČENA"]].tolist()
print("\\nRegresija (%d):" % len(SEL_REG), SEL_REG); print("Klasifikacija (%d):" % len(SEL_CLS), SEL_CLS)
fs_reg.to_csv(TAB_DIR / "05_izbor_regresija.csv"); fs_cls.to_csv(TAB_DIR / "05_izbor_klasifikacija.csv")
RESULTS["sel_reg"], RESULTS["sel_cls"] = SEL_REG, SEL_CLS"""))

A(code("""fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, fs, t in zip(ax, (fs_reg, fs_cls), ("Regresija (G3)", "Klasifikacija (pass)")):
    s = fs["RF pomembnost"].sort_values()
    a.barh(s.index, s.values, color=["#3d9970" if fs.loc[i, "VKLJUČENA"] else "#b0b0b0" for i in s.index])
    a.axvline(0, color="k", lw=.8); a.set_title(f"RF permutacijska pomembnost – {t}\\n(zeleno = vključena v modele po večini glasov)")
    a.set_xlabel("povprečen padec " + ("R²" if "G3" in t else "AUC") + " ob premešanju (CV, učna množica)")
savefig(fig, "05_izbor"); plt.show()"""))
A(interp("fs"))
