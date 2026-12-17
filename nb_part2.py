"""Celice notebooka – 2. del (gradnja modelov, 10-fold CV, izbor 3 najboljših, test)."""
from nb_helpers import md, code, interp

cells = []
A = cells.append

A(md("""---
# 2. DRUGI DEL: Gradnja in ocenjevanje modelov
## 2.2 Gradnja modelov na učni množici, optimizacija hiperparametrov in 10-fold validacija

Za vsak primer (regresija, klasifikacija) preizkusimo **linearni/logistični model + 5 inteligentnih algoritmov** (odločitveno drevo, random forest, gradient boosting, k-NN, SVM). Nobeden ne uporablja privzetih nastavitev:
hiperparametre iščemo z `GridSearchCV` (10-fold, **seme 42**: `KFold/StratifiedKFold(shuffle=True, random_state=42)`; vsi modeli uporabijo *iste* delitve, zato so rezultati po zgibih primerljivi).
Predprocesiranje (standardizacija + one-hot) je znotraj `Pipeline`, zato se v vsakem zgibu uči samo na učnem delu zgiba (brez uhajanja).
Opomba: ker hiperparametre izbiramo na istih zgibih, so CV vrednosti rahlo optimistične – končna, nepristranska ocena je šele na testni množici (točka 3).

**Metrike:** regresija – R², RMSE, MAE, MAPE (MAPE samo za `G3 > 0`, kar po čiščenju velja za vse); klasifikacija – AUC, točnost, senzitivnost, specifičnost, PPV, NPV, F1, Brier (pozitivni razred = *opravil*, prag 0,5 v CV; definicije po zapiskih *Merjenje točnosti diagnostičnih testov*).
**AIC/BIC** sta definirana samo za parametrične verjetnostne modele (linearni, logistični); za drevesne, jedrne in k-NN modele nista smiselna (označeno *n/a*). Pri Ridge/penalizirani logistični regresiji ju izračunamo za neregulariziran model z istimi spremenljivkami."""))

A(code("""from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import roc_curve

def mk_pipe(model, features):
    return Pipeline([("pre", make_preprocessor(features)), ("m", model)])

REG_MODELS = {   # ime: (tip, model, mreža hiperparametrov)
    "Ridge (linearna)":   ("linearni", Ridge(), {"m__alpha": [0.1, 1, 3, 10, 30, 100, 300]}),
    "Odločitveno drevo":  ("drevo", DecisionTreeRegressor(random_state=SEED), {"m__max_depth": [2, 3, 4, 5, 7], "m__min_samples_leaf": [5, 10, 20]}),
    "Random forest":      ("ansambel (bagging)", RandomForestRegressor(n_estimators=300, random_state=SEED),
                           {"m__max_depth": [3, 5, None], "m__min_samples_leaf": [3, 5, 10], "m__max_features": [.33, .6, 1.0]}),
    "Gradient boosting":  ("ansambel (boosting)", GradientBoostingRegressor(subsample=.8, random_state=SEED),
                           {"m__n_estimators": [50, 100, 200], "m__learning_rate": [.02, .05, .1], "m__max_depth": [1, 2, 3]}),
    "k-NN":               ("na primerih", KNeighborsRegressor(), {"m__n_neighbors": [5, 10, 15, 25, 40], "m__weights": ["uniform", "distance"]}),
    "SVR (RBF)":          ("jedrni", SVR(), {"m__C": [.3, 1, 3, 10], "m__gamma": ["scale", .01, .03, .1], "m__epsilon": [.1, .5, 1]}),
}
CLS_MODELS = {
    "Logistična (reg.)":  ("linearni", LogisticRegression(solver="saga", max_iter=5000, random_state=SEED),
                           {"m__alpha": [1, 3, 10, 30, 100, 300], "m__l1_ratio": [0.0, 0.5, 1.0]}),
    "Odločitveno drevo":  ("drevo", DecisionTreeClassifier(random_state=SEED),
                           {"m__criterion": ["gini", "entropy"], "m__max_depth": [2, 3, 4, 5], "m__min_samples_leaf": [5, 10, 20]}),
    "Random forest":      ("ansambel (bagging)", RandomForestClassifier(n_estimators=300, random_state=SEED),
                           {"m__max_depth": [3, 5, None], "m__min_samples_leaf": [3, 5, 10], "m__max_features": ["sqrt", .6, 1.0]}),
    "Gradient boosting":  ("ansambel (boosting)", GradientBoostingClassifier(subsample=.8, random_state=SEED),
                           {"m__n_estimators": [50, 100, 200], "m__learning_rate": [.02, .05, .1], "m__max_depth": [1, 2, 3]}),
    "k-NN":               ("na primerih", KNeighborsClassifier(), {"m__n_neighbors": [5, 10, 15, 25, 40], "m__weights": ["uniform", "distance"]}),
    "SVM (RBF)":          ("jedrni", SVC(probability=True, random_state=SEED), {"m__C": [.3, 1, 3, 10], "m__gamma": ["scale", .01, .03, .1]}),
}

CV_REG = KFold(10, shuffle=True, random_state=SEED)
CV_CLS = StratifiedKFold(10, shuffle=True, random_state=SEED)

def tune(models, features, X, y, cv, scoring):
    fitted = {}
    for name, (typ, est, grid) in models.items():
        gs = GridSearchCV(mk_pipe(est, features), grid, cv=cv, scoring=scoring, n_jobs=-1).fit(X[features], y)
        fitted[name] = gs
        print(f"  {name:20s} najboljši parametri: { {k[3:]: v for k, v in gs.best_params_.items()} } | CV {scoring} = {gs.best_score_:.4f}")
    return fitted

def cv_fold_metrics(est, X, y, cv, kind):
    \"\"\"10-fold CV s fiksnimi zgibi: vrne metrike po zgibih in out-of-fold napovedi.\"\"\"
    rows, oof = [], np.zeros(len(y))
    for a, b in cv.split(X, y):
        m = clone(est).fit(X.iloc[a], y.iloc[a])
        if kind == "reg":
            p = m.predict(X.iloc[b]); rows.append(reg_metrics(y.iloc[b], p))
        else:
            p = m.predict_proba(X.iloc[b])[:, 1]; rows.append(clf_metrics(y.iloc[b], p))
        oof[b] = p
    return pd.DataFrame(rows), oof

def pm(s, nd=3):
    return f"{s.mean():.{nd}f} ± {s.std():.{nd}f}".replace(".", ",")

def aic_bic(kind, features):
    \"\"\"Pravi AIC/BIC (statsmodels, neregulariziran model, izvirna lestvica spremenljivk, učna množica).\"\"\"
    X = design_matrix(train, features)
    if kind == "reg":
        r = sm.OLS(train["G3"], X).fit()
    else:
        r = sm.Logit(train["pass"], X).fit(disp=0, maxiter=200)
    return r.aic, r.bic"""))

A(md("""### a) REGRESIJA – ciljna spremenljivka `G3`"""))
A(code("""print("Optimizacija hiperparametrov (regresija), spremenljivke:", SEL_REG)
y_tr_reg = train["G3"]
gs_reg = tune(REG_MODELS, SEL_REG, train, y_tr_reg, CV_REG, "neg_root_mean_squared_error")"""))
A(code("""def evaluate_all(models, gs, features, y, cv, kind, sort_col, ascending):
    folds, oofs, rows = {}, {}, []
    for name, (typ, est, grid) in models.items():
        best = gs[name].best_estimator_
        f, oof = cv_fold_metrics(best, train[features], y, cv, kind)
        folds[name], oofs[name] = f, oof
        resub = best.fit(train[features], y)
        tr_metric = (reg_metrics(y, resub.predict(train[features])) if kind == "reg"
                     else clf_metrics(y, resub.predict_proba(train[features])[:, 1]))
        row = {"Model": name, "Tip": typ, "Parametri": ", ".join(f"{k[3:]}={v}" for k, v in gs[name].best_params_.items())}
        for m in f.columns: row[m] = pm(f[m])
        ab = aic_bic(kind, features) if typ == "linearni" else None
        row["AIC / BIC"] = f"{ab[0]:.1f} / {ab[1]:.1f}" if ab else "n/a"
        row["_cv"] = f[sort_col].mean(); row["_train"] = tr_metric[sort_col]
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("_cv", ascending=ascending).reset_index(drop=True)
    top3 = tab["Model"].head(3).tolist()
    tab["Komentar"] = [f"rang {i+1}/{len(tab)} po {sort_col}; učna {sort_col} {r['_train']:.3f} vs CV {r['_cv']:.3f} (razlika {abs(r['_train']-r['_cv']):.3f})" for i, r in tab.iterrows()]
    tab["Izbor"] = np.where(tab["Model"].isin(top3), "✔ top 3", "")
    return tab.drop(columns=["_cv", "_train"]), folds, oofs, top3

tab_reg, folds_reg, oof_reg, TOP_REG = evaluate_all(REG_MODELS, gs_reg, SEL_REG, y_tr_reg, CV_REG, "reg", "RMSE", True)
print("Tabela: Primerjava algoritmov (10-fold CV, mean ± SD) – REGRESIJA")
display(tab_reg); tab_reg.to_csv(TAB_DIR / "06_cv_regresija.csv", index=False)
print("Top 3:", TOP_REG)"""))
A(code("""# grafična primerjava: boxplot metrik po zgibih (mediana, ne povprečje)
def fold_boxplots(folds, metrics, fname, title):
    fig, ax = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.2))
    names = list(folds)
    for a, m in zip(np.atleast_1d(ax), metrics):
        a.boxplot([folds[n][m].values for n in names], tick_labels=names, patch_artist=True,
                  boxprops=dict(facecolor="#cfe3f1", edgecolor="#2a6f97"), medianprops=dict(color="#e07a5f", lw=2))
        a.set_title(f"{m} po 10 zgibih (črta = mediana)"); a.tick_params(axis="x", rotation=30)
    fig.suptitle(title); savefig(fig, fname); plt.show()

fold_boxplots(folds_reg, ["RMSE", "R2", "MAE"], "06_cv_regresija", "Regresija – 10-fold CV")

# ali so razlike med modeli med zgibi sploh statistično zaznavne? (ponavljajoče meritve na istih zgibih → avtomat)
rm = select_paired(*[folds_reg[n]["RMSE"].values for n in folds_reg])
print(*rm.trace, sep="\\n"); print(format_result(rm))
if rm.posthoc is not None:
    ph = rm.posthoc.copy(); names = list(folds_reg); ph["A"] = ph["A"].map(lambda s: names[int(s[1:])]); ph["B"] = ph["B"].map(lambda s: names[int(s[1:])])
    print("post hoc:", rm.posthoc_name); display(ph[ph["p"] < .05].round(4))"""))
A(interp("cv_reg"))

A(md("""### b) KLASIFIKACIJA – ciljna spremenljivka `pass` (G3 ≥ 10)"""))
A(code("""print("Optimizacija hiperparametrov (klasifikacija), spremenljivke:", SEL_CLS)
y_tr_cls = train["pass"]
gs_cls = tune(CLS_MODELS, SEL_CLS, train, y_tr_cls, CV_CLS, "roc_auc")
tab_cls, folds_cls, oof_cls, TOP_CLS = evaluate_all(CLS_MODELS, gs_cls, SEL_CLS, y_tr_cls, CV_CLS, "cls", "AUC", False)
print("\\nTabela: Primerjava algoritmov (10-fold CV, mean ± SD) – KLASIFIKACIJA")
display(tab_cls); tab_cls.to_csv(TAB_DIR / "06_cv_klasifikacija.csv", index=False)
print("Top 3:", TOP_CLS)"""))
A(code("""fold_boxplots(folds_cls, ["AUC", "F1", "Brier"], "06_cv_klasifikacija", "Klasifikacija – 10-fold CV")
rm = select_paired(*[folds_cls[n]["AUC"].values for n in folds_cls])
print(*rm.trace, sep="\\n"); print(format_result(rm))
if rm.posthoc is not None:
    ph = rm.posthoc.copy(); names = list(folds_cls); ph["A"] = ph["A"].map(lambda s: names[int(s[1:])]); ph["B"] = ph["B"].map(lambda s: names[int(s[1:])])
    print("post hoc:", rm.posthoc_name); display(ph[ph["p"] < .05].round(4))"""))
A(interp("cv_cls"))

# ----------------------------------------------------------------------------- 3
A(md("""---
# 3. Izbor 3 najboljših algoritmov in testiranje na testni množici

Po validacijskih rezultatih (RMSE oz. AUC v 10-fold CV) izberemo 3 najboljše algoritme in jih **ponovno zgradimo na celotni učni množici (80 %)**. **Testno množico uporabimo prvič šele zdaj.**
*Klasifikacija:* prag za razvrstitev ni 0,5, temveč Youdenov prag (max senzitivnost + specifičnost − 1, ROC – zapiski *Merjenje točnosti diagnostičnih testov*), določen izključno iz out-of-fold napovedi na učni množici. S tem se izognemo pristranski izbiri praga na testnih podatkih.
95 % intervali zaupanja metrik na testni množici so bootstrap (2000 ponovitev, percentilna metoda)."""))

A(code("""def youden_threshold(y, proba):
    fpr, tpr, thr = roc_curve(y, proba)
    return float(thr[np.argmax(tpr - fpr)])

def boot_ci(y, p, fn, key, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p); vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2 and key == "AUC": continue
        vals.append(fn(y[i], p[i])[key])
    return np.percentile(vals, [2.5, 97.5])

FINAL_REG, FINAL_CLS, THR = {}, {}, {}
for name in TOP_REG:
    FINAL_REG[name] = clone(gs_reg[name].best_estimator_).fit(train[SEL_REG], train["G3"])
for name in TOP_CLS:
    FINAL_CLS[name] = clone(gs_cls[name].best_estimator_).fit(train[SEL_CLS], train["pass"])
    THR[name] = youden_threshold(train["pass"], oof_cls[name])
print("Youdenov prag (iz OOF na učni):", {k: round(v, 3) for k, v in THR.items()})

# --- regresija na testni množici
P_te_reg = {n: m.predict(test[SEL_REG]) for n, m in FINAL_REG.items()}
rows = []
for n in TOP_REG:
    mt = reg_metrics(test["G3"], P_te_reg[n]); row = {"Model": n, "Tip": REG_MODELS[n][0],
          "Parametri": ", ".join(f"{k[3:]}={v}" for k, v in gs_reg[n].best_params_.items())}
    for k, v in mt.items():
        ci = boot_ci(test["G3"], P_te_reg[n], reg_metrics, k)
        row[k] = f"{v:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]".replace(".", ",")
    row["_rmse"] = mt["RMSE"]
    ab = aic_bic("reg", SEL_REG) if REG_MODELS[n][0] == "linearni" else None
    row["AIC / BIC"] = f"{ab[0]:.1f} / {ab[1]:.1f}" if ab else "n/a"
    rows.append(row)
test_reg = pd.DataFrame(rows).sort_values("_rmse").reset_index(drop=True)
BEST_REG = test_reg.loc[0, "Model"]
test_reg["Komentar"] = [f"CV RMSE {folds_reg[m]['RMSE'].mean():.2f} → test {r:.2f}" for m, r in zip(test_reg["Model"], test_reg["_rmse"])]
test_reg["Izbor"] = ["✔ najboljši na testu"] + [""] * (len(test_reg) - 1)
test_reg = test_reg.drop(columns="_rmse")
print("Tabela: Primerjava modelov na TESTNI množici (točka ocena [95 % IZ]) – REGRESIJA"); display(test_reg)
test_reg.to_csv(TAB_DIR / "07_test_regresija.csv", index=False)"""))

A(code("""# --- klasifikacija na testni množici
P_te_cls = {n: m.predict_proba(test[SEL_CLS])[:, 1] for n, m in FINAL_CLS.items()}
rows = []
for n in TOP_CLS:
    mt = clf_metrics(test["pass"], P_te_cls[n], THR[n]); row = {"Model": n, "Tip": CLS_MODELS[n][0],
          "Parametri": ", ".join(f"{k[3:]}={v}" for k, v in gs_cls[n].best_params_.items()), "Prag": round(THR[n], 3)}
    for k, v in mt.items():
        ci = boot_ci(test["pass"], P_te_cls[n], lambda yy, pp: clf_metrics(yy, pp, THR[n]), k)
        row[k] = f"{v:.3f} [{np.nanmin(ci):.3f}; {np.nanmax(ci):.3f}]".replace(".", ",")
    row["_auc"] = mt["AUC"]
    ab = aic_bic("cls", SEL_CLS) if CLS_MODELS[n][0] == "linearni" else None
    row["AIC / BIC"] = f"{ab[0]:.1f} / {ab[1]:.1f}" if ab else "n/a"
    rows.append(row)
test_cls = pd.DataFrame(rows).sort_values("_auc", ascending=False).reset_index(drop=True)
BEST_CLS = test_cls.loc[0, "Model"]
test_cls["Komentar"] = [f"CV AUC {folds_cls[m]['AUC'].mean():.3f} → test {a:.3f}" for m, a in zip(test_cls["Model"], test_cls["_auc"])]
test_cls["Izbor"] = ["✔ najboljši na testu"] + [""] * (len(test_cls) - 1)
test_cls = test_cls.drop(columns="_auc")
print("Tabela: Primerjava modelov na TESTNI množici (točka ocena [95 % IZ]) – KLASIFIKACIJA"); display(test_cls)
test_cls.to_csv(TAB_DIR / "07_test_klasifikacija.csv", index=False)
print("Najboljši (test): regresija =", BEST_REG, "| klasifikacija =", BEST_CLS)
RESULTS.update(top_reg=TOP_REG, top_cls=TOP_CLS, best_reg=BEST_REG, best_cls=BEST_CLS, thr=THR)"""))

A(code("""# grafi: regresija – dejansko vs napovedano (z Bland–Altmanom za najboljši model)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
for a, n in zip(ax[:3], TOP_REG):
    a.scatter(test["G3"] + np.random.default_rng(0).normal(0, .1, len(test)), P_te_reg[n], s=18, alpha=.6, color="#2a6f97")
    a.plot([4, 20], [4, 20], "k--", lw=1); a.set_xlabel("dejanski G3"); a.set_ylabel("napovedani G3")
    a.set_title(f"{n}\\nRMSE = {reg_metrics(test['G3'], P_te_reg[n])['RMSE']:.2f}, R² = {reg_metrics(test['G3'], P_te_reg[n])['R2']:.2f}")
bland_altman(ax[3], test["G3"], P_te_reg[BEST_REG], title=f"Bland–Altman: {BEST_REG}")
savefig(fig, "07_test_regresija"); plt.show()

# stolpčni graf metrik (točkovne ocene na testni množici) z 95 % IZ
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for a, k in zip(ax, ["RMSE", "MAE", "R2"]):
    v = [reg_metrics(test["G3"], P_te_reg[n])[k] for n in TOP_REG]
    ci = np.array([boot_ci(test["G3"], P_te_reg[n], reg_metrics, k) for n in TOP_REG])
    a.bar(TOP_REG, v, yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=4, color="#2a6f97", alpha=.85)
    a.set_title(f"{k} na testni množici (95 % IZ)"); a.tick_params(axis="x", rotation=20)
savefig(fig, "07_test_regresija_metrike"); plt.show()"""))
A(code("""# grafi: klasifikacija – ROC, matrike zmede
fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
for n in TOP_CLS:
    fpr, tpr, _ = roc_curve(test["pass"], P_te_cls[n]); ax[0].plot(fpr, tpr, lw=2, label=f"{n} (AUC = {roc_auc_score(test['pass'], P_te_cls[n]):.2f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("1 − specifičnost"); ax[0].set_ylabel("senzitivnost"); ax[0].set_title("ROC krivulje (testna množica)"); ax[0].legend(frameon=False, fontsize=8)
for a, n in zip(ax[1:], TOP_CLS):
    pred = (P_te_cls[n] >= THR[n]).astype(int); cm = confusion_matrix(test["pass"], pred, labels=[0, 1])
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks([0, 1], ["ni opravil", "opravil"]); a.set_yticks([0, 1], ["ni opravil", "opravil"]); a.set_xlabel("napoved"); a.set_ylabel("dejansko")
    a.set_title(f"{n} (prag {THR[n]:.2f})"); a.grid(False)
savefig(fig, "07_test_klasifikacija"); plt.show()"""))
A(interp("test"))

# ----------------------------------------------------------------------------- diagnostika + interpretacija
A(md("""## 3.1 Diagnostika in interpretacija modelov (Vaja 5: preveri predpostavke, smer in moč vpliva)

**Linearni model (OLS) na učni množici** z izbranimi spremenljivkami (neregulariziran, izvirna lestvica), da lahko koeficiente neposredno interpretiramo in preverimo predpostavke: nepovezanost napovednikov (VIF), normalnost ostankov (Shapiro–Wilk, Q–Q), konstantna varianca (Breusch–Pagan)."""))
A(code("""from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
Xd = design_matrix(train, SEL_REG); ols = sm.OLS(train["G3"], Xd).fit()
coef = pd.DataFrame({"koeficient": ols.params, "95 % IZ od": ols.conf_int()[0], "95 % IZ do": ols.conf_int()[1], "p": ols.pvalues}).drop("const")
coef["p (Holm)"] = holm(coef["p"].tolist()); coef["smer"] = np.where(coef["koeficient"] > 0, "+", "−")
print(f"OLS: R² = {ols.rsquared:.3f}, prilagojeni R² = {ols.rsquared_adj:.3f}, AIC = {ols.aic:.1f}, BIC = {ols.bic:.1f}, F-test p = {ols.f_pvalue:.2g}")
display(coef.sort_values("p").round(4)); coef.to_csv(TAB_DIR / "08_ols_koeficienti.csv")
vif = pd.Series([variance_inflation_factor(Xd.values, i) for i in range(1, Xd.shape[1])], index=Xd.columns[1:])
bp = het_breuschpagan(ols.resid, Xd)
res = ols.resid; sw = stats.shapiro(res)
print(f"VIF: max = {vif.max():.2f} ({vif.idxmax()}) → {'brez resne kolinearnosti (VIF < 10; višji VIF pri dummy stolpcih iste kategorialne spremenljivke je pričakovan)' if vif.max() < 10 else 'POZOR: kolinearnost'}")
print(f"Ostanki: Shapiro–Wilk p = {sw.pvalue:.4f} ({'normalni' if sw.pvalue >= .05 else 'NISO normalni'}), asimetrija = {stats.skew(res):.2f}; Breusch–Pagan p = {bp[1]:.4f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].scatter(ols.fittedvalues, res, s=14, alpha=.5, color="#2a6f97"); ax[0].axhline(0, color="k", lw=1); ax[0].set_xlabel("napovedani G3"); ax[0].set_ylabel("ostanek"); ax[0].set_title("Ostanki vs napovedane vrednosti")
sm.qqplot(res, line="s", ax=ax[1], markerfacecolor="#2a6f97", alpha=.5); ax[1].set_title("Q–Q graf ostankov")
plot_hist(ax[2], pd.Series(res), "Porazdelitev ostankov")
savefig(fig, "08_ols_diagnostika"); plt.show()"""))
A(code("""# logistična regresija (neregulariziran model) – razmerja obobetov (OR) s 95 % IZ
Xl = design_matrix(train, SEL_CLS); lg = sm.Logit(train["pass"], Xl).fit(disp=0)
orr = pd.DataFrame({"OR": np.exp(lg.params), "95 % IZ od": np.exp(lg.conf_int()[0]), "95 % IZ do": np.exp(lg.conf_int()[1]), "p": lg.pvalues}).drop("const")
print(f"Logit: McFadden pseudo-R² = {lg.prsquared:.3f}, AIC = {lg.aic:.1f}, BIC = {lg.bic:.1f}, LR-test p = {lg.llr_pvalue:.2g}")
display(orr.sort_values("p").round(4)); orr.to_csv(TAB_DIR / "08_logit_OR.csv")
vifl = pd.Series([variance_inflation_factor(Xl.values, i) for i in range(1, Xl.shape[1])], index=Xl.columns[1:]); print(f"VIF max = {vifl.max():.2f}")"""))

A(code("""# permutacijska pomembnost najboljšega modela na TESTNI množici (30 ponovitev); prikaz: mediana in IQR (porazdelitev ponovitev ni nujno normalna)
def perm_importance(model, feats, y, scoring):
    pi = permutation_importance(model, test[feats], y, n_repeats=30, random_state=SEED, scoring=scoring)
    d = pd.DataFrame(pi.importances.T, columns=feats)
    return pd.DataFrame({"mediana": d.median(), "Q1": d.quantile(.25), "Q3": d.quantile(.75)}).sort_values("mediana", ascending=False)

imp_reg = perm_importance(FINAL_REG[BEST_REG], SEL_REG, test["G3"], "neg_root_mean_squared_error")
imp_cls = perm_importance(FINAL_CLS[BEST_CLS], SEL_CLS, test["pass"], "roc_auc")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for a, imp, t, xl in zip(ax, (imp_reg, imp_cls), (f"Regresija: {BEST_REG}", f"Klasifikacija: {BEST_CLS}"), ("padec −RMSE ob premešanju (točke ocene)", "padec AUC ob premešanju")):
    s = imp.head(10).iloc[::-1]
    a.barh(s.index, s["mediana"], xerr=[s["mediana"] - s["Q1"], s["Q3"] - s["mediana"]], color="#2a6f97", alpha=.85, capsize=3)
    a.axvline(0, color="k", lw=.8); a.set_title(f"Pomembnost spremenljivk – {t}\\n(mediana in IQR 30 ponovitev, testna množica)"); a.set_xlabel(xl)
savefig(fig, "09_pomembnost"); plt.show()
imp_reg.round(4).to_csv(TAB_DIR / "09_pomembnost_regresija.csv"); imp_cls.round(4).to_csv(TAB_DIR / "09_pomembnost_klasifikacija.csv")
display(imp_reg.head(8).round(4)); display(imp_cls.round(4))"""))

A(code("""# smer vpliva: delna odvisnost (what-if za vsako vrednost spremenljivke, ostale ostanejo kot v testni množici)
def partial_dependence_plot(model, feats, top, kind, fname, title):
    fig, axes = plt.subplots(1, len(top), figsize=(4.2 * len(top), 3.6))
    base = model.predict(test[feats]) if kind == "reg" else model.predict_proba(test[feats])[:, 1]
    stat = central(base)[0]                         # eno pravilo za vse točke: povprečje samo če so napovedi normalne, sicer mediana
    for a, c in zip(np.atleast_1d(axes), top):
        vals = sorted(df[c].unique()) if df[c].nunique() <= 12 else np.linspace(df[c].min(), np.percentile(df[c], 95), 12)
        cen, lo, hi = [], [], []
        for v in vals:
            d = test[feats].copy(); d[c] = v
            p = model.predict(d) if kind == "reg" else model.predict_proba(d)[:, 1]
            cen.append(central(p, stat)[1]); lo.append(np.percentile(p, 25)); hi.append(np.percentile(p, 75))
        x = [str(v) for v in vals] if META[c][1] == "nominal" else vals
        a.plot(x, cen, "-o", color="#e07a5f", lw=2); a.fill_between(range(len(vals)) if META[c][1] == "nominal" else vals, lo, hi, color="#2a6f97", alpha=.15)
        a.set_xlabel(c); a.set_ylabel(("napovedani G3" if kind == "reg" else "P(opravil)") + f": {stat}"); a.set_title(c)
    fig.suptitle(title + f" – črta: {stat} napovedi, pas: IQR"); savefig(fig, fname); plt.show()
    return stat

top_reg_vars = [v for v in imp_reg.index if imp_reg.loc[v, "mediana"] > 0][:5]
top_cls_vars = [v for v in imp_cls.index if imp_cls.loc[v, "mediana"] > 0][:4]
print("Pomembne spremenljivke (regresija):", top_reg_vars, "| (klasifikacija):", top_cls_vars)
partial_dependence_plot(FINAL_REG[BEST_REG], SEL_REG, top_reg_vars, "reg", "09_pd_regresija", f"Delna odvisnost – {BEST_REG}")
partial_dependence_plot(FINAL_CLS[BEST_CLS], SEL_CLS, top_cls_vars, "cls", "09_pd_klasifikacija", f"Delna odvisnost – {BEST_CLS}")"""))
A(interp("importance"))
