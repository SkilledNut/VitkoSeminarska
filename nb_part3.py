"""Celice notebooka – 3. del (aplikacija, povzetek, globalne spremembe, Six Sigma, shranjevanje)."""
from nb_helpers import md, code, interp

cells = []
A = cells.append

A(md("""---
# 4. Interaktivna aplikacija (Simulacija in optimizacija)
Aplikacija je v datoteki [app.py](app.py) (Streamlit). Zagon: `venv\\Scripts\\streamlit run app.py` (podrobnosti v [README.md](README.md)). Omogoča izbiro enega od 3 najboljših modelov (za regresijo in klasifikacijo), napoved za posameznega dijaka ali skupino (CSV), simulacijo sprememb s prikazom vpliva posamezne spremenljivke in izvoz rezultatov v CSV.
Zadnja celica tega notebooka shrani modele (`models/`) in specifikacijo vnosnih polj, ki jih aplikacija uporablja.

# 5. Povzetek ugotovitev in priporočila
Najboljši model po rezultatih na testni množici ter vpliv spremenljivk sta predstavljena v razdelkih 3 in 3.1; priporočila vodstvu so zbrana po simulacijah (razdelek 8)."""))

# ----------------------------------------------------------------------------- 6
A(md("""---
# 6. Testiranje globalnih sprememb (simulacije)

**Optimizacijska ideja:** šola z *dolgoročnimi, izvedljivimi* ukrepi vpliva na procesno vplivne spremenljivke (tiste, na katere šola/dijak lahko vpliva), model pa nam pove, kakšna sprememba ocene/verjetnosti opravljanja bi bila *pri enakih ostalih lastnostih* napovedana. Spremenljivk, ki jih ni mogoče spreminjati (spol, izobrazba staršev, pretekli padci, starost), ne spreminjamo.

| Scenarij | Sprememba na testni množici | Smiselnost |
|---|---|---|
| S1 | tedenski čas učenja +1 stopnja (največ 4) | organizirane učne ure, mentorstvo |
| S2 | število izostankov −50 % (zaokroženo navzdol) | spremljanje prisotnosti, zgodnji opomnik |
| S3 | druženje s prijatelji −1 (najmanj 1) | skupinske dejavnosti pod nadzorom, svetovanje |
| S4 | alkohol med tednom in ob koncih tedna −1 (najmanj 1) | preventivni program |
| S5 | kombinacija S1–S4 | celostni program |

Vse spremembe so omejene na veljavno domeno (cela števila, `studytime` ≤ 4, najmanj 1 pri lestvicah 1–5, izostanki ≥ 0). Ker po spremembi ni *dejanskih* vrednosti, R²/AUC ne moremo računati; primerjamo **procesne metrike na napovedih**: mediano napovedi (napovedi niso normalne → mediana) in delež dijakov nad pragom. »Prej« in »potem« sta **parni meritvi na istih dijakih** → test izbere avtomat (parni t-test/Wilcoxon za zvezne napovedi, McNemar za binarni izid).
**Procesna pomembnost:** razlika mediane ocene ≥ 1 točka (5 % lestvice) oz. razlika deleža ≥ 5 odstotnih točk."""))

A(code("""from functools import reduce
SCEN = {
    "S1 učni čas +1":        lambda d: d.assign(studytime=(d["studytime"] + 1).clip(upper=4)),
    "S2 izostanki −50 %":    lambda d: d.assign(absences=np.floor(d["absences"] * 0.5).astype(int)),
    "S3 druženje −1":        lambda d: d.assign(goout=(d["goout"] - 1).clip(lower=1)),
    "S4 alkohol −1":         lambda d: d.assign(Walc=(d["Walc"] - 1).clip(lower=1), Dalc=(d["Dalc"] - 1).clip(lower=1)),
}
_basic = list(SCEN.values())
SCEN["S5 kombinacija S1–S4"] = lambda d: reduce(lambda x, f: f(x), _basic, d)
MAIN = "S5 kombinacija S1–S4"

def predict(model, d, feats, kind):
    return model.predict(d[feats]) if kind == "reg" else model.predict_proba(d[feats])[:, 1]

def fmt(v, nd=2): return f"{v:.{nd}f}".replace(".", ",")

def scenario_table(final, feats, kind, thr):
    rows, store = [], {}
    for name, model in final.items():
        pre = predict(model, test, feats, kind)
        for sname, fn in SCEN.items():
            post = predict(model, fn(test), feats, kind)
            store[(name, sname)] = (pre, post)
            t = select_paired(pre, post)                          # zvezna napoved: parni t / Wilcoxon (po normalnosti razlik)
            lim = PASS_MARK if kind == "reg" else thr[name]
            b0, b1 = (pre >= lim).astype(int), (post >= lim).astype(int)
            mc = select_paired(b0, b1, binary=True)
            d_med = np.median(post) - np.median(pre)
            if kind == "reg":
                m1 = ("mediana napovedanega G3", np.median(pre), np.median(post), d_med, abs(d_med) >= 1, "točke", 2)
            else:
                m1 = ("mediana P(opravil)", np.median(pre), np.median(post), d_med, abs(d_med) >= .05, "", 3)
            m2 = ("delež nad pragom (%)", 100 * b0.mean(), 100 * b1.mean(), 100 * (b1.mean() - b0.mean()), abs(100 * (b1.mean() - b0.mean())) >= 5, "o.t.", 1)
            for (mn, a, b, dd, prac, unit, nd), tt in ((m1, t), (m2, mc)):
                stat = "p < 0,001" if tt.p_value is not None and tt.p_value < .001 else f"p = {fmt(tt.p_value, 3)}"
                interp_txt = (("statistično značilna" if tt.p_value < .05 else "statistično neznačilna") + ", "
                              + ("procesno pomembna" if prac else "procesno majhna/nepomembna"))
                rows.append({"Model": name, "Scenarij": sname, "Metrika": mn, "Pred": round(a, nd), "Po": round(b, nd), "Razlika": round(dd, nd),
                             "Test": tt.test, "p": tt.p_value, "Interpretacija": f"{stat}; {interp_txt}"})
    return pd.DataFrame(rows), store

sc_reg, store_reg = scenario_table(FINAL_REG, SEL_REG, "reg", None)
sc_cls, store_cls = scenario_table(FINAL_CLS, SEL_CLS, "cls", THR)
print("Tabela: Pred–potem – REGRESIJA (testna množica, n = %d)" % len(test)); display(sc_reg.drop(columns="p"))
print("Tabela: Pred–potem – KLASIFIKACIJA"); display(sc_cls.drop(columns="p"))
sc_reg.to_csv(TAB_DIR / "10_scenariji_regresija.csv", index=False); sc_cls.to_csv(TAB_DIR / "10_scenariji_klasifikacija.csv", index=False)"""))

A(code("""# grafi pred–po za kombiniran scenarij S5 (najboljša modela) – parni podatki → razlike prikazane z mediano
fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
for r, (best, kind, store, lab) in enumerate([(BEST_REG, "reg", store_reg, "napovedani G3"), (BEST_CLS, "cls", store_cls, "P(opravil)")]):
    pre, post = store[(best, MAIN)]
    bp = ax[r, 0].boxplot([pre, post], tick_labels=["pred", "po (S5)"], patch_artist=True, medianprops=dict(color="#e07a5f", lw=2))
    for p_ in bp["boxes"]: p_.set(facecolor="#cfe3f1", edgecolor="#2a6f97")
    for a_, b_ in zip(pre, post): ax[r, 0].plot([1, 2], [a_, b_], color="gray", alpha=.12, lw=.7)
    ax[r, 0].set_ylabel(lab); ax[r, 0].set_title(f"{best}: napovedi na istih dijakih (črta = mediana)")
    plot_hist(ax[r, 1], pd.Series(post - pre), f"Razlika po − pred ({lab})")
    # učinek posameznih scenarijev: mediana razlike (ne povprečje) s 95 % bootstrap IZ
    names = list(SCEN); med, lo, hi = [], [], []
    rng = np.random.default_rng(SEED)
    for s in names:
        a_, b_ = store[(best, s)]; d_ = b_ - a_
        bs = [np.median(d_[rng.integers(0, len(d_), len(d_))]) for _ in range(1000)]
        med.append(np.median(d_)); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    ax[r, 2].barh(names, med, xerr=[np.array(med) - lo, np.array(hi) - med], color="#2a6f97", alpha=.85, capsize=3)
    ax[r, 2].axvline(0, color="k", lw=.8); ax[r, 2].set_xlabel(f"mediana razlike {lab} (95 % IZ)"); ax[r, 2].set_title("Učinek posameznih scenarijev"); ax[r, 2].invert_yaxis()
savefig(fig, "10_scenariji"); plt.show()"""))
A(interp("scen"))

# ----------------------------------------------------------------------------- 7
A(md("""---
# 7. Six Sigma analiza – PREJ in POTEM

**Definicija napake (defect) in priložnosti:** enota = dijak (testna množica), 1 priložnost za napako na enoto.
* **Regresija:** napaka je določena prek **tolerance** – spodnja specifikacijska meja LSL = 10 (minimalna pozitivna ocena); napaka = napovedani `G3` < 10. DPMO = napake / enote · 10⁶; sigma nivo = Φ⁻¹(1 − DPMO/10⁶) + 1,5 (običajni 1,5σ premik).
* **Klasifikacija:** dijak je napaka, če je model napovedal *ni opravil* (P(opravil) < prag). Naloga zahteva tudi napake = napačne klasifikacije: ta mera velja za **kakovost modela na dejanskih oznakah** (samo »prej«, ker »po« ukrepih dejanskih oznak ni); prikazana je kot ločena vrstica. »Po« je napoved procesa ob spremembi – ne dokazano dejansko stanje.
* Dodatno prikazujemo **opaženi** proces: dejanski `G3 < 10` na testni množici.

Pri n = 72 je en dijak ≈ 13 900 DPMO – sigma nivoji so zato groba ocena; spodaj dodajamo 95 % bootstrap IZ razlike DPMO (parno vzorčenje dijakov). Statistično pomembnost spremembe preverimo z McNemarjevim testom (binarna napaka pred/po na istih dijakih)."""))
A(code("""def six_sigma_table(final, feats, kind, thr, scen_name):
    rows = []; rng = np.random.default_rng(SEED)
    for name in final:
        pre, post = (store_reg if kind == "reg" else store_cls)[(name, scen_name)]
        lim = PASS_MARK if kind == "reg" else thr[name]
        d0, d1 = (pre < lim).astype(int), (post < lim).astype(int); n = len(d0)
        dp0, dp1 = dpmo(d0.sum(), n), dpmo(d1.sum(), n)
        bs = [dpmo(d1[i].sum(), n) - dpmo(d0[i].sum(), n) for i in (rng.integers(0, n, n) for _ in range(2000))]
        mc = select_paired(d0, d1, binary=True)
        rows.append({"Model": name, "Napaka": "napovedan G3 < 10" if kind == "reg" else "napovedano: ni opravil",
                     "Napake PREJ": int(d0.sum()), "DPMO PREJ": round(dp0), "Sigma PREJ": round(sigma_level(dp0), 2),
                     "Napake POTEM": int(d1.sum()), "DPMO POTEM": round(dp1), "Sigma POTEM": round(sigma_level(dp1), 2),
                     "Izboljšava (Δσ)": round(sigma_level(dp1) - sigma_level(dp0), 2), "Δ DPMO [95 % IZ]": f"{dp1-dp0:+.0f} [{np.percentile(bs, 2.5):+.0f}; {np.percentile(bs, 97.5):+.0f}]",
                     "McNemar p": round(mc.p_value, 4)})
    return pd.DataFrame(rows)

ss_reg = six_sigma_table(FINAL_REG, SEL_REG, "reg", None, MAIN)
ss_cls = six_sigma_table(FINAL_CLS, SEL_CLS, "cls", THR, MAIN)
n = len(test); obs_def = int((test["G3"] < PASS_MARK).sum())
print(f"Opaženo (dejanski G3 < 10, testna množica): {obs_def}/{n} → DPMO = {dpmo(obs_def, n):.0f}, sigma = {sigma_level(dpmo(obs_def, n)):.2f}")
print("\\nTabela: Primerjava sigma stopnje – REGRESIJA (scenarij S5)"); display(ss_reg)
print("Tabela: Primerjava sigma stopnje – KLASIFIKACIJA (scenarij S5)"); display(ss_cls)
mis = []
for name in FINAL_CLS:
    e = int(((P_te_cls[name] >= THR[name]).astype(int) != test["pass"]).sum())
    mis.append({"Model": name, "napačne klasifikacije": e, "DPMO (kakovost modela)": round(dpmo(e, n)), "Sigma modela": round(sigma_level(dpmo(e, n)), 2)})
print("Kakovost modela (napačne klasifikacije na testni množici, brez »po«):"); display(pd.DataFrame(mis))
ss_reg.to_csv(TAB_DIR / "11_sigma_regresija.csv", index=False); ss_cls.to_csv(TAB_DIR / "11_sigma_klasifikacija.csv", index=False); pd.DataFrame(mis).to_csv(TAB_DIR / "11_sigma_model_napake.csv", index=False)"""))
A(code("""# vsi scenariji za najboljša modela
allsc = []
for sname in SCEN:
    for tab, final, kind, thr, best in ((six_sigma_table(FINAL_REG, SEL_REG, "reg", None, sname), FINAL_REG, "reg", None, BEST_REG),
                                       (six_sigma_table(FINAL_CLS, SEL_CLS, "cls", THR, sname), FINAL_CLS, "cls", THR, BEST_CLS)):
        r = tab[tab["Model"] == best].iloc[0]; allsc.append({"Primer": "regresija" if kind == "reg" else "klasifikacija", "Model": best, "Scenarij": sname,
              "DPMO PREJ": r["DPMO PREJ"], "Sigma PREJ": r["Sigma PREJ"], "DPMO POTEM": r["DPMO POTEM"], "Sigma POTEM": r["Sigma POTEM"], "Δσ": r["Izboljšava (Δσ)"], "McNemar p": r["McNemar p"]})
allsc = pd.DataFrame(allsc); display(allsc); allsc.to_csv(TAB_DIR / "11_sigma_scenariji.csv", index=False)"""))
A(interp("sigma"))

# ----------------------------------------------------------------------------- 8
A(md("""---
# 8. Končni povzetek"""))
A(interp("summary"))

# ----------------------------------------------------------------------------- shranjevanje
A(md("""---
# Shranjevanje modelov za aplikacijo
Zadnja celica shrani 3 + 3 končne modele (`joblib`), specifikacijo vnosnih polj (obseg, kategorije, privzete vrednosti – mediana oz. modus učne množice) in rezultate."""))
A(code("""joblib.dump(FINAL_REG, MODEL_DIR / "reg_models.joblib"); joblib.dump(FINAL_CLS, MODEL_DIR / "cls_models.joblib")

def input_spec(feats):
    spec = {}
    for f in feats:
        s = train[f]
        if META[f][1] == "numeric":
            spec[f] = {"type": "numeric", "desc": META[f][0], "min": int(df[f].min()), "max": int(df[f].max()), "default": float(s.median()),
                       "ordinal": bool(df[f].nunique() <= 12)}
        else:
            spec[f] = {"type": "nominal", "desc": META[f][0], "choices": sorted(df[f].unique().tolist()), "default": s.mode().iloc[0]}
    return spec

meta = {"reg": {"features": SEL_REG, "top3": TOP_REG, "best": BEST_REG, "spec": input_spec(SEL_REG)},
        "cls": {"features": SEL_CLS, "top3": TOP_CLS, "best": BEST_CLS, "thr": THR, "spec": input_spec(SEL_CLS)},
        "pass_mark": PASS_MARK, "controllable": CONTROLLABLE, "seed": SEED}
json.dump(meta, open(MODEL_DIR / "meta.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=str)
df.to_csv(ROOT / "data" / "student_clean.csv", index=False); test.to_csv(ROOT / "data" / "test_set.csv", index=False)
RESULTS.update(ols_r2=float(ols.rsquared), ols_r2_adj=float(ols.rsquared_adj), logit_pr2=float(lg.prsquared),
               test_n=len(test), obs_defects=obs_def)
json.dump(RESULTS, open(ROOT / "outputs" / "results.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=str)
print("Shranjeno:", sorted(p.name for p in MODEL_DIR.iterdir()))"""))
