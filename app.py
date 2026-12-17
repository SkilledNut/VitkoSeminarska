"""
Streamlit aplikacija – simulacija in optimizacija uspešnosti dijakov (seminarska naloga).

Zagon (iz mape projekta):   venv\\Scripts\\streamlit run app.py

Aplikacija uporablja modele, ki jih shrani notebook (Seminarska_naloga.ipynb) v mapo models/.
Pravilo prikaza: če porazdelitev ni normalna, se prikaže MEDIANA (ne povprečje).
"""
import json
from functools import reduce
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from stat_decision_tree import format_result, is_normal, select_paired

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
TABLES = ROOT / "outputs" / "tables"

st.set_page_config(page_title="Uspešnost dijakov – simulacija", layout="wide")


@st.cache_resource
def load():
    meta = json.load(open(MODELS / "meta.json", encoding="utf8"))
    # joblib nalaga SAMO lastne modele, ki jih je shranil notebook v mapo models/ (ne naloženih datotek)
    reg = joblib.load(MODELS / "reg_models.joblib")
    cls = joblib.load(MODELS / "cls_models.joblib")
    data = pd.read_csv(ROOT / "data" / "student_clean.csv")
    test = pd.read_csv(ROOT / "data" / "test_set.csv")
    return meta, reg, cls, data, test


if not (MODELS / "meta.json").exists():
    st.error("Manjkajo modeli. Najprej izvedite notebook Seminarska_naloga.ipynb (ali build_notebook.py).")
    st.stop()
meta, REG, CLS, DATA, TEST = load()
PASS = meta["pass_mark"]


def center(values):
    """Mediana za nenormalne, povprečje za normalne porazdelitve."""
    v = pd.Series(values).dropna()
    return ("povprečje", float(v.mean())) if is_normal(v) else ("mediana", float(v.median()))


# --------------------------------------------------------------------------- #
# Stranska vrstica: izbira primera in modela
# --------------------------------------------------------------------------- #
st.sidebar.title("Nastavitve")
case = st.sidebar.radio("Primer", ["Regresija – končna ocena G3", "Klasifikacija – opravil (G3 ≥ 10)"])
kind = "reg" if case.startswith("Regresija") else "cls"
cfg = meta[kind]
models = REG if kind == "reg" else CLS
names = cfg["top3"]
labels = {n: n + ("  ★ najboljši na testu" if n == cfg["best"] else "") for n in names}
model_name = st.sidebar.selectbox("Model (3 najboljši)", names, format_func=lambda n: labels[n])
model = models[model_name]
feats = cfg["features"]
spec = cfg["spec"]
thr = cfg.get("thr", {}).get(model_name, 0.5)
st.sidebar.markdown(f"**Spremenljivke modela ({len(feats)}):** " + ", ".join(feats))
if kind == "cls":
    st.sidebar.caption(f"Prag razvrstitve (Youden, iz učne množice): {thr:.3f}")


def predict(df_in: pd.DataFrame) -> np.ndarray:
    x = df_in[feats]
    return model.predict(x) if kind == "reg" else model.predict_proba(x)[:, 1]


def describe_pred(p: float) -> str:
    if kind == "reg":
        return f"{p:.2f}".replace(".", ",")
    return f"{100 * p:.1f} %".replace(".", ",")


def widget(f, key, value=None, container=st):
    s = spec[f]
    if s["type"] == "numeric":
        v = int(round(value if value is not None else s["default"]))
        return container.slider(f"{f} – {s['desc']}", s["min"], s["max"], int(np.clip(v, s["min"], s["max"])), 1, key=key)
    v = value if value is not None else s["default"]
    return container.selectbox(f"{f} – {s['desc']}", s["choices"], index=s["choices"].index(v), key=key)


st.title("Uspešnost dijakov pri matematiki – simulacija in optimizacija procesa")
st.caption(f"Model: **{model_name}** · primer: **{case}** · Podatki: UCI Student Performance (matematika, n = {len(DATA)} po čiščenju). "
           "Simulacije so napovedi modela na opazovalnih podatkih – ne dokazujejo vzročnosti.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Posamezen dijak", "2 · Simulacija sprememb", "3 · Skupinska napoved / globalne spremembe", "4 · O modelih"])

# --------------------------------------------------------------------------- #
# 1. Napoved za posameznika
# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("Vnos vrednosti spremenljivk in napoved")
    cols = st.columns(3)
    base = {f: widget(f, f"b_{f}", container=cols[i % 3]) for i, f in enumerate(feats)}
    row = pd.DataFrame([base])
    p = float(predict(row)[0])
    c1, c2 = st.columns([1, 2])
    with c1:
        if kind == "reg":
            st.metric("Napovedana končna ocena G3", describe_pred(p))
            st.write("**Opravil**" if p >= PASS else "**Pod pragom 10 (neopravljeno)**")
        else:
            st.metric("Verjetnost, da dijak opravi", describe_pred(p))
            st.write(f"**Razvrstitev (prag {thr:.2f}):** " + ("opravil" if p >= thr else "ni opravil"))
    with c2:
        allp = predict(TEST)
        stat, c = center(allp)
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ax.hist(allp, bins=15, color="#2a6f97", alpha=.8)
        ax.axvline(c, color="#e07a5f", ls="--", label=f"{stat} testne množice = {c:.2f}")
        ax.axvline(p, color="black", lw=2, label=f"vnos = {p:.2f}")
        ax.set_xlabel("napoved" + (" G3" if kind == "reg" else " P(opravil)")); ax.set_ylabel("št. dijakov v testni množici")
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
    st.session_state["base_row"] = row

# --------------------------------------------------------------------------- #
# 2. Simulacija sprememb za posameznika
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("Simulacija sprememb izbranega dijaka")
    row0 = st.session_state.get("base_row", pd.DataFrame([{f: spec[f]["default"] for f in feats}])).iloc[0].to_dict()
    changeable = [f for f in feats if f in meta["controllable"]]
    if not changeable:
        st.info("Model ne vsebuje procesno vplivnih spremenljivk.")
    st.write("Spremenite procesno vplivne spremenljivke (ostale ostanejo kot v zavihku 1):")
    cols = st.columns(3)
    new = dict(row0)
    for i, f in enumerate(changeable):
        new[f] = widget(f, f"n_{f}", value=row0[f], container=cols[i % 3])
    row1 = pd.DataFrame([new])
    p0, p1 = float(predict(pd.DataFrame([row0]))[0]), float(predict(row1)[0])
    m1, m2, m3 = st.columns(3)
    m1.metric("Napoved PREJ", describe_pred(p0))
    m2.metric("Napoved POTEM", describe_pred(p1), delta=(f"{p1 - p0:+.2f}" if kind == "reg" else f"{100 * (p1 - p0):+.1f} o.t."))
    if kind == "cls":
        m3.metric("Razvrstitev", ("opravil" if p1 >= thr else "ni opravil"), delta=("spremenjena" if (p0 >= thr) != (p1 >= thr) else "enaka"), delta_color="off")

    st.markdown("**Vpliv posamezne spremenljivke** (ostale vrednosti fiksne)")
    var = st.selectbox("Spremenljivka", feats, index=feats.index(changeable[0]) if changeable else 0)
    s = spec[var]
    vals = list(range(s["min"], s["max"] + 1)) if s["type"] == "numeric" else s["choices"]
    if s["type"] == "numeric" and len(vals) > 40:
        vals = list(np.linspace(s["min"], s["max"], 40).round().astype(int))
    curve = []
    for v in vals:
        d = pd.DataFrame([new]); d[var] = v
        curve.append(float(predict(d)[0]))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    xs = vals if s["type"] == "numeric" else range(len(vals))
    ax.plot(xs, curve, "-o", color="#2a6f97")
    ax.scatter([new[var] if s["type"] == "numeric" else vals.index(new[var])], [p1], color="#e07a5f", s=90, zorder=5, label="trenutna vrednost")
    if s["type"] != "numeric":
        ax.set_xticks(list(xs), [str(v) for v in vals])
    ax.set_xlabel(var); ax.set_ylabel("napoved" + (" G3" if kind == "reg" else " P(opravil)")); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False); st.pyplot(fig)

    out = pd.DataFrame({"spremenljivka": feats, "PREJ": [row0[f] for f in feats], "POTEM": [new[f] for f in feats]})
    out.loc[len(out)] = ["NAPOVED (" + model_name + ")", round(p0, 4), round(p1, 4)]
    st.download_button("⬇ Izvozi izbrani vzorec v CSV", out.to_csv(index=False).encode("utf-8"), "simulacija_vzorec.csv", "text/csv")

# --------------------------------------------------------------------------- #
# 3. Skupinska napoved + globalne spremembe
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("Skupinska napoved in globalne spremembe")
    src = st.radio("Vir podatkov", ["Testna množica (72 dijakov)", "Naloži lastni CSV"], horizontal=True)
    if src.startswith("Naloži"):
        up = st.file_uploader("CSV z stolpci: " + ", ".join(feats), type="csv")
        grp = pd.read_csv(up, sep=None, engine="python") if up else None
        if grp is not None and not set(feats) <= set(grp.columns):
            st.error("Manjkajo stolpci: " + ", ".join(sorted(set(feats) - set(grp.columns)))); grp = None
    else:
        grp = TEST.copy()
    if grp is not None:
        st.markdown("**Globalne spremembe** (veljajo za vse dijake; vrednosti so omejene na veljavno domeno)")
        c = st.columns(4)
        d_study = c[0].slider("Učni čas: +stopnje (max 4)", 0, 3, 1)
        d_abs = c[1].slider("Izostanki: zmanjšanje (%)", 0, 100, 50, 5)
        d_go = c[2].slider("Druženje: −stopnje (min 1)", 0, 4, 1)
        d_alc = c[3].slider("Alkohol (Dalc, Walc): −stopnje (min 1)", 0, 4, 1)
        g1 = grp.copy()
        if "studytime" in g1: g1["studytime"] = (g1["studytime"] + d_study).clip(upper=4)
        if "absences" in g1: g1["absences"] = np.floor(g1["absences"] * (1 - d_abs / 100)).astype(int)
        if "goout" in g1: g1["goout"] = (g1["goout"] - d_go).clip(lower=1)
        for a in ("Dalc", "Walc"):
            if a in g1: g1[a] = (g1[a] - d_alc).clip(lower=1)
        ignored = [v for v, used in (("studytime", d_study), ("absences", d_abs), ("goout", d_go), ("Dalc", d_alc), ("Walc", d_alc)) if used and v not in feats]
        if ignored:
            st.caption("Izbrani model teh spremenljivk ne vsebuje, zato nanj ne vplivajo: " + ", ".join(ignored))
        pre, post = predict(grp), predict(g1)
        lim = PASS if kind == "reg" else thr
        s0, s1 = center(pre), center(post)
        k1, k2, k3 = st.columns(3)
        k1.metric(f"{s0[0].capitalize()} napovedi PREJ", f"{s0[1]:.2f}")
        k2.metric(f"{s1[0].capitalize()} napovedi POTEM", f"{s1[1]:.2f}", delta=f"{np.median(post) - np.median(pre):+.2f} (razlika median)")
        k3.metric("Delež nad pragom PREJ → POTEM", f"{100 * (pre >= lim).mean():.1f} % → {100 * (post >= lim).mean():.1f} %")
        t = select_paired(pre, post)
        mc = select_paired((pre >= lim).astype(int), (post >= lim).astype(int), binary=True)
        st.write(f"**Parni test napovedi (izbral avtomat):** {t.test} – {format_result(t)}  \n**Binarni izid nad pragom:** {mc.test} – p = {mc.p_value:.4f}")
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        bp = ax[0].boxplot([pre, post], tick_labels=["PREJ", "POTEM"], patch_artist=True, medianprops=dict(color="#e07a5f", lw=2))
        for b in bp["boxes"]: b.set(facecolor="#cfe3f1", edgecolor="#2a6f97")
        ax[0].axhline(lim, color="gray", ls=":", label=f"prag {lim:.2f}"); ax[0].legend(frameon=False)
        ax[0].set_title("Napovedi (črta = mediana)")
        d = post - pre
        ax[1].hist(d, bins=15, color="#2a6f97", alpha=.8)
        dstat, dc = center(d); ax[1].axvline(dc, color="#e07a5f", ls="--", label=f"{dstat} razlike = {dc:.3f}"); ax[1].legend(frameon=False)
        ax[1].set_title("Razlika POTEM − PREJ"); [a.spines[["top", "right"]].set_visible(False) for a in ax]
        st.pyplot(fig)
        res = grp.copy(); res["napoved_prej"] = pre; res["napoved_potem"] = post; res["razlika"] = d
        st.dataframe(res[feats + ["napoved_prej", "napoved_potem", "razlika"]].head(50))
        st.download_button("⬇ Izvozi rezultate v CSV", res.to_csv(index=False).encode("utf-8"), "skupinska_napoved.csv", "text/csv")

# --------------------------------------------------------------------------- #
# 4. O modelih
# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("Primerjava algoritmov (10-fold CV) in rezultati na testni množici")
    name = "regresija" if kind == "reg" else "klasifikacija"
    for fn, title in ((f"06_cv_{name}.csv", "10-fold CV (učna množica)"), (f"07_test_{name}.csv", "Testna množica – 3 končni modeli"),
                      (f"11_sigma_{name}.csv", "Six Sigma – scenarij S5 (testna množica)")):
        p_ = TABLES / fn
        if p_.exists():
            st.markdown(f"**{title}**"); st.dataframe(pd.read_csv(p_))
    st.caption("Podrobna analiza: Seminarska_naloga.ipynb in poročilo.")
