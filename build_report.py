"""Zgradi Porocilo.docx iz outputs/ (tabele, grafi) in interpretations.py.  Zagon: venv\\Scripts\\python build_report.py"""
import re
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from interpretations import INTERP

ROOT = Path(__file__).resolve().parent
T, F = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
doc = Document()
doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10)
for s in doc.sections: s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)

def para(text):
    """Minimalni markdown: **krepko**, `koda`, '* ' alineje, | tabele |."""
    lines = text.split("\n"); i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.fullmatch(r"\|[-| ]+\|", lines[i]): rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            tb = doc.add_table(rows=len(rows), cols=len(rows[0])); tb.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, v in enumerate(row): add_runs(tb.cell(r, c).paragraphs[0], v, 8)
            continue
        if ln.strip():
            p = doc.add_paragraph(style="List Bullet" if ln.startswith("* ") else None)
            add_runs(p, ln[2:] if ln.startswith("* ") else ln)
        i += 1

def add_runs(p, text, size=None):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part: continue
        if part.startswith("**"): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"): r = p.add_run(part[1:-1]); r.font.name = "Consolas"
        elif part.startswith("*"): r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part)
        if size: r.font.size = Pt(size)

def table(csv, cols=None, title=None, size=7, rename=None, maxrows=40):
    df = pd.read_csv(T / csv)
    if cols: df = df[[c for c in cols if c in df.columns]]
    df = df.head(maxrows)
    for c in df.columns:
        if df[c].dtype == float: df[c] = df[c].map(lambda v: f"{v:.3g}" if abs(v) < 1e-3 and v != 0 else f"{v:.3f}".rstrip("0").rstrip("."))
    if title: p = doc.add_paragraph(); r = p.add_run(title); r.bold = True
    tb = doc.add_table(rows=1, cols=len(df.columns)); tb.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns): add_runs(tb.rows[0].cells[j].paragraphs[0], f"**{c}**", size)
    for _, row in df.iterrows():
        cells = tb.add_row().cells
        for j, v in enumerate(row): add_runs(cells[j].paragraphs[0], "" if pd.isna(v) else str(v).replace("*", "×"), size)
    doc.add_paragraph()

def fig(name, caption, width=16.5):
    doc.add_picture(str(F / f"{name}.png"), width=Cm(width))
    p = doc.add_paragraph(); r = p.add_run(caption); r.italic = True; r.font.size = Pt(8)

H = doc.add_heading
H("Seminarska naloga: uspešnost srednješolcev pri matematiki", 0)
para("**Celovita podatkovna analiza in optimizacija procesa** · Vitko upravljanje (Lean Six Sigma) · baza: UCI *Student Performance* (matematika). Regresija: končna ocena `G3`; klasifikacija: opravil (`G3 ≥ 10`). Priloge: `Seminarska_naloga.ipynb` (koda in rezultati), `app.py` (Streamlit), `stat_decision_tree.py` (avtomat za izbiro testa po Vaji 4).")

H("1. Priprava podatkov in osnovna analiza", 1)
H("1.1 Podatki, namen in cilji", 2)
para("Baza vsebuje 395 dijakov dveh portugalskih šol z 30 vhodnimi spremenljivkami (demografija, družina, učenje, prosti čas, alkohol, izostanki) ter ocenami G1, G2 in G3 (0–20). Proces: »vhodne lastnosti dijaka → končna ocena«; enota = dijak, napaka (defect) = ocena < 10. Cilji: (1) poiskati dejavnike ocene, (2) zgraditi najboljši regresijski in klasifikacijski model, (3) simulirati ukrepe na procesno vplivnih spremenljivkah in ovrednotiti z DPMO/sigma. Oceni G1 in G2 sta izključeni (r = 0,80 / 0,90 z G3; sta posledica procesa, ne vhod, na katerega bi lahko vplivali).")
table("01_spremenljivke.csv", title="Tabela 1: Opis spremenljivk", size=7)
H("1.2 Čiščenje", 2)
para("Manjkajočih vrednosti in podvojenih zapisov ni. Ekstremne vrednosti (zlasti `absences` do 75) so resnični podatki in jih ohranimo. **38 dijakov z `G3 = 0`** smo izločili: vsi imajo `absences = 0`, čeprav je mediana izostankov ostalih 4 – gre za administrativne ničle (izpis/neopravljen izpit), ki ustvarijo umetno povezavo »0 izostankov → ocena 0«. Občutljivostna analiza je v notebooku. Analizirana baza: n = 357, delež opravljenih 74,2 %.")
fig("02_g3_nic", "Slika 1: Dijaki z G3 = 0 imajo vse 0 izostankov (mediana prikazana, porazdelitve niso normalne).")
H("1.3 Deskriptivna statistika", 2)
para("Pravilo: normalna spremenljivka (Shapiro–Wilk p ≥ 0,05 in |asimetrija| < 1) → mean ± SD, sicer mediana (Q1–Q3); kategorialne n (%). Na grafih pri nenormalnih spremenljivkah prikazujemo mediano, ne povprečja.")
table("03_opisna_statistika.csv", ["spremenljivka", "normalna", "oblika", "povzetek", "min–max"], "Tabela 2: Opisna statistika vseh spremenljivk", 6.5)
fig("03_hist_numericne", "Slika 2: Numerične spremenljivke (rdeča črta = mediana, pas = IQR).")
fig("03_bar_nominalne", "Slika 3: Kategorialne spremenljivke n (%).")
para(INTERP["desc"])
H("1.4 Bivariatna analiza", 2)
para("Test izbere avtomat `stat_decision_tree.py` (diagram iz Vaje 4); poročamo test, velikost učinka in p (Holmova korekcija zaradi 30 testov).")
table("04_bivariatna_regresija.csv", ["spremenljivka", "test", "rezultat", "p (Holm)", "značilno (Holm)"], "Tabela 3a: Napovednik ~ G3", 7)
table("04_bivariatna_klasifikacija.csv", ["spremenljivka", "test", "rezultat", "p (Holm)", "značilno (Holm)"], "Tabela 3b: Napovednik ~ opravil", 7)
fig("04_biv_regresija", "Slika 4: Najmočnejše povezave z G3 (LOWESS trend; boxplot = mediana).")
fig("04_biv_klasifikacija", "Slika 5: Najmočnejše povezave z opravljanjem.")
para(INTERP["biv"])
H("1.5 Izbor spremenljivk", 2)
para("Razdelitev 80/20 (seme 42, stratificirano po izidu, n = 285 / 72) je narejena pred izborom, ki poteka samo na učni množici: RF permutacijska pomembnost (CV), LASSO, RFECV; vključena spremenljivka ima ≥ 2 glasova.")
table("05_izbor_regresija.csv", ["Unnamed: 0", "RF pomembnost", "LASSO izbrana", "RFE izbrana", "glasovi", "VKLJUČENA"], "Tabela 4a: Izbor – regresija (prvih 20)", 7, maxrows=20)
table("05_izbor_klasifikacija.csv", ["Unnamed: 0", "RF pomembnost", "LASSO izbrana", "RFE izbrana", "glasovi", "VKLJUČENA"], "Tabela 4b: Izbor – klasifikacija (prvih 10)", 7, maxrows=10)
fig("05_izbor", "Slika 6: RF pomembnost; zeleno = vključena spremenljivka.")
para(INTERP["fs"])

H("2. Gradnja in validacija modelov", 1)
para("Linearni/logistični model in 5 inteligentnih algoritmov (drevo, random forest, gradient boosting, k-NN, SVM), hiperparametri optimizirani z GridSearchCV (10-fold, seme 42, Pipeline brez uhajanja). Metrike: mean ± SD čez 10 zgibov. AIC/BIC samo za linearni/logistični model (neregulariziran ekvivalent), za ostale n/a.")
table("06_cv_regresija.csv", ["Model", "Tip", "Parametri", "R2", "RMSE", "MAE", "MAPE", "AIC / BIC", "Izbor"], "Tabela 5a: Primerjava algoritmov (10-fold CV) – regresija", 6.5)
fig("06_cv_regresija", "Slika 7: Metrike po zgibih (črta = mediana).")
para(INTERP["cv_reg"])
table("06_cv_klasifikacija.csv", ["Model", "Tip", "Parametri", "AUC", "Accuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1", "Brier", "AIC / BIC", "Izbor"], "Tabela 5b: Primerjava algoritmov (10-fold CV) – klasifikacija", 6)
fig("06_cv_klasifikacija", "Slika 8: Metrike po zgibih.")
para(INTERP["cv_cls"])

H("3. Končni modeli na testni množici", 1)
para("Trije najboljši modeli so ponovno zgrajeni na celotni učni množici. Klasifikacijski prag je Youdenov, določen iz out-of-fold napovedi na učni množici. 95 % IZ: bootstrap.")
table("07_test_regresija.csv", ["Model", "R2", "RMSE", "MAE", "MAPE", "AIC / BIC", "Komentar", "Izbor"], "Tabela 6a: Testna množica – regresija", 6.5)
fig("07_test_regresija", "Slika 9: Dejansko vs napovedano; Bland–Altman (mediana in percentila, ker razlike niso normalne).")
table("07_test_klasifikacija.csv", ["Model", "Prag", "AUC", "Accuracy", "Sensitivity", "Specificity", "PPV", "NPV", "F1", "Brier", "Izbor"], "Tabela 6b: Testna množica – klasifikacija", 6)
fig("07_test_klasifikacija", "Slika 10: ROC krivulje in matrike zmede.")
para(INTERP["test"])
H("3.1 Diagnostika in interpretacija", 2)
table("08_ols_koeficienti.csv", ["Unnamed: 0", "koeficient", "95 % IZ od", "95 % IZ do", "p", "p (Holm)"], "Tabela 7: OLS koeficienti (učna množica)", 7, maxrows=12)
table("08_logit_OR.csv", None, "Tabela 8: Logistična regresija – razmerja obetov", 7)
fig("08_ols_diagnostika", "Slika 11: Diagnostika ostankov OLS.")
fig("09_pomembnost", "Slika 12: Permutacijska pomembnost (mediana in IQR).")
fig("09_pd_regresija", "Slika 13: Delna odvisnost – regresija (črta = mediana napovedi).")
fig("09_pd_klasifikacija", "Slika 14: Delna odvisnost – klasifikacija.")
para(INTERP["importance"])

H("4. Interaktivna aplikacija", 1)
para("Streamlit aplikacija `app.py` (zagon: `venv\\Scripts\\streamlit run app.py`) omogoča: izbiro enega od 3 najboljših modelov (regresija in klasifikacija), vnos vrednosti z drsniki in izbirniki, napoved z grafom, simulacijo sprememb s krivuljo vpliva posamezne spremenljivke, skupinsko napoved (testna množica ali lasten CSV) z globalnimi spremembami ter izvoz v CSV. Pri nenormalnih porazdelitvah aplikacija prikaže mediano.")

H("5. Povzetek ugotovitev in priporočila", 1)
para("Najboljša modela glede na testno množico: Ridge (regresija) in logistična regresija (klasifikacija). Glej razdelek 3.1 (smer in moč vpliva) ter razdelek 8 (priporočila).")

H("6. Testiranje globalnih sprememb", 1)
para("Scenariji (na testni množici, spremembe omejene na veljavno domeno): S1 učni čas +1 stopnja (max 4); S2 izostanki −50 %; S3 druženje −1; S4 alkohol −1; S5 kombinacija. »Prej« in »potem« sta parni meritvi na istih dijakih → parni t/Wilcoxon (avtomat), McNemar za binarni izid.")
table("10_scenariji_regresija.csv", ["Model", "Scenarij", "Metrika", "Pred", "Po", "Razlika", "Interpretacija"], "Tabela 9a: Pred–potem – regresija", 6, maxrows=30)
table("10_scenariji_klasifikacija.csv", ["Model", "Scenarij", "Metrika", "Pred", "Po", "Razlika", "Interpretacija"], "Tabela 9b: Pred–potem – klasifikacija", 6, maxrows=30)
fig("10_scenariji", "Slika 15: Napovedi pred/po (S5), razlike (mediana) in učinek posameznih scenarijev (mediana, 95 % bootstrap IZ).")
para(INTERP["scen"])

H("7. Six Sigma analiza", 1)
para("Regresija: napaka = napovedan G3 < LSL = 10 (toleranca). Klasifikacija: napaka = napovedano »ni opravil« (prag Youden); napačne klasifikacije prikazane ločeno kot kakovost modela. DPMO = napake/enote·10⁶; sigma = Φ⁻¹(1 − DPMO/10⁶) + 1,5.")
table("11_sigma_regresija.csv", None, "Tabela 10a: Sigma – regresija (S5)", 6.5)
table("11_sigma_klasifikacija.csv", None, "Tabela 10b: Sigma – klasifikacija (S5)", 6.5)
table("11_sigma_model_napake.csv", None, "Tabela 10c: Kakovost modela – napačne klasifikacije (testna množica)", 7)
table("11_sigma_scenariji.csv", None, "Tabela 10d: Sigma po scenarijih (najboljša modela)", 6.5)
para(INTERP["sigma"])

H("8. Končni povzetek", 1)
para(INTERP["summary"])
H("Viri", 1)
para("* Cortez, P., Silva, A. (2008). Using data mining to predict secondary school student performance. UCI ML Repository (id 320).\n* Greenland idr. (2016), doi:10.1007/s10654-016-0149-3; Wasserstein & Lazar (2016), doi:10.1080/00031305.2016.1154108; Delacre, Lakens & Leys (2017), doi:10.5334/irsp.82 – izbira testov in poročanje (Vaja 4).\n* Giavarina, D. (2015). Understanding Bland Altman analysis; Merjenje ujemanja (McNemar); Merjenje točnosti diagnostičnih testov (ROC, Youden).\n* Hakim idr. (2026). Data-driven decision-support framework for predictive quality management in FMCG manufacturing. J. Eng. Appl. Sci. 73:383 (Six Sigma DMAIC z regresijo).")
doc.save(ROOT / "Porocilo.docx"); print("Porocilo.docx shranjeno")
