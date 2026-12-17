# Seminarska naloga – uspešnost srednješolcev pri matematiki

Baza: UCI *Student Performance* (matematika, `student-mat.csv`, 395 dijakov; po čiščenju 357).
Regresija: končna ocena `G3` · Klasifikacija: opravil (`G3 ≥ 10`).

## Struktura
| Datoteka | Vsebina |
|---|---|
| `Seminarska_naloga.ipynb` | celotna analiza s kodo in rezultati (točke 1–8 navodil) |
| `stat_decision_tree.py` | **avtomat za izbiro statističnega testa** (diagram iz Vaje 4: χ²/Fisher, t-test/Welch/Mann–Whitney, ANOVA/Welch/Kruskal–Wallis + post hoc, Pearson/Spearman, parni t/Wilcoxon/McNemar, ANOVA za ponovljene meritve/Friedman, ANCOVA). Samotest: `python stat_decision_tree.py` |
| `utils.py` | opisna statistika, grafi (nenormalno → mediana), metrike, Six Sigma |
| `app.py` | Streamlit aplikacija (izbira modela, napoved, simulacija, izvoz CSV) |
| `build_notebook.py`, `nb_*.py`, `interpretations.py` | skripte, ki zgradijo in izvedejo notebook |
| `build_report.py` | zgradi poročilo `Porocilo.docx` iz rezultatov |
| `models/`, `data/`, `outputs/` | shranjeni modeli, podatki, tabele in grafi |

## Zagon
```powershell
python -m venv venv                       # že ustvarjeno
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python build_notebook.py     # (po želji) ponovno izvede notebook (~15 min) in shrani modele
venv\Scripts\streamlit run app.py         # aplikacija: http://localhost:8501
venv\Scripts\python build_report.py       # poročilo Porocilo.docx
```
Vse poti so relativne glede na mapo projekta.

## Viri
* Cortez & Silva (2008). *Using data mining to predict secondary school student performance.* UCI ML Repository, id 320.
* Zapiski vaj: Vaja 2 (8 Wastes), Vaja 3 (grafična predstavitev), Vaja 4 (izbira statističnih testov; Greenland idr. 2016; Wasserstein & Lazar 2016; Delacre idr. 2017), Vaja 5 (multipla regresija, ROC), Merjenje ujemanja (McNemar, Bland–Altman; Giavarina 2015), Hakim idr. (2026) – Six Sigma DMAIC z regresijskim modeliranjem.
