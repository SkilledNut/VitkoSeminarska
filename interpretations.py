"""Besedila interpretacij (vstavljena v notebook in poročilo). Številke izvirajo iz izvedenega notebooka."""
INTERP = {}

INTERP["desc"] = """**Interpretacija opisne statistike.**
* Nobena od 14 numeričnih spremenljivk ni normalna (Shapiro–Wilk *p* < 0,05 ali |asimetrija| ≥ 1); večina je ordinalna lestvica 1–5, zato povsod poročamo **mediano (Q1–Q3)** in na grafih mediano (rdeča črta) – povprečja ne prikazujemo.
* Končna ocena `G3`: mediana 11 (Q1–Q3: 9–14); **74 % dijakov opravi** (G3 ≥ 10), 26 % ne – to je »delež napak« procesa.
* `absences` ima izrazito desno asimetrično porazdelitev (mediana 4, IQR 2–8, max 75); `failures` ima pri 82 % dijakov vrednost 0; alkohol med tednom (`Dalc`) je pri večini 1.
* Kategorialne spremenljivke: večina je dvonivojska; `schoolsup` (dodatna šolska podpora) ima le 14 % dijakov, kar omejuje moč testov."""

INTERP["biv"] = """**Interpretacija bivariatnih rezultatov.**
* Ker nobena numerična spremenljivka ni normalna, je avtomat povsod izbral neparametrične teste: **Spearman** (numerična–numerična), **Mann–Whitney** (binarna nominalna–numerična), **Kruskal–Wallis + Dunn** (večnivojska nominalna), **χ² / Fisher** (nominalna–pass).
* Po Holmovi korekciji so z oceno `G3` značilno povezani: **pretekli padci** (ρ = −0,30), **izostanki** (ρ = −0,24), **dodatna šolska podpora** (r = −0,40; dijaki s podporo imajo *nižje* ocene – podporo dobijo šibkejši dijaki, ne gre za škodljiv učinek), **izobrazba matere** (ρ = 0,19), **druženje** (ρ = −0,19), **alkohol ob koncih tedna** (ρ = −0,19) in izobrazba očeta (ρ = 0,16).
* Pri klasifikaciji (`pass`) so po korekciji značilni: padci, izostanki, druženje in šolska podpora.
* Velikosti učinka so majhne do zmerne (|ρ| ≤ 0,30): noben posamezen dejavnik ne pojasni večjega dela variabilnosti. Povezave niso vzročne."""

INTERP["fs"] = """**Interpretacija izbora spremenljivk.**
* *Regresija:* po večini glasov (RF, LASSO, RFE) je izbranih 15 spremenljivk; vsi trije načini soglašajo pri `failures`, `absences`, `schoolsup`, `sex`, `studytime`, `Medu`.
* *Klasifikacija:* z manjšim vzorcem in binarnim izidom ostanejo samo 4 spremenljivke: `failures`, `absences`, `schoolsup`, `goout`.
* Izbor je bil narejen samo na učni množici, zato testna ocena ni »kontaminirana«."""

INTERP["cv_reg"] = """**Interpretacija (regresija, 10-fold CV).** Napovedna moč je skromna: najboljši modeli dosežejo R² ≈ 0,17–0,19 in RMSE ≈ 2,8 točke na lestvici 0–20. Najboljši po RMSE je SVR (2,77), sledita gradient boosting (2,81) in linearni Ridge (2,81); razlike med njimi so manjše od SD med zgibi (~0,3). Test ponovljenih meritev (ANOVA za ponovljene meritve, izbrana po normalnosti) kaže, da se modeli skupno razlikujejo (*p* = 0,002), vendar po Holmovi korekciji nobena **parna** razlika ni značilna – torej so 3 najboljši praktično enakovredni, odločitveno drevo pa je najslabše (R² ≈ 0). Preprost linearni model je torej tekmec kompleksnim, kar kaže, da so odnosi v podatkih pretežno linearni/šibki. Stabilnost: SD R² čez zgibe ≈ 0,15 (zmerna nestabilnost pri n = 285)."""

INTERP["cv_cls"] = """**Interpretacija (klasifikacija, 10-fold CV).** Najboljša je logistična regresija (AUC 0,77 ± 0,06; Brier 0,158), sledita SVM (0,765) in k-NN (0,755). Pri pragu 0,5 je senzitivnost zelo visoka (≈ 0,96), a specifičnost nizka (≈ 0,2–0,3), ker je 74 % dijakov v pozitivnem razredu – zato pri testu uporabimo Youdenov prag. Friedmanov test pokaže skupne razlike (*p* = 0,009), po Holmu pa nobena parna razlika ni značilna. Linearni model ima tudi najmanjšo razliko med učno in CV vrednostjo (0,005) – najmanj prilagajanja šumu."""

INTERP["test"] = """**Interpretacija testne množice (prva uporaba, n = 72).**
* *Regresija:* najboljši je **Ridge** (RMSE 3,02 [2,62; 3,41], MAE 2,50, R² 0,17 [−0,02; 0,31]), SVR in GB sta praktično enaka (preklapljanje 95 % IZ). Napaka na testu je nekoliko večja kot v CV (2,81 → 3,02), kar je pričakovano za majhno testno množico. Model razloži ≈ 17 % variance ocene; Bland–Altmanov graf (razlike niso normalne → mediana in percentila 2,5/97,5) kaže razpon ujemanja (2,5.–97,5. percentil) od −5,1 do +5,2 točke – napovedi za posameznika so zelo negotove, uporabne so za *skupine* in iskanje dejavnikov.
* *Klasifikacija:* najboljša je **logistična regresija** (AUC 0,69 [0,56; 0,82], senzitivnost 0,55, specifičnost 0,74, PPV 0,85, NPV 0,37). SVM (AUC 0,63) in k-NN (0,68) sta slabša; vsi IZ so široki. Višja točnost/F1 SVM-ja je posledica nižjega praga, ne boljše razvrstitve (AUC je merodajnejša).
* Zmerna razlika CV→test (AUC 0,77 → 0,69) kaže, da so napovedi zmerne kakovosti; model je primerjalno uporaben za presejanje ogroženih dijakov, ne za natančne napovedi."""

INTERP["importance"] = """**Interpretacija vpliva spremenljivk (smer in moč).**

| Spremenljivka | Smer | Velikost (OLS / logit) | Opomba |
|---|---|---|---|
| `failures` (pretekli padci) | **−** | −1,13 točke / padec; OR = 0,38 | najmočnejši dejavnik v obeh primerih; **ni procesno spremenljiv**, a je kazalnik tveganja |
| `schoolsup` (dodatna podpora = da) | **−** | −2,24 točke; OR = 0,29 | *selekcijski* učinek: podporo dobivajo šibki dijaki; **ni dokaz, da podpora škodi** |
| `absences` | **−** | −0,055 točke / izostanek; OR = 0,945 | spremenljiv (prisotnost) |
| `goout` (druženje) | **−** | −0,40 točke / stopnjo; OR = 0,68 | spremenljiv (svetovanje, organiziran prosti čas) |
| `studytime` (učni čas) | **+** | +0,49 točke / stopnjo | spremenljiv (učni čas) |
| `Medu`, `sex`, `age`, `famsize` | + / + / − / + | *p* > 0,05 v multivariatnem modelu | kontekstni, ne spremenljivi |

Permutacijska pomembnost (mediana in IQR) in grafi delne odvisnosti potrjujejo isti vrstni red: `failures`, `schoolsup`, `Mjob`, `goout`, `Fjob`, `studytime` (regresija) ter `goout`, `absences`, `failures`, `schoolsup` (klasifikacija).
**Preverjanje predpostavk OLS:** ostanki so normalni (Shapiro *p* = 0,67, asimetrija 0,12), varianca konstantna (Breusch–Pagan *p* = 0,26), VIF ≤ 6,2 (višji VIF le pri dummy stolpcih `Fjob`), torej predpostavke so zadovoljene. R² = 0,34, prilagojeni R² = 0,29 (na učni množici, manj spremenljivk bi bilo robustneje)."""

INTERP["scen"] = """**Interpretacija globalnih sprememb.**
* *Regresija (najboljši Ridge):* S1 (+1 stopnja učenja) dvigne mediano napovedane ocene za 0,45 točke, S3 (druženje −1) za 0,40, S2 (izostanki −50 %) za 0,18, S4 (alkohol) le za 0,04. Posamezni ukrepi so **procesno majhni (< 1 točka)**; kombinacija S5 poveča mediano za **1,10 točke** (11,75 → 12,85) in delež napovedanih opravljenih z 83 % na 90 % (McNemar *p* = 0,06; pri GB 82 → 92 %, *p* = 0,016).
* *Klasifikacija (logistična):* S3 (druženje −1) in S2 (izostanki −50 %) povečata delež napovedanih opravljenih za 11 oz. 7 o.t.; S5: 47 % → 64 % (McNemar *p* < 0,001). Učni čas in alkohol nista v modelu → učinek 0. SVM je praktično neobčutljiv (spremembe ≤ 1,4 o.t.), kar kaže na šibko odvisnost modela od teh spremenljivk – **zaključek je občutljiv na izbiro modela**.
* **Pozor:** *p*-vrednosti parnih testov nad napovedmi so zelo majhne (Wilcoxon *p* < 0,001 že pri 0,2 točke), ker je razlika *deterministična posledica modela* in ne vzorčna ocena učinka v resničnem svetu. Presojamo velikost učinka in procesno pomembnost (≥ 1 točka, ≥ 5 o.t.), ne *p*. Ukrepi so napovedi na opazovalnih podatkih, ne dokazan vzročni učinek."""

INTERP["sigma"] = """**Interpretacija Six Sigma.**
* *Regresija:* ob scenariju S5 se napake (napovedan G3 < 10) zmanjšajo z 12 na 7 od 72 dijakov: DPMO 166 667 → 97 222, sigma **2,47 → 2,80 (+0,33)** pri Ridge in SVR; gradient boosting 2,41 → 2,88 (+0,47, McNemar *p* = 0,016). Δ DPMO ima 95 % bootstrap IZ [−138 889; −13 889], torej ne vključuje 0. Opaženi proces (dejanski G3 < 10) ima 19/72 napak: DPMO 263 889, sigma 2,13 – model napovedi so »milejše« od realnosti (regresija k sredini).
* *Klasifikacija:* napaka = napovedano »ni opravil« (prag Youden presejalno označi veliko dijakov, zato je DPMO PREJ visok). S5 zmanjša napake pri logistični regresiji 38 → 26 (sigma 1,43 → 1,86, *p* < 0,001), pri k-NN 27 → 15 (1,82 → 2,31), pri SVM le 17 → 16. Kakovost samega modela (napačne klasifikacije na testu): 29/72 (sigma 1,75) pri logistični, 22/72 (2,01) pri SVM.
* *Ocena:* izboljšava je **statistično** razumna pri dveh modelih od treh, **procesno** pa le pri kombinaciji ukrepov (posamezni ukrepi < 0,2σ). Sigma nivo ≈ 2–3 ostaja daleč od 6σ, ker je osnovni proces (26 % neopravljenih) zelo variabilen. Zaradi majhnega n (en dijak ≈ 13 900 DPMO) in opazovalnih podatkov je upravičeno **pilotno testiranje** (npr. spremljanje učnega časa in izostankov z evalvacijo), ne takojšnja splošna uvedba."""

INTERP["summary"] = """**Povzetek (½–1 stran).**

**Problem.** Pri 26 % dijakov (po izločitvi 38 administrativnih ničel; n = 357) je matematika neopravljena (G3 < 10). Zanima nas, kateri dejavniki so povezani z oceno in ali bi ukrepi na spremenljivih dejavnikih zmanjšali delež napak. Analizirali smo regresijsko (G3) in klasifikacijsko (opravil/ne) različico; G1 in G2 smo izključili, ker nista procesno vplivna.

**Modeli.** V 10-fold CV so po napovedni moči vsi trije najboljši modeli enakovredni: regresija SVR/GB/Ridge (RMSE 2,8; R² ≈ 0,17), klasifikacija logistična/SVM/k-NN (AUC 0,75–0,77). Na testni množici je najboljši **Ridge** (RMSE 3,02; R² 0,17) in **logistična regresija** (AUC 0,69). Prednost linearnih modelov: enostavnost, interpretabilnost, najmanjša razlika učna–CV, AIC/BIC. Napovedna moč je skromna – podatki ne vsebujejo vseh pomembnih dejavnikov (motivacija, kakovost poučevanja).

**Dejavniki.** Negativno: pretekli padci (−1,1 točke na padec), izostanki (−0,055 na dan), druženje (−0,40 na stopnjo), dodatna podpora (selekcijski učinek). Pozitivno: tedenski čas učenja (+0,49 na stopnjo). Procesno spremenljivi so: **učni čas, izostanki, druženje (in alkohol, kjer ga model uporablja)**.

**Učinki sprememb (S1–S4 skupaj).** Povečan učni čas (+1), −50 % izostankov, manj druženja in manj alkohola dvignejo mediano napovedane ocene za ≈ 1,1 točke (11,75 → 12,85) in delež napovedanih opravljenih z 83 % na 90 % (regresija); v klasifikaciji 47 % → 64 % (logistična).

**Six Sigma.** Pri regresiji sigma 2,47 → 2,80 (DPMO 166 667 → 97 222); pri klasifikaciji logistična 1,43 → 1,86 in k-NN 1,82 → 2,31.

**Priporočilo.** (1) Uvesti zgodnje opozarjanje za dijake s preteklimi padci in veliko izostanki – to sta najmočnejša kazalnika tveganja. (2) Pilotno uvesti program: organizirane učne ure (cilj ≥ 2–5 h tedensko), spremljanje prisotnosti, svetovanje o druženju/alkoholu; učinek spremljati na kontrolni skupini. (3) Pred širšo uvedbo učinek preveriti eksperimentalno – gre za asociacije, ne vzročnost; učinki posameznih ukrepov so majhni (< 1 točka), zaznavno izboljšanje daje šele kombinacija. (4) Podpora (`schoolsup`) ni neučinkovita – gre za izbor šibkejših dijakov."""
