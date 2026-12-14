# Strategia Semnal

**Obiectiv:** un sistem deschis, verificabil și automatizat de *nowcasting* săptămânal pentru **inflația (IPC)** și **creșterea PIB-ului** României, conceput atât ca instrument riguros econometric, cât și ca proiect public de portofoliu pentru comunitatea economică și jurnaliști.

---

## 1. Poziționare: ce înseamnă „să bați INS-ul”

INS nu face prognoze, ci măsoară și publică cifrele oficiale. Semnal își propune să concureze pe trei dimensiuni măsurabile:

1. **Viteză (*nowcasting*):** estimări publicate cu **2–6 săptămâni înainte** de comunicatul oficial INS (folosind indicatori zilnici, săptămânali și de final de lună).
2. **Acuratețe față de revizuiri (la PIB):** în România, prima estimare INS (*semnal*, ~T+45 zile) este frecvent revizuită ulterior (*provizoriu 1*, *provizoriu 2*, revizuiri anuale). Evaluăm modelele atât față de prima publicare (`first_release`), cât și față de seria revizuită (`latest`).
3. **Scor față de benchmark-uri și consens:** orice model trebuie să bată benchmark-urile simple (`random_walk`, `seasonal_mean`, `ar1`) în backtest *out-of-sample* (`RMSE` relativ `< 1`, test Diebold-Mariano). După lansare, rezultatele sunt comparabile public și cu prognozele disponibile în piață.

---

## 2. Țintele de estimare

| Indicator | Serii țintă | Frecvență | Evaluare |
| --- | --- | --- | --- |
| **Inflație (IPC)** | Rata anuală (`y/y`), rata lunară (`m/m`), plus cele 3 grupe mari (alimentare, nealimentare, servicii) | Lunară | `first_release` și `latest` |
| **PIB** | Creșterea trimestrială ajustată sezonier (`q/q SA`) și ritmul anual (`y/y`) | Trimestrială | `first_release` (*semnal*) și `latest` (revizuit) |

---

## 3. Strategia de date (straturi de viteză și *vintage*-uri)

În macroeconomie, seriile lunare/trimestriale sunt scurte (~200 de luni din 2010 până în prezent). Adăugăm cât mai multe serii cu **mecanism economic clar** și **avantaj de timp**, dar le structurăm pe componente și factori pentru a evita *overfitting*-ul.

Regula proiectului rămâne neschimbată: **nicio sursă sau cod de serie nu primește `verified=True` până nu este verificată manual la sursa oficială.**

| Strat / Sursă | Indicatori vizați | Frecvență | Lag tipic | Vintage istoric | Stare |
| --- | --- | --- | --- | --- | --- |
| **BNR (`bnr`)** | Curs EUR/RON, USD/RON | Zilnică | 0 zile | Real (nu se revizuiește) | Verificat (`2005–prezent`) |
| **BNR extins** | ROBOR 3M/6M, rată politică monetară, credit privat, M3, randamente titluri | Zilnică / Lunară | 0–30 zile | Mixt | Planificat (Etapa 1) |
| **Eurostat (`eurostat`)** | IAPC România (`prc_hicp_minr`), componente HICP, PIB & industrie Zona Euro | Lunară / Trimestrială | ~15–45 zile | *Pseudo-real-time* (API are doar ultima versiune) | IAPC RO verificat; extinderi în Etapa 1 |
| **INS Comunicate (`ins_press`)** | IPC total + grupe + ponderi coș; PIB *semnal* + provizoriu 1/2 | Lunară / Trimestrială | ~12 zile (IPC) / ~45 zile (PIB) | Reconstituibil din arhiva comunicatelor INS | De implementat (Etapa 1) |
| **CE Sondaje (`ec_esi`)** | ESI România, încrederea consumatorilor, sub-indici sectoriali, așteptări de prețuri/comenzi, ESI Zona Euro & Germania | Lunară | ~0 zile (penultima zi a lunii) | Aproape fără revizuiri | De implementat (Etapa 1) |
| **EC Weekly Oil Bulletin** | Prețuri medii la pompă România (benzină, motorină, cu și fără taxe) | Săptămânală | ~3–5 zile | Real | Planificat (Etapa 1) |
| **Energie & mărfuri** | Petrol Brent, gaze TTF, energie PZU / consum electric România (Transelectrica / ENTSO-E), FAO Food Index | Zilnică / Lunară | 0–10 zile | Real | Planificat (Etapa 1) |
| **Auto (DGPCI / ACEA)** | Înmatriculări autoturisme noi | Lunară | ~5–15 zile | Real | Planificat (Etapa 1) |
| **INS TEMPO (`ins_tempo`)** | Producție industrială, comerț cu amănuntul, construcții, salariu net, șomaj, comerț exterior | Lunară | ~35–45 zile | *Pseudo-real-time* (risc de revizuire în backtest) | De implementat (Etapa 1) |
| **Calendar fiscal (`calendar/`)** | TVA, accize, plafonări/liberalizări energie, adaos comercial, salariu minim | Evenimente | Cunoscut dinainte (Monitorul Oficial) | Real (2010–prezent) | Schelet creat; de populat (Etapa 1) |

### Tratarea riscului de *look-ahead*
- Pentru seriile fără arhivă istorică de *vintage*-uri (`ins_tempo`, `eurostat`), backtest-ul `2010–2025` aplică strict **lag-ul calendaristic real de publicare** (ex. producția industrială pe martie devine vizibilă abia după ~40 de zile) și marchează explicit aceste serii ca *pseudo-real-time*.
- Începând din `2026`, fiecare rulare săptămânală în GitHub Actions salvează *snapshot*-urile reale în `data/parquet/`, construind treptat o bază completă *true real-time*.

---

## 4. Strategia de modelare

### Inflație (Etapa 3) — abordare *bottom-up* pe componente
1. Modelăm separat componentele principale: **alimente**, **combustibili**, **energie (electricitate/gaze)**, **mărfuri nealimentare non-energie** și **servicii**.
2. Aplicăm explicit șocurile din `calendar/administrative_measures.csv` (ex. modificări de TVA sau accize) astfel încât modelul statistic să nu confunde șocurile fiscale cu tendința de fond.
3. Agregăm componentele folosind ponderile oficiale ale coșului IPC publicate anual de INS, obținând atât `m/m`, cât și `y/y`.
4. Candidați per componentă: regresii regularizate (`Ridge` / `ElasticNet`), `SARIMAX`, și eventual `LightGBM` doar dacă aduce câștig real *out-of-sample*.

### PIB (Etapa 4) — ansamblu pe date cu frecvențe mixte (*ragged edge*)
1. **Bridge equations:** agregare lunară → trimestrială cu prognoze auxiliare pentru lunile lipsă din trimestru.
2. **MIDAS (*Mixed-Data Sampling*):** integrare directă a seriilor lunare/săptămânale în regresia trimestrială.
3. **Dynamic Factor Model (DFM / filtru Kalman):** extrage factori latenți comuni din seriile de ofertă, consum, energie, sentiment și Zona Euro; gestionează nativ *ragged edge* și produce descompunerea exactă a știrilor noi (**„Ce a mișcat estimarea”**).
4. **Ansamblu final:** medie ponderată (ex. inversul erorii recente în backtest) doar a modelelor care bat benchmark-urile.

### Intervale de încredere și explicabilitate
- **Intervale `80%` și `90%`:** calibrate empiric din distribuția istorică a erorilor *out-of-sample* la fiecare orizont (`T-30`, `T-14`, `T-7`, `T-2` zile înaintea comunicatului).
- **„Ce a mișcat estimarea”:** fiecare actualizare descompune diferența față de săptămâna anterioară pe contribuții ale surselor noi de date.

---

## 5. Produs public, transparență și comunicare

### Licență și cod deschis
- **Cod sursă:** licență **MIT**.
- **Date (`data/parquet/`, `nowcasts.parquet`) și metodologie:** **CC-BY 4.0**.
- **Dovadă imuabilă:** rulările automate în GitHub Actions fac commit cu `nowcasts.parquet` înaintea comunicatelor INS, astfel încât istoricul predicțiilor să poată fi verificat public de oricine.

### Site public și automatizare (Etapa 5)
- **Site static** (generat automat în CI din `data/parquet/` și găzduit pe GitHub Pages / Cloudflare Pages):
  - carduri principale pentru **IPC** (`y/y`, `m/m`) și **PIB** (`q/q SA`, `y/y`), cu intervalele de încredere;
  - graficul evoluției nowcast-ului în ultimele săptămâni;
  - grafic tip *waterfall* **„Ce a mișcat estimarea săptămâna aceasta”**;
  - **tabloul public de acuratețe** (istoric predicții vs INS + vs `AR(1)` / `random_walk`);
  - download direct pentru date (`CSV` / `Parquet`) și pagină de metodologie.
- **Rulări programate:** în fiecare luni dimineață + rulări suplimentare în zilele cu comunicate INS (IPC, PIB) și Comisia Europeană (ESI).

### Strategie de comunicare (LinkedIn & jurnaliști economici)
- **În timpul construcției (*build in public*):** postări scurte despre probleme reale întâlnite în date și metodologie (de ex. de ce backtest-urile macro au *look-ahead bias* fără *vintage*-uri, cum funcționează coșul IPC sau revizuirile PIB).
- **Ciclul editorial lunar/trimestrial (după lansare):**
  - **T-3 zile înainte de INS:** publicarea estimării Semnal cu un card grafic generat automat (cifra estimată, intervalul `80%`, principalele surse care au mișcat estimarea).
  - **Ziua comunicatului INS:** comparație onestă între cifra INS, estimarea Semnal și eroarea cumulativă pe ultimele luni (inclusiv explicația surprizelor când modelul greșește).
- **Relația cu presa economică:** după acumularea a 2–3 luni consecutive de estimări publicate și verificate public înaintea INS, trimiterea unui rezumat scurt pre-INS redacțiilor economice cu grafic citabil și link către datele deschise.

---

## 6. Roadmap și criterii de finalizare

1. **Etapa 1 — Ingestia completă & Calendarul fiscal**
   - *Gata când:* o singură comandă aduce la zi toate sursele verificate (`bnr`, `eurostat`, `ins_press`, `ec_esi`, `ins_tempo` și sursele *high-frequency*), iar `calendar/administrative_measures.csv` acoperă `2010–prezent`.
2. **Etapa 2 — Vintage-uri & Benchmark Suite (`2010–prezent`)**
   - *Gata când:* avem tabloul de erori pentru `random_walk`, `historical_mean`, `seasonal_mean` și `ar1` pe orizonturi realiste (`T-30`, `T-14`, `T-7`, `T-2`), atât pentru `first_release`, cât și pentru `latest`.
3. **Etapa 3 — Modelul de Inflație**
   - *Gata când:* modelul pe componente + calendar bate benchmark-urile în backtest și generează contribuții explicabile.
4. **Etapa 4 — Modelul de PIB**
   - *Gata când:* ansamblul Bridge/MIDAS/DFM bate benchmark-urile pe `first_release` și `latest` și produce *news decomposition*.
5. **Etapa 5 — Live, site public & lansare**
   - *Gata când:* pipeline-ul rulează automat săptămânal și în zilele INS, site-ul static + cardurile grafice se actualizează din CI, iar tablou de acuratețe este public timp de cel puțin câteva cicluri consecutive.
