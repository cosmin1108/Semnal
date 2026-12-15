# Semnal

**Nowcasting macroeconomic deschis pentru România: estimări săptămânale pentru inflație (IPC) și creșterea PIB-ului înaintea comunicatelor INS.**

Dashboard live și carduri publice: **[cosmin1108.github.io/Semnal](https://cosmin1108.github.io/Semnal/)**

---

## Ce face proiectul

Semnal colectează automat indicatori oficiali de frecvență mixtă (zilnici, săptămânali, lunari, trimestriali), îi stochează într-o bază DuckDB/Parquet cu marcaj de publicare (*vintage*), estimează inflația IPC și dinamica PIB înaintea comunicatelor INS și publică automat rezultatele, graficele interactive și datele deschise în `site/`.

### Ce funcționează și limitările asumate

- **Inflație IPC (producție):** model *bottom-up* pe 5 componente (`food`, `fuels`, `energy`, `nonfood_core`, `services`) cu regresie Ridge, calendar fiscal & decizii ANRE (`effective_date` și `announced_date` în [calendar/administrative_measures.csv](calendar/administrative_measures.csv)) și intervale empirice 80%/90%. În backtest-ul *out-of-sample* (`2016–2026`, `T-7` zile), bate semnificativ benchmark-ul *Random Walk* atât în lunile normale, cât și în cele cu șocuri fiscale.
- **Creștere PIB (*Experimental*):** combinație între modele *Bridge*, *Almon MIDAS* și *Dynamic Factor Model* cu filtru Kalman + descompunere a știrilor (*news decomposition*). Folosește inclusiv *vintage*-uri reale din comunicatele INS pentru comerțul cu amănuntul și producția industrială, dar excluzând anii COVID (`2020–2021`) câștigul față de media istorică rămâne modest (`~0.94×–0.95×` RMSE), motiv pentru care modelul de PIB este etichetat *Experimental*.
- **Transparența datelor (*vintage*):** nu toate seriile publice au arhivă istorică de revizuiri. Seriile cu istoric real (`ins_press`, `bnr`, `ec_oil`, `energy_ro`) folosesc data exactă a publicării, seriile proxy (`fao`, `fred`) aplică lag fix conservator, iar seriile API de tip *snapshot* (`ins_tempo`, `ec_esi`, `eurostat`) sunt restricționate prin decalajul calendaristic tipic de publicare.
- **Urmărirea live:** estimările calculate live sunt salvate cu marcaj de timp în [data/parquet/nowcasts.parquet](data/parquet/nowcasts.parquet) și verificate automat față de cifrele INS pe măsură ce apar comunicatele oficiale.

---

## Structura proiectului

```text
src/semnal/
  ingestion/      ingestoare automate (INS comunicate & TEMPO, BNR, Eurostat, CE-ESI, EC Oil, FAO, FRED, SEN)
  storage/        stocare DuckDB + export Parquet cu suport pentru vintage-uri (schema.sql)
  models/         benchmark-uri, calendar fiscal/ANRE, model bottom-up IPC & modele PIB (Bridge/MIDAS/DFM)
  backtest/       evaluare out-of-sample rolling, audit vintage și simulare ragged-edge (T-30/14/7/2)
  site/           generator de site static (index.html, carduri SVG & PNG pentru LinkedIn, CSV-uri open-data)
  cli.py          interfața CLI (`semnal`)
calendar/         măsuri fiscale și decizii energie cu `announced_date` și `effective_date`
data/parquet/     exportul public versionat al seriilor, backtest-urilor și estimărilor timestampate
site/             site-ul static publicat prin GitHub Pages
.github/workflows workflow-uri CI (teste + rulare programată luni / ferestre INS & CE + deploy Pages)
```

---

## Rulare locală

Proiectul folosește Python 3.12 și [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # instalează dependențele
uv run pytest                         # rulează testele unitare (fără rețea)
uv run semnal ingest --export         # actualizează seriile oficiale și exportă Parquet
uv run semnal status                  # stare serii, observații și ultimul vintage
uv run semnal audit --full            # audit regim vintage și risc look-ahead per serie
uv run semnal benchmark --save        # rulează benchmark-urile (RW, AR(1), medie istorică)
uv run semnal inflation --save --live # backtest + subperioade + nowcast live IPC
uv run semnal gdp --save --live       # backtest + ex-COVID + nowcast live PIB
uv run semnal build-site --out site   # generează site-ul static, cardurile SVG/PNG și CSV-urile
```

Baza DuckDB locală (`data/semnal.duckdb`) nu este versionată în git; [scripts/restore_from_parquet.py](scripts/restore_from_parquet.py) o reconstruiește integral din `data/parquet/` la fiecare rulare în CI.

---

## Surse de date verificate

| Sursă | Ingestor | Indicatori |
| --- | --- | --- |
| INS – comunicate oficiale | `ins_press` | IPC total/grupe/ponderi, PIB semnal & provizoriu, comerț cu amănuntul și producție industrială cu *vintage* real |
| INS – TEMPO Online | `ins_tempo` | Producție industrială, comerț, construcții, comerț exterior, salarii, șomaj |
| BNR | `bnr` | Curs de referință EUR/RON, USD/RON (zilnic din 2005) |
| Eurostat | `eurostat` | IAPC, PIB Zona Euro, dobânzi interbancare & randamente 10Y, comerț auto |
| Comisia Europeană – DG ECFIN | `ec_esi` | ESI România, Zona Euro & Germania, încredere și așteptări de prețuri |
| Comisia Europeană – Weekly Oil Bulletin | `ec_oil` | Prețuri săptămânale la pompă în România (benzină Euro 95, motorină) |
| FAO | `fao` | Indicele global al prețurilor alimentare |
| România – SEN | `energy_ro` | Consum și producție zilnică de energie electrică |
| FRED | `fred` | Petrol Brent zilnic și gaze naturale TTF lunar |

Rapoarte detaliate de evaluare sunt în [docs/](docs/).

---

## Autor

**Dinu Andrei Cosmin**  
- LinkedIn: [linkedin.com/in/dinuandreicosmin](https://www.linkedin.com/in/dinuandreicosmin/)
- GitHub: [github.com/cosmin1108](https://github.com/cosmin1108)

## Licență

- **Cod:** [MIT](https://opensource.org/licenses/MIT)
- **Date (`data/parquet/`) și metodologie:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
