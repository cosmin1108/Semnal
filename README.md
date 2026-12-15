# Semnal

Semnal estimează în fiecare săptămână inflația și creșterea economică a României, înainte ca INS să publice cifrele oficiale. Fiecare estimare rămâne salvată public, cu data la care a fost făcută, ca să poată fi comparată cu cifra INS după comunicat.

**Estimarea de azi și istoricul: [cosmin1108.github.io/Semnal](https://cosmin1108.github.io/Semnal/)**

## Cum funcționează

Inflația e estimată separat pentru cinci grupe din coșul INS (alimente, carburanți, electricitate și gaze, alte bunuri, servicii), apoi adunată cu ponderile oficiale. Carburanții vin din prețurile săptămânale raportate Comisiei Europene. Schimbările de TVA, accize și tarife la energie vin dintr-un calendar construit de mână ([calendar/administrative_measures.csv](calendar/administrative_measures.csv)), cu data la care au fost anunțate și data la care intră în vigoare.

Pentru PIB folosesc trei modele clasice de nowcasting: ecuații bridge, MIDAS și un model dinamic cu factori, combinate după cât de bine au mers recent.

Fiecare valoare din baza de date are data la care a fost publicată. Așa, testele pe date istorice folosesc doar ce se știa la momentul respectiv. Unde o sursă nu păstrează istoricul revizuirilor, simulez întârzierea obișnuită de publicare, dar valorile sunt cele revizuite. Asta poate face testul puțin mai optimist decât realitatea, mai ales la PIB.

## Cât de bine merge

Rezultatele de mai jos vin dintr-un test pe 2016–2026, cu 7 zile înainte de fiecare comunicat INS. Primele estimări făcute în timp real se verifică în ianuarie 2027.

- **Inflația anuală:** eroare tipică (RMSE) de 0,44 pp, cu aproximativ 44% mai mică decât metoda naivă (rămâne cifra lunii trecute). Cifra INS a căzut în intervalul de 80% în 79% din luni.
- **Lunile cu schimbări de taxe** sunt cele grele: eroarea urcă de la 0,28 pp în lunile normale la 0,72 pp.
- **PIB-ul e experimental.** Fără 2020–2021, modelul combinat greșește cu doar aproximativ 5% mai puțin decât media istorică a creșterii, iar diferența nu e semnificativă statistic.

Rapoartele complete sunt în [docs/](docs/). Cifrele de pe site se recalculează la fiecare rulare.

## Date deschise

Toate seriile, testele istorice și estimările salvate sunt în [data/parquet/](data/parquet/) și, ca CSV, pe site. Le poți folosi liber cu mențiunea sursei (CC-BY 4.0).

| Sursă | Ce iau de acolo |
| --- | --- |
| INS, comunicate de presă | IPC total și pe grupe, ponderi, PIB (semnal și provizoriu), comerț și industrie cu istoric de publicare |
| INS, TEMPO Online | producție industrială, comerț, construcții, comerț exterior, salarii, șomaj |
| BNR | cursul EUR/RON și USD/RON, zilnic din 2005 |
| Eurostat | IAPC, PIB zona euro, dobânzi și randamente, comerț auto |
| Comisia Europeană | sentimentul economic și așteptările de prețuri; prețurile carburanților (Weekly Oil Bulletin) |
| FAO | indicele global al prețurilor alimentelor |
| Sistemul Energetic Național (energiaromaniei.ro) | consumul și producția zilnică de electricitate |
| FRED | petrolul Brent și gazele TTF |

Semnal nu e afiliat cu niciuna dintre aceste instituții.

## Cum citezi

> Dinu Andrei Cosmin (2026). *Semnal: estimări săptămânale pentru inflația și PIB-ul României.* https://cosmin1108.github.io/Semnal/

## Rulare locală

Python 3.12 și [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # dependențele
uv run pytest                         # testele (fără rețea)
uv run python scripts/restore_from_parquet.py   # reconstruiește baza DuckDB din data/parquet
uv run semnal ingest --export         # descarcă datele noi și exportă Parquet
uv run semnal inflation --save --live # test istoric + estimarea curentă pentru inflație
uv run semnal gdp --save --live       # test istoric + estimarea curentă pentru PIB
uv run semnal build-site --out site   # site-ul static, cardurile și CSV-urile
```

Alte comenzi: `semnal status`, `semnal audit --full`, `semnal benchmark --save`.

Rularea automată (`.github/workflows/weekly.yml`) pornește lunea, în zilele 10–15 ale lunii (comunicatele INS) și în zilele 27–30 (anchetele Comisiei Europene), apoi publică site-ul prin GitHub Pages.

```text
src/semnal/
  ingestion/   câte un modul pentru fiecare sursă
  storage/     DuckDB + Parquet, cu data publicării pentru fiecare valoare
  models/      benchmark-uri, calendarul fiscal, modelul de inflație, modelele de PIB
  backtest/    testele pe date istorice și auditul surselor
  site/        generatorul site-ului și al cardurilor pentru LinkedIn
calendar/      măsurile fiscale și deciziile ANRE
data/parquet/  datele publice
```

## Autor

Sunt Dinu Andrei Cosmin, student la FSEGA în Cluj. Dacă scrii despre economie, lucrezi cu prognoze sau găsești o greșeală, scrie-mi pe [LinkedIn](https://www.linkedin.com/in/dinuandreicosmin/).

## Licență

- **Date și metodologie** (`data/`, `calendar/`, `docs/`, textele site-ului): [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le poți folosi oricum, cu mențiunea sursei.
- **Cod:** © 2026 Dinu Andrei Cosmin, toate drepturile rezervate. Îl poți citi și rula local ca să verifici rezultatele. Pentru orice altă folosire, scrie-mi.
