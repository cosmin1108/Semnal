# Semnal

**Economia României, înaintea cifrelor oficiale.**

Semnal estimează săptămânal inflația (IPC) și creșterea PIB-ului României înainte ca INS să publice
cifrele oficiale, și arată public cât de exacte au fost estimările.

> Stadiu: **luna 1 – datele**. Există scheletul complet (stocare cu vintage-uri, ingestori, benchmark-uri,
> backtest, workflow-uri). Sursele marcate `TODO(verify)` nu au încă URL-urile și codurile de serii verificate.

## Principiul central: vintage-uri

Fiecare valoare se salvează împreună cu **data la care a fost publicată** (`vintage_date`). O revizuire
nu suprascrie nimic, ci adaugă un rând nou. Așa, backtest-ul vede doar ce se știa la fiecare dată
(`VintageStore.as_of`), iar estimările istorice rămân oneste, fără look-ahead bias.

## Structura

```
src/semnal/
  ingestion/      un ingestor pe sursă (INS, BNR, Eurostat, CE-ESI)
  storage/        DuckDB + export Parquet, cu vintage-uri (schema.sql)
  models/         benchmark-uri, calendar fiscal, model bottom-up inflație & modele PIB (Bridge/MIDAS/DFM)
  backtest/       origine mobilă, audit vintage, ragged-edge (T-30/14/7/2), suite benchmark
  cli.py          `semnal ingest`, `semnal status`, `semnal audit`, `semnal benchmark`, `semnal inflation`, `semnal gdp`, `semnal build-site`
calendar/         calendarul de măsuri administrative (TVA, accize, energie), completat manual
data/parquet/     exportul public al datelor (versionat în git)
site/             site-ul static public (`index.html`, carduri SVG și exporturi CSV)
notebooks/        explorare
.github/workflows ci.yml (lint + teste), weekly.yml (ingestie săptămânală, luni 06:00 UTC)
```

## Pornire rapidă

Ai nevoie de [uv](https://docs.astral.sh/uv/). Versiunea de Python (3.12) e fixată în `.python-version`.

```bash
uv sync                      # instalează dependențele
uv run pytest                # rulează testele (fără rețea)
uv run semnal ingest --export
uv run semnal status         # ce serii avem, câte rânduri, ultimul vintage
uv run semnal audit --full   # audit regim vintage și risc look-ahead per serie
uv run semnal benchmark --save # tabel de erori benchmark 2016-2026 (T-30/14/7/2)
uv run semnal inflation --save --live # model bottom-up IPC + nowcast live & descompunere
uv run semnal gdp --save --live       # Bridge/MIDAS/DFM/Ansamblu PIB + news decomposition
uv run semnal build-site --out site   # site static (index.html, carduri SVG, date CSV)
```

Baza DuckDB locală (`data/semnal.duckdb`) nu intră în git. Sursa comună e exportul Parquet din
`data/parquet/`, din care workflow-ul săptămânal reconstruiește baza înainte de fiecare rulare.

## Surse (luna 1)

| Sursă | Ingestor | Stare |
| --- | --- | --- |
| INS – comunicate (IPC, PIB semnal & provizoriu) | `ins_press` | verificat pe `insse.ro` (IPC din 2015, PIB semnal & provizoriu cu vintage real) |
| INS – activitate, salarii & comerț | `ins_tempo` | verificat (`sts_inpr_m`, `sts_trtu_m`, `sts_copr_m`, `une_rt_m`, `ei_eteu27_2020_m`, `COM1072`, `FOM105I`, salarii 2005+) |
| BNR – curs de referință | `bnr` | verificat pe `curs.bnr.ro` (feed 10 zile + arhivă anuală din 2005) |
| Eurostat – IAPC, PIB, dobânzi & energie RO | `eurostat` | verificat pe API JSON-stat (`prc_hicp_minr`, `namq_10_gdp`, `sts_inpr_m`, `irt_st_m`, `irt_lt_mcby_m`, `nrg_cb_em`, `sts_trtu_m`) |
| CE – ESI, încredere și așteptări prețuri | `ec_esi` | verificat pe API Eurostat DG ECFIN (`ei_bssi_m_r2`, `ei_bs*`) |
| CE – Weekly Oil Bulletin (carburanți RO) | `ec_oil` | verificat pe `energy.ec.europa.eu` (prețuri săptămânale RON/L din 2007) |
| FAO – Indicele global al prețurilor alimentare | `fao` | verificat pe `fao.org` (indice agregat și 5 sub-indici lunari din 1990) |
| România – Consum și producție energie SEN | `energy_ro` | verificat pe `energiaromaniei.ro` (medii zilnice MW din telemetria SEN) |
| FRED – Brent și gaze naturale TTF UE | `fred` | verificat pe `fred.stlouisfed.org` (`DCOILBRENTEU` zilnic, `PNGASEUUSDM` lunar) |

Regulă: nicio serie nu primește `verified=True` până nu e verificată de mână la sursă.
Ingestorii neimplementați sunt săriți cu un avertisment, nu opresc rularea.

## Reguli de lucru

- Orice model se compară cu un benchmark simplu; intră în produs doar dacă îl bate în backtest.
- Backtest-urile folosesc doar `as_of(...)`. Orice serie fără date de publicare reale se semnalează ca risc de look-ahead.
- Cod, nume de variabile și comentarii în engleză; documentația pentru utilizatori în română.
- Scopul de lansare: nowcast inflație, nowcast PIB, tabloul de acuratețe, „Ce a mișcat estimarea”, date deschise.

## Strategia și roadmap-ul

Detaliile complete despre poziționare, sursele extinse de date, arhitectura modelelor și planul de lansare publică sunt în [docs/strategy.md](docs/strategy.md).

1. **Datele și calendarul fiscal** *(Finalizat)* – ingestie automată pentru toate sursele verificate (INS, BNR, Eurostat, CE-ESI, carburanți, energie, FAO, materii prime FRED, piața auto) + `calendar/administrative_measures.csv` (`2010–2026`). *Gata când:* o comandă aduce toate seriile la zi.
2. **Vintage-uri și benchmark-uri** *(Finalizat)* – audit *vintage* & *look-ahead* pe toate cele 73 de serii, simulare *ragged edge* (`T-30`, `T-14`, `T-7`, `T-2`) și tabel de erori `2016–2026` pe `first_release` și `latest` ([raport Etapa 2](docs/stage2_benchmarks.md)).
3. **Modelul de inflație** *(Finalizat)* – model *bottom-up* pe 5 componente (`food`, `fuels`, `energy`, `nonfood_core`, `services`) + calendarul de măsuri fiscale, intervale empirice 80%/90% și descompunere ([raport Etapa 3](docs/stage3_inflation.md)).
4. **Modelul de PIB** *(Finalizat)* – Bridge, Almon MIDAS, Dynamic Factor Model (Kalman + *news decomposition*) și ansamblu ponderat, evaluat pe `first_release` și `latest` ([raport Etapa 4](docs/stage4_gdp.md)).
5. **Live, site public și lansare** *(Finalizat)* – rulare săptămânală + în zilele de comunicat INS, site static generat în CI, carduri grafice și date deschise.

## Licență

- **Cod:** [MIT](https://opensource.org/licenses/MIT)
- **Date (`data/parquet/`) și metodologie:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
