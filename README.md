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
  models/         benchmark-uri: random walk, medie istorică, medie sezonieră, AR(1)
  backtest/       origine mobilă pe vintage-uri; RMSE relativ, Diebold-Mariano, acoperirea intervalelor
  cli.py          `semnal ingest`, `semnal status`
calendar/         calendarul de măsuri administrative (TVA, accize, energie), completat manual
data/parquet/     exportul public al datelor (versionat în git)
site/             placeholder pentru site (luna 5)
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
```

Baza DuckDB locală (`data/semnal.duckdb`) nu intră în git. Sursa comună e exportul Parquet din
`data/parquet/`, din care workflow-ul săptămânal reconstruiește baza înainte de fiecare rulare.

## Surse (luna 1)

| Sursă | Ingestor | Stare |
| --- | --- | --- |
| INS – comunicate (IPC, PIB semnal) | `ins_press` | TODO: URL-urile și structura XLS |
| INS – TEMPO Online | `ins_tempo` | TODO: codurile matricelor |
| BNR – curs de referință | `bnr` | parser scris; TODO: verificat URL-ul și formatul pe un fișier real |
| Eurostat – IAPC România | `eurostat` | parser JSON-stat scris; TODO: verificat codurile de dataset |
| CE – ESI și încrederea consumatorilor | `ec_esi` | TODO: fișierul și coloanele pentru România |

Regulă: nicio serie nu primește `verified=True` până nu e verificată de mână la sursă.
Ingestorii neimplementați sunt săriți cu un avertisment, nu opresc rularea.

## Reguli de lucru

- Orice model se compară cu un benchmark simplu; intră în produs doar dacă îl bate în backtest.
- Backtest-urile folosesc doar `as_of(...)`. Orice serie fără date de publicare reale se semnalează ca risc de look-ahead.
- Cod, nume de variabile și comentarii în engleză; documentația pentru utilizatori în română.
- Scopul de lansare: nowcast inflație, nowcast PIB, tabloul de acuratețe, „Ce a mișcat estimarea”, date deschise.

## Roadmap

1. **Datele** – ingestie automată, stocare DuckDB. *Gata când:* o comandă aduce toate seriile la zi.
2. **Vintage-uri și benchmark-uri** – istoricul a ce se știa la fiecare dată, tabel de erori 2010–prezent.
3. **Modelul de inflație** – pe componente, plus calendarul de măsuri.
4. **Modelul de PIB** – bridge, MIDAS, model cu factori, ansamblu.
5. **Live, în privat** – rulare săptămânală, prima versiune de site.
6. **Pregătirea lansării** – site final, pachet Python, metodologie.

## Licență

Nedecisă încă (cod open-source sau doar date și metodologie publice). Până atunci repository-ul e privat.
