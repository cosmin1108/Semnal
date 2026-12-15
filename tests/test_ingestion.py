from datetime import date
from io import BytesIO
from pathlib import Path

import openpyxl
import pytest

from semnal.ingestion import INGESTORS, get_ingestor
from semnal.ingestion.bnr import BnrFxIngestor, parse_bnr_xml
from semnal.ingestion.ec_esi import EcEsiIngestor
from semnal.ingestion.ec_oil import EcOilIngestor, extract_oil_history_url, parse_oil_bulletin_excel
from semnal.ingestion.energy_ro import EnergyRoIngestor, parse_energy_ro_csv
from semnal.ingestion.eurostat import EurostatIngestor, parse_jsonstat
from semnal.ingestion.fao import FaoFoodIngestor, extract_fao_csv_url, parse_fao_csv
from semnal.ingestion.fred import FRED_SERIES, FredCommoditiesIngestor, parse_fred_csv
from semnal.ingestion.ins_press import (
    InsPressReleaseIngestor,
    parse_ins_cpi_excel,
    parse_ins_gdp_excel,
    parse_ins_ip_excel,
    parse_ins_retail_excel,
    parse_tag_page,
)
from semnal.ingestion.ins_tempo import InsTempoIngestor, parse_gov2_rows, parse_ins_wage_html

FIXTURES = Path(__file__).parent / "fixtures"
VERIFIED_SOURCES = {
    "bnr",
    "eurostat",
    "ins_press",
    "ins_tempo",
    "ec_esi",
    "ec_oil",
    "fao",
    "energy_ro",
    "fred",
}


def _xlsx_bytes(sheets: dict[str, list[list[object]]]) -> bytes:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_bnr_parser_reads_multiple_cubes_and_filters_currencies():
    df = parse_bnr_xml((FIXTURES / "bnr_sample.xml").read_text())
    assert set(df["series_id"]) == {"bnr_eur_ron", "bnr_usd_ron"}
    assert len(df) == 4
    eur = df.loc[df["series_id"] == "bnr_eur_ron"]
    assert eur.iloc[0]["value"] == pytest.approx(5.3496)
    assert str(eur.iloc[0]["vintage_date"]) == "2026-12-11"
    assert eur.iloc[1]["value"] == pytest.approx(5.3487)
    assert str(eur.iloc[1]["vintage_date"]) == "2026-12-14"


def test_bnr_parser_applies_multiplier():
    xml = """<?xml version="1.0" encoding="utf-8"?>
    <DataSet xmlns="https://www.bnr.ro/xsd">
      <Body><Cube date="2026-12-14"><Rate currency="EUR" multiplier="10">53.487</Rate></Cube></Body>
    </DataSet>"""
    df = parse_bnr_xml(xml)
    assert df.iloc[0]["value"] == pytest.approx(5.3487)


def test_jsonstat_parser_single_series():
    payload = {
        "id": ["freq", "unit", "coicop18", "geo", "time"],
        "size": [1, 1, 1, 1, 3],
        "updated": "2026-12-01T11:00:00+0100",
        "value": {"0": 6.5, "2": 7.0},
        "dimension": {"time": {"category": {"index": {"2026-09": 0, "2026-10": 1, "2026-11": 2}}}},
    }
    df = parse_jsonstat(payload, "eurostat_hicp_ro_yoy")
    assert len(df) == 2  # missing value for 2026-10 is skipped
    assert str(df["vintage_date"].iloc[0]) == "2026-12-01"
    assert df["value"].tolist() == pytest.approx([6.5, 7.0])


def test_ins_tag_parser_extracts_attachments_and_max_page():
    html = """
    <article>
      <span property="dc:title" content="IPC septembrie 2026"></span>
      <span property="dc:date dc:created" content="2026-10-13T09:00:00+03:00"></span>
      <a href="/cms/sites/default/files/com_presa/anexa_date/ipc09r26.xls">ipc09r26.xls</a>
    </article>
    <article>
      <span property="dc:title" content="Future release"></span>
      <span property="dc:date dc:created" content="2026-12-15T09:00:00+02:00"></span>
    </article>
    <a href="?page=14">last</a>
    """
    items, max_page = parse_tag_page(html, kind="cpi")
    assert max_page == 14
    assert len(items) == 1
    assert items[0].release_date == date(2026, 10, 13)
    assert items[0].attachment_url == "https://insse.ro/cms/sites/default/files/com_presa/anexa_date/ipc09r26.xls"


def test_ins_cpi_parser_handles_quarterly_tabel1_and_anexa():
    # Quarter-end releases (Mar/Jun/Sep/Dec) add a spacer row and quarterly inflation column.
    content = _xlsx_bytes(
        {
            "Tabelul 1": [
                ["Indicele preţurilor de consum"],
                [],
                [],
                [None, "2026-09-01", None, None, "Rata medie", None, "Rata trimestriala"],
                [None, "faţă de:", None, None, "perioada", None, "Trim III 2026"],
                [None, None, None, None, None, None, "faţă de"],
                [None, "2026-08-01", "2025-12-01", "2025-09-01", "2026", "2025", "Trim III 2025"],
                ["Mărfuri alimentare", 100.17, 101.87, 103.00, 0.2, 0.7, 3.5],
                ["Mărfuri nealimentare", 101.19, 106.10, 107.06, 0.7, 1.0, 7.1],
                ["Servicii", 100.71, 109.22, 111.12, 1.0, 1.0, 12.0],
                ["TOTAL", 100.77, 105.41, 106.61, 0.6, 0.9, 7.0],
            ],
            "Anexa": [
                ["INDICELE PREŢURILOR DE CONSUM ÎN LUNA SEPTEMBRIE 2026"],
                [],
                [],
                ["Coeficient de ponderare", "Denumirea mărfurilor/serviciilor", "2026-09-01"],
                [None, None, "fata de:"],
                [None, None, "2026-08-01", "2025-12-01", "2025-09-01"],
                [10000, "TOTAL", 100.77, 105.41, 106.61],
                [3249, "TOTAL MĂRFURI ALIMENTARE", 100.17, 101.87, 103.00],
                [4686, "TOTAL MĂRFURI NEALIMENTARE", 101.19, 106.10, 107.06],
                [838, "Combustibili", 99.50, 110.00, 112.50],
                [651, "Energie electrică, gaze şi încălzire centrală", 100.40, 104.00, 105.20],
                [2065, "TOTAL SERVICII", 100.71, 109.22, 111.12],
            ],
        }
    )
    df = parse_ins_cpi_excel(content, vintage_date=date(2026, 10, 13))
    vals = dict(zip(df["series_id"], df["value"], strict=True))
    assert all(p == date(2026, 9, 1) for p in df["period"])
    assert all(v == date(2026, 10, 13) for v in df["vintage_date"])
    assert vals["ins_cpi_mom"] == pytest.approx(0.77)
    assert vals["ins_cpi_yoy"] == pytest.approx(6.61)
    assert vals["ins_cpi_food_weight"] == pytest.approx(32.49)
    assert vals["ins_cpi_fuels_mom"] == pytest.approx(-0.50)
    assert vals["ins_cpi_energy_yoy"] == pytest.approx(5.20)


def test_ins_gdp_parser_reads_tabel1_and_grafic1():
    content = _xlsx_bytes(
        {
            "Tabel 1": [
                ["Tabel 1: Evoluţia PIB"],
                [None, None, "Trim. I", "Trim. II", "Trim. III", "Trim. IV", "An"],
                ["- în % faţă de perioada corespunzătoare din anul precedent -"],
                ["Serie brută", 2026, 98.80, 99.82, 100.27, "-", "-"],
                [
                    "Serie brută prin metoda volumelor înlănțuite",
                    2026,
                    98.05,
                    98.06,
                    100.61,
                    "-",
                    "-",
                ],
                ["Serie ajustată sezonier", 2026, 98.60, 98.18, 100.45, "-", "-"],
                ["- în % faţă de trimestrul precedent -"],
                ["Serie ajustată sezonier", 2026, 99.81, 100.19, 102.03, "-", "-"],
            ],
            "Grafic 1": [
                ["Grafic 1"],
                ["Perioada", "PIB", None],
                [None, "% faţă de trimestrul precedent", "% faţă de trimestrul corespunzător"],
                ["2010T1", 94.58, 99.09],
                ["2026T3", 102.03, 100.45],
            ],
        }
    )
    df = parse_ins_gdp_excel(content, vintage_date=date(2026, 12, 7))
    lookup = {(r.series_id, r.period): r.value for r in df.itertuples()}
    assert lookup[("ins_gdp_qoq_sa", date(2026, 7, 1))] == pytest.approx(2.03)
    assert lookup[("ins_gdp_yoy_sa", date(2026, 7, 1))] == pytest.approx(0.45)
    # Must take Serie bruta (100.27 -> 0.27), not chain-linked (100.61).
    assert lookup[("ins_gdp_yoy", date(2026, 7, 1))] == pytest.approx(0.27)
    assert lookup[("ins_gdp_qoq_sa", date(2010, 1, 1))] == pytest.approx(-5.42)


def test_ec_oil_extract_url_and_parse_excel():
    path = "/document/download/abc_en?filename=Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx"
    html = f'<a href="{path}">x</a>'
    assert extract_oil_history_url(html) == f"https://energy.ec.europa.eu{path}"
    content = _xlsx_bytes(
        {
            "Prices with taxes": [
                [
                    "Title",
                    "RO_exchange_rate",
                    "RO_price_with_tax_euro95",
                    "RO_price_with_tax_diesel",
                ],
                ["Desc", None, "Euro-super 95", "Diesel"],
                ["Date", None, "1000 l", "1000 l"],
                [date(2026, 12, 7), 0.2, 1700.0, 1900.0],
            ],
            "Prices wo taxes": [
                ["Title", "RO_exchange_rate", "RO_price_wo_tax_euro95", "RO_price_wo_tax_diesel"],
                ["Desc", None, "Euro-super 95", "Diesel"],
                ["Date", None, "1000 l", "1000 l"],
                [date(2026, 12, 7), 0.2, 900.0, 1000.0],
            ],
        }
    )
    df = parse_oil_bulletin_excel(content)
    vals = dict(zip(df["series_id"], df["value"], strict=True))
    assert vals["ec_oil_ro_euro95_ron"] == pytest.approx(8.5)
    assert vals["ec_oil_ro_diesel_ron"] == pytest.approx(9.5)
    assert vals["ec_oil_ro_euro95_notax_ron"] == pytest.approx(4.5)
    assert vals["ec_oil_ro_diesel_notax_ron"] == pytest.approx(5.0)
    assert all(v == date(2026, 12, 10) for v in df["vintage_date"])


def test_ins_wage_html_and_gov2_parsers():
    html = """
    <table>
      <tr><td>2004</td><td>5.771.049</td><td>5.477.573</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
      <tr><td>2005*)</td><td>723</td><td>674</td><td>708</td><td>743</td><td>720</td><td>722</td><td>730</td><td>734</td><td>736</td><td>742</td><td>774</td><td>848</td></tr>
      <tr><td>2026</td><td>5518</td><td>5557</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
    </table>
    """
    wdf = parse_ins_wage_html(html, vintage_date=date(2026, 12, 14))
    assert len(wdf) == 14
    assert wdf.iloc[0]["period"] == date(2005, 1, 1)
    assert wdf.iloc[0]["value"] == pytest.approx(723.0)
    assert wdf.iloc[-1]["period"] == date(2026, 2, 1)
    assert wdf.iloc[-1]["value"] == pytest.approx(5557.0)

    gov2 = parse_gov2_rows(
        {
            "columns": ["ECON_ACTIVITY", "TIME_PERIOD", "UNIT_MEASURE", "VALUE"],
            "rows": [["TOTAL ECONOMIE", "2026-09", "Mii persoane", 5091.8]],
        },
        series_id="ins_employees",
        vintage_date=date(2026, 11, 12),
    )
    assert len(gov2) == 1
    assert gov2.iloc[0]["period"] == date(2026, 9, 1)
    assert gov2.iloc[0]["value"] == pytest.approx(5091.8)


def test_fao_csv_and_url_parser():
    html = '<a href="/fileadmin/user_upload/food_price_indices_data.csv?v=1">CSV</a>'
    assert extract_fao_csv_url(html) == (
        "https://www.fao.org/fileadmin/user_upload/food_price_indices_data.csv?v=1"
    )
    csv_text = "\n".join(
        [
            "FAO Food Price Index",
            "Date,Food Price Index,Meat,Dairy,Cereals,Oils,Sugar,",
            "2024-01,118.0,110.2,118.7,120.1,122.5,135.3,",
            "2026-11,127.4,119.8,139.0,111.4,164.1,126.4,",
        ]
    )
    df = parse_fao_csv(csv_text, last_modified=date(2026, 12, 4))
    assert len(df) == 12
    hist = df[(df["period"] == date(2024, 1, 1)) & (df["series_id"] == "fao_food_price_index")]
    assert hist.iloc[0]["value"] == pytest.approx(118.0)
    assert hist.iloc[0]["vintage_date"] == date(2024, 2, 7)
    recent = df[(df["period"] == date(2026, 11, 1)) & (df["series_id"] == "fao_sugar_index")]
    assert recent.iloc[0]["vintage_date"] == date(2026, 12, 4)


def test_energy_ro_csv_parser():
    csv_text = "\n".join(
        [
            "ts,consum,productie,sold",
            "2026-12-10,7215.5,6810.0,405.5",
            "2026-12-11,7100.0,7300.0,-200.0",
        ]
    )
    df = parse_energy_ro_csv(csv_text)
    assert len(df) == 6
    assert set(df["series_id"]) == {
        "ro_grid_consumption_mw",
        "ro_grid_production_mw",
        "ro_grid_net_import_mw",
    }
    row = df[(df["period"] == date(2026, 12, 11)) & (df["series_id"] == "ro_grid_net_import_mw")]
    assert row.iloc[0]["value"] == pytest.approx(-200.0)
    assert row.iloc[0]["vintage_date"] == date(2026, 12, 11)


def test_ins_retail_and_ip_excel_parsers():
    retail_wb = _xlsx_bytes(
        {
            "LP": [
                ["Indici ajustati sezonier", None, None, None],
                ["Simbol", "Denumire", "Dec", "Ian"],
                ["G47", "Total retail", 100.6, 98.5],
            ]
        }
    )
    rdf = parse_ins_retail_excel(retail_wb, date(2026, 3, 4), "com_amanunt_01r26.xls")
    assert len(rdf) == 2
    assert rdf.iloc[0]["series_id"] == "ins_retail_mom_sa"
    assert rdf.iloc[0]["period"] == date(2025, 12, 1)
    assert rdf.iloc[0]["value"] == pytest.approx(0.6)
    assert rdf.iloc[1]["period"] == date(2026, 1, 1)
    assert rdf.iloc[1]["value"] == pytest.approx(-1.5)

    ip_wb = _xlsx_bytes(
        {
            "tabel_serie ajustata sezonier": [
                ["Activitati", "Octombrie 2026", "Octombrie 2025"],
                ["INDUSTRIE - TOTAL", 99.8, 93.4],
            ]
        }
    )
    idf = parse_ins_ip_excel(ip_wb, date(2026, 12, 15), "ipi10r26.xls")
    assert len(idf) == 1
    assert idf.iloc[0]["series_id"] == "ins_ip_mom_sa"
    assert idf.iloc[0]["period"] == date(2026, 10, 1)
    assert idf.iloc[0]["value"] == pytest.approx(-0.2)


def test_fred_csv_parser():
    brent_spec, ttf_spec = FRED_SERIES
    brent_csv = "\n".join(
        [
            "observation_date,DCOILBRENTEU",
            "2026-12-03,72.45",
            "2026-12-04,.",
            "2026-12-05,71.90",
        ]
    )
    bdf = parse_fred_csv(brent_csv, brent_spec, cap_date=date(2026, 12, 8))
    assert len(bdf) == 2
    assert bdf.iloc[0]["series_id"] == "fred_brent_usd"
    assert bdf.iloc[0]["period"] == date(2026, 12, 3)
    assert bdf.iloc[0]["vintage_date"] == date(2026, 12, 7)
    assert bdf.iloc[1]["vintage_date"] == date(2026, 12, 8)

    ttf_csv = "\n".join(
        [
            "DATE,PNGASEUUSDM",
            "2026-10-01,12.85",
            "2026-11-01,.",
        ]
    )
    tdf = parse_fred_csv(ttf_csv, ttf_spec, cap_date=date(2026, 12, 14))
    assert len(tdf) == 1
    assert tdf.iloc[0]["series_id"] == "fred_ttf_gas_usd"
    assert tdf.iloc[0]["vintage_date"] == date(2026, 11, 8)


def test_month_one_sources_are_registered():
    assert {
        "ins_press",
        "ins_tempo",
        "bnr",
        "eurostat",
        "ec_esi",
        "ec_oil",
        "fao",
        "energy_ro",
        "fred",
    } <= set(INGESTORS)


def test_verification_flags_match_reviewed_sources():
    for source in INGESTORS:
        for spec in get_ingestor(source).series:
            if source in VERIFIED_SOURCES:
                assert spec.verified is True, f"{spec.series_id} should be verified"
                assert spec.source_code, f"{spec.series_id} missing source_code"
            else:
                assert spec.verified is False, f"{spec.series_id} marked verified without review"


@pytest.mark.network
def test_live_verified_ingestors():
    bnr_df = BnrFxIngestor().run()
    assert not bnr_df.empty
    assert set(bnr_df["series_id"]) == {"bnr_eur_ron", "bnr_usd_ron"}

    eurostat_df = EurostatIngestor().run()
    assert not eurostat_df.empty
    assert {
        "eurostat_hicp_ro_yoy",
        "eurostat_hicp_ro_energy_yoy",
        "eurostat_gdp_ea_qoq_sa",
        "eurostat_ip_ea_mom_sa",
        "ro_rate_3m",
        "ro_rate_6m",
        "ro_yield_10y",
        "ro_electricity_aim_gwh",
        "ro_motor_trade_sa",
    } <= set(eurostat_df["series_id"])

    ins_df = InsPressReleaseIngestor().run()
    assert not ins_df.empty
    assert {"ins_cpi_yoy", "ins_cpi_mom", "ins_gdp_qoq_sa", "ins_gdp_yoy_sa"} <= set(
        ins_df["series_id"]
    )

    esi_df = EcEsiIngestor().run()
    assert not esi_df.empty
    assert {"ec_esi_ro", "ec_consumer_confidence_ro", "ec_esi_ea"} <= set(esi_df["series_id"])

    oil_df = EcOilIngestor().run()
    assert not oil_df.empty
    assert {"ec_oil_ro_euro95_ron", "ec_oil_ro_diesel_ron"} <= set(oil_df["series_id"])

    tempo_df = InsTempoIngestor().run()
    assert not tempo_df.empty
    assert {
        "ins_industrial_production",
        "ins_retail_trade",
        "ins_construction",
        "ins_net_wage",
        "ins_unemployment_rate",
    } <= set(tempo_df["series_id"])

    fao_df = FaoFoodIngestor().run()
    assert not fao_df.empty
    assert {"fao_food_price_index", "fao_cereals_index", "fao_oils_index"} <= set(
        fao_df["series_id"]
    )

    energy_df = EnergyRoIngestor().run()
    assert not energy_df.empty
    assert {
        "ro_grid_consumption_mw",
        "ro_grid_production_mw",
        "ro_grid_net_import_mw",
    } == set(energy_df["series_id"])

    fred_df = FredCommoditiesIngestor().run()
    assert not fred_df.empty
    assert {"fred_brent_usd", "fred_ttf_gas_usd"} == set(fred_df["series_id"])
