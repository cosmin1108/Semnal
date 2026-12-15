"""INS press releases: CPI (headline, components, weights) and GDP (flash + provisional).

Verified against insse.ro on 2026-12-14.
Press release archives live under three Drupal tag pages that expose each release's
exact publication timestamp (`dc:date`) alongside its Excel attachment (`.xls`/`.xlsx`):
  - CPI: /cms/ro/tags/comunicat-indicele-preturilor-de-consum
  - GDP flash ("semnal"): /cms/ro/tags/comunicat-evolutia-pib
  - GDP provisional 1 & 2: /cms/ro/tags/comunicat-pib-trimestrial

Note on TLS: insse.ro omits the Sectigo R36 intermediate certificate in its TLS
handshake; `make_ins_client` loads it alongside `certifi` root CAs so full TLS
verification remains enabled.
"""

from __future__ import annotations

import logging
import re
import ssl
import unicodedata
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path

import certifi
import httpx
import pandas as pd

from semnal.config import HTTP_TIMEOUT_SECONDS, USER_AGENT
from semnal.ingestion.base import Ingestor, SeriesSpec

log = logging.getLogger("semnal")

INS_CERT_PATH = Path(__file__).with_name("certs") / "sectigo_r36.pem"

CPI_TAG_URL = "https://insse.ro/cms/ro/tags/comunicat-indicele-preturilor-de-consum"
GDP_FLASH_TAG_URL = "https://insse.ro/cms/ro/tags/comunicat-evolutia-pib"
GDP_PROV_TAG_URL = "https://insse.ro/cms/ro/tags/comunicat-pib-trimestrial"
RETAIL_TAG_URL = "https://insse.ro/cms/ro/tags/comunicat-comert-cu-amanuntul"
IP_TAG_URL = "https://insse.ro/cms/ro/tags/comunicat-indicii-productiei-industriale"

_RO_MONTHS = {
    "ianuarie": 1,
    "februarie": 2,
    "martie": 3,
    "aprilie": 4,
    "mai": 5,
    "iunie": 6,
    "iulie": 7,
    "august": 8,
    "septembrie": 9,
    "octombrie": 10,
    "noiembrie": 11,
    "decembrie": 12,
}

_CPI_TABEL1_LABELS = {
    "marfuri alimentare": ("ins_cpi_food_mom", "ins_cpi_food_yoy"),
    "marfuri nealimentare": ("ins_cpi_nonfood_mom", "ins_cpi_nonfood_yoy"),
    "servicii": ("ins_cpi_services_mom", "ins_cpi_services_yoy"),
    "total": ("ins_cpi_mom", "ins_cpi_yoy"),
}

_CPI_ANEXA_LABELS = {
    "total marfuri alimentare": ("ins_cpi_food_weight", None, None),
    "total marfuri nealimentare": ("ins_cpi_nonfood_weight", None, None),
    "total servicii": ("ins_cpi_services_weight", None, None),
    "combustibili": ("ins_cpi_fuels_weight", "ins_cpi_fuels_mom", "ins_cpi_fuels_yoy"),
    "energie electrica, gaze si incalzire centrala": (
        "ins_cpi_energy_weight",
        "ins_cpi_energy_mom",
        "ins_cpi_energy_yoy",
    ),
}

_OBS_COLUMNS = ["series_id", "period", "value", "vintage_date"]


@dataclass(frozen=True)
class PressReleaseItem:
    kind: str  # "cpi" or "gdp"
    title: str
    release_date: date
    attachment_url: str


def make_ins_client() -> httpx.Client:
    """Create an httpx.Client that verifies insse.ro up to certifi roots."""
    ctx = ssl.create_default_context(cafile=certifi.where())
    if INS_CERT_PATH.exists():
        ctx.load_verify_locations(cafile=str(INS_CERT_PATH))
    return httpx.Client(
        timeout=HTTP_TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        verify=ctx,
    )


class InsPressReleaseIngestor(Ingestor):
    source = "ins_press"
    vintage_note = "Vintage = exact press release publication date (`dc:date`) on insse.ro."
    series = (
        SeriesSpec("ins_cpi_yoy", "CPI, annual rate (INS)", "M", "%", "ipc/total/yoy", True),
        SeriesSpec("ins_cpi_mom", "CPI, monthly rate (INS)", "M", "%", "ipc/total/mom", True),
        SeriesSpec(
            "ins_cpi_food_yoy", "CPI food, annual rate (INS)", "M", "%", "ipc/food/yoy", True
        ),
        SeriesSpec(
            "ins_cpi_food_mom", "CPI food, monthly rate (INS)", "M", "%", "ipc/food/mom", True
        ),
        SeriesSpec(
            "ins_cpi_food_weight",
            "CPI food basket weight (INS)",
            "M",
            "%",
            "ipc/food/weight",
            True,
        ),
        SeriesSpec(
            "ins_cpi_nonfood_yoy",
            "CPI non-food goods, annual rate (INS)",
            "M",
            "%",
            "ipc/nonfood/yoy",
            True,
        ),
        SeriesSpec(
            "ins_cpi_nonfood_mom",
            "CPI non-food goods, monthly rate (INS)",
            "M",
            "%",
            "ipc/nonfood/mom",
            True,
        ),
        SeriesSpec(
            "ins_cpi_nonfood_weight",
            "CPI non-food goods basket weight (INS)",
            "M",
            "%",
            "ipc/nonfood/weight",
            True,
        ),
        SeriesSpec(
            "ins_cpi_services_yoy",
            "CPI services, annual rate (INS)",
            "M",
            "%",
            "ipc/services/yoy",
            True,
        ),
        SeriesSpec(
            "ins_cpi_services_mom",
            "CPI services, monthly rate (INS)",
            "M",
            "%",
            "ipc/services/mom",
            True,
        ),
        SeriesSpec(
            "ins_cpi_services_weight",
            "CPI services basket weight (INS)",
            "M",
            "%",
            "ipc/services/weight",
            True,
        ),
        SeriesSpec(
            "ins_cpi_fuels_yoy", "CPI fuels, annual rate (INS)", "M", "%", "ipc/fuels/yoy", True
        ),
        SeriesSpec(
            "ins_cpi_fuels_mom", "CPI fuels, monthly rate (INS)", "M", "%", "ipc/fuels/mom", True
        ),
        SeriesSpec(
            "ins_cpi_fuels_weight",
            "CPI fuels basket weight (INS)",
            "M",
            "%",
            "ipc/fuels/weight",
            True,
        ),
        SeriesSpec(
            "ins_cpi_energy_yoy",
            "CPI electricity, gas and district heating, annual rate (INS)",
            "M",
            "%",
            "ipc/energy/yoy",
            True,
        ),
        SeriesSpec(
            "ins_cpi_energy_mom",
            "CPI electricity, gas and district heating, monthly rate (INS)",
            "M",
            "%",
            "ipc/energy/mom",
            True,
        ),
        SeriesSpec(
            "ins_cpi_energy_weight",
            "CPI electricity, gas and district heating basket weight (INS)",
            "M",
            "%",
            "ipc/energy/weight",
            True,
        ),
        SeriesSpec(
            "ins_gdp_qoq_sa",
            "GDP, q/q growth, seasonally adjusted (INS)",
            "Q",
            "%",
            "pib/qoq_sa",
            True,
        ),
        SeriesSpec(
            "ins_gdp_yoy_sa",
            "GDP, y/y growth, seasonally adjusted (INS)",
            "Q",
            "%",
            "pib/yoy_sa",
            True,
        ),
        SeriesSpec(
            "ins_gdp_yoy", "GDP, y/y growth, unadjusted (INS)", "Q", "%", "pib/yoy", True
        ),
        SeriesSpec(
            "ins_retail_mom_sa",
            "Retail trade volume, m/m SA (INS press vintage)",
            "M",
            "%",
            "retail/mom_sa",
            True,
        ),
        SeriesSpec(
            "ins_ip_mom_sa",
            "Industrial production, m/m SA (INS press vintage)",
            "M",
            "%",
            "ip/mom_sa",
            True,
        ),
    )

    def run(self, client: httpx.Client | None = None) -> pd.DataFrame:
        own_client = client is None
        client = client or make_ins_client()
        try:
            df = self.fetch(client)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df

    def run_history(self, client: httpx.Client | None = None) -> pd.DataFrame:
        own_client = client is None
        client = client or make_ins_client()
        try:
            df = self.fetch_history(client)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df

    def fetch(self, client: httpx.Client, recent_per_tag: int = 3) -> pd.DataFrame:
        items: list[PressReleaseItem] = []
        for kind, url in (
            ("cpi", CPI_TAG_URL),
            ("gdp", GDP_FLASH_TAG_URL),
            ("gdp", GDP_PROV_TAG_URL),
            ("retail", RETAIL_TAG_URL),
            ("ip", IP_TAG_URL),
        ):
            resp = client.get(url)
            resp.raise_for_status()
            page_items, _ = parse_tag_page(resp.text, kind=kind)
            items.extend(page_items[:recent_per_tag])
        return self._download_and_parse(client, items)

    def fetch_history(self, client: httpx.Client) -> pd.DataFrame:
        items: list[PressReleaseItem] = []
        for kind, url in (
            ("cpi", CPI_TAG_URL),
            ("gdp", GDP_FLASH_TAG_URL),
            ("gdp", GDP_PROV_TAG_URL),
            ("retail", RETAIL_TAG_URL),
            ("ip", IP_TAG_URL),
        ):
            resp = client.get(url)
            resp.raise_for_status()
            page_items, max_page = parse_tag_page(resp.text, kind=kind)
            items.extend(page_items)
            for page in range(1, max_page + 1):
                r_page = client.get(url, params={"page": page})
                r_page.raise_for_status()
                more_items, _ = parse_tag_page(r_page.text, kind=kind)
                items.extend(more_items)
        return self._download_and_parse(client, items)

    def _download_and_parse(
        self, client: httpx.Client, items: list[PressReleaseItem]
    ) -> pd.DataFrame:
        today = date.today()
        # Deduplicate by attachment URL, keeping the earliest publication date if duplicated.
        by_url: dict[str, PressReleaseItem] = {}
        for item in sorted(items, key=lambda x: x.release_date):
            if item.release_date > today:
                continue
            by_url.setdefault(item.attachment_url, item)

        ordered = sorted(by_url.values(), key=lambda x: x.release_date)
        frames: list[pd.DataFrame] = []
        for item in ordered:
            resp = client.get(item.attachment_url)
            if resp.status_code == 404:
                log.warning("ins_press: 404 for %s (%s)", item.attachment_url, item.release_date)
                continue
            resp.raise_for_status()
            if item.kind == "cpi":
                df = parse_ins_cpi_excel(
                    resp.content, vintage_date=item.release_date, filename=item.attachment_url
                )
            elif item.kind == "retail":
                df = parse_ins_retail_excel(
                    resp.content, vintage_date=item.release_date, filename=item.attachment_url
                )
            elif item.kind == "ip":
                df = parse_ins_ip_excel(
                    resp.content, vintage_date=item.release_date, filename=item.attachment_url
                )
            else:
                df = parse_ins_gdp_excel(resp.content, vintage_date=item.release_date)
            if not df.empty:
                frames.append(df)

        if not frames:
            return pd.DataFrame(columns=_OBS_COLUMNS)
        return pd.concat(frames, ignore_index=True)


def parse_tag_page(html: str, kind: str) -> tuple[list[PressReleaseItem], int]:
    """Extract press release items with Excel attachments and max pagination index."""
    pages = [int(p) for p in re.findall(r"page=(\d+)", html)]
    max_page = max(pages) if pages else 0
    items: list[PressReleaseItem] = []

    for article in re.findall(r"<article\b.*?</article>", html, re.S):
        title_m = re.search(r'dc:title"\s+content="([^"]+)"', article)
        date_m = re.search(r'dc:date[^"]*"\s+content="([^"]+)"', article)
        urls = [u.strip() for u in re.findall(r'href="([^"]+\.xlsx?)"', article, re.I)]
        urls = [u for u in urls if "coeficienti_ponderare" not in u.lower()]
        if not (date_m and urls):
            continue
        release_date = pd.Timestamp(date_m.group(1)).date()
        pref = next((u for u in urls if "anexa_date" in u.lower()), urls[0])
        url = f"https://insse.ro{pref}" if pref.startswith("/") else pref
        items.append(
            PressReleaseItem(
                kind=kind,
                title=title_m.group(1).strip() if title_m else "",
                release_date=release_date,
                attachment_url=url,
            )
        )
    return items, max_page


def parse_ins_cpi_excel(
    content: bytes, vintage_date: date, filename: str = ""
) -> pd.DataFrame:
    """Parse an INS monthly CPI press release Excel file (.xls or .xlsx)."""
    xl = _open_excel(content)
    sheets = {_norm(name): name for name in xl.sheet_names}

    t1_name = next((sheets[k] for k in ("tabelul 1", "tabel 1", "tabel1") if k in sheets), None)
    anexa_name = sheets.get("anexa")
    if not t1_name and not anexa_name:
        return pd.DataFrame(columns=_OBS_COLUMNS)

    t1 = pd.read_excel(xl, sheet_name=t1_name, header=None) if t1_name else pd.DataFrame()
    anexa = pd.read_excel(xl, sheet_name=anexa_name, header=None) if anexa_name else pd.DataFrame()

    period = _infer_cpi_period(t1, anexa, filename)
    rows: list[dict] = []

    if not t1.empty:
        rows.extend(_parse_cpi_tabel1(t1, period, vintage_date))
    if not anexa.empty:
        rows.extend(_parse_cpi_anexa(anexa, period, vintage_date))

    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)


def _parse_cpi_tabel1(t1: pd.DataFrame, period: date, vintage_date: date) -> list[dict]:
    first_data_row = None
    for idx, row in t1.iterrows():
        if _norm(row.iloc[0]) in _CPI_TABEL1_LABELS:
            first_data_row = idx
            break
    if first_data_row is None or first_data_row == 0:
        return []

    hdr = t1.iloc[first_data_row - 1]
    comp_cols: list[int] = []
    for c in range(1, len(hdr)):
        if _is_bare_year(hdr.iloc[c]):
            break
        if pd.notna(hdr.iloc[c]):
            comp_cols.append(c)
    if len(comp_cols) < 2:
        return []
    mom_col, yoy_col = comp_cols[0], comp_cols[-1]

    rows: list[dict] = []
    for idx in range(first_data_row, len(t1)):
        label = _norm(t1.iloc[idx, 0])
        if label not in _CPI_TABEL1_LABELS:
            continue
        mom_id, yoy_id = _CPI_TABEL1_LABELS[label]
        mom_val = _to_float(t1.iloc[idx, mom_col])
        yoy_val = _to_float(t1.iloc[idx, yoy_col])
        if mom_val is not None:
            rows.append(_obs(mom_id, period, mom_val - 100.0, vintage_date))
        if yoy_val is not None:
            rows.append(_obs(yoy_id, period, yoy_val - 100.0, vintage_date))
    return rows


def _parse_cpi_anexa(anexa: pd.DataFrame, period: date, vintage_date: date) -> list[dict]:
    hdr_row = None
    weight_col = 0
    label_col = 1
    for idx, row in anexa.iterrows():
        normed = [_norm(v) for v in row]
        if any("coeficient" in cell for cell in normed) and any(
            "denumire" in cell for cell in normed
        ):
            hdr_row = idx
            weight_col = next(i for i, c in enumerate(normed) if "coeficient" in c)
            label_col = next(i for i, c in enumerate(normed) if "denumire" in c)
            break
    if hdr_row is None:
        return []

    # Locate the TOTAL row right below the header to determine which value columns exist.
    val_cols: list[int] = []
    for idx in range(hdr_row + 1, min(hdr_row + 10, len(anexa))):
        if _norm(anexa.iloc[idx, label_col]) == "total":
            val_cols = [
                c
                for c in range(label_col + 1, anexa.shape[1])
                if _to_float(anexa.iloc[idx, c]) is not None
            ]
            break
    if not val_cols:
        return []

    mom_col = val_cols[0]
    yoy_col = val_cols[-1] if len(val_cols) >= 2 else None

    rows: list[dict] = []
    for idx in range(hdr_row + 1, len(anexa)):
        label = _norm(anexa.iloc[idx, label_col])
        if label not in _CPI_ANEXA_LABELS:
            continue
        w_id, mom_id, yoy_id = _CPI_ANEXA_LABELS[label]
        w_val = _to_float(anexa.iloc[idx, weight_col])
        if w_id and w_val is not None:
            rows.append(_obs(w_id, period, w_val / 100.0, vintage_date))
        if mom_id:
            mom_val = _to_float(anexa.iloc[idx, mom_col])
            if mom_val is not None:
                rows.append(_obs(mom_id, period, mom_val - 100.0, vintage_date))
        if yoy_id and yoy_col is not None:
            yoy_val = _to_float(anexa.iloc[idx, yoy_col])
            if yoy_val is not None:
                rows.append(_obs(yoy_id, period, yoy_val - 100.0, vintage_date))
    return rows


def parse_ins_gdp_excel(content: bytes, vintage_date: date) -> pd.DataFrame:
    """Parse an INS quarterly GDP release Excel file (.xls or .xlsx)."""
    xl = _open_excel(content)
    sheets = {_norm(name): name for name in xl.sheet_names}

    rows: list[dict] = []
    # Older history (2010+) from Grafic 1 when it carries both q/q SA and y/y SA.
    if "grafic 1" in sheets:
        g1 = pd.read_excel(xl, sheet_name=sheets["grafic 1"], header=None)
        rows.extend(_parse_gdp_grafic1(g1, vintage_date))

    # Tabel 1 is authoritative for the latest 3 years (raw y/y, SA y/y, SA q/q) across 2015-2026.
    if "tabel 1" in sheets:
        t1 = pd.read_excel(xl, sheet_name=sheets["tabel 1"], header=None)
        rows.extend(_parse_gdp_tabel1(t1, vintage_date))

    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    df = pd.DataFrame(rows, columns=_OBS_COLUMNS)
    return df.drop_duplicates(["series_id", "period", "vintage_date"], keep="last").reset_index(
        drop=True
    )


def _parse_gdp_tabel1(t1: pd.DataFrame, vintage_date: date) -> list[dict]:
    q_cols: dict[int, int] = {}
    hdr_row = None
    for idx, row in t1.iterrows():
        found: dict[int, int] = {}
        for col_idx, val in enumerate(row):
            txt = _norm(val)
            if txt == "trim. i":
                found[1] = col_idx
            elif txt == "trim. ii":
                found[2] = col_idx
            elif txt == "trim. iii":
                found[3] = col_idx
            elif txt == "trim. iv":
                found[4] = col_idx
        if len(found) == 4:
            q_cols = found
            hdr_row = idx
            break
    if hdr_row is None:
        return []

    first_q_col = min(q_cols.values())
    section = "yoy"
    kind = ""
    rows: list[dict] = []

    series_map = {
        ("qoq", "sa"): "ins_gdp_qoq_sa",
        ("yoy", "sa"): "ins_gdp_yoy_sa",
        ("yoy", "raw"): "ins_gdp_yoy",
    }

    for idx in range(hdr_row + 1, len(t1)):
        row = t1.iloc[idx]
        left_text = " ".join(
            _norm(row.iloc[c]) for c in range(first_q_col) if pd.notna(row.iloc[c])
        )
        if "trimestrul precedent" in left_text:
            section = "qoq"
            kind = ""
        elif "perioada corespunzatoare" in left_text or "anul precedent" in left_text:
            section = "yoy"
            kind = ""
        if "volumelor inlantuite" in left_text:
            kind = "chain_raw"
        elif "serie bruta" in left_text:
            kind = "raw"
        elif "ajustata sezonier" in left_text:
            kind = "sa"

        series_id = series_map.get((section, kind))
        if not series_id:
            continue

        year = _find_year_before(row, first_q_col)
        if year is None:
            continue

        for q, col_idx in q_cols.items():
            val = _to_float(row.iloc[col_idx])
            if val is not None:
                period = date(year, (q - 1) * 3 + 1, 1)
                rows.append(_obs(series_id, period, val - 100.0, vintage_date))
    return rows


def _parse_gdp_grafic1(g1: pd.DataFrame, vintage_date: date) -> list[dict]:
    qoq_col = None
    yoy_col = None
    start_row = None
    for idx in range(min(8, len(g1))):
        for col_idx, val in enumerate(g1.iloc[idx]):
            txt = _norm(val)
            if "trimestrul precedent" in txt:
                qoq_col = col_idx
                start_row = idx + 1
            elif "trimestrul corespunzator" in txt:
                yoy_col = col_idx
                start_row = idx + 1
    if start_row is None or qoq_col is None:
        return []

    rows: list[dict] = []
    for idx in range(start_row, len(g1)):
        p_raw = str(g1.iloc[idx, 0]).strip()
        m = re.fullmatch(r"(\d{4})[TQ]([1-4])", p_raw, re.I)
        if not m:
            continue
        period = date(int(m.group(1)), (int(m.group(2)) - 1) * 3 + 1, 1)
        qoq_val = _to_float(g1.iloc[idx, qoq_col])
        if qoq_val is not None:
            rows.append(_obs("ins_gdp_qoq_sa", period, qoq_val - 100.0, vintage_date))
        if yoy_col is not None:
            yoy_val = _to_float(g1.iloc[idx, yoy_col])
            if yoy_val is not None:
                rows.append(_obs("ins_gdp_yoy_sa", period, yoy_val - 100.0, vintage_date))
    return rows


def _open_excel(content: bytes) -> pd.ExcelFile:
    engine = "openpyxl" if content[:2] == b"PK" else "xlrd"
    return pd.ExcelFile(BytesIO(content), engine=engine)


def _infer_cpi_period(t1: pd.DataFrame, anexa: pd.DataFrame, filename: str) -> date:
    if not anexa.empty:
        for idx in range(min(4, len(anexa))):
            txt = _norm(anexa.iloc[idx, 0])
            for month_name, month_num in _RO_MONTHS.items():
                m = re.search(rf"\b{month_name}\s+(20\d{{2}})\b", txt)
                if m:
                    return date(int(m.group(1)), month_num, 1)

    if not t1.empty:
        for idx in range(min(6, len(t1))):
            for val in t1.iloc[idx]:
                if hasattr(val, "year") and hasattr(val, "month"):
                    return date(val.year, val.month, 1)

    m_fn = re.search(r"ipc(\d{2})r(\d{2})", filename, re.I)
    if m_fn:
        return date(2000 + int(m_fn.group(2)), int(m_fn.group(1)), 1)

    raise ValueError(f"cannot infer CPI reference period from {filename or 'excel'}")


def _obs(series_id: str, period: date, value: float, vintage_date: date) -> dict:
    return {
        "series_id": series_id,
        "period": period,
        "value": float(value),
        "vintage_date": vintage_date,
    }


def _norm(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def _is_bare_year(val: object) -> bool:
    s = str(val).strip()
    return bool(re.fullmatch(r"(?:19|20)\d{2}(?:\.0+)?", s))


def _find_year_before(row: pd.Series, limit_col: int) -> int | None:
    for c in range(limit_col):
        val = row.iloc[c]
        if _is_bare_year(val):
            return int(float(str(val).strip()))
    return None


_RO_SHORT_MONTHS = {
    "ian": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "mai": 5,
    "iun": 6,
    "iul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def parse_ins_retail_excel(
    content: bytes, vintage_date: date, filename: str = ""
) -> pd.DataFrame:
    """Parse SA m/m retail trade volume (G47) from INS `LP` sheet."""
    xl = _open_excel(content)
    sheets = {_norm(name): name for name in xl.sheet_names}
    lp_name = sheets.get("lp")
    if not lp_name:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    lp = pd.read_excel(xl, sheet_name=lp_name, header=None)

    sa_start = 0
    for idx, row in lp.iterrows():
        line = " ".join(_norm(v) for v in row if pd.notna(v))
        if "ajustat" in line:
            sa_start = int(idx)
            break

    hdr_idx = None
    g47_idx = None
    for idx in range(sa_start, len(lp)):
        c0 = _norm(lp.iloc[idx, 0])
        if c0 == "simbol" and hdr_idx is None:
            hdr_idx = idx
        elif c0 == "g47" and hdr_idx is not None:
            g47_idx = idx
            break
    if hdr_idx is None or g47_idx is None:
        return pd.DataFrame(columns=_OBS_COLUMNS)

    m_cols: list[tuple[int, int]] = []
    for c in range(2, lp.shape[1]):
        m_num = _RO_SHORT_MONTHS.get(_norm(lp.iloc[hdr_idx, c])[:3])
        if m_num is not None:
            m_cols.append((c, m_num))
    if not m_cols:
        return pd.DataFrame(columns=_OBS_COLUMNS)

    last_c, last_m = m_cols[-1]
    m_fn = re.search(r"com_amanunt_(\d{2})r(\d{2})", filename, re.I)
    if m_fn:
        cur_year = 2000 + int(m_fn.group(2))
    else:
        cur_year = vintage_date.year if last_m <= vintage_date.month else vintage_date.year - 1

    col_periods: list[tuple[int, date]] = [(last_c, date(cur_year, last_m, 1))]
    prev_m = last_m
    for c, m_num in reversed(m_cols[:-1]):
        if m_num > prev_m:
            cur_year -= 1
        col_periods.append((c, date(cur_year, m_num, 1)))
        prev_m = m_num

    rows: list[dict] = []
    for c, period in reversed(col_periods):
        val = _to_float(lp.iloc[g47_idx, c])
        if val is not None:
            rows.append(_obs("ins_retail_mom_sa", period, val - 100.0, vintage_date))
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)


def parse_ins_ip_excel(
    content: bytes, vintage_date: date, filename: str = ""
) -> pd.DataFrame:
    """Parse SA m/m total industrial production index from INS press Excel."""
    xl = _open_excel(content)
    sheets = {_norm(name): name for name in xl.sheet_names}
    t_name = next((orig for norm, orig in sheets.items() if "tabel_serie ajustata" in norm), None)
    if not t_name:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    df = pd.read_excel(xl, sheet_name=t_name, header=None)

    ref_period: date | None = None
    for idx in range(min(8, len(df))):
        for val in df.iloc[idx]:
            txt = _norm(val)
            for m_name, m_num in _RO_MONTHS.items():
                m = re.search(rf"\b{m_name}\s+(20\d{{2}})\b", txt)
                if m:
                    ref_period = date(int(m.group(1)), m_num, 1)
                    break
            if ref_period is not None:
                break
        if ref_period is not None:
            break

    if ref_period is None:
        m_fn = re.search(r"ipi(\d{2})r(\d{2})", filename, re.I)
        if m_fn:
            ref_period = date(2000 + int(m_fn.group(2)), int(m_fn.group(1)), 1)
    if ref_period is None:
        return pd.DataFrame(columns=_OBS_COLUMNS)

    for idx in range(len(df)):
        if _norm(df.iloc[idx, 0]).startswith("industrie - total"):
            val = _to_float(df.iloc[idx, 1])
            if val is not None:
                return pd.DataFrame(
                    [_obs("ins_ip_mom_sa", ref_period, val - 100.0, vintage_date)],
                    columns=_OBS_COLUMNS,
                )
    return pd.DataFrame(columns=_OBS_COLUMNS)


def _to_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return None if pd.isna(val) else float(val)
    s = str(val).strip().replace(",", ".")
    if s in {"", "-", "–", "...", "*", "c"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None
