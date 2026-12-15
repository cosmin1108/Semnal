"""Ex-ante fiscal and administrative shock calendar for bottom-up CPI nowcasting.

Translates entries in `calendar/administrative_measures.csv` into monthly statutory tax
wedges (VAT and excise pass-through priors) and administrative regime-shift flags for the
five CPI components (`food`, `fuels`, `energy`, `nonfood_core`, `services`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from semnal.config import CALENDAR_PATH

DEFAULT_CALENDAR_PATH = CALENDAR_PATH
CPI_COMPONENTS: tuple[str, ...] = ("food", "fuels", "energy", "nonfood_core", "services")


@dataclass(frozen=True)
class ShockSpec:
    """Statutory ex-ante shock prior for a (month, component) pair."""

    tax_wedge_pp: float = 0.0
    admin_regime: bool = False
    label: str = ""


# Ex-ante mechanical tax/price-regime priors keyed by (YYYY-MM, cpi_component).
# Values reflect statutory VAT changes (1+t_new)/(1+t_old)-1 weighted by approximate
# basket coverage plus direct excise steps announced ahead of effective_date.
MEASURE_PRIORS: dict[tuple[str, str], ShockSpec] = {
    # 2013-09: OG 16/2013 bread & flour VAT 24% -> 9% (~10% of food basket)
    ("vat_bread_24_to_9", "food"): ShockSpec(-1.21, False, "OG 16/2013 bread VAT 24->9%"),
    # 2014-04: OUG 102/2013 +7 eurocents/L fuel excise (~+0.40 RON/L on ~6 RON/L)
    ("fuel_excise_plus_7c", "fuel"): ShockSpec(6.50, False, "OUG 102/2013 +7c fuel excise"),
    # 2015-06: OUG 6/2015 food VAT 24% -> 9% (-12.1% raw, partial retail share/pass-through)
    ("vat_food_24_to_9", "food"): ShockSpec(-9.00, True, "OUG 6/2015 food VAT 24->9%"),
    # 2015-06: OUG 6/2015 HORECA VAT 24% -> 9% (small share of services basket)
    ("vat_horeca_24_to_9", "services"): ShockSpec(-0.60, False, "OUG 6/2015 HORECA VAT 24->9%"),
    # 2016-01: Law 227/2015 standard VAT 24% -> 20% (-3.23% statutory)
    ("vat_standard_24_to_20", "nonfood"): ShockSpec(-1.60, False, "VAT 24->20% nonfood"),
    ("vat_standard_24_to_20", "services"): ShockSpec(-1.60, False, "VAT 24->20% services"),
    ("vat_standard_24_to_20", "energy"): ShockSpec(-3.23, True, "VAT 24->20% energy"),
    ("vat_standard_24_to_20", "fuel"): ShockSpec(-3.23, False, "VAT 24->20% fuels"),
    # 2017-01: Law 227/2015 standard VAT 20% -> 19% (-0.83%) + fuel surtax repeal
    ("vat_standard_20_to_19", "nonfood"): ShockSpec(-0.45, False, "VAT 20->19% nonfood"),
    ("vat_standard_20_to_19", "services"): ShockSpec(-0.45, False, "VAT 20->19% services"),
    ("vat_standard_20_to_19", "energy"): ShockSpec(-0.83, True, "VAT 20->19% energy"),
    ("vat_19_and_fuel_surtax_repeal", "fuel"): ShockSpec(-4.50, False, "VAT 19% + surtax repeal"),
    # 2017-09 / 2017-10: OG 25/2017 two-step +0.16 RON/L fuel excise (~+3% each step)
    ("fuel_excise_step1", "fuel"): ShockSpec(2.50, False, "OG 25/2017 excise step 1"),
    ("fuel_excise_step2", "fuel"): ShockSpec(2.50, False, "OG 25/2017 excise step 2"),
    # 2021-01..2026-04: electricity & gas liberalization / cap regime switches
    ("electricity_household_liberalization", "energy"): ShockSpec(
        6.0, True, "2021 electricity liberalization (ANRE 2020-06-29)"
    ),
    ("energy_cap_compensation_start", "energy"): ShockSpec(0.0, True, "OUG 118/2021 cap"),
    ("energy_tiered_price_cap", "energy"): ShockSpec(0.0, True, "OUG 27/2022 tiered cap"),
    ("energy_cap_revision_law357", "energy"): ShockSpec(
        -6.0, True, "Law 357/2022 electricity cap revision"
    ),
    ("electricity_price_cap_expiry", "energy"): ShockSpec(
        28.0, True, "OUG 6/2025 electricity cap expiry (market ~1.45 vs 0.68-0.80 cap)"
    ),
    ("gas_regulated_formula_transition", "energy"): ShockSpec(
        0.0, True, "OUG 12/2026 gas transition"
    ),
    # 2022-07 / 2023-01: OUG 106/2022 0.50 RON/L discount start & expiry
    ("fuel_compensation_start", "fuel"): ShockSpec(-5.50, False, "OUG 106/2022 -0.50 RON/L"),
    ("fuel_compensation_end", "fuel"): ShockSpec(5.50, False, "OUG 106/2022 discount expiry"),
    # 2023-08: OUG 67/2023 basic food markup cap
    ("basic_food_markup_cap_start", "food"): ShockSpec(-1.50, True, "OUG 67/2023 food markup cap"),
    # 2024-01: Law 296/2023 sugar VAT 9%->19% + sugar excises; OUG 115 fuel steps
    ("vat_sugar_foods_9_to_19_and_excise", "food"): ShockSpec(
        0.80, False, "Law 296/2023 sugar VAT & excise"
    ),
    ("fuel_excise_2024_step1", "fuel"): ShockSpec(3.50, False, "OUG 115/2023 fuel excise step 1"),
    ("fuel_excise_2024_step2", "fuel"): ShockSpec(4.50, False, "OUG 115/2023 fuel excise step 2"),
    # 2025-08: Law 141/2025 VAT 19->21% (+1.68%) & reduced VAT 9->11% (+1.83%) + excises
    ("vat_standard_19_to_21", "nonfood"): ShockSpec(
        1.75, True, "Law 141/2025 VAT 21% + tobacco/alcohol excises"
    ),
    ("vat_standard_19_to_21", "services"): ShockSpec(
        1.85, True, "Law 141/2025 VAT 21% + HORECA 11%"
    ),
    ("vat_standard_19_to_21", "energy"): ShockSpec(1.68, True, "Law 141/2025 VAT 19->21% energy"),
    ("vat_reduced_to_11_and_excises", "food"): ShockSpec(
        1.83, True, "Law 141/2025 food VAT 9->11%"
    ),
    ("vat_21_and_fuel_excise_plus_10pct", "fuel"): ShockSpec(
        4.50, True, "Law 141/2025 VAT 21% + 10% fuel excise"
    ),
    # 2026-01 & 2026-08 fuel excise updates
    ("fuel_excise_2026_indexation", "fuel"): ShockSpec(
        1.50, False, "Law 141/2025 2026 fuel excise indexation"
    ),
    ("diesel_crisis_excise_cut", "fuel"): ShockSpec(
        -4.00, False, "Law 162/2026 temporary diesel excise cut"
    ),
}

_COMPONENT_MAP = {
    "food": "food",
    "fuel": "fuels",
    "energy": "energy",
    "nonfood": "nonfood_core",
    "services": "services",
}


def load_calendar(path: Path = DEFAULT_CALENDAR_PATH) -> pd.DataFrame:
    """Load verified fiscal/administrative measures from CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.date
    df["announced_date"] = pd.to_datetime(df["announced_date"]).dt.date
    df["month"] = pd.to_datetime(df["effective_date"]).dt.to_period("M").dt.to_timestamp()
    df["verified"] = df["verified"].astype(str).str.lower().eq("true")
    return df[df["verified"]].copy()


def build_monthly_shock_panel(
    start: str | date = "2015-01-01",
    end: str | date = "2027-12-01",
    calendar_path: Path = DEFAULT_CALENDAR_PATH,
    as_of_date: date | None = None,
) -> pd.DataFrame:
    """Return monthly fiscal/admin shock priors visible on `as_of_date`."""
    months = pd.date_range(start=start, end=end, freq="MS")
    panel = pd.DataFrame(index=months)
    for comp in CPI_COMPONENTS:
        panel[f"{comp}_tax_wedge_pp"] = 0.0
        panel[f"{comp}_admin_regime"] = 0.0

    cal = load_calendar(calendar_path)
    if as_of_date is not None and not cal.empty:
        cal = cal[cal["announced_date"] <= as_of_date].copy()
    for row in cal.itertuples(index=False):
        m = pd.Timestamp(row.month)
        if m not in panel.index:
            continue
        comp_csv = str(row.component)
        comp_target = _COMPONENT_MAP.get(comp_csv)
        if comp_target is None:
            continue
        spec = MEASURE_PRIORS.get((str(row.measure), comp_csv))
        if spec is None:
            continue
        # Only count the shock on the month its effective_date falls in.
        panel.loc[m, f"{comp_target}_tax_wedge_pp"] += spec.tax_wedge_pp
        if spec.admin_regime:
            panel.loc[m, f"{comp_target}_admin_regime"] = 1.0

    # Also track prior-month admin regime so AR terms ignore one-off level jumps.
    for comp in CPI_COMPONENTS:
        panel[f"{comp}_prev_admin_regime"] = panel[f"{comp}_admin_regime"].shift(1).fillna(0.0)

    return panel
