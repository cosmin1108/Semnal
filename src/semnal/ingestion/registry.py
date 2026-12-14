from __future__ import annotations

from semnal.ingestion.base import Ingestor
from semnal.ingestion.bnr import BnrFxIngestor
from semnal.ingestion.ec_esi import EcEsiIngestor
from semnal.ingestion.ec_oil import EcOilIngestor
from semnal.ingestion.energy_ro import EnergyRoIngestor
from semnal.ingestion.eurostat import EurostatIngestor
from semnal.ingestion.fao import FaoFoodIngestor
from semnal.ingestion.fred import FredCommoditiesIngestor
from semnal.ingestion.ins_press import InsPressReleaseIngestor
from semnal.ingestion.ins_tempo import InsTempoIngestor

INGESTORS: dict[str, type[Ingestor]] = {
    cls.source: cls
    for cls in (
        InsPressReleaseIngestor,
        InsTempoIngestor,
        BnrFxIngestor,
        EurostatIngestor,
        EcEsiIngestor,
        EcOilIngestor,
        FaoFoodIngestor,
        EnergyRoIngestor,
        FredCommoditiesIngestor,
    )
}


def get_ingestor(source: str) -> Ingestor:
    try:
        return INGESTORS[source]()
    except KeyError:
        raise KeyError(f"unknown source '{source}'; known: {sorted(INGESTORS)}") from None
