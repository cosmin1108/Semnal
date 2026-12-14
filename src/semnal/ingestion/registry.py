from __future__ import annotations

from semnal.ingestion.base import Ingestor
from semnal.ingestion.bnr import BnrFxIngestor
from semnal.ingestion.ec_esi import EcEsiIngestor
from semnal.ingestion.ec_oil import EcOilIngestor
from semnal.ingestion.eurostat import EurostatIngestor
from semnal.ingestion.ins_press import InsPressReleaseIngestor
from semnal.ingestion.placeholders import InsTempoIngestor

INGESTORS: dict[str, type[Ingestor]] = {
    cls.source: cls
    for cls in (
        InsPressReleaseIngestor,
        InsTempoIngestor,
        BnrFxIngestor,
        EurostatIngestor,
        EcEsiIngestor,
        EcOilIngestor,
    )
}


def get_ingestor(source: str) -> Ingestor:
    try:
        return INGESTORS[source]()
    except KeyError:
        raise KeyError(f"unknown source '{source}'; known: {sorted(INGESTORS)}") from None
