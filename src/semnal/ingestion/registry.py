from __future__ import annotations

from semnal.ingestion.base import Ingestor
from semnal.ingestion.bnr import BnrFxIngestor
from semnal.ingestion.eurostat import EurostatIngestor
from semnal.ingestion.ins_press import InsPressReleaseIngestor
from semnal.ingestion.placeholders import (
    EcEsiIngestor,
    InsTempoIngestor,
)

# Month 1 scope: INS (CPI, GDP), BNR, Eurostat, ESI.
INGESTORS: dict[str, type[Ingestor]] = {
    cls.source: cls
    for cls in (
        InsPressReleaseIngestor,
        InsTempoIngestor,
        BnrFxIngestor,
        EurostatIngestor,
        EcEsiIngestor,
    )
}


def get_ingestor(source: str) -> Ingestor:
    try:
        return INGESTORS[source]()
    except KeyError:
        raise KeyError(f"unknown source '{source}'; known: {sorted(INGESTORS)}") from None
