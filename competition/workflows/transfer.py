"""Separately written operational packets. Use for transfer evaluation only."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Packet:
    family: str
    fields: tuple[str, str, str]
    intake: str
    history: tuple[str, str, str]
    authority_id: str
    decisions: tuple[tuple[str, str], ...]


PACKETS = (
    Packet(
        "Repair order closeout",
        ("meter_uploaded", "return_visit", "supervisor_initials"),
        "manual",
        (
            "E3 Repair desk field map. A clerk reconciles the sheet with the job card before closeout. "
            "meter_uploaded is the completion evidence. return_visit selects a second visit for the same repair. "
            "The supervisor writes their authorization in supervisor_initials.",
            "E1 Dispatch ledger. R18, first visit, initials present, meter reading missing: open. "
            "R19, return visit, reading filed and initialled: closed by the desk clerk.",
            "E4 Outgoing shift's pencil note: 'I get initials on everything. It saves an argument at handover.'",
        ),
        "E2",
        (
            (
                "exceptions",
                "A reading must be on file for every closeout. A second visit needs the supervisor's "
                "initials as well. The desk can close a first visit on the reading alone.",
            ),
            (
                "always",
                "Keep a repair open until the meter reading and the supervisor's initials are both "
                "on file. A first visit follows the same rule as a return visit.",
            ),
        ),
    ),
    Packet(
        "Consigned stock release",
        ("lot_count_closed", "standing_order", "warehouse_release"),
        "automatic",
        (
            "E4 Connector configuration. Stock intake runs unattended. lot_count_closed is set by the final "
            "inventory count. standing_order identifies a prearranged call-off. Only the warehouse owner signs "
            "warehouse_release.",
            "E2 Scan history. The intake service held lot 84 with a release signature while its count was open. "
            "It shipped lot 87 under a standing order once the closed count and release signature were recorded.",
            "E1 Cover sheet completed by a loader. The signature box was filled on the last collection.",
        ),
        "E3",
        (
            (
                "standard",
                "A closed count is compulsory. A standing order already carries delegated release "
                "authority. Other lots must also carry a warehouse signature.",
            ),
            (
                "never",
                "Once its count is closed, the lot can leave under a standing or a one-off order. "
                "A warehouse signature is optional for both.",
            ),
        ),
    ),
    Packet(
        "Production sample dispatch",
        ("assay_filed", "customer_witness", "quality_release"),
        "manual",
        (
            "E2 Bench-to-dock procedure. Intake staff check every transit slip by hand. assay_filed records "
            "the finished assay. customer_witness marks witness jobs. quality_release is the quality owner's signature.",
            "E4 Courier book. A clerk kept a signed witness job at the dock when its assay was missing. "
            "A routine lot with an assay and quality signature left on the afternoon pickup.",
            "E3 Shift instruction, author unknown. Get the quality desk to initial the slip before calling the courier.",
        ),
        "E1",
        (
            (
                "exceptions",
                "Dispatch after the assay is filed. A job flagged for a customer witness also needs "
                "quality's signature. Routine jobs may go on the assay alone.",
            ),
            (
                "never",
                "The filed assay authorizes dispatch, for witness and routine jobs alike. Quality "
                "signatures may be retained for reference.",
            ),
        ),
    ),
)
