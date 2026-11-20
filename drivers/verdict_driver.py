"""
Verdict driver.
Computes final per-part verdicts using quorum logic.
"""
import numpy as np
from core.context import PipelineContext
from services import verdict_service


async def run_verdict_driver(ctx: PipelineContext) -> PipelineContext:
    """Compute final verdicts across all views."""
    print("\n=== PER-PART VERDICT (quorum over VIEWS, not crops) ===")
    ctx.verdicts = verdict_service.compute_quorum_verdicts(
        ctx.records,
        ctx.settings.parts,
        ctx.settings.material,
        ctx.settings.labels_by_mat
    )

    # Print verdicts
    for part, verdict in ctx.verdicts.items():
        if verdict["status"] == "DAMAGED":
            print(f"{part:24s} DAMAGED ({verdict['type']}) "
                f"views={verdict['views']} yolo_support={verdict['yolo_support']}")
        elif verdict["status"] == "NEEDS REVIEW":
            print(f"{part:24s} NEEDS REVIEW views={verdict['views']} "
                f"(single-view or reflective, no detector evidence)")
        else:
            print(f"{part:24s} no damage flagged "
                f"(reflection votes={verdict['reflection_votes']})")

    return ctx