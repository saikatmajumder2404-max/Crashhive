"""
Verdict helper.
Computes final per-part verdicts across views using quorum logic.
"""
import numpy as np

from Helper.pipelineModule.pipelineContext import PipelineContext


def compute_quorum_verdicts(records: list, parts: list, material: dict,
labels_by_mat: dict) -> dict:
    """
    Aggregate per-view records into final per-part verdicts.
    Quorum over VIEWS, not crops!
    """
    verdicts = {}
    for part in parts:
        rs = [r for r in records if r["part"] == part]
        if not rs:
            continue

        # Get best record per view
        best_per_view = {}
        for r in rs:
            key = (r["final"] in ("damage", "damage_dry"), r["yolo"][1], r["margin"])
            if r["view"] not in best_per_view or key > best_per_view[r["view"]][0]:
                best_per_view[r["view"]] = (key, r)

        views = [r for _, r in best_per_view.values()]
        strong = [r for r in views if r["final"] == "damage"]
        dry = [r for r in views if r["final"] == "damage_dry"]
        review = [r for r in views if r["final"] in ("review", "unsure")]

        if strong or len(dry) >= 2:
            # DAMAGED verdict
            worst = max(strong + dry, key=lambda r: 1 - r["probs"][0])
            labs = labels_by_mat[material.get(part, "paint")]
            kind = labs[int(np.argmax(worst["probs"]))]
            verdicts[part] = {
                "status": "DAMAGED",
                "type": kind,
                "views": [r["view"] for r in strong + dry],
                "yolo_support": bool(strong)
            }
        elif dry or review:
            # NEEDS REVIEW verdict
            verdicts[part] = {
                "status": "NEEDS REVIEW",
                "views": [r["view"] for r in dry + review]
            }
        else:
            # No damage flagged
            refl_votes = sum(r["final"] == "reflection" for r in views)
            verdicts[part] = {
                "status": "no damage flagged",
                "reflection_votes": refl_votes
            }

    return verdicts


async def run_verdict_driver(ctx: PipelineContext) -> PipelineContext:
    """Compute final verdicts across all views."""
    print("\n=== PER-PART VERDICT (quorum over VIEWS, not crops) ===")
    ctx.verdicts = compute_quorum_verdicts(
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
