"""
Boundary validation heuristic: Gap Analysis
Evaluates the physical size and characteristics of the gap itself.
Larger gaps are stronger indicators of table separation.
"""
from typing import Dict, Any

from ..config import config
from ..models import BoundaryCandidate, BoundaryDirection, HeuristicName, HeuristicResult
from ..sheet_profile import SheetProfile


def evaluate(
    candidate: BoundaryCandidate,
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> HeuristicResult:
    """
    Evaluate the characteristics of the gap separating two regions.
    
    Args:
        candidate: The gap being evaluated.
        profile: The SheetProfile containing cell data.
        above_start: Starting row of the block above the gap.
        above_end: Ending row of the block above the gap.
        below_start: Starting row of the block below the gap.
        below_end: Ending row of the block below the gap.
    """
    # Base score by gap size
    gap_size = candidate.gap_size
    
    if gap_size == 1:
        score = config.gap_size_1_score
    elif gap_size == 2:
        score = config.gap_size_2_score
    else:
        score = config.gap_size_3_plus_score

    # Spec: Multi-row gap bonus
    # The spec is confusing here. It says: gap of 1 = 10, gap of 2 = 20, 3+ = 30
    # And then says: Gap: multi_row_gap_bonus = 10.0
    # I will add the bonus if the gap is > 1.
    if gap_size > 1:
        score += config.multi_row_gap_bonus

    # Check if gap rows/cols are fully empty vs partially populated
    is_fully_empty = True
    
    if candidate.direction == BoundaryDirection.HORIZONTAL:
        # Check rows in the gap
        # The gap is defined by candidate.gap_start_row and candidate.gap_end_row
        gap_row_start = candidate.gap_start_row
        gap_row_end = candidate.gap_end_row
        
        is_fully_empty = True
        for r_idx in range(max(0, gap_row_start), min(len(profile.rows), gap_row_end + 1)):
            row = profile.rows[r_idx]
            if any(c.dtype != 'empty' for c in row):
                is_fully_empty = False
                break
    else:
        # For vertical gaps, the "gap" is columns, but we might not have 
        # the specific column offsets passed in cleanly via the above/below params.
        # This will be refined when horizontal_detection is wired up fully.
        # For now, we trust the caller's candidate.gap_size definition.
        # We will assume it is fully empty until vertical scanning is fully implemented.
        pass

    # Spec: partially populated gaps should have a lower score
    if not is_fully_empty:
        score *= config.partial_gap_penalty

    details: Dict[str, Any] = {
        "gap_size": gap_size,
        "is_fully_empty": is_fully_empty
    }

    reason_parts = [f"Gap size: {gap_size}"]
    if not is_fully_empty:
        reason_parts.append("partially populated")

    return HeuristicResult(
        name=HeuristicName.gap_analysis,
        score=score,
        confidence=0.9,
        reason=", ".join(reason_parts),
        details=details
    )
