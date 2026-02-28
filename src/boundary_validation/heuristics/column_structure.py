"""
Boundary validation heuristic: Column Structure
Checks if the column arrangement changes significantly across a gap.
"""
from typing import Dict, List, Tuple

from ..config import config
from ..models import BoundaryCandidate, BoundaryDirection, HeuristicName, HeuristicResult
from ..sheet_profile import SheetProfile


def _get_dominant_type(types: List[str]) -> str:
    """Return the most frequent non-empty type, or 'empty' if all are empty."""
    non_empty = [t for t in types if t != 'empty']
    if not non_empty:
        return 'empty'
    
    counts: Dict[str, int] = {}
    for t in non_empty:
        counts[t] = counts.get(t, 0) + 1
        
    return max(counts.items(), key=lambda x: x[1])[0]


def _build_column_signature(
    profile: SheetProfile, 
    start_row: int, 
    end_row: int
) -> Tuple[int, List[str]]:
    """
    Build a signature for a block of rows.
    Returns:
        (populated_col_count, dominant_types)
    """
    if not profile.rows or start_row > end_row:
        return 0, []

    max_cols = len(profile.rows[0])
    dominant_types = []
    populated_count = 0

    for c in range(max_cols):
        types = profile.get_col_types(c, start_row, end_row)
        dom = _get_dominant_type(types)
        dominant_types.append(dom)
        
        if dom != 'empty':
            populated_count += 1

    return populated_count, dominant_types


def evaluate(
    candidate: BoundaryCandidate,
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> HeuristicResult:
    """
    Compare column structures above and below the gap.
    
    Args:
        candidate: The gap being evaluated.
        profile: The SheetProfile containing cell data.
        above_start: Starting row of the block above the gap.
        above_end: Ending row of the block above the gap.
        below_start: Starting row of the block below the gap.
        below_end: Ending row of the block below the gap.
    """
    # This heuristic only applies to horizontal gaps (row gaps)
    if candidate.direction != BoundaryDirection.HORIZONTAL:
        return HeuristicResult(
            name=HeuristicName.column_structure,
            score=0.0,
            confidence=0.0,
            reason="Column structure heuristic only applies to horizontal gaps",
            details={}
        )

    # Build signatures for the blocks above and below
    cnt_a, types_a = _build_column_signature(profile, above_start, above_end)
    cnt_b, types_b = _build_column_signature(profile, below_start, below_end)

    first_a = next((i for i, t in enumerate(types_a) if t != 'empty'), -1)
    last_a = next((len(types_a) - 1 - i for i, t in enumerate(reversed(types_a)) if t != 'empty'), -1)

    first_b = next((i for i, t in enumerate(types_b) if t != 'empty'), -1)
    last_b = next((len(types_b) - 1 - i for i, t in enumerate(reversed(types_b)) if t != 'empty'), -1)

    details = {
        "above": {
            "count": cnt_a,
            "first_col": first_a,
            "last_col": last_a,
            "types": types_a
        },
        "below": {
            "count": cnt_b,
            "first_col": first_b,
            "last_col": last_b,
            "types": types_b
        }
    }

    if cnt_a == 0 or cnt_b == 0:
        return HeuristicResult(
            name=HeuristicName.column_structure,
            score=0.0,
            confidence=0.0,
            reason="One of the blocks is empty",
            details=details
        )

    # 1. Check count changes
    if cnt_a != cnt_b:
        return HeuristicResult(
            name=HeuristicName.column_structure,
            score=config.col_count_change,
            confidence=0.9,
            reason=f"Column count changed from {cnt_a} to {cnt_b}",
            details=details
        )

    # 2. Check alignment shifts
    if first_a != first_b or last_a != last_b:
        return HeuristicResult(
            name=HeuristicName.column_structure,
            score=config.col_alignment_shift,
            confidence=0.8,
            reason="Column alignment shifted",
            details=details
        )

    # 3. Check exact types (only if counts match)
    if cnt_a == cnt_b:
        types_changed = False
        for t_a, t_b in zip(types_a, types_b):
            if t_a != t_b and t_a != 'empty' and t_b != 'empty':
                 types_changed = True
                 break

        if types_changed:
            return HeuristicResult(
                name=HeuristicName.column_structure,
                score=config.col_type_change,
                confidence=0.85,
                reason="Same column count, but dominant types changed",
                details=details
            )

        # 4. Identical structure
        return HeuristicResult(
            name=HeuristicName.column_structure,
            score=config.col_identical,
            confidence=0.9,
            reason="Column structures are identical",
            details=details
        )
    
    # Fallback (shouldn't reach here given the checks above, but just in case)
    return HeuristicResult(
        name=HeuristicName.column_structure,
        score=0.0,
        confidence=0.0,
        reason="Indeterminate column structure",
        details=details
    )
