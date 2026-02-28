"""
Boundary validation heuristic: Header Detection
Checks if the row immediately following a horizontal gap looks like a header,
which strongly indicates a new table starting.
"""
from typing import Dict, List, Any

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
    Check if the first populated row below the gap exhibits header-like traits.
    
    Args:
        candidate: The gap being evaluated.
        profile: The SheetProfile containing cell data.
        above_start: Starting row of the block above the gap.
        above_end: Ending row of the block above the gap.
        below_start: Starting row of the block below the gap.
        below_end: Ending row of the block below the gap.
    """
    # This heuristic only applies to horizontal gaps
    if candidate.direction != BoundaryDirection.HORIZONTAL:
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=0.0,
            confidence=0.0,
            reason="Header detection only applies to horizontal gaps",
            details={}
        )

    # Need at least one row below the gap
    if below_start > below_end or below_start >= len(profile.rows):
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=0.0,
            confidence=0.0,
            reason="No data below the gap",
            details={}
        )

    # Find the actual first populated row below the gap
    # below_start might be an empty row if we didn't perfectly trim gaps,
    # so scan down a bit just to be safe.
    first_row_idx = below_start
    first_row_cells = []
    for idx in range(below_start, min(below_end + 1, len(profile.rows))):
        cells = profile.rows[idx]
        if any(c.dtype != 'empty' for c in cells):
            first_row_idx = idx
            first_row_cells = cells
            break
            
    if not first_row_cells:
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=0.0,
            confidence=0.0,
            reason="No populated rows found below gap",
            details={}
        )
    
    # Calculate density of non-empty cells
    non_empty_cells = [c for c in first_row_cells if c.dtype != 'empty']
    if not non_empty_cells:
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=0.0,
            confidence=0.0,
            reason="Row below gap is empty",
            details={}
        )

    # --- Feature 1: Text vs Numeric Density ---
    text_count = sum(1 for c in non_empty_cells if c.dtype == 'text')
    text_density = text_count / len(non_empty_cells)
    
    # Need to check the row *below* the candidate header for numeric density
    numeric_density = 0.0
    if first_row_idx + 1 <= below_end and first_row_idx + 1 < len(profile.rows):
        second_row_cells = profile.rows[first_row_idx + 1]
        second_non_empty = [c for c in second_row_cells if c.dtype != 'empty']
        if second_non_empty:
            num_count = sum(1 for c in second_non_empty if c.dtype == 'number')
            numeric_density = num_count / len(second_non_empty)

    # --- Feature 2: All values unique strings ---
    values = [str(c.value).strip() for c in non_empty_cells if c.dtype == 'text' and c.value is not None]
    all_unique = len(values) == len(set(values)) and len(values) > 1

    # --- Feature 3: Bold formatting ---
    bold_count = sum(1 for c in non_empty_cells if c.is_bold)
    mostly_bold = (bold_count / len(non_empty_cells)) >= 0.5

    # --- Feature 4: Fill color change vs rows below ---
    first_row_has_fill = any(c.has_fill for c in non_empty_cells)
    fill_changes = False
    
    if first_row_has_fill:
        # Check if the rows below DON'T have fill
        rows_to_check = min(3, max(1, below_end - first_row_idx))
        for r_idx in range(first_row_idx + 1, first_row_idx + 1 + rows_to_check):
            if r_idx < len(profile.rows):
                row_cells = profile.rows[r_idx]
                row_non_empty = [c for c in row_cells if c.dtype != 'empty']
                if row_non_empty:
                    row_has_fill = any(c.has_fill for c in row_non_empty)
                    if not row_has_fill:
                        fill_changes = True
                        break

    # Calculate final score based on combinations
    total_score = 0.0
    reasons = []

    if text_density >= config.text_density_threshold and numeric_density >= config.numeric_density_threshold:
        total_score += config.header_row_score
        reasons.append(f"Text row ({text_density:.0%}) over numeric row ({numeric_density:.0%})")

    if mostly_bold:
        total_score += config.bold_row
        reasons.append("Row is mostly bold")

    if fill_changes:
        total_score += config.fill_change
        reasons.append("Fill color differs from rows below")

    if all_unique and text_density > 0:
        total_score += config.unique_strings_score
        reasons.append("All string values are unique")

    details = {
        "text_density": text_density,
        "numeric_density_below": numeric_density,
        "mostly_bold": mostly_bold,
        "fill_changes": fill_changes,
        "all_unique": all_unique
    }

    if total_score > 0:
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=total_score,
            confidence=0.85,
            reason=" | ".join(reasons),
            details=details
        )
    else:
        return HeuristicResult(
            name=HeuristicName.header_detection,
            score=0.0,
            confidence=0.5,
            reason="No strong header traits detected",
            details=details
        )
