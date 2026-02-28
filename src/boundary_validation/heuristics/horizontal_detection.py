"""
Boundary validation heuristic: Horizontal Detection
Analyzes vertical gaps (blank columns) to decide if they split side-by-side tables.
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
    Evaluate if an empty column gap splits side-by-side tables.
    
    For vertical gaps, the parameters represent:
    above_start: Start column of the block to the left
    above_end: End column of the block to the left
    below_start: Start column of the block to the right
    below_end: End column of the block to the right
    
    The candidate's gap_start_row and gap_end_row contain the column indices of the gap itself.
    """
    if candidate.direction != BoundaryDirection.VERTICAL:
        return HeuristicResult(
            name=HeuristicName.horizontal_detection,
            score=0.0,
            confidence=0.0,
            reason="Horizontal detection only applies to vertical gaps",
            details={}
        )

    # Let's map the variables to what they represent for vertical gaps
    left_start_col = above_start
    left_end_col = above_end
    right_start_col = below_start
    right_end_col = below_end
    
    # Analyze row spans on the left and right sides of the gap
    max_rows = len(profile.rows)
    
    # 1. Compare row spans on each side
    # Find the populated row range for the left block
    left_first_row = -1
    left_last_row = -1
    for r in range(max_rows):
        row_cells = profile.rows[r]
        # Check if any cell in the left block is not empty
        has_data = any(row_cells[c].dtype != 'empty' for c in range(left_start_col, min(left_end_col + 1, len(row_cells))))
        if has_data:
            if left_first_row == -1:
                left_first_row = r
            left_last_row = r
            
    # Find the populated row range for the right block
    right_first_row = -1
    right_last_row = -1
    for r in range(max_rows):
        row_cells = profile.rows[r]
        # Check if any cell in the right block is not empty
        has_data = any(row_cells[c].dtype != 'empty' for c in range(right_start_col, min(right_end_col + 1, len(row_cells))))
        if has_data:
            if right_first_row == -1:
                right_first_row = r
            right_last_row = r

    if left_first_row == -1 or right_first_row == -1:
        # One of the sides is completely empty
        return HeuristicResult(
            name=HeuristicName.horizontal_detection,
            score=0.0,
            confidence=0.9,
            reason="One side of the column gap is completely empty",
            details={}
        )

    # Calculate span characteristics
    left_span = left_last_row - left_first_row + 1
    right_span = right_last_row - right_first_row + 1
    
    score = 0.0
    reasons = []
    
    # If the tables have significantly different vertical alignments, 
    # they are likely distinct side-by-side tables.
    if abs(left_first_row - right_first_row) > 2 or abs(left_last_row - right_last_row) > 3:
        # e.g., one table starts much lower or ends much higher
        score += config.threshold + 5.0 # Guaranteed split
        reasons.append(f"Row spans differ: L({left_first_row}-{left_last_row}) vs R({right_first_row}-{right_last_row})")
    elif left_span > 2 and right_span > 2:
        # If they align well vertically, but both have decent spans, 
        # check if it's one continuous table with an empty column in the middle,
        # or two side-by-side tables.
        
        # Are there row headers on the right block?
        right_header_row = profile.rows[right_first_row]
        
        has_text_header = False
        for c in range(right_start_col, min(right_end_col + 1, len(right_header_row))):
            if right_header_row[c].dtype == 'text' or right_header_row[c].is_bold:
                has_text_header = True
                break
                
        if has_text_header:
            score += 15.0
            reasons.append("Right block has its own headers")
            
        if candidate.gap_size > 0: # Note: Even a gap size of 1 for cols is pretty strong separator on same vertical alignment
            score += 25.0
            reasons.append(f"Gap is {candidate.gap_size} columns wide")

    details = {
        "left_span": [left_first_row, left_last_row],
        "right_span": [right_first_row, right_last_row],
        "gap_size": candidate.gap_size
    }

    if score > 0:
         return HeuristicResult(
            name=HeuristicName.horizontal_detection,
            score=score,
            confidence=0.8,
            reason=" | ".join(reasons) if reasons else "Side-by-side indicator found",
            details=details
        )
    else:
        # Default fallback, we return 0.0 rather than negative to avoid merging tables by default unless very confident
        return HeuristicResult(
            name=HeuristicName.horizontal_detection,
            score=-10.0,
            confidence=0.6,
            reason="Row spans match exactly and no strong side-by-side indicators",
            details=details
        )
