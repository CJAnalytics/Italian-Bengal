"""
Boundary validation heuristic: Value Continuity
Analyzes value distributions, sequences, and sets across the gap.
Contains three sub-checks: sequence continuation, categorical consistency, and statistical consistency.
"""
from typing import List, Optional

from ..config import config
from ..models import BoundaryCandidate, BoundaryDirection, HeuristicName, HeuristicResult
from ..sheet_profile import SheetProfile


def _is_sequence(values: List[float]) -> bool:
    """Check if a list of numbers forms a sequence with consistent steps."""
    if len(values) < 3:
        return False
    
    # Calculate step differences
    steps = [values[i] - values[i-1] for i in range(1, len(values))]
    
    # Allow for very small floating point variations
    first_step = steps[0]
    return all(abs(s - first_step) < 0.0001 for s in steps)


def _check_sequence_continuation(
    candidate: BoundaryCandidate,
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> Optional[HeuristicResult]:
    """Check if numeric columns form sequences that continue or reset across the gap."""
    if not profile.rows or above_start > above_end or below_start > below_end:
        return None

    max_cols = len(profile.rows[0])
    
    # Check sequences col by col
    for c in range(max_cols):
        # Gather numeric values immediately above the gap
        above_vals = []
        for r in range(max(above_start, above_end - 4), above_end + 1):
            cell = profile.rows[r][c]
            if cell.dtype == 'number' and cell.value is not None:
                above_vals.append(float(cell.value))
                
        # Gather numeric values immediately below the gap
        below_vals = []
        for r in range(below_start, min(below_end + 1, below_start + 5)):
            if r < len(profile.rows):
                cell = profile.rows[r][c]
                if cell.dtype == 'number' and cell.value is not None:
                    below_vals.append(float(cell.value))

        if len(above_vals) >= 3 and _is_sequence(above_vals):
            step = above_vals[1] - above_vals[0]
            
            if len(below_vals) >= 1:
                # Does the sequence continue?
                expected_next = above_vals[-1] + step
                # Accounts for the gap size (e.g. sequence 1,2,3 [gap] 5 implies step 1, gap 1)
                expected_next_with_gap = above_vals[-1] + (step * (candidate.gap_size + 1))
                
                if abs(below_vals[0] - expected_next) < 0.0001 or abs(below_vals[0] - expected_next_with_gap) < 0.0001:
                    return HeuristicResult(
                        name=HeuristicName.sequence_continuation,
                        score=config.sequence_continue,
                        confidence=0.8,
                        reason=f"Numeric sequence in col {c} continues across gap",
                        details={"col": c, "sequence_type": "continue"}
                    )
                
                # Does the sequence reset? (e.g. 1, 2, 3 [gap] 1, 2, 3)
                if abs(below_vals[0] - above_vals[0]) < 0.0001:
                     return HeuristicResult(
                        name=HeuristicName.sequence_continuation,
                        score=config.sequence_reset,
                        confidence=0.8,
                        reason=f"Numeric sequence in col {c} resets after gap",
                        details={"col": c, "sequence_type": "reset"}
                    )

    return None


def _check_categorical_consistency(
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> Optional[HeuristicResult]:
    """Check Jaccard similarity of text columns across the gap."""
    if not profile.rows or above_start > above_end or below_start > below_end:
        return None

    max_cols = len(profile.rows[0])
    similarities = []
    
    for c in range(max_cols):
        # Check if column is mostly text in both blocks
        above_types = profile.get_col_types(c, above_start, above_end)
        below_types = profile.get_col_types(c, below_start, below_end)
        
        above_text_count = sum(1 for t in above_types if t == 'text')
        below_text_count = sum(1 for t in below_types if t == 'text')
        
        # Only evaluate columns that have a reasonable amount of text data
        if above_text_count >= 3 and below_text_count >= 3:
            above_set = set()
            for r in range(above_start, above_end + 1):
                val = profile.rows[r][c].value
                if val is not None and profile.rows[r][c].dtype == 'text':
                    above_set.add(str(val).strip().lower())
                    
            below_set = set()
            for r in range(below_start, below_end + 1):
                if r < len(profile.rows):
                    val = profile.rows[r][c].value
                    if val is not None and profile.rows[r][c].dtype == 'text':
                        below_set.add(str(val).strip().lower())

            if above_set and below_set:
                intersection = len(above_set.intersection(below_set))
                union = len(above_set.union(below_set))
                jaccard = intersection / union if union > 0 else 0
                similarities.append(jaccard)

    if not similarities:
        return None

    # Use the max similarity found across any categorical column
    max_sim = max(similarities)
    
    if max_sim > config.jaccard_high:
        return HeuristicResult(
            name=HeuristicName.categorical_consistency,
            score=config.jaccard_high_score,
            confidence=0.7,
            reason=f"High categorical overlap (Jaccard {max_sim:.2f})",
            details={"max_jaccard": max_sim}
        )
    elif max_sim < config.jaccard_low:
         return HeuristicResult(
            name=HeuristicName.categorical_consistency,
            score=config.jaccard_low_score,
            confidence=0.7,
            reason=f"Low categorical overlap (Jaccard {max_sim:.2f})",
            details={"max_jaccard": max_sim}
        )

    return None


def _check_statistical_consistency(
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> Optional[HeuristicResult]:
    """Compare order of magnitude, mean, and range of numeric columns."""
    if not profile.rows or above_start > above_end or below_start > below_end:
        return None

    max_cols = len(profile.rows[0])
    
    # We will aggregate divergence scores across all valid numeric columns
    total_columns_checked = 0
    divergent_columns = 0
    similar_columns = 0

    for c in range(max_cols):
        above_vals = []
        for r in range(above_start, above_end + 1):
            cell = profile.rows[r][c]
            if cell.dtype == 'number' and cell.value is not None:
                above_vals.append(float(cell.value))
                
        below_vals = []
        for r in range(below_start, below_end + 1):
            if r < len(profile.rows):
                cell = profile.rows[r][c]
                if cell.dtype == 'number' and cell.value is not None:
                    below_vals.append(float(cell.value))

        if len(above_vals) >= 3 and len(below_vals) >= 3:
            total_columns_checked += 1
            
            # Simple statistical comparison
            above_mean = sum(above_vals) / len(above_vals)
            below_mean = sum(below_vals) / len(below_vals)
            
            above_max = max(above_vals)
            below_max = max(below_vals)
            
            # Prevent division by zero
            if above_mean == 0: above_mean = 0.0001
            if above_max == 0: above_max = 0.0001
            
            mean_ratio = below_mean / above_mean
            max_ratio = below_max / above_max
            
            # If means or maxes are off by more than an order of magnitude
            if mean_ratio > 10 or mean_ratio < 0.1 or max_ratio > 10 or max_ratio < 0.1:
                divergent_columns += 1
            elif 0.5 <= mean_ratio <= 2.0:
                similar_columns += 1

    if total_columns_checked == 0:
        return None

    if divergent_columns > 0:
        return HeuristicResult(
            name=HeuristicName.statistical_consistency,
            score=config.statistical_divergent_score,
            confidence=0.6,
            reason=f"{divergent_columns}/{total_columns_checked} numeric columns have divergent statistics",
            details={"divergent": divergent_columns, "checked": total_columns_checked}
        )
    elif similar_columns == total_columns_checked:
        return HeuristicResult(
            name=HeuristicName.statistical_consistency,
            score=config.statistical_similar_score,
            confidence=0.6,
            reason="Numeric columns show similar statistical distributions",
            details={"similar": similar_columns, "checked": total_columns_checked}
        )

    return None


def evaluate(
    candidate: BoundaryCandidate,
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> List[HeuristicResult]:
    """
    Run all value continuity heuristics and return a list of results.
    
    Args:
        candidate: The gap being evaluated.
        profile: The SheetProfile containing cell data.
        above_start: Starting row of the block above the gap.
        above_end: Ending row of the block above the gap.
        below_start: Starting row of the block below the gap.
        below_end: Ending row of the block below the gap.
    """
    results = []

    if candidate.direction != BoundaryDirection.HORIZONTAL:
        return results

    seq_result = _check_sequence_continuation(candidate, profile, above_start, above_end, below_start, below_end)
    if seq_result:
        results.append(seq_result)

    cat_result = _check_categorical_consistency(profile, above_start, above_end, below_start, below_end)
    if cat_result:
        results.append(cat_result)
        
    stat_result = _check_statistical_consistency(profile, above_start, above_end, below_start, below_end)
    if stat_result:
        results.append(stat_result)
    
    return results
