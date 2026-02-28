"""
Scoring engine that aggregates heuristic results to make a final boundary decision.
"""
import logging
from typing import List

from .config import config
from .models import BoundaryCandidate, BoundaryDecision, BoundaryDirection, Decision, HeuristicResult
from .sheet_profile import SheetProfile
from .heuristics import column_structure, gap_analysis, header_detection, horizontal_detection, value_continuity

logger = logging.getLogger(__name__)


def evaluate_boundary(
    candidate: BoundaryCandidate,
    profile: SheetProfile,
    above_start: int,
    above_end: int,
    below_start: int,
    below_end: int
) -> BoundaryDecision:
    """
    Run all applicable heuristics for a boundary candidate and aggregate the results.
    
    Args:
        candidate: The gap being evaluated.
        profile: The SheetProfile containing cell data.
        above_start: Starting row of the block above the gap.
        above_end: Ending row of the block above the gap.
        below_start: Starting row of the block below the gap.
        below_end: Ending row of the block below the gap.
        
    Returns:
        BoundaryDecision containing the aggregated score and SPLIT/MERGE decision.
    """
    results: List[HeuristicResult] = []

    # Run horizontal gap heuristics (row gaps)
    if candidate.direction == BoundaryDirection.HORIZONTAL:
        # Gap Analysis
        results.append(gap_analysis.evaluate(
            candidate, profile, above_start, above_end, below_start, below_end
        ))
        
        # Column Structure
        results.append(column_structure.evaluate(
            candidate, profile, above_start, above_end, below_start, below_end
        ))
        
        # Header Detection
        results.append(header_detection.evaluate(
            candidate, profile, above_start, above_end, below_start, below_end
        ))
        
        # Value Continuity (returns list)
        results.extend(value_continuity.evaluate(
            candidate, profile, above_start, above_end, below_start, below_end
        ))
        
    # Run vertical gap heuristics (column gaps)
    elif candidate.direction == BoundaryDirection.VERTICAL:
        # Run Horizontal Detection
        results.append(horizontal_detection.evaluate(
            candidate, profile, above_start, above_end, below_start, below_end
        ))

    # Aggregate scores applying configured weights
    total_score = 0.0
    for r in results:
        weight = config.weights.get(r.name, 1.0)
        weighted_score = r.score * weight
        total_score += weighted_score
        
    # Make decision
    decision_val = Decision.SPLIT if total_score >= config.threshold else Decision.MERGE
    
    decision = BoundaryDecision(
        candidate=candidate,
        heuristic_results=results,
        total_score=total_score,
        threshold=config.threshold,
        decision=decision_val
    )
    
    # Log the summary at INFO level
    logger.info(decision.summary())
    
    return decision
