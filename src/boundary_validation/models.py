"""
Pydantic models for region boundary validation.
These models represent the heuristics used to decide whether an empty row/column gap
actually splits two distinct tables, or just separates rows within a single table.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HeuristicName(str, Enum):
    """Names of all supported boundary validation heuristics."""
    gap_analysis = "gap_analysis"
    column_structure = "column_structure"
    header_detection = "header_detection"
    value_continuity = "value_continuity"
    sequence_continuation = "sequence_continuation"
    categorical_consistency = "categorical_consistency"
    statistical_consistency = "statistical_consistency"
    horizontal_detection = "horizontal_detection"


class BoundaryDirection(str, Enum):
    """Direction of the gap being evaluated."""
    HORIZONTAL = "horizontal"  # Empty rows spanning across columns
    VERTICAL = "vertical"      # Empty columns spanning down rows


class Decision(str, Enum):
    """The final action to take on the candidate gap."""
    SPLIT = "SPLIT"
    MERGE = "MERGE"


class HeuristicResult(BaseModel):
    """Result of a single heuristic check."""
    name: HeuristicName
    score: float = Field(..., description="Positive score = SPLIT signal, Negative = MERGE signal")
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str
    details: Optional[Dict[str, Any]] = None


class BoundaryCandidate(BaseModel):
    """A gap detected between two data blocks, proposed as a potential boundary."""
    # Note: Named "row" for continuity with the spec, but applies to columns for vertical gaps.
    gap_start_row: int = Field(..., ge=0)
    gap_end_row: int = Field(..., ge=0)
    gap_size: int = Field(..., ge=1)
    direction: BoundaryDirection


class BoundaryDecision(BaseModel):
    """Final decision after aggregating all heuristic results."""
    candidate: BoundaryCandidate
    heuristic_results: List[HeuristicResult] = Field(default_factory=list)
    total_score: float
    threshold: float
    decision: Decision

    def summary(self) -> str:
        """Return a human-readable audit trail of the boundary decision."""
        details = [f"{r.name.value} ({r.score:+.1f})" for r in self.heuristic_results]
        heuristics_str = ", ".join(details) if details else "none"
        gap_type = "row" if self.candidate.direction == BoundaryDirection.HORIZONTAL else "col"
        start = self.candidate.gap_start_row
        end = self.candidate.gap_end_row
        
        return (
            f"[{self.decision.value}] {self.candidate.direction.value.title()} "
            f"gap at {gap_type}s {start}-{end} "
            f"(Score: {self.total_score:+.1f} / Threshold: {self.threshold}). "
            f"Heuristics applied: {heuristics_str}"
        )
