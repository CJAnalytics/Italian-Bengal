"""
Configuration tunables for boundary validation heuristics.
"""
from dataclasses import dataclass, field
from typing import Dict

from .models import HeuristicName


@dataclass
class BoundaryConfig:
    """All tunable parameters for boundary heuristics."""
    
    threshold: float = 25.0
    
    weights: Dict[HeuristicName, float] = field(default_factory=lambda: {
        HeuristicName.column_structure: 1.2,
        HeuristicName.gap_analysis: 1.0,
        HeuristicName.header_detection: 1.0,
        HeuristicName.value_continuity: 1.0,
        HeuristicName.sequence_continuation: 1.0,
        HeuristicName.categorical_consistency: 1.0,
        HeuristicName.statistical_consistency: 0.7,
        HeuristicName.horizontal_detection: 1.0,
    })

    # Gap Analysis
    gap_size_1_score: float = 10.0
    gap_size_2_score: float = 20.0
    gap_size_3_plus_score: float = 30.0
    multi_row_gap_bonus: float = 10.0  # As specifically requested in the spec
    partial_gap_penalty: float = 0.5   # Penalty factor for partially populated gaps
    
    # Column Structure
    col_count_change: float = 25.0
    col_type_change: float = 15.0
    col_identical: float = -20.0
    col_alignment_shift: float = 10.0
    
    # Header Detection
    text_density_threshold: float = 0.7
    numeric_density_threshold: float = 0.7
    header_row_score: float = 20.0
    bold_row: float = 10.0
    fill_change: float = 10.0
    unique_strings_score: float = 5.0
    
    # Value Continuity
    sequence_continue: float = -15.0
    sequence_reset: float = 15.0
    
    jaccard_high: float = 0.5
    jaccard_high_score: float = -10.0
    jaccard_low: float = 0.1
    jaccard_low_score: float = 10.0
    
    statistical_similar_score: float = -10.0
    statistical_divergent_score: float = 10.0

    log_level: str = "INFO"


# Global singleton for tunables
config = BoundaryConfig()
