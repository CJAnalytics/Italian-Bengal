"""
Data Region Detector — finds rectangular data regions within Excel sheets.

Given a raw sheet (loaded via openpyxl or as a DataFrame), this module
identifies distinct tabular areas by scanning for blank-row/column gaps,
separating title blocks, footnotes, and stacked/side-by-side tables.

Each detected region becomes its own DataFrame for downstream pipeline stages.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import structlog

from src.models.schemas import DataRegion
from src.boundary_validation import (
    evaluate_boundary,
    BoundaryCandidate,
    BoundaryDecision,
    BoundaryDirection,
    Decision,
    SheetProfile,
)

logger = structlog.get_logger(__name__)

# Minimum rows/columns for a region to be considered a data table
_MIN_DATA_ROWS = 2
_MIN_DATA_COLS = 2
_ROW_GAP_THRESHOLD = 1  # consecutive blank rows that split regions
_COL_GAP_THRESHOLD = 1  # consecutive blank cols that split regions
_HEADER_NON_NULL_FRACTION = 0.5


def detect_regions(
    sheet_df: pd.DataFrame,
    sheet_name: str,
    merged_ranges: Optional[List[Any]] = None,
    profile: Optional[SheetProfile] = None,
) -> List[Tuple[DataRegion, pd.DataFrame]]:
    """
    Detect rectangular data regions on a single sheet.

    Parameters
    ----------
    sheet_df : pd.DataFrame
        Raw sheet data (all cells, including blanks).
    sheet_name : str
        Name of the source sheet.
    merged_ranges : list, optional
        openpyxl MergedCellRange objects for the sheet.
    profile : SheetProfile, optional
        Pre-built SheetProfile for boundary validation heuristics.

    Returns
    -------
    list of (DataRegion, DataFrame)
        Each item is a metadata descriptor paired with the extracted table.
    """
    if sheet_df.empty:
        return []

    # _find_row_bands now uses _validate_and_merge_bands internally
    row_bands = _find_row_bands(sheet_df, profile)
    results: List[Tuple[DataRegion, pd.DataFrame]] = []

    for r_start, r_end in row_bands:
        band_df = sheet_df.iloc[r_start:r_end + 1].reset_index(drop=True)
        # Pass row offset so vertical heuristic can inspect the correct rows in SheetProfile
        col_bands = _find_col_bands(band_df, profile, row_offset=r_start)

        for c_start, c_end in col_bands:
            sub = band_df.iloc[:, c_start:c_end + 1].copy()
            region_info = _extract_table_from_sub(
                sub, sheet_name, r_start, c_start, merged_ranges
            )
            if region_info is not None:
                # We could potentially attach the `decisions` from validate_and_merge_bands to `region_info[0].boundary_decisions` here.
                results.append(region_info)

    logger.info(
        "regions_detected",
        sheet=sheet_name,
        count=len(results),
    )
    return results


def detect_regions_openpyxl(
    ws: Any,
    sheet_name: str,
) -> List[Tuple[DataRegion, pd.DataFrame]]:
    """
    Detect regions directly from an openpyxl Worksheet object,
    which provides access to merged cell metadata.

    Parameters
    ----------
    ws : openpyxl.worksheet.worksheet.Worksheet
        The openpyxl worksheet object.
    sheet_name : str
        Name of the sheet.

    Returns
    -------
    list of (DataRegion, DataFrame)
    """
    data = []
    for row in ws.iter_rows(values_only=True):
        data.append(list(row))

    if not data:
        return []

    max_cols = max(len(r) for r in data)
    for r in data:
        while len(r) < max_cols:
            r.append(None)

    df = pd.DataFrame(data)
    merged = list(ws.merged_cells.ranges) if ws.merged_cells else []

    _unmerge_cells(df, merged)
    
    # 1. Build SheetProfile in detect_regions_openpyxl() after unmerge, before gap scanning
    profile = SheetProfile(ws)

    return detect_regions(df, sheet_name, merged, profile=profile)


def _unmerge_cells(df: pd.DataFrame, merged_ranges: List[Any]) -> None:
    """Fill merged cell regions so every cell in the range has the value."""
    for mr in merged_ranges:
        min_row = mr.min_row - 1
        max_row = mr.max_row - 1
        min_col = mr.min_col - 1
        max_col = mr.max_col - 1
        if min_row < 0 or min_col < 0:
            continue
        if max_row >= len(df) or max_col >= len(df.columns):
            continue
        value = df.iloc[min_row, min_col]
        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                df.iloc[r, c] = value


def _find_row_bands(df: pd.DataFrame, profile: Optional[SheetProfile] = None) -> List[Tuple[int, int]]:
    """
    Split the sheet into horizontal bands separated by fully blank rows.
    Returns list of (start_row, end_row) inclusive.
    """
    n_rows = len(df)
    non_blank = np.array([
        df.iloc[i].notna().any() and not all(
            str(v).strip() == "" for v in df.iloc[i] if pd.notna(v)
        )
        for i in range(n_rows)
    ])

    bands: List[Tuple[int, int]] = []
    i = 0
    while i < n_rows:
        if non_blank[i]:
            start = i
            while i < n_rows and non_blank[i]:
                i += 1
            bands.append((start, i - 1))
        else:
            i += 1

    return _validate_and_merge_bands(bands, profile, direction=BoundaryDirection.HORIZONTAL)


def _find_col_bands(df: pd.DataFrame, profile: Optional[SheetProfile] = None, row_offset: int = 0) -> List[Tuple[int, int]]:
    """
    Split a horizontal band into vertical sub-regions separated by blank columns.
    Returns list of (start_col, end_col) inclusive.
    """
    n_cols = len(df.columns)
    non_blank = np.array([
        df.iloc[:, c].notna().any() and not all(
            str(v).strip() == "" for v in df.iloc[:, c] if pd.notna(v)
        )
        for c in range(n_cols)
    ])

    bands: List[Tuple[int, int]] = []
    i = 0
    while i < n_cols:
        if non_blank[i]:
            start = i
            while i < n_cols and non_blank[i]:
                i += 1
            bands.append((start, i - 1))
        else:
            i += 1

    # Keep track of the row context for vertical boundaries (useful in step 10)
    return _validate_and_merge_bands(bands, profile, direction=BoundaryDirection.VERTICAL, row_offset=row_offset)


def _validate_and_merge_bands(
    bands: List[Tuple[int, int]], 
    profile: Optional[SheetProfile], 
    direction: BoundaryDirection,
    row_offset: int = 0
) -> List[Tuple[int, int]]:
    """
    Merge adjacent bands using boundary validation heuristics.
    Falls back to simple gap distance if profile is not available.
    """
    if not bands:
        return bands
        
    merged = [bands[0]]
    for start, end in bands[1:]:
        prev_start, prev_end = merged[-1]
        
        # Calculate physical gap size
        gap_size = start - prev_end - 1
        
        # If we have a profile, use heuristics to decide
        if profile is not None:
            # Create a candidate for the gap
            # Note: For horizontal gaps, gap_start_row points to physical rows.
            # For vertical gaps, it points to physical columns. 
            # In _find_col_bands, the df passed is a horizontal slice, so `start` is the column index relative to 0.
            # For horizontal gaps, row_offset is 0 from df.
            # Let's adjust for clarity.
            candidate = BoundaryCandidate(
                gap_start_row=prev_end + 1,
                gap_end_row=start - 1,
                gap_size=gap_size,
                direction=direction
            )
            
            # Setup above/below boundaries for heuristic eval
            if direction == BoundaryDirection.HORIZONTAL:
                above_start = prev_start
                above_end = prev_end
                below_start = start
                below_end = end
            else:
                # For vertical bands, the parameters map to columns
                above_start = prev_start
                above_end = prev_end
                below_start = start
                below_end = end
            
            decision = evaluate_boundary(
                candidate=candidate,
                profile=profile,
                above_start=above_start,
                above_end=above_end,
                below_start=below_start,
                below_end=below_end
            )
            
            if decision.decision == Decision.MERGE:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
                
        # Fallback to simple logic if no profile (e.g., CSVs or older paths)
        else:
            gap_threshold = _ROW_GAP_THRESHOLD if direction == BoundaryDirection.HORIZONTAL else _COL_GAP_THRESHOLD
            if start - prev_end <= gap_threshold + 1:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
                
    return merged


def _extract_table_from_sub(
    sub: pd.DataFrame,
    sheet_name: str,
    abs_row_offset: int,
    abs_col_offset: int,
    merged_ranges: Optional[List[Any]] = None,
) -> Optional[Tuple[DataRegion, pd.DataFrame]]:
    """
    Given a candidate rectangular block, return a raw DataFrame with generic
    column names.  The detected "header row" is recorded in the DataRegion
    metadata but is kept as data — the Analyze stage decides the real header.
    """
    if sub.shape[0] < _MIN_DATA_ROWS or sub.shape[1] < _MIN_DATA_COLS:
        return None

    # -- Trim leading/trailing fully-empty columns from the entire block ------
    is_col_empty = []
    for c in range(len(sub.columns)):
        col = sub.iloc[:, c]
        is_empty = col.apply(lambda x: str(x).strip() == "" if pd.notna(x) else True).all()
        is_col_empty.append(is_empty)

    if all(is_col_empty):
        return None

    first_valid_col = 0
    while first_valid_col < len(is_col_empty) and is_col_empty[first_valid_col]:
        first_valid_col += 1

    last_valid_col = len(is_col_empty) - 1
    while last_valid_col >= 0 and is_col_empty[last_valid_col]:
        last_valid_col -= 1

    if first_valid_col > 0 or last_valid_col < len(is_col_empty) - 1:
        sub = sub.iloc[:, first_valid_col : last_valid_col + 1].copy()
        abs_col_offset += first_valid_col

    if sub.shape[1] < _MIN_DATA_COLS:
        return None

    # -- Detect the probable header row (for metadata only) -------------------
    header_idx = _detect_header_row(sub)
    has_title = header_idx > 0
    title_rows_trimmed = header_idx
    has_multi_header = _detect_multi_level_header(sub, header_idx)

    # -- Build the output DataFrame: include ALL rows from the block ----------
    # Use generic column names; the Analyze stage will determine the real header.
    n_cols = sub.shape[1]
    generic_cols = [f"Column_{i + 1}" for i in range(n_cols)]

    data_df = sub.copy()
    data_df.columns = generic_cols
    data_df = data_df.reset_index(drop=True)

    # -- Trim trailing footnote rows ------------------------------------------
    footnote_rows = _detect_footnote_rows(data_df)
    has_footnotes = footnote_rows > 0
    if footnote_rows > 0:
        data_df = data_df.iloc[:-footnote_rows].reset_index(drop=True)

    if len(data_df) < 1:
        return None

    has_total_rows = _detect_total_rows(data_df)

    # -- Build region metadata ------------------------------------------------
    region = DataRegion(
        region_id=str(uuid.uuid4())[:8],
        sheet_name=sheet_name,
        start_row=abs_row_offset,
        start_col=abs_col_offset,
        end_row=abs_row_offset + len(data_df) - 1,
        end_col=abs_col_offset + n_cols - 1,
        header_row=abs_row_offset + header_idx,
        row_count=len(data_df),
        col_count=n_cols,
        column_names=generic_cols,
        has_multi_level_header=has_multi_header,
        has_title_block=has_title,
        has_footnotes=has_footnotes,
        has_total_rows=has_total_rows,
        title_rows_trimmed=title_rows_trimmed,
        footnote_rows_trimmed=footnote_rows,
        boundary_decisions=[], # Could be populated with specific decisions that isolated this region
    )
    
    return region, data_df


def _detect_header_row(sub: pd.DataFrame) -> int:
    """
    Find the most likely header row: the first row where > 50% of cells
    are non-null strings (not purely numeric).
    """
    for i in range(min(len(sub), 10)):
        row = sub.iloc[i]
        non_null_vals = [v for v in row if pd.notna(v) and str(v).strip()]
        if not non_null_vals:
            continue

        frac_non_null = len(non_null_vals) / len(row)
        if frac_non_null < _HEADER_NON_NULL_FRACTION:
            continue

        string_count = sum(
            1 for v in non_null_vals
            if isinstance(v, str) and not _is_pure_number(v)
        )
        if string_count / len(non_null_vals) > 0.4:
            return i

    return 0


def _detect_multi_level_header(sub: pd.DataFrame, header_idx: int) -> bool:
    """Check if there's a second header-like row immediately above or below the header."""
    if header_idx > 0:
        row_above = sub.iloc[header_idx - 1]
        non_null = sum(1 for v in row_above if pd.notna(v) and str(v).strip())
        if non_null >= 2:
            string_count = sum(
                1 for v in row_above
                if pd.notna(v) and isinstance(v, str) and not _is_pure_number(str(v))
            )
            if string_count >= 2:
                return True
    return False


def _detect_footnote_rows(data_df: pd.DataFrame) -> int:
    """
    Count trailing rows that look like footnotes: text in columns
    that are otherwise numeric, or rows that are mostly blank.
    """
    if len(data_df) < 3:
        return 0

    numeric_cols = data_df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [c for c in data_df.columns if c not in numeric_cols]

    footnote_count = 0
    for i in range(len(data_df) - 1, max(len(data_df) - 6, -1), -1):
        row = data_df.iloc[i]

        non_null_count = sum(1 for v in row if pd.notna(v) and str(v).strip())
        if non_null_count <= 1 and len(data_df.columns) > 2:
            footnote_count += 1
            continue

        if numeric_cols:
            num_vals = row[numeric_cols]
            num_non_null = sum(1 for v in num_vals if pd.notna(v))
            if num_non_null == 0 and non_null_count > 0:
                footnote_count += 1
                continue

        break

    return footnote_count


def _detect_total_rows(data_df: pd.DataFrame) -> bool:
    """Check if the last few rows contain 'total' or 'grand total' labels."""
    check_rows = min(3, len(data_df))
    for i in range(len(data_df) - check_rows, len(data_df)):
        row = data_df.iloc[i]
        for v in row:
            if pd.notna(v) and isinstance(v, str):
                lower = v.strip().lower()
                if lower in ("total", "grand total", "subtotal", "totals"):
                    return True
    return False


def _make_column_names(header_row: pd.Series) -> List[str]:
    """Convert a header row into clean column name strings."""
    names: List[str] = []
    seen: Dict[str, int] = {}
    for v in header_row:
        if pd.isna(v) or str(v).strip() == "":
            name = "unnamed"
        else:
            name = str(v).strip()
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    return names


def _is_pure_number(s: str) -> bool:
    """Check if a string is purely numeric (int or float)."""
    try:
        float(s.replace(",", "").replace("$", "").replace("%", ""))
        return True
    except (ValueError, AttributeError):
        return False
