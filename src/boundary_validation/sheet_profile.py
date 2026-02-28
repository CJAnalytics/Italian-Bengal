"""
Sheet profile structure that caches formatting, values, and types across a worksheet
to enable fast boundary validation heuristics.
"""
from dataclasses import dataclass
from typing import Any, List

from openpyxl.worksheet.worksheet import Worksheet


@dataclass
class CellMeta:
    """Metadata and content cached for a single cell."""
    value: Any
    dtype: str  # 'text', 'number', 'date', 'bool', 'empty'
    is_bold: bool = False
    has_fill: bool = False
    has_border: bool = False
    font_size: float = 11.0


class SheetProfile:
    """
    2D grid of CellMeta objects built once from an openpyxl worksheet,
    allowing O(1) cell access and caching of types/formats.
    """
    def __init__(self, ws: Worksheet):
        self.rows: List[List[CellMeta]] = []
        self._build_profile(ws)

    def _build_profile(self, ws: Worksheet) -> None:
        """Read the worksheet cells and extract values, types, and formatting."""
        # Find maximum bounds
        max_col = ws.max_column if ws.max_column is not None else 0
        
        for row in ws.iter_rows():
            row_meta: List[CellMeta] = []
            
            for cell in row:
                # Value and Type
                val = cell.value
                dtype = 'empty'
                
                if val is not None:
                    if isinstance(val, bool):
                        dtype = 'bool'
                    elif isinstance(val, (int, float)):
                        dtype = 'number'
                    elif hasattr(val, 'date') or hasattr(val, 'time'):
                        dtype = 'date'
                    elif str(val).strip():
                        dtype = 'text'

                # Formatting (safeguard against styles missing)
                is_bold = False
                has_fill = False
                has_border = False
                font_size = 11.0

                try:
                    if hasattr(cell, 'font') and cell.font:
                        is_bold = bool(cell.font.bold)
                        font_size = float(cell.font.size) if cell.font.size is not None else 11.0
                    if hasattr(cell, 'fill') and cell.fill and getattr(cell.fill, 'fill_type', None):
                        has_fill = cell.fill.fill_type != 'none'
                    if hasattr(cell, 'border') and cell.border:
                        has_border = any([
                            getattr(cell.border.left, 'style', None) if hasattr(cell.border, 'left') else False,
                            getattr(cell.border.right, 'style', None) if hasattr(cell.border, 'right') else False,
                            getattr(cell.border.top, 'style', None) if hasattr(cell.border, 'top') else False,
                            getattr(cell.border.bottom, 'style', None) if hasattr(cell.border, 'bottom') else False
                        ])
                except Exception:
                    # Catch any style-related exceptions
                    pass

                row_meta.append(CellMeta(
                    value=val,
                    dtype=dtype,
                    is_bold=is_bold,
                    has_fill=has_fill,
                    has_border=has_border,
                    font_size=font_size
                ))
            
            # Pad the row to match the max columns width if needed
            while len(row_meta) < max_col:
                row_meta.append(CellMeta(None, 'empty'))
                
            self.rows.append(row_meta)
            
    def get_row_types(self, row_idx: int) -> List[str]:
        """Get the datatypes for all cells in a row."""
        if 0 <= row_idx < len(self.rows):
            return [cell.dtype for cell in self.rows[row_idx]]
        return []
        
    def get_col_types(self, col_idx: int, start_row: int, end_row: int) -> List[str]:
        """Get the datatypes for a column across a span of rows."""
        types = []
        for r in range(max(0, start_row), min(len(self.rows), end_row + 1)):
            if 0 <= col_idx < len(self.rows[r]):
                types.append(self.rows[r][col_idx].dtype)
        return types
        
    def get_row_formatting(self, row_idx: int) -> List[dict]:
        """Get formatting dictionaries for all cells in a row."""
        if 0 <= row_idx < len(self.rows):
            return [
                {
                    "is_bold": cell.is_bold,
                    "has_fill": cell.has_fill,
                    "has_border": cell.has_border,
                    "font_size": cell.font_size
                }
                for cell in self.rows[row_idx]
            ]
        return []
