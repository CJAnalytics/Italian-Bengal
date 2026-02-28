"""LLM-as-Architect: AI-generated data cleaning code.

Generates a custom Python cleaning function per table using Gemini 2.5 Flash,
executes it in a sandboxed environment, and validates the result.

This module uses asyncio for non-blocking LLM calls and ThreadPoolExecutor
for isolated code execution (avoids ProcessPoolExecutor hang on Windows).
"""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from google import genai
from google.genai import types

from src.models.schemas import (
    ArchitectCodeGenResult,
    ArchitectValidationCheck,
    ArchitectValidationResult,
)

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

_SYSTEM_INSTRUCTION = """\
You are an expert Python Data Engineer specializing in Pandas.
Your goal is to write a ROBUST cleaning function `process_data(raw_text)` to transform raw CSV text into a clean DataFrame.

### INPUT DATA:
You will receive a sample of raw text (CSV/TSV format) and 'Hints' from a previous analysis stage.

### RESPONSE FORMAT:
You MUST return a JSON object:
{
  "class": "data" | "metadata",
  "reasoning": "Step-by-step analysis of the data structure (headers, footers, garbage chars)",
  "code": "The full Python code string",
  "delimiter": "," | "\\t" | "|" | ";"
}

### CRITICAL RULES FOR 'code':
1.  **Function Signature:** MUST start with `def process_data(raw_text):`.
2.  **Imports:** ONLY use `import pandas as pd`, `import numpy as np`, `import io`, `import re`.
3.  **Parsing:**
    * Use `pd.read_csv(io.StringIO(raw_text), ...)`
    * ALWAYS determine the correct `skiprows` if metadata exists at the top.
    * ALWAYS use `dtype=str` initially to preserve formatting (e.g. leading zeros), then convert types.
    * Use `on_bad_lines='skip'` for robustness.
4.  **Transformation Steps (Mandatory):**
    * **Headers:** Clean column names using vectorized methods ONLY. Ensure they are strings before calling `.str`.
      * **DO NOT** use list comprehensions for headers (they fail if columns are NaN).
      * **NEVER** assign `df.columns = [hardcoded, list, of, names]` — column count may differ from the hardcoded list.
      * **MANDATORY PATTERN:** `df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(r'[^a-z0-9]+', '_', regex=True).str.strip('_')`
    * **Structure:** Drop empty rows/cols: `dropna(how='all', axis=0)`.
    * **Types:**
        * Convert numeric columns (remove '$', ',', '%') -> `pd.to_numeric(df[col].astype(str).str.replace(r'[^0-9.\\-]', '', regex=True), errors='coerce')`.
        * Convert dates -> `pd.to_datetime(..., errors='coerce')`.
5.  **Constraints:**
    * Avoid explicit row-by-row loops; prefer vectorized Pandas methods.
    * NO external variables. Everything must be inside `process_data`.
    * **CRITICAL:** Use triple quotes `\"\"\"` for multi-line strings or regex patterns that might contain backslashes.
    * Return a `pd.DataFrame`.

### HINT UTILIZATION:
* If Hints contain "shape_type": "wide_pivoted", you MUST attempt to `melt` the dataframe to long format if obvious.
* If Hints contain "cross_tab_suspected": true, treat column headers as value labels.
* If Hints suggest the file is "metadata" class, double-check content is not a real table.
"""

_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "class": {"type": "string", "enum": ["data", "metadata"]},
        "reasoning": {"type": "string"},
        "code": {"type": "string"},
        "delimiter": {"type": "string"},
    },
    "required": ["class", "reasoning", "code", "delimiter"],
}

_SAFE_BUILTIN_NAMES = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "complex",
    "dict", "divmod", "enumerate", "filter", "float", "format",
    "frozenset", "getattr", "hasattr", "hash", "hex", "id", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max",
    "min", "next", "object", "oct", "ord", "pow", "print", "property",
    "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "str", "sum", "super", "tuple", "type", "vars", "zip",
    "True", "False", "None",
    "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError",
    "StopIteration", "RuntimeError", "Exception",
}

# Note: The sandbox allows datetime and math as a safe fallback, even though 
# the prompt specifically tells the LLM to "ONLY use" pandas, numpy, io, and re.
_ALLOWED_IMPORTS = {"pandas", "numpy", "io", "re", "datetime", "math"}

_DANGEROUS_PATTERNS = [
    r"__import__\s*\(",
    r"__class__",
    r"__subclasses__",
    r"__bases__",
    r"__mro__",
    r"globals\s*\(",
    r"locals\s*\(",
    r"breakpoint\s*\(",
    r"\bos\b\s*\.\s*\w+",
    r"\bsys\b\s*\.\s*\w+",
    r"\bsubprocess\b",
    r"\bshutil\b",
    r"\bpathlib\b",
    r"\bsocket\b",
    r"\brequests\b",
    r"\burllib\b",
]

# ---------------------------------------------------------------------------
# Sandboxed execution (Thread-level isolation)
# ---------------------------------------------------------------------------

class SandboxError(Exception):
    """Raised when sandbox execution fails or is blocked."""

class SandboxTimeout(SandboxError):
    """Raised when sandbox execution exceeds the time limit."""

def _make_restricted_import(allowed: set):
    """Return a custom __import__ that only permits whitelisted modules."""
    _real_import = builtins.__import__

    def _restricted_import(name, *args, **kwargs):
        top_level = name.split(".")[0]
        if top_level not in allowed:
            raise ImportError(
                f"Import of '{name}' is not allowed in the sandbox. "
                f"Allowed modules: {', '.join(sorted(allowed))}"
            )
        return _real_import(name, *args, **kwargs)

    return _restricted_import

def _scan_for_dangerous_patterns(code: str) -> Optional[str]:
    """Pre-scan code for dangerous patterns. Returns a message if found, else None."""
    for pattern in _DANGEROUS_PATTERNS:
        match = re.search(pattern, code)
        if match:
            return (
                f"Blocked: code contains dangerous pattern '{match.group()}'. "
                f"This is not allowed in the sandbox."
            )
    return None


def _ensure_process_data_function(code: str) -> str:
    """Ensure the code contains a proper process_data function definition.

    If the LLM returned bare statements or a differently-named function,
    wrap them in a process_data(raw_text) function that uses a safe fallback.
    """
    if not code or not code.strip():
        return ""

    # Unescape JSON string escapes that may still be present (aggressive unescape)
    if '\\n' in code and '\n' not in code:
        try:
            # Try to decode it as a JSON string to handle all escapes properly
            code = json.loads(f'"{code}"')
        except Exception:
            # Fallback to manual if it's not a simple string
            code = code.replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"').replace('\\\\', '\\')

    # Already has def process_data -- return as-is
    if re.search(r'^def\s+process_data\s*\(', code, re.MULTILINE):
        return code

    # Has a function def but not called process_data -- rename it
    fn_match = re.search(r'^(def\s+)(\w+)(\s*\()', code, re.MULTILINE)
    if fn_match:
        renamed = code[:fn_match.start(2)] + 'process_data' + code[fn_match.end(2):]
        return renamed

    # Bare code statements -- wrap in a function that uses a safe CSV parse
    # and hope the bare code was meant as the function body
    lines = code.strip().split('\n')
    indented = '\n'.join('    ' + line for line in lines)
    return f"def process_data(raw_text):\n{indented}"


def _run_sandboxed(code_str: str, raw_data: str) -> pd.DataFrame:
    """Execute LLM-generated code in a restricted namespace."""
    restricted_builtins = {}
    for name in _SAFE_BUILTIN_NAMES:
        val = getattr(builtins, name, None)
        if val is not None:
            restricted_builtins[name] = val

    restricted_builtins["__import__"] = _make_restricted_import(_ALLOWED_IMPORTS)

    def _blocked(name):
        def _raise(*a, **kw):
            raise SandboxError(f"'{name}' is not allowed in the sandbox.")
        return _raise

    restricted_builtins["open"] = _blocked("open")
    restricted_builtins["compile"] = _blocked("compile")
    restricted_builtins["input"] = _blocked("input")

    import datetime as _dt

    sandbox_globals: Dict[str, Any] = {
        "__builtins__": restricted_builtins,
        "pd": pd,
        "np": np,
        "io": io,
        "re": re,
        "datetime": _dt,
        "math": math,
    }

    try:
        exec(code_str, sandbox_globals)  # noqa: S102
        fn = sandbox_globals.get("process_data")
        if fn is None:
            raise SandboxError("Generated code does not define a 'process_data' function.")

        try:
            result = fn(raw_data)
        except ValueError as fn_exc:
            fn_exc_str = str(fn_exc)
            # Specific fallback: "Length mismatch" from incorrect df.columns assignment
            # Try re-running with a patched version that uses safe column normalisation instead
            if "Length mismatch" in fn_exc_str or "length mismatch" in fn_exc_str.lower():
                logger.warning(f"Column length mismatch in generated code; retrying with safe column normalisation.")
                safe_patch = (
                    "import re as _re\n"
                    "def _safe_norm_cols(df):\n"
                    "    df.columns = df.columns.astype(str).str.strip().str.lower()"
                    ".str.replace(r'[^a-z0-9]+','_',regex=True).str.strip('_')\n"
                    "    return df\n"
                )
                patched_code = safe_patch + code_str.replace(
                    "df.columns =", "df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(r'[^a-z0-9]+','_',regex=True).str.strip('_') #patched:"
                )
                try:
                    patched_globals = {**sandbox_globals}
                    exec(patched_code, patched_globals)  # noqa: S102
                    fn2 = patched_globals.get("process_data")
                    if fn2:
                        result = fn2(raw_data)
                        logger.info("Patched process_data succeeded after column length mismatch.")
                    else:
                        raise SandboxError("Patched code does not define 'process_data'.")
                except Exception as patch_exc:
                    error_msg = f"Error inside process_data: {fn_exc} (patched retry also failed: {patch_exc})"
                    logger.error(error_msg)
                    raise SandboxError(error_msg) from fn_exc
            else:
                error_msg = f"Error inside process_data: {fn_exc}"
                logger.error(f"Sandbox execution failed.\nCode:\n{code_str}\n{error_msg}")
                raise SandboxError(error_msg) from fn_exc
        except Exception as fn_exc:
            # Capture more context for debugging cleaning code failures
            error_msg = f"Error inside process_data: {fn_exc}"
            logger.error(f"Sandbox execution failed.\nCode:\n{code_str}\n{error_msg}")
            raise SandboxError(error_msg) from fn_exc

        if not isinstance(result, pd.DataFrame):
            raise SandboxError(f"process_data returned {type(result).__name__}, expected DataFrame.")

        return result
    except Exception as exc:
        if isinstance(exc, SandboxError):
            raise
        logger.error(f"Sandbox setup or execution failed.\nCode:\n{code_str}\nError: {exc}")
        raise SandboxError(f"Execution error: {exc}")

# ---------------------------------------------------------------------------
# LLMArchitect Class
# ---------------------------------------------------------------------------

class LLMArchitect:
    def __init__(self, model_id: str = "gemini-2.5-flash"):
        self.model_id = model_id
        self._initialized = False
        self._client: Optional[genai.Client] = None
        self._executor = ThreadPoolExecutor(max_workers=min(os.cpu_count() or 4, 8))

    def _ensure_init(self) -> bool:
        if self._initialized:
            return True

        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            logger.warning("Google AI initialization failed: missing GOOGLE_API_KEY. LLM features will be mocked.")
            return False

        try:
            self._client = genai.Client(api_key=api_key)
            self._initialized = True
            return True
        except Exception as e:
            logger.warning(f"Google AI initialization failed: {e}. LLM features will be mocked.")
            return False

    async def generate_cleaning_code_async(
        self,
        table_name: str,
        raw_sample: str,
        analysis_hints: Optional[Dict[str, Any]] = None,
        timeout: int = 60
    ) -> ArchitectCodeGenResult:
        hints_text = ""
        if analysis_hints:
            hints_text = f"\nHints: {json.dumps(analysis_hints, separators=(',', ':'), default=str)}"

        prompt = (
            f"Table: {table_name}{hints_text}\n\n"
            f"Raw sample (first ~15 rows):\n```\n{raw_sample}\n```\n\n"
            "Write process_data to clean this data."
        )

        if not self._ensure_init():
            return self._mock_result(table_name, prompt)

        try:
            config = types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=_RESPONSE_SCHEMA,
                temperature=0.0,
                max_output_tokens=8192,
            )

            response = await asyncio.wait_for(
                asyncio.to_thread(self._client.models.generate_content, model=self.model_id, contents=prompt, config=config),
                timeout=timeout
            )

            data = self._parse_response(response.text)

            um = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(um, "prompt_token_count", 0) or 0
            completion_tokens = getattr(um, "candidates_token_count", 0) or 0

            return ArchitectCodeGenResult(
                table_name=table_name,
                classification=data.get("classification", "data"),
                reasoning=data.get("reasoning", ""),
                generated_code=data.get("code", ""),
                delimiter=data.get("delimiter"),
                explanation=data.get("explanation", ""),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_text=prompt,
            )
        except asyncio.TimeoutError:
            logger.warning(f"LLM generation timed out for {table_name}")
            return ArchitectCodeGenResult(
                table_name=table_name,
                generated_code="",
                explanation=f"Code generation timed out after {timeout}s",
                prompt_text=prompt,
            )
        except Exception as exc:
            logger.warning(f"architect_code_gen_failed table={table_name} error={exc}")
            return ArchitectCodeGenResult(
                table_name=table_name,
                generated_code="",
                explanation=f"Code generation failed: {exc}",
                prompt_text=prompt,
            )

    async def repair_code_async(
        self,
        original_code: str,
        validation_result: ArchitectValidationResult,
        raw_sample: str,
        feedback: Optional[str] = None,
        attempt: int = 2,
        timeout: int = 45
    ) -> ArchitectCodeGenResult:
        failure_lines = [f"- {c.name}: {c.message}" for c in validation_result.checks if not c.passed]
        failures_text = "\n".join(failure_lines)
        feedback_text = f"\n\nUser feedback:\n{feedback}" if feedback else ""

        prompt = (
            f"Your previous cleaning code produced a result that failed validation:\n"
            f"{failures_text}\n\n"
            f"Original code:\n```python\n{original_code}\n```\n\n"
            f"Raw data sample:\n```\n{raw_sample}\n```"
            f"{feedback_text}\n\n"
            "Please fix the code to address these issues. "
            "Return the corrected function in the same JSON format."
        )

        if not self._ensure_init():
            return self._mock_result("", prompt, attempt=attempt, code=original_code)

        try:
            config = types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=_RESPONSE_SCHEMA,
                temperature=0.0,
                max_output_tokens=8192,
            )

            response = await asyncio.wait_for(
                asyncio.to_thread(self._client.models.generate_content, model=self.model_id, contents=prompt, config=config),
                timeout=timeout
            )

            data = self._parse_response(response.text)

            um = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(um, "prompt_token_count", 0) or 0
            completion_tokens = getattr(um, "candidates_token_count", 0) or 0

            return ArchitectCodeGenResult(
                table_name="",
                classification=data.get("classification", "data"),
                reasoning=data.get("reasoning", ""),
                generated_code=data.get("code", ""),
                delimiter=data.get("delimiter"),
                explanation=data.get("explanation", ""),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                attempt_number=attempt,
                prompt_text=prompt,
            )
        except Exception as exc:
            logger.error("architect_repair_failed", exc_info=True)
            return ArchitectCodeGenResult(
                table_name="",
                generated_code=original_code,
                explanation=f"Repair failed: {exc}",
                attempt_number=attempt,
                prompt_text=prompt,
            )

    async def execute_in_sandbox_async(
        self,
        code_str: str,
        raw_data: str,
        timeout: int = 30
    ) -> pd.DataFrame:
        """Execute generated code in a thread with restricted builtins."""
        danger = _scan_for_dangerous_patterns(code_str)
        if danger:
            raise SandboxError(danger)

        loop = asyncio.get_running_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(self._executor, _run_sandboxed, code_str, raw_data),
                timeout=timeout
            )
            return result
        except asyncio.TimeoutError:
            raise SandboxTimeout(f"Execution timed out after {timeout} seconds.")
        except Exception as exc:
            if isinstance(exc, SandboxError):
                raise
            raise SandboxError(f"Sandbox execution failed: {exc}")

    def _mock_result(self, table_name: str, prompt: str, attempt: int = 1, code: Optional[str] = None) -> ArchitectCodeGenResult:
        mock_code = code or (
            "def process_data(raw_text):\n"
            "    import pandas as pd\n"
            "    import io\n"
            "    try:\n"
            "        df = pd.read_csv(io.StringIO(raw_text), dtype=str, on_bad_lines='skip')\n"
            "        df.columns = df.columns.astype(str).str.strip().str.lower().str.replace(r'[^a-z0-9]', '_', regex=True)\n"
            "        df = df.dropna(how='all')\n"
            "        return df\n"
            "    except Exception:\n"
            "        return pd.DataFrame({'error': ['parsing_failed']})"
        )
        return ArchitectCodeGenResult(
            table_name=table_name,
            classification="data",
            generated_code=mock_code,
            delimiter=",",
            explanation="[MOCK] Google AI not initialized.",
            prompt_tokens=0,
            completion_tokens=0,
            prompt_text=prompt,
            attempt_number=attempt
        )

    def _parse_response(self, raw_text: str) -> dict:
        """Parse the LLM JSON response and ensure code is valid."""
        text = raw_text.strip()

        def _clean_result(d: dict) -> dict:
            if "class" in d:
                d["classification"] = d.pop("class")
            
            d.setdefault("reasoning", "")

            code = d.get("code", "")
            if isinstance(code, str):
                code = _ensure_process_data_function(code)
                d["code"] = code
            return d

        # Try direct JSON parse
        try:
            return _clean_result(json.loads(text))
        except json.JSONDecodeError:
            pass

        # If it contains text around the JSON, try to extract the JSON block
        json_match = re.search(r'(\{.*\})', text, re.DOTALL)
        if json_match:
            try:
                return _clean_result(json.loads(json_match.group(1)))
            except json.JSONDecodeError:
                pass

        # Strip markdown fences
        text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        try:
            return _clean_result(json.loads(text))
        except json.JSONDecodeError:
            pass

        # Regex fallback
        classification = "data"
        reasoning = ""
        code = ""
        delimiter = ""
        explanation = ""

        m_cls = re.search(r'"(?:classification|class)"\s*:\s*"([^"]+)"', text)
        if m_cls: classification = m_cls.group(1)

        m_rsn = re.search(r'"reasoning"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.DOTALL)
        if m_rsn: reasoning = m_rsn.group(1)

        m_exp = re.search(r'"explanation"\s*:\s*"([^"]*)"', text)
        if m_exp: explanation = m_exp.group(1)

        m_code = re.search(r'"code"\s*:\s*"((?:\\.|[^"\\])*)"', text, re.DOTALL)
        if m_code:
            code = m_code.group(1).rstrip('}" \t\n')

        m_del = re.search(r'"delimiter"\s*:\s*"([^"]*)"', text)
        if m_del: delimiter = m_del.group(1)

        logger.warning("architect_json_parse_fallback used")
        return _clean_result({
            "classification": classification,
            "reasoning": reasoning,
            "code": code,
            "delimiter": delimiter,
            "explanation": explanation
        })

# ---------------------------------------------------------------------------
# Validation & Synchronous Helpers (Legacy/Convenience)
# ---------------------------------------------------------------------------

def validate_result(result_df: pd.DataFrame, original_row_count: int) -> ArchitectValidationResult:
    """Run validation checks on the cleaned DataFrame."""
    checks: List[ArchitectValidationCheck] = []
    row_count = len(result_df)
    col_count = len(result_df.columns)
    columns = [str(c) for c in result_df.columns]

    checks.append(ArchitectValidationCheck(
        name="non_empty",
        passed=row_count > 0,
        message=f"Result has {row_count} rows." if row_count > 0 else "Result is empty.",
        severity="error",
    ))

    generic_pattern = re.compile(r"^(Unnamed[:\s]*\d*|col\d+|column[_\s]*\d+|field\d+|f\d+)$", re.IGNORECASE)
    generic_cols = [c for c in columns if generic_pattern.match(str(c))]
    checks.append(ArchitectValidationCheck(
        name="column_quality",
        passed=len(generic_cols) == 0,
        message="All columns have names." if not generic_cols else f"Generic names: {generic_cols[:5]}",
        severity="warning",
    ))

    col_ok = 2 <= col_count <= 200
    checks.append(ArchitectValidationCheck(
        name="column_count",
        passed=col_ok,
        message=f"Column count ({col_count}) ok." if col_ok else f"Count ({col_count}) out of range.",
        severity="error",
    ))

    if original_row_count > 0:
        ratio = row_count / original_row_count
        preservation_ok = 0.10 <= ratio <= 2.0
        checks.append(ArchitectValidationCheck(
            name="data_preservation",
            passed=preservation_ok,
            message=f"Ratio: {ratio:.1%}." if preservation_ok else f"Drastic change: {ratio:.1%}.",
            severity="warning",
        ))

    non_object = sum(1 for dt in result_df.dtypes if dt != object)
    checks.append(ArchitectValidationCheck(
        name="type_diversity",
        passed=non_object > 0 or col_count == 0,
        message=f"{non_object} non-object cols." if non_object > 0 else "All object types.",
        severity="warning",
    ))

    # #region agent log
    try:
        import json, time
        from pathlib import Path
        with open("debug-6a1791.log", "a") as f:
            f.write(json.dumps({"sessionId":"6a1791","hypothesisId":"1","location":"services/llm_architect.py:603","message":"Inspecting result_df columns","data":{"columns": list(result_df.columns.map(str)), "is_unique": result_df.columns.is_unique, "dtypes": str(result_df.dtypes)},"timestamp":int(time.time()*1000)}) + "\n")
            for c in result_df.columns:
                col_obj = result_df[c]
                f.write(json.dumps({"sessionId":"6a1791","hypothesisId":"1","location":"services/llm_architect.py:603","message":f"Inspecting column {c}","data":{"column": str(c), "type": str(type(col_obj))},"timestamp":int(time.time()*1000)}) + "\n")
    except Exception as e:
        with open("debug-6a1791.log", "a") as f:
            f.write(json.dumps({"sessionId":"6a1791","hypothesisId":"1","location":"services/llm_architect.py:603","message":"Logging failed","data":{"error": str(e)},"timestamp":int(time.time()*1000)}) + "\n")
    # #endregion

    all_passed = all(c.passed for c in checks if c.severity == "error")
    return ArchitectValidationResult(
        passed=all_passed,
        checks=checks,
        row_count_before=original_row_count,
        row_count_after=row_count,
        col_count_after=col_count,
        columns_after=columns,
        dtypes_after={str(c): str(result_df[c].dtype) for c in result_df.columns},
    )

_DEFAULT_ARCHITECT: Optional[LLMArchitect] = None

def get_architect() -> LLMArchitect:
    global _DEFAULT_ARCHITECT
    if _DEFAULT_ARCHITECT is None:
        _DEFAULT_ARCHITECT = LLMArchitect()
    return _DEFAULT_ARCHITECT

def generate_cleaning_code(table_name: str, raw_sample: str, hints: Optional[Dict] = None) -> ArchitectCodeGenResult:
    return asyncio.run(get_architect().generate_cleaning_code_async(table_name, raw_sample, hints))

def execute_in_sandbox(code: str, raw_data: str, timeout: int = 30) -> pd.DataFrame:
    return asyncio.run(get_architect().execute_in_sandbox_async(code, raw_data, timeout))

def repair_code(original_code: str, validation_result: ArchitectValidationResult, raw_sample: str, feedback: Optional[str] = None, attempt: int = 2) -> ArchitectCodeGenResult:
    return asyncio.run(get_architect().repair_code_async(original_code, validation_result, raw_sample, feedback, attempt))
