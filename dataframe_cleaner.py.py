"""
Universal DataFrame Cleaner
============================
Cleans any DataFrame regardless of column count or dtype mix.
Handles: strings, integers, floats, dates, booleans, categoricals.

Author  : Data Engineering Utility
Version : 3.0.0

Supported input formats  : CSV, TSV, Excel (.xlsx/.xls), JSON, Parquet
Supported output formats : CSV (default), Excel, JSON, Parquet

Column type routing (automatic, no configuration needed):
  - datetime columns       → NaT filled with default date
  - boolean columns        → nulls filled with False
  - integer columns        → nulls filled with 0, cast to Int64
  - float columns          → whole-number floats cast to Int64;
                             decimal floats kept as float64
  - ID-type float columns  → decimal truncated, cast to Int64
  - phone-type columns     → zero-padded string (preserves leading zeros)
  - email columns          → lowercase + strip only (@ and . preserved)
  - boolean-as-object      → parsed to proper bool dtype
  - numeric-as-string      → surrounding quotes stripped, cast to Int64
  - date-as-string         → auto-parsed to datetime64
  - general text           → title-case, apostrophes preserved

Pre-processing (always applied before column cleaning):
  - Duplicate pandas-renamed columns (e.g. col.1, col.2) are dropped
  - Column names are normalized to lowercase_snake_case
  - Fully duplicate rows are removed
"""

import re
import logging
import pandas as pd
import numpy as np
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Logging setup
# Outputs timestamped INFO/ERROR messages to console during cleaning.
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Default fill values
# Used when a null is encountered and no override is provided by the caller.
# Override via the fill_values parameter in clean_dataframe().
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_FILL: dict = {
    "string":   "NA",
    "integer":  0,
    "float":    0.0,
    "date":     "1900-01-01",
    "bool":     False,
    "category": "NA",
}


# ──────────────────────────────────────────────────────────────────────────────
# Compiled regex patterns and value sets
# Pre-compiled for performance when applied across many rows.
# ──────────────────────────────────────────────────────────────────────────────

# Matches email-related column names (email, e_mail, mail, etc.)
_EMAIL_PATTERN = re.compile(r"\b(email|e_mail|e-mail|mail)\b", re.IGNORECASE)

# Matches phone-related column names (mobile, phone, tel, fax, etc.)
_PHONE_KEYWORDS = re.compile(
    r"\b(mobile|phone|contact|tel|fax|whatsapp|cell)\b",
    re.IGNORECASE,
)

# String values that represent True and False for boolean detection
_BOOL_TRUE_VALS  = {"true", "yes", "1", "y", "t", "on"}
_BOOL_FALSE_VALS = {"false", "no", "0", "n", "f", "off"}

# String values that represent null/missing data in text columns
_NULL_STRINGS = {"nan", "none", "null", "na", "n/a", r"n\a", "<na>", ""}


# ──────────────────────────────────────────────────────────────────────────────
# Column type detection helpers
# Each function inspects a column's name and/or values to classify it.
# These drive the routing logic in clean_dataframe().
# ──────────────────────────────────────────────────────────────────────────────

def _is_email_column(col_name: str, series: pd.Series) -> bool:
    """
    Returns True if the column is an email column.
    Detection is based on column name match first, then falls back to
    checking whether more than 50% of non-null values contain '@'.
    """
    if _EMAIL_PATTERN.search(col_name):
        return True
    non_null = series.dropna().astype(str)
    if len(non_null) == 0:
        return False
    return non_null.str.contains("@", regex=False).mean() >= 0.5


def _is_phone_column(series: pd.Series, col_name: str) -> bool:
    """
    Returns True if the column holds phone/mobile numbers.
    Triggers on phone keyword in name, or when 60%+ of values are
    7-to-15 digit numbers. Short IDs (e.g. 4-digit customer_id) are excluded.
    """
    if _PHONE_KEYWORDS.search(col_name):
        return True
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null.str.replace(r"\.0+$", "", regex=True)
    non_null = non_null.str.replace(r'^["\']|["\']$', "", regex=True)
    if len(non_null) == 0:
        return False
    digit_pct = non_null.str.match(r"^\d{7,15}$").sum() / len(non_null)
    return digit_pct >= 0.6


def _is_id_column(col_name: str) -> bool:
    """
    Returns True if the column is an ID or code column based on name tokens.
    Examples: customer_id, order_no, emp_code, invoice_num, txn_ref, etc.
    Uses token splitting on underscore/dash/space so that 'customer_id'
    correctly matches 'id' as a token (word-boundary regex fails on underscores).
    ID columns always store whole numbers — any decimal is treated as a
    data entry mistake and will be truncated.
    """
    tokens = set(re.split(r'[_\-\s]+', col_name.lower()))
    id_tokens = {'id', 'code', 'no', 'num', 'number', 'emp', 'order',
                 'account', 'ref', 'record', 'seq', 'serial',
                 'ticket', 'invoice', 'txn', 'trans', 'key', 'pk', 'fk'}
    return bool(tokens & id_tokens)


def _is_bool_object_column(series: pd.Series) -> bool:
    """
    Returns True if an object-dtype column actually holds boolean data.
    This happens when True/False values are mixed with None, causing Pandas
    to store the column as object instead of bool. Checks that every
    non-null value belongs to the known true/false string sets.
    """
    non_null = series.dropna().astype(str).str.strip().str.lower()
    if len(non_null) == 0:
        return False
    return bool(non_null.isin(_BOOL_TRUE_VALS | _BOOL_FALSE_VALS).all())


def _is_whole_number_float(series: pd.Series) -> bool:
    """
    Returns True if a float64 column contains only whole numbers (no decimals).
    This typically happens when an integer column has NaN values — Pandas
    cannot store NaN in int64, so it upcasts the whole column to float64.
    e.g. [1001.0, NaN, 1003.0] → should be Int64 [1001, 0, 1003].
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    return bool((non_null % 1 == 0).all())


def _is_numeric_string_column(series: pd.Series) -> bool:
    """
    Returns True if an object/str column is entirely numeric after cleaning.
    Handles values like '"458991599"' (with surrounding quotes) or '  123  '
    (with extra whitespace) that should be integers, not strings.
    Requires 90%+ of non-null values to parse as numbers.
    """
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null.str.replace(r'^["\']|["\']$', "", regex=True).str.strip()
    non_null = non_null.str.replace(r"\.0+$", "", regex=True)
    if len(non_null) == 0:
        return False
    return non_null.str.match(r"^-?\d+(\.\d+)?$").mean() >= 0.90


# ──────────────────────────────────────────────────────────────────────────────
# Per-column cleaning functions
# Each function handles one data type or special column category.
# They are called by the routing logic in clean_dataframe().
# ──────────────────────────────────────────────────────────────────────────────

def _strip_quotes(value: str) -> str:
    """
    Removes surrounding single or double quotes from a string value.
    Also strips surrounding whitespace.
    e.g. '"458991599"' → '458991599', '  hello  ' → 'hello'
    """
    if not isinstance(value, str):
        return value
    return re.sub(r'^["\'\s]+|["\'\s]+$', "", value)


def _clean_text(value: str) -> str:
    """
    Normalises general text values for consistent storage:
      1. Separator characters (-, _, /, |, .) are replaced with a space
      2. All non-alphanumeric characters are removed, except apostrophes
         (so "Dead Man's Chest" stays intact, not "Dead Mans Chest")
      3. Multiple consecutive spaces are collapsed to a single space
      4. Result is Title Cased
    e.g. 'PUNE_city'  → 'Pune City'
         'rushikesh-ghate:' → 'Rushikesh Ghate'
         "dead man's chest" → "Dead Man'S Chest"
    """
    if not isinstance(value, str):
        return value
    value = re.sub(r"[-_./\\|]+", " ", value)
    value = re.sub(r"[^a-zA-Z0-9\s\']", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value.title()


def _clean_email(value: str) -> str:
    """
    Cleans an email value — lowercase and strip whitespace only.
    Does NOT remove @ or . symbols, and does NOT apply title-case.
    e.g. '  Rushikesh@Gmail.COM  ' → 'rushikesh@gmail.com'
    """
    if not isinstance(value, str):
        return value
    return value.strip().lower()


def _zero_pad_null_numeric(series: pd.Series) -> pd.Series:
    """
    Converts a phone/mobile number column to zero-padded strings.
    Required because phone numbers stored with NaN in the source get
    coerced to float64 by Pandas, producing values like 9.85e+09 or 9850521052.0.

    Steps:
      1. Strip '.0' float artifact and surrounding quotes from each value
      2. Determine expected digit length from the most common length (mode)
         of non-null values in the column
      3. Replace null / zero / blank entries with a zero-string of that length
         e.g. expected_len=10 → '0000000000'
    """
    def to_clean_str(x):
        if pd.isna(x):
            return None
        s = str(x).strip()
        s = re.sub(r'^["\']|["\']$', "", s)   # remove surrounding quotes
        s = re.sub(r"\.0+$", "", s)            # remove .0 float artifact
        return s if s not in ("nan", "None", "") else None

    as_str     = series.apply(to_clean_str)
    digit_vals = as_str.dropna()
    digit_vals = digit_vals[digit_vals.str.match(r"^\d+$")]

    # Infer expected number length from the most common length in the column
    expected_len = int(digit_vals.str.len().mode()[0]) if not digit_vals.empty else 10
    zero_fill    = "0" * expected_len

    def fix(val):
        if val is None or str(val).strip() in ("", "0", "nan", "None"):
            return zero_fill
        s = re.sub(r"\.0+$", "", re.sub(r'^["\']|["\']$', "", str(val).strip()))
        return s if s else zero_fill

    return as_str.apply(fix)


def _clean_string_column(series: pd.Series, fill_value: str = "NA") -> pd.Series:
    """
    Cleans a general text/string column:
      1. Strip surrounding quotes from every value
      2. Replace known null-sentinel strings (nan, none, null, na, n/a, etc.) with NaN
      3. Apply _clean_text(): separator→space, remove specials, title-case
      4. Fill remaining NaN with fill_value (default 'NA')
    """
    cleaned = series.copy().astype(str)
    cleaned = cleaned.apply(_strip_quotes)           # remove surrounding quotes
    cleaned = cleaned.str.strip()
    cleaned = cleaned.apply(                         # replace null sentinels with NaN
        lambda x: np.nan if x.lower() in _NULL_STRINGS else x
    )
    cleaned = cleaned.apply(lambda x: _clean_text(x) if pd.notna(x) else x)
    return cleaned.fillna(fill_value)


def _clean_email_column(series: pd.Series, fill_value: str = "NA") -> pd.Series:
    """
    Cleans an email column — lowercase and strip only.
    Email structure (@ and . symbols) is fully preserved.
    Null sentinels are replaced with fill_value.
    """
    cleaned = series.copy().astype(str)
    cleaned = cleaned.str.strip()
    cleaned = cleaned.apply(
        lambda x: np.nan if x.lower() in _NULL_STRINGS else x
    )
    cleaned = cleaned.apply(lambda x: _clean_email(x) if pd.notna(x) else x)
    return cleaned.fillna(fill_value)


def _clean_bool_object_column(series: pd.Series, fill_value: bool = False) -> pd.Series:
    """
    Converts an object column that holds boolean-like strings into a proper
    bool dtype. Handles mixed-case variants: 'True', 'TRUE', 'yes', 'Y', '1', etc.
    Null values are filled with fill_value (default False).
    """
    def parse(val):
        if pd.isna(val) or str(val).strip().lower() in ("nan", "none", ""):
            return fill_value
        return str(val).strip().lower() in _BOOL_TRUE_VALS
    return series.apply(parse).astype(bool)


def _clean_integer_column(series: pd.Series, is_phone: bool = False,
                           fill_value: int = 0) -> pd.Series:
    """
    Cleans an integer column.
    If it's a phone column → delegates to _zero_pad_null_numeric() for
    zero-padded string output.
    Otherwise → coerces to numeric, fills nulls with fill_value, casts to Int64.
    Int64 (nullable integer) is used instead of int64 to support NaN-safe operations.
    """
    if is_phone:
        return _zero_pad_null_numeric(series)
    cleaned = pd.to_numeric(series, errors="coerce").fillna(fill_value)
    try:
        return cleaned.astype("Int64")
    except Exception:
        return cleaned.astype(int)


def _clean_float_column(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """
    Cleans a float column with real decimal values (e.g. salary, imdb_score).
    Coerces non-numeric values to NaN, then fills NaN with fill_value.
    Column stays as float64 — decimal precision is intentionally preserved.
    """
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)


def _clean_numeric_string_column(series: pd.Series,
                                  fill_value: int = 0) -> pd.Series:
    """
    Cleans a string column that contains numeric data with surrounding quotes.
    e.g. A gross revenue column where one row has '"458991599"' instead of 458991599.
    Steps:
      1. Strip surrounding quotes and whitespace
      2. Strip '.0' float artifacts
      3. Coerce to numeric, fill NaN with fill_value, cast to Int64
    """
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(r'^["\']|["\']$', "", regex=True).str.strip()
    cleaned = cleaned.str.replace(r"\.0+$", "", regex=True)
    numeric = pd.to_numeric(cleaned, errors="coerce").fillna(fill_value)
    try:
        return numeric.astype("Int64")
    except Exception:
        return numeric


def _clean_date_column(series: pd.Series, fill_value: str = "1900-01-01",
                        date_format: Optional[str] = None) -> pd.Series:
    """
    Cleans a datetime column or a string column with date-like values.
    Unparseable values are coerced to NaT, then filled with fill_value timestamp.
    If date_format is provided (e.g. '%d/%m/%Y'), it is used for parsing;
    otherwise Pandas auto-infers the format.
    """
    return pd.to_datetime(
        series, errors="coerce", format=date_format
    ).fillna(pd.Timestamp(fill_value))


def _clean_bool_column(series: pd.Series, fill_value: bool = False) -> pd.Series:
    """
    Cleans a native bool column.
    Fills any null values with fill_value (default False) and ensures dtype is bool.
    """
    return series.fillna(fill_value).astype(bool)


def _clean_category_column(series: pd.Series, fill_value: str = "NA") -> pd.Series:
    """
    Cleans a categorical column by treating each category label as a string.
    Applies the same text cleaning as _clean_string_column(), then re-casts
    back to 'category' dtype to preserve memory efficiency.
    """
    return _clean_string_column(series.astype(str), fill_value).astype("category")


# ──────────────────────────────────────────────────────────────────────────────
# DataFrame-level pre-processing
# Applied once to the whole DataFrame before any per-column cleaning begins.
# Handles structural issues: duplicate columns, inconsistent naming, duplicate rows.
# ──────────────────────────────────────────────────────────────────────────────

def _preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies three structural fixes to the DataFrame before column cleaning:

    1. Drop pandas auto-renamed duplicate columns
       When a source file has two columns with the same name, Pandas renames
       the second one as 'col_name.1', 'col_name.2', etc. These are detected
       by the pattern '<base_name>.<number>' and dropped.
       e.g. ['title_year', 'title_year.1'] → ['title_year']

    2. Normalize column names to lowercase_snake_case
       Removes inconsistent casing (DIRECTOR_, ACTOR_, Cast_Total_) and
       normalizes all names to a consistent format.
       e.g. 'DIRECTOR_facebook_likes' → 'director_facebook_likes'
            'Cast Total facebook likes' → 'cast_total_facebook_likes'

    3. Remove fully duplicate rows
       Rows where every column value is identical are dropped, keeping the
       first occurrence.
    """
    result = df

    # Step 1: Drop duplicate columns created by Pandas on read (col.1, col.2)
    existing = set(result.columns)
    to_drop  = [
        col for col in result.columns
        if re.match(r'^(.+)\.\d+$', col)
        and re.match(r'^(.+)\.\d+$', col).group(1) in existing
    ]
    if to_drop:
        result = result.drop(columns=to_drop)
        logger.info(f"  Dropped duplicate columns: {to_drop}")

    # Step 2: Normalize all column names → lowercase_snake_case
    result.columns = (
        result.columns
        .str.strip()
        .str.lower()
        .str.replace(r'[\s]+', '_', regex=True)   # spaces → underscore
        .str.replace(r'[^a-z0-9_]', '', regex=True)  # remove special chars
        .str.replace(r'_+', '_', regex=True)       # collapse multiple underscores
        .str.strip('_')                            # remove leading/trailing underscore
    )

    # Step 3: Remove fully duplicate rows
    dupes = result.duplicated().sum()
    if dupes:
        result = result.drop_duplicates()
        logger.info(f"  Removed {dupes} duplicate row(s)")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Master cleaner — main public API
# ──────────────────────────────────────────────────────────────────────────────

def clean_dataframe(
    df: pd.DataFrame,
    fill_values: Optional[dict] = None,
    date_format: Optional[str] = None,
    inplace: bool = False,
    log_summary: bool = True,
) -> pd.DataFrame:
    """
    Universal DataFrame cleaner — handles any schema automatically.

    Each column is inspected individually. Its dtype and name are used to
    route it to the appropriate cleaning function. No manual configuration
    is required — the cleaner adapts to whatever columns are present.

    Column routing order (first match wins):
      1. datetime dtype       → fill NaT with default date
      2. bool dtype           → fill nulls with False
      3. integer dtype        → phone → zero-padded str; else → Int64
      4. float dtype          → phone → zero-padded str
                                ID col → truncate decimals, Int64
                                whole numbers → Int64
                                decimals → fill 0.0, stay float64
      5. category dtype       → clean as string, re-cast to category
      6. object/string dtype  → email   → lowercase + strip
                                bool    → parse to proper bool
                                numeric → strip quotes, cast Int64
                                date    → parse to datetime64
                                phone   → zero-padded string
                                text    → title-case, apostrophes preserved

    Pre-processing runs first on the full DataFrame:
      - Duplicate pandas-renamed columns dropped  (col.1, col.2)
      - Column names normalized to lowercase_snake_case
      - Fully duplicate rows removed

    Parameters
    ----------
    df           : Input DataFrame to clean
    fill_values  : Dict to override default null fills.
                   Keys: 'string', 'integer', 'float', 'date', 'bool', 'category'
                   e.g. {'string': 'UNKNOWN', 'float': -1}
    date_format  : strftime format string for date parsing (None = auto-detect)
                   e.g. '%d/%m/%Y' for DD/MM/YYYY formatted strings
    inplace      : If True, modifies the original DataFrame.
                   If False (default), works on a copy.
    log_summary  : If True (default), logs each column's cleaning result.
                   Set to False for silent operation.

    Returns
    -------
    pd.DataFrame  — cleaned DataFrame
    """
    if df is None or df.empty:
        logger.warning("Received empty or None DataFrame. Returning as-is.")
        return df

    # Merge caller-supplied fill overrides with defaults
    fills  = {**DEFAULT_FILL, **(fill_values or {})}

    # Run pre-processing (column rename, dedup cols, dedup rows)
    result = _preprocess_dataframe(df.copy() if not inplace else df)
    total_cols, cleaned_cols = len(result.columns), 0

    logger.info(f"Starting clean: {result.shape[0]:,} rows × {total_cols} columns")

    for col in result.columns:
        series      = result[col]
        dtype       = series.dtype
        col_name    = str(col)
        null_before = series.isna().sum()

        try:
            # ── datetime columns ─────────────────────────────────────────────
            # Covers native datetime64 columns — fills NaT with default date.
            if pd.api.types.is_datetime64_any_dtype(dtype):
                result[col] = _clean_date_column(series, fills["date"], date_format)
                col_type = "datetime"

            # ── native bool columns ──────────────────────────────────────────
            # Pandas bool dtype — simply fills any nulls with False.
            elif pd.api.types.is_bool_dtype(dtype):
                result[col] = _clean_bool_column(series, fills["bool"])
                col_type = "bool (native)"

            # ── integer columns ──────────────────────────────────────────────
            # Phone/mobile integers → zero-padded string output.
            # All other integers → fill nulls with 0, cast to Int64.
            elif pd.api.types.is_integer_dtype(dtype):
                is_phone = _is_phone_column(series, col_name)
                result[col] = _clean_integer_column(series, is_phone, fills["integer"])
                col_type = "integer (phone→zero-padded)" if is_phone else "integer"

            # ── float columns ────────────────────────────────────────────────
            # Four sub-cases handled in priority order:
            #   phone   → zero-padded string (e.g. mobile stored as float due to NaN)
            #   ID col  → truncate any decimal (e.g. 1006.5 → 1006), cast Int64
            #   whole#  → pure integers stored as float due to NaN → cast Int64
            #   decimal → real floats (salary, score) → fill 0.0, stay float64
            elif pd.api.types.is_float_dtype(dtype):
                is_phone = _is_phone_column(series, col_name)
                is_id    = _is_id_column(col_name)
                if is_phone:
                    result[col] = _zero_pad_null_numeric(series)
                    col_type = "float (phone→zero-padded)"
                elif is_id:
                    # Truncate accidental decimals (e.g. 1006.5 → 1006) then cast Int64
                    cleaned = pd.to_numeric(series, errors="coerce")
                    cleaned = cleaned.apply(
                        lambda x: int(x) if pd.notna(x) else fills["integer"]
                    )
                    result[col] = cleaned.astype("Int64")
                    col_type = "float→Int64 (ID, decimals truncated)"
                elif _is_whole_number_float(series):
                    # e.g. facebook_likes stored as float64 due to NaN → Int64
                    cleaned = pd.to_numeric(series, errors="coerce").fillna(fills["integer"])
                    result[col] = cleaned.astype("Int64")
                    col_type = "float→Int64 (whole numbers)"
                else:
                    # Real decimal columns: salary, imdb_score, balance, etc.
                    result[col] = _clean_float_column(series, fills["float"])
                    col_type = "float"

            # ── categorical columns ──────────────────────────────────────────
            # Category labels are strings — cleaned as text then re-cast to category.
            elif isinstance(dtype, pd.CategoricalDtype):
                result[col] = _clean_category_column(series, fills["category"])
                col_type = "category"

            # ── object / string columns ──────────────────────────────────────
            # Most complex branch — further sub-classified by content inspection.
            else:
                # Email: lowercase + strip, preserve @ and . symbols
                if _is_email_column(col_name, series):
                    result[col] = _clean_email_column(series, fills["string"])
                    col_type = "email (lowercase preserved)"

                # Bool-as-object: e.g. [True, None, False] → proper bool dtype
                elif _is_bool_object_column(series):
                    result[col] = _clean_bool_object_column(series, fills["bool"])
                    col_type = "bool (parsed from object)"

                else:
                    # Numeric string: e.g. '"458991599"' → strip quotes → Int64
                    if _is_numeric_string_column(series):
                        result[col] = _clean_numeric_string_column(series, fills["integer"])
                        col_type = "str→Int64 (numeric string, quotes stripped)"

                    else:
                        # Date-like strings: match YYYY-MM-DD, DD/MM/YYYY, etc.
                        # Sample first 50 non-null rows to detect the pattern.
                        sample    = series.dropna().astype(str).head(50)
                        date_like = sample.str.match(
                            r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}$"
                        ).mean()

                        if date_like > 0.5:
                            # More than half look like dates → parse to datetime64
                            result[col] = _clean_date_column(
                                series, fills["date"], date_format
                            )
                            col_type = "date (auto-detected)"

                        elif _is_phone_column(series, col_name):
                            # Phone numbers stored as strings → zero-pad
                            result[col] = _zero_pad_null_numeric(series)
                            col_type = "str (phone→zero-padded)"

                        else:
                            # General text: title-case, preserve apostrophes,
                            # replace null sentinels, strip special chars
                            result[col] = _clean_string_column(series, fills["string"])
                            col_type = "string (title-case)"

            null_after = result[col].isna().sum()
            cleaned_cols += 1
            if log_summary:
                logger.info(
                    f"  [{col_name}] {col_type} | "
                    f"nulls: {null_before} → {null_after}"
                )

        except Exception as exc:
            logger.error(f"  [{col_name}] FAILED — {exc}. Column unchanged.")

    logger.info(f"Cleaning complete: {cleaned_cols}/{total_cols} columns processed.")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI helpers — file I/O utilities
# Used by the __main__ block to read and write files from the command line.
# ──────────────────────────────────────────────────────────────────────────────

def _detect_encoding(path) -> str:
    """
    Auto-detects the character encoding of a file by reading the first 50 KB.
    Uses the 'chardet' library if installed; falls back to utf-8 otherwise.
    Install chardet with: pip install chardet
    """
    try:
        import chardet
        with open(path, "rb") as f:
            raw = f.read(50000)
        detected = chardet.detect(raw)
        enc  = detected.get("encoding") or "utf-8"
        conf = detected.get("confidence", 0)
        print(f"  Encoding detected : {enc} (confidence: {conf:.0%})")
        return enc
    except ImportError:
        return "utf-8"


def _read_input(path: str) -> pd.DataFrame:
    """
    Reads a data file into a Pandas DataFrame.
    Supports: .csv, .tsv, .xlsx, .xls, .json, .parquet
    For CSV/TSV files, encoding is auto-detected with a fallback chain:
    utf-8 → utf-8-sig → utf-16 → latin-1 → cp1252 → iso-8859-1
    This covers Excel-exported UTF-16 BOM files and Windows encoding variants.
    """
    from pathlib import Path
    p   = Path(path)
    ext = p.suffix.lower()

    if ext == ".parquet":
        return pd.read_parquet(p)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(p)
    elif ext == ".json":
        return pd.read_json(p)
    elif ext in (".csv", ".tsv"):
        sep = "\t" if ext == ".tsv" else ","
        enc = _detect_encoding(p)
        try:
            return pd.read_csv(p, sep=sep, encoding=enc)
        except (UnicodeDecodeError, LookupError):
            print(f"  [WARN] Encoding '{enc}' failed — trying fallback chain...")
            for fb in ["utf-8-sig", "utf-16", "latin-1", "cp1252", "iso-8859-1"]:
                try:
                    df = pd.read_csv(p, sep=sep, encoding=fb)
                    print(f"  Fallback encoding : {fb} ✓")
                    return df
                except (UnicodeDecodeError, LookupError):
                    continue
            raise ValueError(f"Cannot decode file: {p.name}")
    else:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: .csv .tsv .xlsx .xls .json .parquet"
        )


def _write_output(df: pd.DataFrame, output_path: str) -> str:
    """
    Writes the cleaned DataFrame to a file.
    Output format is inferred from the file extension:
      .parquet → Parquet (columnar, best for large datasets)
      .xlsx    → Excel workbook
      .json    → JSON (records orientation, indented)
      anything else → CSV (default)
    Creates parent directories automatically if they do not exist.
    """
    from pathlib import Path
    p   = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()

    if ext == ".parquet":
        df.to_parquet(p, index=False)
    elif ext in (".xlsx", ".xls"):
        df.to_excel(p, index=False)
    elif ext == ".json":
        df.to_json(p, orient="records", indent=2)
    else:
        df.to_csv(p, index=False)
    return str(p)


# ──────────────────────────────────────────────────────────────────────────────
# CLI entrypoint
# Run this file directly from the command line:
#   py dataframe_cleaner.py --input data.csv
#   py dataframe_cleaner.py --input data.xlsx --output cleaned.csv
#   py dataframe_cleaner.py --input data.csv --output out/result.xlsx --no-log
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        prog="dataframe_cleaner",
        description=(
            "Universal DataFrame Cleaner\n"
            "Cleans any CSV/Excel/JSON/Parquet file automatically.\n"
            "Handles: strings, integers, floats, dates, booleans, categoricals."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  py dataframe_cleaner.py --input data.csv\n"
            "  py dataframe_cleaner.py --input data.xlsx --output cleaned.csv\n"
            "  py dataframe_cleaner.py --input data.csv --output out/result.xlsx --no-log\n"
        )
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input file (.csv, .tsv, .xlsx, .xls, .json, .parquet)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Path to output file. Default: cleaned_<input_name>.csv in same folder"
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Suppress per-column cleaning log (show summary only)"
    )
    parser.add_argument(
        "--fill-string",
        default="NA",
        help="Fill value for null strings (default: NA)"
    )
    parser.add_argument(
        "--fill-float",
        type=float,
        default=0.0,
        help="Fill value for null floats (default: 0.0)"
    )
    parser.add_argument(
        "--fill-date",
        default="1900-01-01",
        help="Fill value for null dates (default: 1900-01-01)"
    )

    args = parser.parse_args()

    # Resolve output path — default to cleaned_<inputname>.csv in same directory
    input_path = Path(args.input)
    if args.output:
        output_path = args.output
    else:
        output_path = str(input_path.parent / f"cleaned_{input_path.stem}.csv")

    # Print run banner
    print(f"\n{'═' * 55}")
    print(f"  Universal DataFrame Cleaner")
    print(f"{'═' * 55}")
    print(f"  Input   : {args.input}")
    print(f"  Output  : {output_path}")
    print(f"{'─' * 55}")

    # Read input file
    try:
        df_raw = _read_input(args.input)
    except Exception as e:
        print(f"\n❌ ERROR reading file: {e}")
        raise SystemExit(1)

    print(f"  Rows    : {len(df_raw):,}")
    print(f"  Columns : {len(df_raw.columns)}")
    print(f"  Dtypes  : {df_raw.dtypes.astype(str).value_counts().to_dict()}")
    print(f"  Nulls   : {int(df_raw.isnull().sum().sum()):,} total")
    print(f"{'─' * 55}")

    # Build fill-value overrides from CLI arguments
    fill_values = {
        "string": args.fill_string,
        "float":  args.fill_float,
        "date":   args.fill_date,
    }

    # Run the cleaner
    df_clean = clean_dataframe(
        df_raw,
        fill_values=fill_values,
        log_summary=not args.no_log,
    )

    # Write output file
    try:
        out = _write_output(df_clean, output_path)
    except Exception as e:
        print(f"\n❌ ERROR writing output: {e}")
        raise SystemExit(1)

    # Print final summary
    total_nulls_before = int(df_raw.isnull().sum().sum())
    total_nulls_after  = int(df_clean.isnull().sum().sum())
    print(f"{'─' * 55}")
    print(f"  Rows cleaned   : {len(df_clean):,}")
    print(f"  Nulls before   : {total_nulls_before:,}")
    print(f"  Nulls after    : {total_nulls_after:,}")
    print(f"  Nulls filled   : {total_nulls_before - total_nulls_after:,}")
    print(f"{'─' * 55}")
    print(f"  ✓ Saved to : {out}")
    print(f"{'═' * 55}\n")
