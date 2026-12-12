"""Reading company financial statements from CSV / Excel (tidy or wide layout) and PDF annual reports."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .schema import FIELDS, FLOW, FREQS, STOCK, label, match_field, norm

PCODE = {"Annual": "Y", "Quarterly": "Q", "Monthly": "M"}
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# ----------------------------------------------------------------------------------------- periods
def parse_period(v, freq: str) -> Optional[pd.Period]:
    """Parse '2024', 'FY2024', '2023/24', '2024Q1', 'Q1 2024', '2024-03', 'Mar 2024', dates…"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    code = PCODE[freq]
    if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year") and hasattr(v, "month"):
        return pd.Timestamp(v).to_period(code)
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        y = int(v)
        if 1950 <= y <= 2100:
            return pd.Period(year=y, freq="Y") if code == "Y" else (pd.Period(f"{y}Q4", "Q") if code == "Q" else pd.Period(f"{y}-12", "M"))
        return None
    s = str(v).strip()
    sl = s.lower()
    m = re.search(r"(19|20)\d{2}\s*[/\-–]\s*(\d{2,4})", s)           # fiscal 2023/24 → 2024
    if m and code == "Y":
        a = int(m.group(0)[:4]); b = m.group(2)
        y = int(b) if len(b) == 4 else (a // 100) * 100 + int(b)
        if y < a:
            y += 100
        return pd.Period(year=y, freq="Y")
    q = re.search(r"((?:19|20)\d{2})\s*[-_ ]?\s*q([1-4])", sl) or re.search(r"q([1-4])\s*[-_ /]?\s*((?:19|20)\d{2})", sl)
    if q:
        g = q.groups()
        y, qq = (int(g[0]), int(g[1])) if len(g[0]) == 4 else (int(g[1]), int(g[0]))
        p = pd.Period(f"{y}Q{qq}", "Q")
        return p if code == "Q" else (p.asfreq("M", "end") if code == "M" else pd.Period(year=y, freq="Y"))
    mm = re.search(r"((?:19|20)\d{2})[-/\. ](\d{1,2})(?:[-/\. ]\d{1,2})?$", s)
    if mm and 1 <= int(mm.group(2)) <= 12:
        p = pd.Period(year=int(mm.group(1)), month=int(mm.group(2)), freq="M")
        return p if code == "M" else p.asfreq(code)
    mn = re.search(r"([a-z]{3})[a-z]*[\s\-/']*((?:19|20)?\d{2})\b", sl)
    if mn and mn.group(1) in MONTHS:
        y = int(mn.group(2)); y = y + 2000 if y < 100 else y
        p = pd.Period(year=y, month=MONTHS[mn.group(1)], freq="M")
        return p if code == "M" else p.asfreq(code)
    y4 = re.search(r"(?:fy\s*)?((?:19|20)\d{2})", sl)
    if y4:
        y = int(y4.group(1))
        return pd.Period(year=y, freq="Y") if code == "Y" else None
    try:
        return pd.Timestamp(s).to_period(code)
    except Exception:
        return None


def _num(x) -> float:
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    if s in ("", "-", "–", "—", "nan", "None"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-")
    s = re.sub(r"[^\d\.]", "", s)
    if s.count(".") > 1:
        s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -v if neg else v


# ----------------------------------------------------------------------------------------- results
@dataclass
class Parsed:
    data: pd.DataFrame                         # index: Period, columns: canonical fields
    mapping: pd.DataFrame                      # source → field
    notes: List[str] = field(default_factory=list)
    unit_hint: str = ""
    source: str = ""


# ----------------------------------------------------------------------------------------- tables
def read_table_file(name: str, raw: bytes) -> Dict[str, pd.DataFrame]:
    n = name.lower()
    if n.endswith((".xlsx", ".xlsm", ".xls")):
        xl = pd.ExcelFile(io.BytesIO(raw))
        return {sh: xl.parse(sh, header=None) for sh in xl.sheet_names}
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text.count(";") > text.count(",") else ","
    return {"data": pd.read_csv(io.StringIO(text), header=None, sep=sep, dtype=str, keep_default_na=False)}


def _find_header_row(df: pd.DataFrame) -> int:
    """First row that looks like a header (several text cells)."""
    for i in range(min(15, len(df))):
        row = df.iloc[i]
        txt = sum(isinstance(v, str) and v.strip() != "" and not re.fullmatch(r"[\d,\.\(\)\-\s]+", v.strip()) for v in row)
        if txt >= 2:
            return i
    return 0


def parse_table(df0: pd.DataFrame, freq: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Detect tidy (rows = periods) vs wide (rows = line items, columns = periods) layout and parse."""
    df0 = df0.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    notes: List[str] = []
    h = _find_header_row(df0)
    header = [str(x).strip() for x in df0.iloc[h].tolist()]
    body = df0.iloc[h + 1:].reset_index(drop=True)

    # --- wide: header cells (after the first) parse as periods
    per_cols = [(j, parse_period(c, freq)) for j, c in enumerate(header)]
    per_hits = [j for j, p in per_cols if p is not None and j > 0]
    first_col_fields = [match_field(x) for x in body.iloc[:, 0].astype(str)] if len(body) else []
    if len(per_hits) >= 2 and sum(f is not None for f in first_col_fields) >= 2:
        rows, mp = {}, []
        for i, r in body.iterrows():
            src = str(r.iloc[0]).strip(); f = match_field(src)
            mp.append({"Source": src, "Field": f or "", "Status": "mapped" if f else "ignored"})
            if f and f not in rows:
                rows[f] = {per_cols[j][1]: _num(r.iloc[j]) for j in per_hits}
        data = pd.DataFrame(rows)
        notes.append("Detected a wide layout (line items in rows, periods in columns).")
        return _tidy(data), pd.DataFrame(mp), notes

    # --- tidy: one column holds periods
    pcol = None
    for j, c in enumerate(header):
        if norm(c) in ("period", "year", "date", "quarter", "month", "fiscal year", "financial year", "fy"):
            pcol = j; break
    if pcol is None:
        for j in range(len(header)):
            vals = body.iloc[:, j].head(12)
            if len(vals) and np.mean([parse_period(v, freq) is not None for v in vals]) > 0.7:
                pcol = j; break
    if pcol is None:
        raise ValueError("Could not find a period column (e.g. 'Period', 'Year', '2024Q1', 'Mar 2024').")
    periods = [parse_period(v, freq) for v in body.iloc[:, pcol]]
    cols, mp = {}, []
    for j, c in enumerate(header):
        if j == pcol:
            continue
        f = match_field(c)
        mp.append({"Source": c, "Field": f or "", "Status": "mapped" if f else "ignored"})
        if f and f not in cols:
            cols[f] = [_num(v) for v in body.iloc[:, j]]
    data = pd.DataFrame(cols, index=periods)
    data = data[[p is not None for p in data.index]]
    notes.append("Detected a tidy layout (one row per period).")
    return _tidy(data), pd.DataFrame(mp), notes


def _tidy(data: pd.DataFrame) -> pd.DataFrame:
    data = data.loc[~data.index.duplicated(keep="first")]
    data = data.sort_index()
    return data.apply(pd.to_numeric, errors="coerce")


def parse_upload(name: str, raw: bytes, freq: str) -> Parsed:
    if name.lower().endswith(".pdf"):
        return parse_pdf(raw, freq, name)
    sheets = read_table_file(name, raw)
    best, err = None, []
    for sh, df in sheets.items():
        try:
            d, mp, notes = parse_table(df, freq)
            if best is None or d.notna().sum().sum() > best[0].notna().sum().sum():
                best = (d, mp, notes + ([f"Using sheet '{sh}'."] if len(sheets) > 1 else []))
        except Exception as e:  # keep trying other sheets
            err.append(f"{sh}: {e}")
    if best is None:
        raise ValueError("No usable table found. " + " | ".join(err))
    return Parsed(best[0], best[1], best[2], source=name)


# ----------------------------------------------------------------------------------------- PDF annual reports
UNIT_PATTERNS = [(r"rs\.?\s*['’]?\s*000|lkr\s*['’]?\s*000|in thousands|\(\s*'000\s*\)", "thousands"),
                 (r"rs\.?\s*mn|lkr\s*mn|in millions|rs\.?\s*million", "millions")]
STATEMENT_HINTS = ["statement of profit or loss", "income statement", "statement of comprehensive income",
                   "statement of financial position", "balance sheet", "statement of cash flows", "cash flow statement"]


def parse_pdf(raw: bytes, freq: str, name: str = "") -> Parsed:
    """Best-effort extraction of headline line items from a text-based annual report PDF.

    Statement pages are located by their titles; for each recognised line item the first two
    amounts are read as (current year, prior year) — the usual layout of Group columns.
    The user reviews and edits every value before analysis.
    """
    import pdfplumber
    notes: List[str] = []
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        pages = [(i, (p.extract_text() or "")) for i, p in enumerate(pdf.pages)]
    if not any(t.strip() for _, t in pages):
        raise ValueError("This PDF has no extractable text (it is probably scanned). Please upload the statements as Excel/CSV.")
    stmt_pages = [(i, t) for i, t in pages if any(h in t.lower() for h in STATEMENT_HINTS)]
    use = stmt_pages if stmt_pages else pages
    notes.append(f"Read {len(pages)} pages; {len(stmt_pages)} look like primary statements.")
    years: List[int] = []
    unit = ""
    found: Dict[str, Tuple[float, float, str]] = {}
    for i, t in use:
        low = t.lower()
        if not unit:
            for pat, u in UNIT_PATTERNS:
                if re.search(pat, low):
                    unit = u; break
        for line in t.splitlines():
            ys = re.findall(r"\b(20\d{2}|19\d{2})\b", line)
            if len(ys) >= 2 and not years and len(re.findall(r"[a-zA-Z]", line)) < 40:
                years = [int(y) for y in ys[:2]]
            m = re.match(r"^\s*([A-Za-z][A-Za-z ,&'’/\-\(\)]+?)\s+((?:\(?-?[\d,]+(?:\.\d+)?\)?\s*){1,8})$", line.strip())
            if not m:
                continue
            lab = m.group(1).strip()
            nums = re.findall(r"\(?-?[\d,]+(?:\.\d+)?\)?", m.group(2))
            vals = [_num(x) for x in nums]
            big = [v for x, v in zip(nums, vals) if ("," in x or abs(v) >= 1000) and not (1900 <= abs(v) <= 2100 and "," not in x)]
            if len(big) < 1:
                continue
            f = match_field(lab)
            if f and f not in found:
                cur = big[0]; prev = big[1] if len(big) > 1 else np.nan
                found[f] = (cur, prev, f"p.{i+1}: {lab}")
    if not found:
        raise ValueError("No recognisable statement line items were found in the PDF.")
    if not years:
        y = re.findall(r"\b(20\d{2})\b", " ".join(t for _, t in use[:3]))
        years = [int(max(y)), int(max(y)) - 1] if y else [0, -1]
        notes.append("Year columns not detected; assumed the latest year mentioned and the year before. Please check.")
    p_cur = parse_period(years[0], "Annual"); p_prev = parse_period(years[1], "Annual")
    data = pd.DataFrame({k: {p_cur: v[0], p_prev: v[1]} for k, v in found.items()})
    mp = pd.DataFrame([{"Source": v[2], "Field": k, "Status": "extracted"} for k, v in found.items()])
    if freq != "Annual":
        notes.append("Annual reports contain annual figures — frequency set to Annual for this file.")
    notes.append(f"Extracted {len(found)} line items for {years[0]} and {years[1]}" + (f" (amounts in {unit})." if unit else "."))
    return Parsed(_tidy(data), mp, notes, unit_hint=unit, source=name)


# ----------------------------------------------------------------------------------------- completion & checks
def complete(data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str], List[str]]:
    """Derive missing items from accounting identities and run consistency checks."""
    d = data.copy()
    for k in FIELDS:
        if k not in d:
            d[k] = np.nan
    derived: Dict[str, str] = {}
    # Sign convention: expenses are stored as positive amounts. Statements often print them in brackets (negative);
    # if most values of an expense line are negative the whole line is flipped (a genuine tax credit in one year survives).
    for k in ("cost_of_sales", "operating_expenses", "finance_cost", "tax", "depreciation", "capex", "dividends"):
        v = d[k].dropna()
        if len(v) and (v < 0).mean() > 0.5:
            d[k] = -d[k]
            derived[k] = "sign flipped (expenses entered as negatives)"

    def fill(k, expr, val):
        m = d[k].isna() & val.notna()
        if m.any():
            d.loc[m, k] = val[m]
            derived[k] = expr

    fill("gross_profit", "Revenue − Cost of sales", d.revenue - d.cost_of_sales)
    fill("cost_of_sales", "Revenue − Gross profit", d.revenue - d.gross_profit)
    fill("total_liabilities", "Current + non-current liabilities", d.current_liabilities + d.non_current_liabilities)
    fill("total_liabilities", "Total assets − Total equity", d.total_assets - d.total_equity)
    fill("total_equity", "Total assets − Total liabilities", d.total_assets - d.total_liabilities)
    fill("total_assets", "Total liabilities + Total equity", d.total_liabilities + d.total_equity)
    fill("non_current_liabilities", "Total − current liabilities", d.total_liabilities - d.current_liabilities)
    fill("pbt", "EBIT − Finance cost (approximation)", d.ebit - d.finance_cost)
    fill("ebit", "PBT + Finance cost (approximation)", d.pbt + d.finance_cost)
    fill("net_profit", "PBT − Tax", d.pbt - d.tax)
    fill("tax", "PBT − Profit after tax", d.pbt - d.net_profit)
    fill("retained_earnings", "Total equity − Stated capital (proxy)", d.total_equity - d.share_capital)

    checks: List[str] = []
    def chk(name, lhs, rhs, scale, tol=0.02):
        g = ((lhs - rhs).abs() / scale.abs()).dropna()
        if len(g) and (g > tol).any():
            checks.append(f"{name}: differs by more than {tol:.0%} in {int((g > tol).sum())} of {len(g)} periods (max {g.max():.1%}).")
    if "gross_profit" not in derived and "cost_of_sales" not in derived:
        chk("Gross profit ≠ Revenue − Cost of sales", d.revenue - d.cost_of_sales, d.gross_profit, d.revenue)
    if not {"total_assets", "total_equity", "total_liabilities"} & set(derived):
        chk("Total assets ≠ Liabilities + Equity", d.total_liabilities + d.total_equity, d.total_assets, d.total_assets)
    if (d.revenue <= 0).any():
        checks.append("Revenue is zero or negative in some periods; growth-based forecasts use only positive values.")
    keep = [k for k in d.columns if d[k].notna().any()]
    return d[keep], derived, checks


def coverage(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, v in FIELDS.items():
        n = int(d[k].notna().sum()) if k in d else 0
        rows.append({"Statement": v["stmt"], "Item": v["label"], "Periods available": n, "key": k})
    return pd.DataFrame(rows)


def to_template_frame() -> pd.DataFrame:
    cols = ["Period"] + [FIELDS[k]["label"] for k in FIELDS]
    return pd.DataFrame(columns=cols)
