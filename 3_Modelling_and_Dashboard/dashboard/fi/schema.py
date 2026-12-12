"""Canonical financial-statement schema, synonyms used for automatic column mapping, and frequency settings."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

# key: (label, statement, kind, synonyms)
#   kind = "flow" (summed over periods: income statement / cash flow) or "stock" (point-in-time: balance sheet)
FIELDS: Dict[str, dict] = {
    "revenue": dict(label="Revenue", stmt="Income statement", kind="flow",
                    syn=["revenue", "turnover", "sales", "net sales", "total revenue", "revenue from contracts with customers", "gross revenue", "income from operations", "net revenue"]),
    "cost_of_sales": dict(label="Cost of sales", stmt="Income statement", kind="flow",
                          syn=["cost of sales", "cost of goods sold", "cogs", "cost of revenue", "direct costs"]),
    "gross_profit": dict(label="Gross profit", stmt="Income statement", kind="flow", syn=["gross profit", "gross margin amount"]),
    "operating_expenses": dict(label="Operating expenses", stmt="Income statement", kind="flow",
                               syn=["operating expenses", "selling and distribution expenses", "administrative expenses", "opex", "total operating expenses"]),
    "ebit": dict(label="Operating profit (EBIT)", stmt="Income statement", kind="flow",
                 syn=["ebit", "operating profit", "results from operating activities", "profit from operations", "operating income", "profit before interest and tax"]),
    "finance_cost": dict(label="Finance cost", stmt="Income statement", kind="flow",
                         syn=["finance cost", "finance costs", "finance expenses", "interest expense", "interest expenses", "net finance cost"]),
    "pbt": dict(label="Profit before tax", stmt="Income statement", kind="flow",
                syn=["profit before tax", "profit before taxation", "pbt", "income before tax", "earnings before tax"]),
    "tax": dict(label="Income tax", stmt="Income statement", kind="flow",
                syn=["tax", "taxation", "income tax expense", "income tax", "tax expense"]),
    "net_profit": dict(label="Profit after tax", stmt="Income statement", kind="flow",
                       syn=["profit after tax", "profit for the year", "profit for the period", "net profit", "net income", "pat", "profit attributable", "earnings"]),
    "depreciation": dict(label="Depreciation & amortisation", stmt="Income statement", kind="flow",
                         syn=["depreciation", "depreciation and amortisation", "depreciation and amortization", "d&a"]),
    "total_assets": dict(label="Total assets", stmt="Balance sheet", kind="stock", syn=["total assets"]),
    "current_assets": dict(label="Current assets", stmt="Balance sheet", kind="stock", syn=["total current assets", "current assets"]),
    "inventories": dict(label="Inventories", stmt="Balance sheet", kind="stock", syn=["inventories", "inventory", "stock in trade", "stocks"]),
    "receivables": dict(label="Trade receivables", stmt="Balance sheet", kind="stock",
                        syn=["trade receivables", "trade and other receivables", "trade debtors", "receivables", "accounts receivable", "debtors"]),
    "cash": dict(label="Cash & equivalents", stmt="Balance sheet", kind="stock",
                 syn=["cash and cash equivalents", "cash and equivalents", "cash", "cash at bank", "cash and bank balances"]),
    "ppe": dict(label="Property, plant & equipment", stmt="Balance sheet", kind="stock",
                syn=["property plant and equipment", "property, plant and equipment", "ppe", "fixed assets"]),
    "current_liabilities": dict(label="Current liabilities", stmt="Balance sheet", kind="stock",
                                syn=["total current liabilities", "current liabilities"]),
    "payables": dict(label="Trade payables", stmt="Balance sheet", kind="stock",
                     syn=["trade payables", "trade and other payables", "trade creditors", "accounts payable", "payables", "creditors"]),
    "non_current_liabilities": dict(label="Non-current liabilities", stmt="Balance sheet", kind="stock",
                                    syn=["total non current liabilities", "non current liabilities", "non-current liabilities", "long term liabilities"]),
    "total_liabilities": dict(label="Total liabilities", stmt="Balance sheet", kind="stock", syn=["total liabilities"]),
    "total_debt": dict(label="Interest-bearing borrowings", stmt="Balance sheet", kind="stock",
                       syn=["interest bearing borrowings", "interest-bearing borrowings", "borrowings", "total debt", "loans and borrowings", "bank borrowings"]),
    "total_equity": dict(label="Total equity", stmt="Balance sheet", kind="stock",
                         syn=["total equity", "total shareholders equity", "shareholders funds", "total shareholders' equity", "equity attributable", "net assets"]),
    "share_capital": dict(label="Stated / share capital", stmt="Balance sheet", kind="stock", syn=["stated capital", "share capital", "issued capital"]),
    "retained_earnings": dict(label="Retained earnings", stmt="Balance sheet", kind="stock",
                              syn=["retained earnings", "retained profits", "accumulated profits", "revenue reserves"]),
    "operating_cash_flow": dict(label="Operating cash flow", stmt="Cash flow", kind="flow",
                                syn=["net cash from operating activities", "net cash generated from operating activities", "cash generated from operations", "operating cash flow", "net cash flow from operating activities"]),
    "capex": dict(label="Capital expenditure", stmt="Cash flow", kind="flow",
                  syn=["capital expenditure", "capex", "purchase of property plant and equipment", "acquisition of property, plant and equipment"]),
    "dividends": dict(label="Dividends paid", stmt="Cash flow", kind="flow", syn=["dividends paid", "dividend paid", "dividends"]),
}
REQUIRED = ["revenue"]
RECOMMENDED = ["cost_of_sales", "ebit", "finance_cost", "net_profit", "total_assets", "current_assets", "inventories",
               "receivables", "cash", "current_liabilities", "total_liabilities", "total_equity"]
FLOW = [k for k, v in FIELDS.items() if v["kind"] == "flow"]
STOCK = [k for k, v in FIELDS.items() if v["kind"] == "stock"]


@dataclass(frozen=True)
class Freq:
    name: str          # Annual / Quarterly / Monthly
    m: int             # periods per year (seasonal period)
    unit: str          # year / quarter / month
    max_h: int
    default_h: int
    min_obs: int       # minimum observations for model-based forecasting


FREQS = {
    "Annual": Freq("Annual", 1, "year", 5, 3, 6),
    "Quarterly": Freq("Quarterly", 4, "quarter", 12, 4, 12),
    "Monthly": Freq("Monthly", 12, "month", 24, 12, 24),
}


def norm(s: str) -> str:
    s = str(s).lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_SYN = sorted(((norm(s), k) for k, v in FIELDS.items() for s in v["syn"] + [v["label"], k.replace("_", " ")]), key=lambda x: -len(x[0]))


def match_field(name: str) -> Optional[str]:
    """Map a free-text line item / column name to a canonical field (exact, then contained-phrase, then fuzzy)."""
    import difflib
    n = norm(name)
    if not n:
        return None
    for s, k in _SYN:
        if n == s:
            return k
    # Phrase matching: 'revenue from contracts with customers' → revenue, 'total revenue' → revenue,
    # but never sub-items such as 'other operating revenue', 'deferred tax assets' or 'income tax payable'.
    blocked = ("other", "deferred", "share of", "provision", "payable", "recoverable", "receivable from", "change in", "movement")
    if not any(b in n for b in blocked):
        for s, k in _SYN:
            if len(s) < 4:
                continue
            prefix = n[: -len(s)].strip() if n.endswith(s) else None
            if n.startswith(s + " ") or (prefix is not None and prefix in ("total", "net", "group", "consolidated", "total net")):
                if k == "tax" and ("asset" in n or "liabilit" in n):
                    continue
                return k
    best = difflib.get_close_matches(n, [s for s, _ in _SYN], n=1, cutoff=0.88)
    if best:
        return dict(_SYN)[best[0]]
    return None


def label(key: str) -> str:
    return FIELDS[key]["label"] if key in FIELDS else key.replace("_", " ").title()
