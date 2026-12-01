#!/usr/bin/env python3
"""
Prepare free, public-domain test corpora for the Multi-Hop Hybrid RAG system.

Sources
-------
SEC 10-K filings
    Downloaded with ``sec-edgar-downloader`` (the SEC EDGAR API wrapper), then
    converted to Markdown with Docling.  Ten-K ``Item`` headings are promoted
    to real Markdown headings so the pipeline's section hierarchy works.

IETF RFCs
    Plain-text RFCs from rfc-editor.org, de-paginated and converted to
    Markdown with section-number headings.

PubMed clinical trials
    PubMed abstracts fetched through NCBI E-utilities and rendered as one
    Markdown document per PMID with structured abstract sections.

Outputs
-------
``data/corpus/{sec,rfc,pubmed}/*.md``
    Normalised documents ready for ``scripts/ingest_corpus.py``.
``data/corpus/manifest.json``
    Machine-readable manifest with source metadata and checksums.
``data/golden_dataset.json``
    A starter Ragas/DeepEval dataset (query + ground_truth) built only from
    facts present in the downloaded documents / SEC XBRL company facts.

Everything downloaded here is free to reuse.  SEC filings and PubMed
abstracts are public; RFC text is published under the IETF Trust licence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "test_datasets.yaml"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "corpus"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"

logger = logging.getLogger("prepare_datasets")

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|"
    "November|December"
)
RFC_FOOTER_RE = re.compile(r"\[Page \d+\]\s*$")
RFC_RUNNING_HEADER_RE = re.compile(
    rf"^RFC\s+\d+\s{{2,}}.*\s{{2,}}(?:{MONTHS})\s+\d{{4}}\s*$"
)
RFC_TITLE_LINE_RE = re.compile(
    rf"^RFC\s+(\d+)\s{{2,}}(.+?)\s{{2,}}((?:{MONTHS})\s+\d{{4}})\s*$"
)
RFC_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(\S.*)$")
SEC_ITEM_RE = re.compile(r"^Item\s+\d+[A-Z]?\.\s+\S")
SEC_PART_RE = re.compile(r"^PART\s+[IVX]+$")

SEC_FACT_TAGS: Dict[str, Tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "operating_income": ("OperatingIncomeLoss",),
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def slugify(value: str, *, max_length: int = 90) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return (slug or "document")[:max_length]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_text(path: Path, text: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def format_usd(value: Optional[float]) -> str:
    if value is None:
        return "not available"
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:.3f} billion"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f} million"
    return f"${value:,.0f}"


def sec_financial_highlights(
    metrics: Dict[str, Dict[str, Any]],
    fiscal_year: Any,
    period_end: Optional[str],
    company: Optional[str] = None,
) -> str:
    """Render authoritative XBRL facts as a compact, retrievable section."""
    labels = (
        ("revenue", "Total revenue"),
        ("research_and_development", "Research and development expense"),
        ("net_income", "Net income"),
        ("operating_income", "Operating income"),
    )
    lines = ["## Financial Highlights (XBRL company facts)"]
    if company:
        lines.append(f"- Company: {company}")
    period = f" (period ended {period_end})" if period_end else ""
    lines.append(f"- Fiscal year: {fiscal_year}{period}")
    for key, label in labels:
        metric = metrics.get(key)
        if metric:
            lines.append(
                f"- {label}: {format_usd(metric['value'])} "
                f"(period ended {metric.get('end')})"
            )
    return "\n".join(lines) if len(lines) > 2 else ""


def load_config(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Dataset config must be a mapping: {path}")
    return config


# ---------------------------------------------------------------------------
# SEC 10-K
# ---------------------------------------------------------------------------
def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _table_cells(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator_row(line: str) -> bool:
    cells = _table_cells(line)
    return bool(cells) and all(
        cell and set(cell) <= {"-", ":", " "} for cell in cells
    )


def _dedupe_table_row(line: str) -> str:
    """Collapse Docling's repeated cells for merged table columns.

    Docling renders a horizontally merged cell once per spanned column, e.g.
    ``| Total net sales | Total net sales | Total net sales | $ | 478,834 |``.
    Keeping the repeats makes chunks sparse and hurts retrieval, so adjacent
    identical non-empty cells are collapsed.
    """
    cells = _table_cells(line)
    deduped: List[str] = []
    for cell in cells:
        if cell and deduped and cell == deduped[-1]:
            continue
        if not cell and deduped and not deduped[-1]:
            continue
        deduped.append(cell)
    while deduped and not deduped[0]:
        deduped.pop(0)
    while deduped and not deduped[-1]:
        deduped.pop()
    if not deduped:
        return ""
    return "| " + " | ".join(deduped) + " |"


def strip_empty_tables(markdown: str) -> str:
    """Remove Docling's layout tables and compact repeated table cells."""
    lines = markdown.splitlines()
    output: List[str] = []
    block: List[str] = []

    def flush() -> None:
        if not block:
            return
        content_rows = [
            line
            for line in block
            if not _is_separator_row(line) and any(_table_cells(line))
        ]
        if content_rows:
            header_width: Optional[int] = None
            for line in block:
                if _is_separator_row(line):
                    if header_width:
                        line = "| " + " | ".join(
                            ["---"] * header_width
                        ) + " |"
                    output.append(line)
                    continue
                cleaned = _dedupe_table_row(line)
                if cleaned:
                    if header_width is None:
                        header_width = len(_table_cells(cleaned))
                    output.append(cleaned)
        block.clear()

    for line in lines:
        if _is_table_line(line):
            block.append(line)
        else:
            flush()
            output.append(line)
    flush()
    return "\n".join(output)


def promote_sec_headings(markdown: str) -> str:
    """Turn ``Item N.`` / ``PART I`` lines into real Markdown headings."""
    output: List[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            output.append(line)
        elif SEC_PART_RE.match(stripped):
            output.append(f"# {stripped}")
        elif SEC_ITEM_RE.match(stripped) and len(stripped) < 200:
            output.append(f"## {stripped}")
        else:
            output.append(line)
    result = "\n".join(output)
    if markdown.endswith("\n") and not result.endswith("\n"):
        result += "\n"
    return result


def sec_html_to_markdown(html_path: Path, title: str) -> str:
    """Convert an SEC primary document to section-aware Markdown.

    SEC filings are inline XBRL (iXBRL), which Docling routes to its XBRL
    backend.  That backend needs the filing's remote taxonomy; with fetching
    disabled it logs a warning and falls back to plain HTML anyway.  The
    authoritative facts are rendered from the SEC company-facts API (see
    :func:`sec_financial_highlights`), so the HTML backend is selected
    explicitly to keep conversion offline and quiet.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, HTMLFormatOption

    converter = DocumentConverter(
        format_options={InputFormat.XML_XBRL: HTMLFormatOption()}
    )
    result = converter.convert(str(html_path))
    markdown = result.document.export_to_markdown()
    markdown = strip_empty_tables(markdown)
    markdown = promote_sec_headings(markdown)
    return f"# {title}\n\n{markdown}\n"


def _sec_company_tickers(
    session: requests.Session, raw_dir: Path
) -> Dict[str, Dict[str, Any]]:
    """Download (and cache) the SEC ticker -> CIK mapping."""
    cache = raw_dir / "sec" / "company_tickers.json"
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
    else:
        url = "https://www.sec.gov/files/company_tickers.json"
        response = session.get(url, timeout=60)
        response.raise_for_status()
        payload = response.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(payload), encoding="utf-8")

    mapping: Dict[str, Dict[str, Any]] = {}
    for entry in payload.values():
        ticker = str(entry.get("ticker", "")).upper()
        if ticker:
            mapping[ticker] = {
                "cik": str(entry["cik_str"]).zfill(10),
                "company": entry.get("title", ticker),
            }
    return mapping


def _fetch_company_facts(
    session: requests.Session,
    ticker: str,
    cik: str,
    raw_dir: Path,
) -> Dict[str, Any]:
    cache = raw_dir / "sec" / f"{ticker.upper()}_companyfacts.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    response = session.get(url, timeout=90)
    response.raise_for_status()
    payload = response.json()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _latest_annual_fact(
    company_facts: Dict[str, Any], tags: Sequence[str]
) -> Optional[Dict[str, Any]]:
    """Pick the latest full-year 10-K value across the candidate tags."""
    facts = company_facts.get("facts", {}).get("us-gaap", {})
    annual: List[Dict[str, Any]] = []
    for tag in tags:
        node = facts.get(tag)
        if not node:
            continue
        rows = node.get("units", {}).get("USD", [])
        for row in rows:
            if row.get("form") != "10-K" or not row.get("end"):
                continue
            start = row.get("start")
            if start:
                try:
                    days = (
                        date.fromisoformat(row["end"])
                        - date.fromisoformat(start)
                    ).days
                except ValueError:
                    continue
                if not 300 <= days <= 400:
                    continue
            annual.append(
                {
                    "tag": tag,
                    "value": float(row["val"]),
                    "start": row.get("start"),
                    "end": row["end"],
                    "filed": row.get("filed"),
                    "fy": row.get("fy"),
                }
            )

    if not annual:
        return None
    return max(annual, key=lambda item: (item["end"], item.get("filed") or ""))



def _extract_sec_metrics(company_facts: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    metrics: Dict[str, Dict[str, Any]] = {}
    for name, tags in SEC_FACT_TAGS.items():
        fact = _latest_annual_fact(company_facts, tags)
        if fact:
            metrics[name] = fact
    return metrics


def _find_primary_document(
    raw_dir: Path, ticker: str, form: str
) -> Optional[Path]:
    base = raw_dir / "sec" / "sec-edgar-filings" / ticker.upper() / form
    if not base.exists():
        return None
    candidates = sorted(
        (path for path in base.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for folder in candidates:
        html = folder / "primary-document.html"
        if html.exists():
            return html
    return None


def download_sec(
    config: Dict[str, Any],
    raw_dir: Path,
    out_dir: Path,
    *,
    session: requests.Session,
    skip_existing: bool,
) -> List[Dict[str, Any]]:
    from sec_edgar_downloader import Downloader

    cfg = config.get("sec", {}) or {}
    tickers = [str(t).upper() for t in cfg.get("tickers", [])]
    form = str(cfg.get("form", "10-K"))
    limit = int(cfg.get("limit", 1))
    after = str(cfg.get("after", "2023-01-01"))
    if limit > 1:
        logger.warning(
            "SEC: limit=%s requested, but only the newest primary document "
            "per ticker is normalised",
            limit,
        )
    user_agent = os.getenv("SEC_USER_AGENT") or cfg.get(
        "user_agent", "multi-hop-hybrid-rag-test admin@example.com"
    )
    email = user_agent.split()[-1] if "@" in user_agent else "admin@example.com"

    if not tickers:
        return []

    ticker_map = _sec_company_tickers(session, raw_dir)
    downloader = Downloader("multi-hop-hybrid-rag-test", email, raw_dir / "sec")

    documents: List[Dict[str, Any]] = []
    for ticker in tickers:
        if ticker not in ticker_map:
            logger.warning("SEC: unknown ticker %s, skipping", ticker)
            continue
        cik = ticker_map[ticker]["cik"]
        logger.info("SEC: downloading %s %s for %s", form, limit, ticker)

        try:
            count = downloader.get(
                form,
                ticker,
                limit=limit,
                after=after,
                download_details=True,
            )
            logger.info("SEC: %s -> %s filing(s)", ticker, count)
        except Exception:
            logger.exception("SEC: download failed for %s", ticker)
            continue

        company_facts: Dict[str, Any] = {}
        metrics: Dict[str, Dict[str, Any]] = {}
        try:
            company_facts = _fetch_company_facts(
                session, ticker, cik, raw_dir
            )
            metrics = _extract_sec_metrics(company_facts)
        except Exception:
            logger.exception(
                "SEC: could not load XBRL company facts for %s", ticker
            )

        html_path = _find_primary_document(raw_dir, ticker, form)
        if html_path is None:
            logger.error("SEC: no primary document found for %s", ticker)
            continue

        company = (
            company_facts.get("entityName")
            or ticker_map[ticker]["company"]
            or ticker
        )
        period_end = (
            metrics.get("revenue", {}).get("end")
            or metrics.get("net_income", {}).get("end")
        )
        fiscal_year = (
            metrics.get("revenue", {}).get("fy")
            or (period_end[:4] if period_end else "unknown")
        )
        filed = metrics.get("revenue", {}).get("filed")
        doc_id = f"sec_{ticker.lower()}_{form.lower().replace('-', '')}_fy{fiscal_year}"
        if skip_existing and (out_dir / "sec" / f"{doc_id}.md").exists():
            logger.info("SEC: reusing existing %s", doc_id)
            existing = _read_manifest_doc(out_dir, doc_id)
            if existing:
                documents.append(existing)
                continue

        title = f"{company} {form} for fiscal year {fiscal_year}"
        try:
            markdown = sec_html_to_markdown(html_path, title)
            highlights = sec_financial_highlights(
                metrics, fiscal_year, period_end, company=company
            )
            if highlights:
                first_line, _, rest = markdown.partition("\n")
                markdown = f"{first_line}\n\n{highlights}\n\n{rest}"
        except Exception:
            logger.exception("SEC: Docling conversion failed for %s", ticker)
            continue

        relative_path = Path("sec") / f"{doc_id}.md"
        write_text(out_dir / relative_path, markdown)

        documents.append(
            {
                "doc_id": doc_id,
                "source": "sec",
                "path": relative_path.as_posix(),
                "title": title,
                "url": (
                    "https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{html_path.parent.name.replace('-', '')}/"
                    f"{html_path.name}"
                ),
                "sha256": sha256_text(markdown),
                "bytes": len(markdown.encode("utf-8")),
                "metadata": {
                    "ticker": ticker,
                    "cik": cik,
                    "company": company,
                    "form": form,
                    "accession": html_path.parent.name,
                    "fiscal_year": int(fiscal_year)
                    if str(fiscal_year).isdigit()
                    else fiscal_year,
                    "period_end": period_end,
                    "filed": filed,
                    "metrics": {
                        name: {
                            "value": fact["value"],
                            "formatted": format_usd(fact["value"]),
                            "start": fact.get("start"),
                            "end": fact.get("end"),
                            "tag": fact.get("tag"),
                        }
                        for name, fact in metrics.items()
                    },
                },
            }
        )
        time.sleep(0.5)

    return documents


def _read_manifest_doc(out_dir: Path, doc_id: str) -> Optional[Dict[str, Any]]:
    manifest = out_dir / "manifest.json"
    if not manifest.exists():
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    for document in payload.get("documents", []):
        if document.get("doc_id") == doc_id:
            return document
    return None


# ---------------------------------------------------------------------------
# IETF RFCs
# ---------------------------------------------------------------------------
def parse_rfc_header(text: str) -> Dict[str, str]:
    """Read the RFC number, title and publication month from the header.

    RFC front matter is not uniform: some documents carry the title on the
    ``RFC NNNN ... Title ... Date`` running-header line, while others centre it
    on its own line below the author block.  Both layouts are handled here.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    header = lines[:30]

    number = ""
    for line in header:
        match = re.search(r"Request for Comments:\s*(\d+)", line)
        if match:
            number = match.group(1)
            break
    if not number:
        for line in header:
            match = RFC_TITLE_LINE_RE.match(line)
            if match:
                number = match.group(1)
                break

    published = ""
    for line in header:
        match = re.search(rf"\b({MONTHS})\s+(\d{{4}})\b", line)
        if match:
            published = f"{match.group(1)} {match.group(2)}"
            break

    skip_prefixes = (
        "Internet Engineering",
        "Request for Comments",
        "STD:",
        "Obsoletes:",
        "Updates:",
        "Category:",
        "ISSN:",
        "Stream:",
        "DOI:",
    )
    header_end = 0
    for index, line in enumerate(header):
        if line.startswith("ISSN:"):
            header_end = index + 1
        elif line.startswith("Category:") and not header_end:
            header_end = index + 1

    title = ""
    title_started = False
    for line in header[header_end:]:
        stripped = line.strip()
        if not stripped:
            if title_started:
                break
            continue
        if stripped in {
            "Abstract",
            "Status of This Memo",
            "Copyright Notice",
        }:
            break
        if stripped.startswith(skip_prefixes):
            continue
        if line.startswith((" ", "\t")) and len(stripped) <= 160:
            if not title_started:
                title = stripped
                title_started = True
            else:
                title = f"{title} {stripped}"
        elif title_started:
            break

    # Fallback for documents that only expose the running-header layout,
    # e.g. "RFC 9110        HTTP Semantics        June 2022".
    if not title or not published:
        for line in header:
            match = RFC_TITLE_LINE_RE.match(line)
            if match:
                title = title or match.group(2).strip()
                published = published or match.group(3).strip()
                break

    return {
        "number": number,
        "title": title,
        "published": published,
    }


def normalize_rfc_text(text: str) -> str:
    """Remove pagination and add Markdown headings for RFC sections."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    pages = text.split("\f")
    cleaned_pages: List[str] = []
    for page in pages:
        lines = []
        for line in page.split("\n"):
            if RFC_FOOTER_RE.search(line):
                continue
            if RFC_RUNNING_HEADER_RE.match(line):
                continue
            lines.append(line.rstrip())
        cleaned_pages.append("\n".join(lines))

    text = "\n".join(cleaned_pages)
    output: List[str] = []
    for line in text.split("\n"):
        match = RFC_SECTION_RE.match(line)
        if match and "..." not in line and len(line) <= 120:
            number, title = match.group(1), match.group(2).strip()
            if title[:1].isupper() and not title.endswith(","):
                level = min(number.count(".") + 2, 6)
                output.append(f"{'#' * level} {number}. {title}")
                continue
        output.append(line)

    text = "\n".join(output)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip() + "\n"


def download_rfc(
    config: Dict[str, Any],
    out_dir: Path,
    *,
    session: requests.Session,
    skip_existing: bool,
) -> List[Dict[str, Any]]:
    cfg = config.get("rfc", {}) or {}
    numbers = [int(number) for number in cfg.get("numbers", [])]
    base_url = str(
        cfg.get("base_url", "https://www.rfc-editor.org/rfc")
    ).rstrip("/")

    documents: List[Dict[str, Any]] = []
    for number in numbers:
        doc_id = f"rfc_{number}"
        relative_path = Path("rfc") / f"{doc_id}.md"
        if skip_existing and (out_dir / relative_path).exists():
            existing = _read_manifest_doc(out_dir, doc_id)
            if existing:
                logger.info("RFC: reusing existing %s", doc_id)
                documents.append(existing)
                continue

        url = f"{base_url}/rfc{number}.txt"
        logger.info("RFC: downloading RFC %s", number)
        try:
            response = session.get(url, timeout=60)
            response.raise_for_status()
        except Exception:
            logger.exception("RFC: download failed for RFC %s", number)
            continue

        header = parse_rfc_header(response.text)
        title = header.get("title", f"RFC {number}")
        published = header.get("published", "unknown")
        body = normalize_rfc_text(response.text)
        markdown = (
            f"# RFC {number}: {title}\n\n"
            f"## Publication Metadata\n"
            f"- RFC number: {number}\n"
            f"- Title: {title}\n"
            f"- Published: {published}\n"
            f"- Source: {url}\n\n"
            f"{body}"
        )
        write_text(out_dir / relative_path, markdown)

        documents.append(
            {
                "doc_id": doc_id,
                "source": "rfc",
                "path": relative_path.as_posix(),
                "title": f"RFC {number}: {title}",
                "url": url,
                "sha256": sha256_text(markdown),
                "bytes": len(markdown.encode("utf-8")),
                "metadata": {
                    "rfc": number,
                    "title": title,
                    "published": published,
                },
            }
        )
        time.sleep(0.2)

    return documents


# ---------------------------------------------------------------------------
# PubMed clinical trials
# ---------------------------------------------------------------------------
def _text_of(node: Optional[ET.Element]) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def parse_pubmed_xml(xml_text: str) -> List[Dict[str, Any]]:
    """Parse an EFetch XML payload into plain records."""
    root = ET.fromstring(xml_text)
    records: List[Dict[str, Any]] = []

    for article in root.findall(".//PubmedArticle"):
        pmid = _text_of(article.find(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        title = _text_of(article.find(".//Article/ArticleTitle"))
        journal = _text_of(article.find(".//Journal/Title"))
        journal_abbrev = _text_of(article.find(".//Journal/ISOAbbreviation"))
        pub_date = article.find(".//JournalIssue/PubDate")
        year = _text_of(pub_date.find("Year")) if pub_date is not None else ""
        if not year and pub_date is not None:
            year = _text_of(pub_date.find("MedlineDate"))[:4]
        month = _text_of(pub_date.find("Month")) if pub_date is not None else ""

        abstract_parts: List[Dict[str, str]] = []
        for node in article.findall(".//Abstract/AbstractText"):
            text = _text_of(node)
            if text:
                abstract_parts.append(
                    {
                        "label": node.get("Label")
                        or node.get("NlmCategory")
                        or "",
                        "text": text,
                    }
                )

        doi = ""
        for location in article.findall(".//ELocationID"):
            if location.get("EIdType") == "doi":
                doi = _text_of(location)
                break

        keywords = [
            _text_of(node)
            for node in article.findall(".//KeywordList/Keyword")
            if _text_of(node)
        ]
        publication_types = [
            _text_of(node)
            for node in article.findall(".//PublicationTypeList/PublicationType")
            if _text_of(node)
        ]
        authors = []
        for author in article.findall(".//AuthorList/Author")[:12]:
            last = _text_of(author.find("LastName"))
            initials = _text_of(author.find("Initials"))
            if last:
                authors.append(f"{last} {initials}".strip())

        records.append(
            {
                "pmid": pmid,
                "title": title,
                "journal": journal,
                "journal_abbrev": journal_abbrev,
                "year": year,
                "month": month,
                "doi": doi,
                "authors": authors,
                "abstract_parts": abstract_parts,
                "keywords": keywords,
                "publication_types": publication_types,
            }
        )
    return records


def pubmed_record_to_markdown(record: Dict[str, Any]) -> str:
    title = record["title"] or f"PubMed record {record['pmid']}"
    lines = [f"# {title} (PMID {record['pmid']})", ""]
    lines.extend(["## Publication Metadata", ""])
    lines.append(f"- PMID: {record['pmid']}")
    if record.get("journal"):
        lines.append(f"- Journal: {record['journal']}")
    if record.get("year"):
        lines.append(f"- Publication year: {record['year']}")
    if record.get("doi"):
        lines.append(f"- DOI: {record['doi']}")
    if record.get("authors"):
        lines.append(f"- Authors: {', '.join(record['authors'])}")
    if record.get("publication_types"):
        lines.append(
            "- Publication types: "
            + ", ".join(record["publication_types"])
        )
    lines.extend(["", "## Abstract", ""])
    label_map = {
        "BACKGROUND": "Background and Objective",
        "OBJECTIVE": "Objective",
        "OBJECTIVES": "Objectives",
        "METHODS": "Methods",
        "PATIENTS AND METHODS": "Methods",
        "MATERIALS AND METHODS": "Methods",
        "RESULTS": "Results",
        "CONCLUSION": "Conclusions",
        "CONCLUSIONS": "Conclusions",
        "DISCUSSION": "Discussion",
    }
    for index, part in enumerate(record["abstract_parts"]):
        raw_label = (part.get("label") or "").strip()
        heading = label_map.get(
            raw_label.upper(),
            raw_label.title() if raw_label else (
                "Objective" if index == 0 else "Abstract"
            ),
        )
        lines.append(f"### {heading}")
        lines.append(part["text"])
        lines.append("")
    if record.get("keywords"):
        lines.extend(["## Keywords", ""])
        lines.extend(f"- {keyword}" for keyword in record["keywords"])
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def download_pubmed(
    config: Dict[str, Any],
    out_dir: Path,
    *,
    session: requests.Session,
    skip_existing: bool,
) -> List[Dict[str, Any]]:
    cfg = config.get("pubmed", {}) or {}
    queries = cfg.get("queries", []) or []
    retmax = int(cfg.get("retmax_per_query", 2))
    base_url = str(
        cfg.get("base_url", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils")
    ).rstrip("/")
    email = os.getenv("NCBI_EMAIL") or cfg.get("email", "")
    tool = cfg.get("tool", "multi-hop-hybrid-rag-test")

    documents: List[Dict[str, Any]] = []
    for query in queries:
        topic = str(query.get("name") or "pubmed")
        term = str(query["term"])
        logger.info("PubMed: searching %r", term)
        try:
            search = session.get(
                f"{base_url}/esearch.fcgi",
                params={
                    "db": "pubmed",
                    "term": term,
                    "retmode": "json",
                    "retmax": retmax,
                    "tool": tool,
                    "email": email,
                },
                timeout=60,
            )
            search.raise_for_status()
            pmids = search.json().get("esearchresult", {}).get("idlist", [])
        except Exception:
            logger.exception("PubMed: search failed for %r", term)
            continue

        if not pmids:
            logger.warning("PubMed: no results for %r", term)
            continue

        try:
            fetch = session.get(
                f"{base_url}/efetch.fcgi",
                params={
                    "db": "pubmed",
                    "id": ",".join(pmids),
                    "retmode": "xml",
                    "tool": tool,
                    "email": email,
                },
                timeout=60,
            )
            fetch.raise_for_status()
            records = parse_pubmed_xml(fetch.text)
        except Exception:
            logger.exception("PubMed: fetch failed for %r", term)
            continue

        for record in records:
            doc_id = f"pubmed_{record['pmid']}"
            relative_path = Path("pubmed") / f"{doc_id}.md"
            if skip_existing and (out_dir / relative_path).exists():
                existing = _read_manifest_doc(out_dir, doc_id)
                if existing:
                    logger.info("PubMed: reusing existing %s", doc_id)
                    documents.append(existing)
                    continue

            markdown = pubmed_record_to_markdown(record)
            write_text(out_dir / relative_path, markdown)

            objective = ""
            for part in record["abstract_parts"]:
                if part["label"].upper() in {"BACKGROUND", "OBJECTIVE", "OBJECTIVES"}:
                    objective = part["text"]
                    break
            if not objective and record["abstract_parts"]:
                objective = record["abstract_parts"][0]["text"]

            documents.append(
                {
                    "doc_id": doc_id,
                    "source": "pubmed",
                    "path": relative_path.as_posix(),
                    "title": record["title"] or f"PubMed {record['pmid']}",
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{record['pmid']}/",
                    "sha256": sha256_text(markdown),
                    "bytes": len(markdown.encode("utf-8")),
                    "metadata": {
                        "pmid": record["pmid"],
                        "journal": record["journal"],
                        "year": record["year"],
                        "doi": record["doi"],
                        "topic": topic,
                        "abstract_labels": [
                            part["label"] for part in record["abstract_parts"]
                        ],
                        "objective": objective,
                    },
                }
            )
        time.sleep(0.4)

    return documents


# ---------------------------------------------------------------------------
# Golden dataset
# ---------------------------------------------------------------------------
def _first_sentence(text: str, max_chars: int = 320) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ""
    sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    if len(sentence) > max_chars:
        sentence = sentence[:max_chars].rsplit(" ", 1)[0] + "..."
    return sentence


def build_golden_dataset(
    documents: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Create starter evaluation questions whose answers are known facts."""
    samples: List[Dict[str, Any]] = []
    sec_docs = [
        doc
        for doc in documents
        if doc["source"] == "sec" and doc["metadata"].get("metrics")
    ]
    rfc_docs = [doc for doc in documents if doc["source"] == "rfc"]
    pubmed_docs = [
        doc
        for doc in documents
        if doc["source"] == "pubmed" and doc["metadata"].get("objective")
    ]

    for doc in sec_docs:
        meta = doc["metadata"]
        company = meta.get("company", meta.get("ticker"))
        metrics = meta["metrics"]
        fiscal_year = meta.get("fiscal_year")
        revenue = metrics.get("revenue")
        if revenue:
            samples.append(
                {
                    "query": (
                        f"What total revenue did {company} report for fiscal "
                        f"year {fiscal_year} in its {meta.get('form', '10-K')}?"
                    ),
                    "ground_truth": (
                        f"{company} reported total revenue of "
                        f"{revenue['formatted']} for the fiscal year ended "
                        f"{revenue['end']}."
                    ),
                    "metadata": {
                        "domain": "sec",
                        "complexity": "single_hop",
                        "doc_ids": [doc["doc_id"]],
                    },
                }
            )

    if len(sec_docs) >= 2:
        ranked = sorted(
            sec_docs,
            key=lambda doc: doc["metadata"]["metrics"].get(
                "research_and_development", {}
            ).get("value", float("-inf")),
            reverse=True,
        )
        winner = ranked[0]
        wmeta = winner["metadata"]
        wrd = wmeta["metrics"]["research_and_development"]
        names = ", ".join(
            doc["metadata"].get("company", doc["metadata"].get("ticker"))
            for doc in sec_docs
        )
        samples.append(
            {
                "query": (
                    f"Among {names}, which company reported the highest "
                    "research and development expense in its most recent "
                    "10-K, and what was that amount?"
                ),
                "ground_truth": (
                    f"{wmeta.get('company')} reported the highest research "
                    f"and development expense at {wrd['formatted']} for the "
                    f"fiscal year ended {wrd['end']}."
                ),
                "metadata": {
                    "domain": "sec",
                    "complexity": "multi_hop",
                    "doc_ids": [doc["doc_id"] for doc in sec_docs],
                },
            }
        )

        pair = sec_docs[:2]
        left, right = pair[0]["metadata"], pair[1]["metadata"]
        left_income = left["metrics"].get("net_income")
        right_income = right["metrics"].get("net_income")
        if left_income and right_income:
            higher, lower = (
                (left, right)
                if left_income["value"] >= right_income["value"]
                else (right, left)
            )
            higher_income = higher["metrics"]["net_income"]
            lower_income = lower["metrics"]["net_income"]
            difference = (
                higher_income["value"] - lower_income["value"]
            )
            samples.append(
                {
                    "query": (
                        "Compare the most recent 10-K net income of "
                        f"{left.get('company')} and {right.get('company')}. "
                        "Which company reported higher net income and by "
                        "how much?"
                    ),
                    "ground_truth": (
                        f"{higher.get('company')} reported higher net income "
                        f"at {higher_income['formatted']} versus "
                        f"{lower_income['formatted']} for {lower.get('company')}, "
                        f"a difference of {format_usd(difference)}."
                    ),
                    "metadata": {
                        "domain": "sec",
                        "complexity": "multi_hop",
                        "doc_ids": [pair[0]["doc_id"], pair[1]["doc_id"]],
                    },
                }
            )

    for doc in rfc_docs:
        meta = doc["metadata"]
        samples.append(
            {
                "query": (
                    f"What is the full title and publication date of "
                    f"RFC {meta['rfc']}?"
                ),
                "ground_truth": (
                    f"RFC {meta['rfc']} is titled \u201c{meta['title']}\u201d "
                    f"and was published in {meta['published']}."
                ),
                "metadata": {
                    "domain": "rfc",
                    "complexity": "single_hop",
                    "doc_ids": [doc["doc_id"]],
                },
            }
        )

    if len(rfc_docs) >= 2:
        listed = "; ".join(
            f"RFC {doc['metadata']['rfc']} ({doc['metadata']['title']})"
            for doc in rfc_docs
        )
        samples.append(
            {
                "query": (
                    "List the RFCs in the corpus with their full titles."
                ),
                "ground_truth": listed + ".",
                "metadata": {
                    "domain": "rfc",
                    "complexity": "multi_hop",
                    "doc_ids": [doc["doc_id"] for doc in rfc_docs],
                },
            }
        )

        for keyword in ("TLS 1.3", "OAuth 2.0", "HTTP Semantics"):
            matches = [
                doc
                for doc in rfc_docs
                if keyword.lower() in doc["metadata"]["title"].lower()
            ]
            if not matches:
                continue
            target = matches[0]
            samples.append(
                {
                    "query": (
                        f"Which RFC in the corpus covers {keyword}?"
                    ),
                    "ground_truth": (
                        f"RFC {target['metadata']['rfc']}, "
                        f"\u201c{target['metadata']['title']}\u201d."
                    ),
                    "metadata": {
                        "domain": "rfc",
                        "complexity": "single_hop",
                        "doc_ids": [target["doc_id"]],
                    },
                }
            )

    for doc in pubmed_docs:
        meta = doc["metadata"]
        objective = _first_sentence(meta["objective"])
        if not objective:
            continue
        samples.append(
            {
                "query": (
                    f"What was the stated objective of the clinical trial "
                    f"with PMID {meta['pmid']}?"
                ),
                "ground_truth": objective,
                "metadata": {
                    "domain": "pubmed",
                    "complexity": "single_hop",
                    "doc_ids": [doc["doc_id"]],
                },
            }
        )
        samples.append(
            {
                "query": (
                    f"What journal and publication year are associated with "
                    f"the clinical trial PMID {meta['pmid']}?"
                ),
                "ground_truth": (
                    f"PMID {meta['pmid']} was published in "
                    f"{meta.get('journal') or 'an indexed journal'} in "
                    f"{meta.get('year') or 'an unknown year'}."
                ),
                "metadata": {
                    "domain": "pubmed",
                    "complexity": "single_hop",
                    "doc_ids": [doc["doc_id"]],
                },
            }
        )

    topics = sorted(
        {doc["metadata"].get("topic") for doc in pubmed_docs if doc["metadata"].get("topic")}
    )
    if len(topics) >= 2:
        first_by_topic = []
        for topic in topics:
            match = next(
                (
                    doc
                    for doc in pubmed_docs
                    if doc["metadata"].get("topic") == topic
                ),
                None,
            )
            if match:
                first_by_topic.append((topic, match))
        if len(first_by_topic) >= 2:
            ground_truth = " ".join(
                f"The {topic} topic is represented by PMID "
                f"{doc['metadata']['pmid']} ({doc['metadata'].get('year')});"
                for topic, doc in first_by_topic
            )
            samples.append(
                {
                    "query": (
                        "The corpus contains PubMed trials grouped by topic. "
                        "For each topic, name one PMID that represents it."
                    ),
                    "ground_truth": ground_truth.rstrip(";") + ".",
                    "metadata": {
                        "domain": "pubmed",
                        "complexity": "multi_hop",
                        "doc_ids": [doc["doc_id"] for _, doc in first_by_topic],
                    },
                }
            )

    years = [
        (int(doc["metadata"]["year"]), doc)
        for doc in pubmed_docs
        if str(doc["metadata"].get("year", "")).isdigit()
    ]
    if len(years) >= 2:
        earliest_year, earliest_doc = min(years, key=lambda item: item[0])
        samples.append(
            {
                "query": (
                    "Across the PubMed trials in the corpus, which one has "
                    "the earliest publication year, and what is its PMID?"
                ),
                "ground_truth": (
                    f"PMID {earliest_doc['metadata']['pmid']} has the earliest "
                    f"publication year ({earliest_year})."
                ),
                "metadata": {
                    "domain": "pubmed",
                    "complexity": "multi_hop",
                    "doc_ids": [doc["doc_id"] for _, doc in years],
                },
            }
        )

    return samples


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def merge_documents(
    existing: Iterable[Dict[str, Any]],
    fresh: Iterable[Dict[str, Any]],
    sources: Sequence[str],
) -> List[Dict[str, Any]]:
    fresh = list(fresh)
    fresh_ids = {doc["doc_id"] for doc in fresh}
    kept = [
        doc
        for doc in existing
        if doc.get("source") not in sources and doc.get("doc_id") not in fresh_ids
    ]
    by_id = {doc["doc_id"]: doc for doc in kept + fresh}
    return sorted(
        by_id.values(),
        key=lambda doc: (doc.get("source", ""), doc.get("doc_id", "")),
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare free SEC/RFC/PubMed test corpora for the RAG system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument(
        "--source",
        default="all",
        help="Comma-separated sources to prepare: all, sec, rfc, pubmed",
    )
    parser.add_argument(
        "--sec-tickers",
        help="Comma-separated tickers (overrides config)",
    )
    parser.add_argument("--sec-limit", type=int, help="Filings per ticker")
    parser.add_argument("--sec-after", help="Earliest filing date (YYYY-MM-DD)")
    parser.add_argument(
        "--rfc",
        help="Comma-separated RFC numbers (overrides config)",
    )
    parser.add_argument("--pubmed-retmax", type=int, help="Results per query")
    parser.add_argument(
        "--golden-path",
        default=str(DEFAULT_GOLDEN_PATH),
        help="Where to write the starter golden dataset",
    )
    parser.add_argument(
        "--no-golden",
        action="store_true",
        help="Do not write data/golden_dataset.json",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse documents already present in the corpus",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    config = load_config(Path(args.config))
    source_arg = args.source.strip().lower()
    sources = (
        ["sec", "rfc", "pubmed"]
        if source_arg == "all"
        else [item.strip() for item in source_arg.split(",") if item.strip()]
    )
    unknown = set(sources) - {"sec", "rfc", "pubmed"}
    if unknown:
        logger.error("Unknown source(s): %s", ", ".join(sorted(unknown)))
        return 2

    # Command-line overrides.
    config.setdefault("sec", {})
    config.setdefault("rfc", {})
    config.setdefault("pubmed", {})
    if args.sec_tickers:
        config["sec"]["tickers"] = [
            ticker.strip().upper()
            for ticker in args.sec_tickers.split(",")
            if ticker.strip()
        ]
    if args.sec_limit is not None:
        config["sec"]["limit"] = args.sec_limit
    if args.sec_after:
        config["sec"]["after"] = args.sec_after
    if args.rfc:
        config["rfc"]["numbers"] = [
            int(number.strip())
            for number in args.rfc.split(",")
            if number.strip()
        ]
    if args.pubmed_retmax is not None:
        config["pubmed"]["retmax_per_query"] = args.pubmed_retmax

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    user_agent = os.getenv("SEC_USER_AGENT") or config["sec"].get(
        "user_agent", "multi-hop-hybrid-rag-test admin@example.com"
    )
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
    )

    fresh: List[Dict[str, Any]] = []
    if "sec" in sources:
        fresh.extend(
            download_sec(
                config,
                raw_dir,
                out_dir,
                session=session,
                skip_existing=args.skip_existing,
            )
        )
    if "rfc" in sources:
        fresh.extend(
            download_rfc(
                config,
                out_dir,
                session=session,
                skip_existing=args.skip_existing,
            )
        )
    if "pubmed" in sources:
        fresh.extend(
            download_pubmed(
                config,
                out_dir,
                session=session,
                skip_existing=args.skip_existing,
            )
        )

    manifest_path = out_dir / "manifest.json"
    existing_documents: List[Dict[str, Any]] = []
    if manifest_path.exists():
        try:
            existing_documents = json.loads(
                manifest_path.read_text(encoding="utf-8")
            ).get("documents", [])
        except json.JSONDecodeError:
            logger.warning("Could not parse existing manifest; replacing it")

    documents = merge_documents(existing_documents, fresh, sources)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": sorted({doc["source"] for doc in documents}),
        "num_documents": len(documents),
        "documents": documents,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote %s with %s documents", manifest_path, len(documents))

    if not args.no_golden:
        golden = build_golden_dataset(documents)
        golden_path = Path(args.golden_path)
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")
        logger.info("Wrote %s starter questions", len(golden))
        if not golden:
            logger.warning(
                "Golden dataset is empty; check that downloads succeeded"
            )

    by_source: Dict[str, int] = {}
    for doc in documents:
        by_source[doc["source"]] = by_source.get(doc["source"], 0) + 1
    print("\nCorpus summary")
    print("-" * 40)
    for source in ("sec", "rfc", "pubmed"):
        if source in by_source:
            print(f"  {source:<8} {by_source[source]:>3} document(s)")
    print(f"  manifest {manifest_path}")
    if not args.no_golden:
        print(f"  golden   {args.golden_path}")
    print(
        "\nNext: python scripts/ingest_corpus.py --domain all --limit 3"
    )
    return 0 if documents else 1


if __name__ == "__main__":
    sys.exit(main())
