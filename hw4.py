"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import threading
import time
import traceback
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

_KNOWN_COMPANIES: dict[str, str] = {}
_PARSE_CACHE: dict[str, dict] = {}
_ENTITY_LLM = None
_ANSWERABILITY_LLM = None
_ANSWERABILITY_CACHE: dict[str, bool] = {}

_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+")
_QUERY_STOPWORDS = {
    "a", "an", "and", "at", "be", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "higher", "hold", "held", "how", "in", "is", "it",
    "its", "more", "much", "of", "on", "or", "than", "the", "their", "they",
    "to", "was", "were", "what", "when", "which", "who", "whose", "with",
    "company", "companies", "report", "reported", "according", "end", "ended",
    "year", "fiscal", "fy", "december", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october", "november",
    "usd", "million", "millions", "billion", "billions", "percent", "percentage",
}
_SYNONYMS = {
    "cash": ("cash equivalents", "cash and cash equivalents"),
    "cash equivalents": ("cash",),
    "revenue": ("sales",),
    "sales": ("revenue",),
    "net income": ("profit", "net earnings"),
    "net profit": ("net income", "earnings"),
    "operating income": ("operating profit",),
    "gross profit": ("gross income",),
    "accounts receivable": ("receivables", "trade receivables"),
    "receivables": ("accounts receivable",),
    "borrowings": ("debt", "loans"),
    "debt": ("borrowings", "loans"),
    "employees": ("headcount", "staff"),
    "headcount": ("employees", "staff"),
    "target price": ("price target",),
    "price target": ("target price",),
    "share repurchase": ("buyback", "repurchase programme"),
    "chief executive officer": ("ceo",),
    "chief financial officer": ("cfo",),
}
_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "ltd", "limited", "plc",
    "llc", "co", "company",
}


class BM25Index:
    """Small pure-Python BM25 index; the corpus is small and contains no embeddings."""

    def __init__(self, tokenized_documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.documents = tokenized_documents
        self.k1 = k1
        self.b = b
        self.lengths = [len(document) for document in tokenized_documents]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency: Counter[str] = Counter()
        self.term_frequencies = []
        for document in tokenized_documents:
            frequencies = Counter(document)
            self.term_frequencies.append(frequencies)
            document_frequency.update(frequencies.keys())
        count = max(len(tokenized_documents), 1)
        raw_idf = {
            term: math.log(count - frequency + 0.5) - math.log(frequency + 0.5)
            for term, frequency in document_frequency.items()
        }
        average_idf = sum(raw_idf.values()) / max(len(raw_idf), 1)
        self.idf = {
            term: value if value >= 0 else 0.25 * average_idf
            for term, value in raw_idf.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        terms = set(query_tokens)
        scores = []
        for frequencies, length in zip(self.term_frequencies, self.lengths):
            normalization = self.k1 * (
                1 - self.b + self.b * length / max(self.average_length, 1.0)
            )
            score = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if frequency:
                    score += self.idf.get(term, 0.0) * (
                        frequency * (self.k1 + 1) / (frequency + normalization)
                    )
            scores.append(score)
        return scores


def _squash_space(value: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or ""))).strip()


def _company_name_key(value: Any) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", str(value)).casefold()).split()
    while words and words[-1].rstrip(".") in _LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def _plain_text(value: str) -> str:
    return BeautifulSoup(value or "", "html.parser").get_text(" ", strip=True)


def _expand_table_grid(rows: list[Any]) -> list[list[str]]:
    """Expand rowspan/colspan cells into a rectangular text grid."""
    grid: list[list[str]] = []
    pending: dict[tuple[int, int], tuple[str, int]] = {}
    for row_index, tr in enumerate(rows):
        row: list[str] = []
        for (r, c), (value, remaining) in list(pending.items()):
            if r == row_index:
                while len(row) <= c:
                    row.append("")
                row[c] = value
                if remaining <= 1:
                    del pending[(r, c)]
                else:
                    pending[(r + 1, c)] = (value, remaining - 1)
                    del pending[(r, c)]

        col = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while col < len(row) and row[col]:
                col += 1
            text = _squash_space(cell.get_text(" ", strip=True))
            colspan = max(1, int(cell.get("colspan", 1) or 1))
            rowspan = max(1, int(cell.get("rowspan", 1) or 1))
            for offset in range(colspan):
                target = col + offset
                while len(row) <= target:
                    row.append("")
                row[target] = text
                if rowspan > 1:
                    pending[(row_index + 1, target)] = (text, rowspan - 1)
            col += colspan
        grid.append(row)
    width = max((len(row) for row in grid), default=0)
    return [row + [""] * (width - len(row)) for row in grid]


def _split_long_text(text: str, limit: int) -> list[str]:
    text = _squash_space(text)
    if len(text) <= limit:
        return [text] if text else []
    parts: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _document_metadata(file_name: str, html: str) -> tuple[str, int, str, BeautifulSoup]:
    soup = BeautifulSoup(html, "html.parser")
    whole_text = _plain_text(html)
    front_text = " ".join(
        [soup.title.get_text(" ", strip=True) if soup.title else ""]
        + [heading.get_text(" ", strip=True) for heading in soup.find_all(["h1", "h2", "h3"])[:4]]
        + [whole_text[:700]]
    )
    first_heading = soup.find("h1")
    raw_company = _squash_space(first_heading.get_text(" ", strip=True) if first_heading else "")
    company = re.sub(r"\s*\([^)]*\)\s*$", "", raw_company).strip()
    company = re.sub(
        r"\s+(?:incorporated|inc\.?|corp\.?|corporation|ltd\.?|limited|plc|llc|co\.?)$",
        "",
        company,
        flags=re.IGNORECASE,
    ).strip()

    if re.search(r"earnings conference call|earnings call|earnings call transcript", front_text, re.IGNORECASE):
        doc_type = "earnings_call"
        year_match = re.search(
            r"(?:full year|FY)\s*(20\d{2})\s+earnings(?: conference)? call",
            front_text,
            re.IGNORECASE,
        )
    elif re.search(r"equity research|results review", front_text, re.IGNORECASE):
        doc_type = "research_report"
        year_match = re.search(r"FY\s*(20\d{2})\s+results review", front_text, re.IGNORECASE)
    else:
        doc_type = "annual_report"
        year_match = re.search(r"annual report\s+(20\d{2})", whole_text, re.IGNORECASE)
    if not year_match:
        year_match = re.search(r"\b(20\d{2})\b", whole_text)
    if not company or not year_match:
        raise ValueError(f"Could not parse company/year from {file_name}")
    return company, int(year_match.group(1)), doc_type, soup


def _tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    tokens = _TOKEN_RE.findall(text)
    return [token.replace(",", "") for token in tokens if token not in _QUERY_STOPWORDS]


def _expanded_query_tokens(question: str) -> list[str]:
    tokens = _tokenize(question)
    expanded = list(tokens)
    lowered = unicodedata.normalize("NFKC", question).casefold()
    for phrase, alternatives in _SYNONYMS.items():
        if phrase in lowered:
            for alternative in alternatives:
                expanded.extend(_tokenize(alternative))
    return expanded or ["company"]


def _contains_table_rows(chunk: Document) -> bool:
    return any(" | " in line and ": " in line for line in chunk.page_content.splitlines())


def _table_metric_overlap(question: str, chunk: Document, companies: list[str]) -> float:
    question_terms = _tokenize(question)
    for company in companies:
        remove = set(_tokenize(company))
        question_terms = [term for term in question_terms if term not in remove]
    question_terms = [term for term in question_terms if not term.isdigit()]
    if not question_terms:
        return 0.0
    passage_tokens = _tokenize(chunk.page_content)
    passage_terms = set(passage_tokens)
    overlap = len(set(question_terms) & passage_terms) / len(set(question_terms))
    phrase = " ".join(question_terms)
    if len(question_terms) > 1 and phrase in " ".join(passage_tokens):
        return 2.0 + overlap
    return overlap


def _known_company_mentions(question: str) -> list[str]:
    matches: list[tuple[int, str]] = []
    for key, canonical in sorted(_KNOWN_COMPANIES.items(), key=lambda item: len(item[0]), reverse=True):
        escaped = re.escape(canonical)
        suffix = r"(?:\s+(?:incorporated|inc\.?|corp\.?|corporation|ltd\.?|limited|plc|llc|co\.?))?"
        pattern = re.compile(r"(?<![A-Za-z0-9])" + escaped + suffix + r"(?![A-Za-z0-9])", re.IGNORECASE)
        for match in pattern.finditer(question):
            after = question[match.end():]
            next_word = re.match(r"\s+([A-Z][A-Za-z]+)\b", after)
            if next_word and next_word.group(1).casefold() not in _LEGAL_SUFFIXES:
                continue
            matches.append((match.start(), canonical))
            break
    ordered: list[str] = []
    seen: set[str] = set()
    for _, name in sorted(matches):
        key = _company_name_key(name)
        if key not in seen:
            ordered.append(name)
            seen.add(key)
    return ordered


def _fallback_company_guess(question: str) -> list[str]:
    known = _known_company_mentions(question)
    if known:
        return known
    candidate_pattern = re.compile(
        r"\b(?:[A-Z][A-Za-z0-9&.'-]*)(?:\s+(?:[A-Z][A-Za-z0-9&.'-]*|of|&)){1,4}\b"
    )
    excluded = {
        "what", "which", "who", "when", "where", "how", "on", "at", "in", "the",
        "chief", "financial", "executive", "technology", "officer", "director",
        "december", "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november",
    }
    candidates: list[str] = []
    for match in candidate_pattern.finditer(question):
        words = match.group(0).split()
        if words and words[0].casefold() not in excluded and not re.search(r"\bFY?\s*20\d{2}\b", match.group(0), re.I):
            candidates.append(re.sub(r"(?:'s|’s)$", "", _squash_space(match.group(0))))
    return candidates[:2]


def _llm_company_names(question: str) -> list[str]:
    global _ENTITY_LLM
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return _fallback_company_guess(question)
    try:
        if _ENTITY_LLM is None:
            _ENTITY_LLM = make_llm(temperature=0.0, max_tokens=128)
        prompt = (
            "Extract every company the question asks about. Exclude brokers, research firms, "
            "and audit firms. Include companies even if they may not be in a document library. "
            "Copy each company name as written in the question. Return only JSON of the form "
            '{"companies":["Company A","Company B"]}. If none, return {"companies":[]}.\n\n'
            f"Question: {question}"
        )
        content = str(_ENTITY_LLM.invoke(prompt).content).strip()
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return _fallback_company_guess(question)
        parsed = json.loads(match.group(0))
        names = parsed.get("companies", [])
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list):
            return _fallback_company_guess(question)
        return [_squash_space(name) for name in names if isinstance(name, str) and name.strip()]
    except Exception:
        return _fallback_company_guess(question)


def _question_year(question: str) -> int | None:
    match = re.search(r"\b(?:FY\s*)?(20\d{2})\b", question, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _question_doc_type(question: str) -> str:
    lowered = question.casefold()
    if re.search(r"earnings?\s+(?:conference\s+)?call|conference call|q[1-4]\s+call", lowered):
        return "earnings_call"
    if re.search(
        r"research report|\bbroker\b|\btarget price\b|\bprice target\b|\brating\b|"
        r"\bforecast(?:s|ed|ing)?\b|\bresults review\b|\bestimates?\b",
        lowered,
    ):
        return "research_report"
    return "annual_report"


def _llm_says_supported(question: str, chunks: list[Document]) -> bool | None:
    """Ask the permitted model only whether the passages directly support the request."""
    global _ANSWERABILITY_LLM
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return None
    try:
        if _ANSWERABILITY_LLM is None:
            _ANSWERABILITY_LLM = make_llm(temperature=0.0, max_tokens=16)
        context = "\n\n".join(
            f"Company={c.metadata.get('company')}; document year={c.metadata.get('fiscal_year')}; "
            f"type={c.metadata.get('doc_type')}\n{c.page_content}"
            for c in chunks
        )
        prompt = (
            "Decide whether the passages contain direct evidence for every fact needed to answer "
            "the question. Check the named company, requested fiscal year, metric/person, and all "
            "companies in a comparison. Do not infer missing figures. Reply with exactly YES or NO.\n\n"
            f"Question: {question}\n\nPassages:\n{context}"
        )
        answer = str(_ANSWERABILITY_LLM.invoke(prompt).content).strip().upper()
        first_vote = re.search(r"\b(YES|NO)\b", answer)
        return first_vote.group(1) == "YES" if first_vote else None
    except Exception:
        return None


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html or "", "html.parser")
    table = soup.find("table")
    if table is None:
        return _squash_space(soup.get_text(" ", strip=True))

    caption_tag = table.find("caption")
    caption = _squash_space(caption_tag.get_text(" ", strip=True) if caption_tag else "")
    all_rows = table.find_all("tr")
    thead = table.find("thead")
    header_rows = thead.find_all("tr") if thead else []
    header_grid = _expand_table_grid(header_rows)
    header_width = max((len(row) for row in header_grid), default=0)
    if not header_rows:
        leading_headers = []
        for tr in all_rows:
            cells = tr.find_all(["th", "td"], recursive=False)
            if len(cells) > 1 and all(cell.name == "th" and cell.get("scope") != "row" for cell in cells):
                leading_headers.append(tr)
            else:
                break
        header_rows = leading_headers
        header_grid = _expand_table_grid(header_rows)
        header_width = max((len(row) for row in header_grid), default=0)

    header_labels: list[str] = []
    for column in range(max(1, header_width)):
        parts: list[str] = []
        for row in header_grid:
            if column < len(row) and row[column] and row[column] not in parts:
                parts.append(row[column])
        header_labels.append(" / ".join(parts))

    header_ids = {id(row) for row in header_rows}
    data_rows = [row for row in all_rows if id(row) not in header_ids]
    rendered: list[str] = [caption] if caption else []
    for source_row, row in zip(data_rows, _expand_table_grid(data_rows)):
        direct_cells = source_row.find_all(["th", "td"], recursive=False)
        if len(direct_cells) == 1 and int(direct_cells[0].get("colspan", 1) or 1) > 1:
            continue
        cells = [_squash_space(value) for value in row]
        while cells and not cells[-1]:
            cells.pop()
        if len(cells) < 2 or not any(cells[1:]):
            continue
        label = cells[0] or "Row"
        value_pairs = []
        for column, value in enumerate(cells[1:], start=1):
            if not value:
                continue
            header = header_labels[column] if column < len(header_labels) else ""
            header = header or f"Column {column + 1}"
            value_pairs.append(f"{header}: {value}")
        if not value_pairs:
            continue
        combined = f"{label} | " + " | ".join(value_pairs)
        if len(combined) <= MAX_LINE_CHARS:
            rendered.append(combined)
        else:
            for pair in value_pairs:
                line = f"{label} | {pair}"
                if len(line) <= MAX_LINE_CHARS:
                    rendered.append(line)
                else:
                    for part in _split_long_text(line, MAX_LINE_CHARS):
                        rendered.append(part)
    return "\n".join(line for line in rendered if line)


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    company, fiscal_year, doc_type, soup = _document_metadata(file_name, html)
    _KNOWN_COMPANIES.setdefault(_company_name_key(company), company)
    metadata = {
        "source": file_name,
        "company": company,
        "fiscal_year": int(fiscal_year),
        "doc_type": doc_type,
    }

    elements = soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"])
    atoms: list[str] = []
    sections: list[str] = []
    for element in elements:
        tag_name = element.name.lower()
        section_prefix = "Section: " + " / ".join(sections) if sections else ""
        if tag_name in {"h1", "h2", "h3", "h4"}:
            heading = _squash_space(element.get_text(" ", strip=True))
            if not heading:
                continue
            if tag_name == "h1":
                sections = [heading]
            elif tag_name == "h2":
                sections = sections[:1] + [heading]
            else:
                sections = sections[:2] + [heading]
            atoms.append("Section: " + " / ".join(sections) + "\n" + heading)
            continue
        if tag_name == "table":
            table_text = table_to_text(str(element))
            lines = [line for line in table_text.splitlines() if line.strip()]
            if not lines:
                continue
            caption = lines[0]
            for row_line in lines[1:]:
                prefix = "Section: " + " / ".join(sections) if sections else ""
                atoms.append("\n".join(part for part in (prefix, caption, row_line) if part))
            continue
        if element.find_parent(["p", "li"]) is not None:
            continue
        body_text = _squash_space(element.get_text(" ", strip=True))
        if not body_text:
            continue
        prefix = "Section: " + " / ".join(sections) if sections else ""
        for part in _split_long_text(body_text, MAX_CHUNK_CHARS - min(len(prefix) + 1, 200)):
            atoms.append("\n".join(part for part in (prefix, part) if part))

    if not atoms:
        fallback = _squash_space(soup.get_text(" ", strip=True))
        atoms.extend(_split_long_text(fallback, MAX_CHUNK_CHARS))

    chunks: list[Document] = []
    current = ""
    for atom in atoms:
        for piece in _split_long_text(atom, MAX_CHUNK_CHARS):
            if not piece:
                continue
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) > MAX_CHUNK_CHARS and current:
                chunks.append(Document(page_content=current, metadata=dict(metadata)))
                current = piece
            else:
                current = candidate
    if current:
        chunks.append(Document(page_content=current, metadata=dict(metadata)))
    return chunks


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    cached = _PARSE_CACHE.get(question)
    if cached is not None:
        return dict(cached)

    companies = _known_company_mentions(question)
    comparison = bool(re.search(r"\b(?:or|versus|vs\.?)\b|which company|between .+ and ", question, re.IGNORECASE))
    if not companies or (comparison and len(companies) < 2):
        extracted = _llm_company_names(question)
        if extracted:
            companies = extracted
    result = {
        "companies": companies,
        "fiscal_year": _question_year(question),
        "doc_type": _question_doc_type(question),
    }
    _PARSE_CACHE[question] = dict(result)
    return result


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    if not chunks:
        return {"chunks": [], "bm25": None, "companies": set(), "doc_types": set()}
    tokenized = [_tokenize(chunk.page_content) or ["document"] for chunk in chunks]
    return {
        "chunks": list(chunks),
        "bm25": BM25Index(tokenized),
        "companies": {_company_name_key(chunk.metadata.get("company", "")) for chunk in chunks},
        "doc_types": {chunk.metadata.get("doc_type") for chunk in chunks},
    }


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not index or not index.get("chunks") or index.get("bm25") is None:
        return []
    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    known = index["companies"]
    if companies and any(_company_name_key(company) not in known for company in companies):
        return []

    requested_year = parsed.get("fiscal_year")
    requested_type = parsed.get("doc_type")
    candidates: list[tuple[int, Document]] = []
    for position, chunk in enumerate(index["chunks"]):
        meta = chunk.metadata or {}
        if companies and _company_name_key(meta.get("company", "")) not in {
            _company_name_key(company) for company in companies
        }:
            continue
        if requested_type and meta.get("doc_type") != requested_type:
            continue
        doc_year = as_year(meta.get("fiscal_year"))
        if requested_year is not None and doc_year is not None:
            if requested_type == "annual_report" and doc_year not in {requested_year, requested_year + 1}:
                continue
            if requested_type == "earnings_call" and not (doc_year <= requested_year <= doc_year + 1):
                continue
            if requested_type == "research_report" and not (doc_year <= requested_year <= doc_year + 2):
                continue
        candidates.append((position, chunk))
    if not candidates:
        return []

    query_tokens = _expanded_query_tokens(question)
    all_scores = index["bm25"].get_scores(query_tokens)
    candidate_scores = [(float(all_scores[position]), chunk) for position, chunk in candidates]
    candidate_scores.sort(key=lambda item: item[0], reverse=True)

    if len(companies) > 1:
        grouped: dict[str, list[tuple[float, Document]]] = defaultdict(list)
        for score, chunk in candidate_scores:
            grouped[_company_name_key(chunk.metadata.get("company", ""))].append((score, chunk))
        selected: list[Document] = []
        for company in companies:
            group = grouped.get(_company_name_key(company), [])
            table_chunks = [item for item in group if _contains_table_rows(item[1])]
            if table_chunks:
                best_table = max(
                    table_chunks,
                    key=lambda item: (
                        _table_metric_overlap(question, item[1], companies),
                        item[0],
                    ),
                )
                selected.append(best_table[1])
            elif group:
                selected.append(group[0][1])
        for rank in range(3):
            for company in companies:
                group = grouped.get(_company_name_key(company), [])
                if rank < len(group) and group[rank][1] not in selected:
                    selected.append(group[rank][1])
                    if len(selected) >= MAX_RETRIEVED:
                        break
            if len(selected) >= MAX_RETRIEVED:
                break
        if len(selected) < MAX_RETRIEVED:
            for _, chunk in candidate_scores:
                if chunk not in selected:
                    selected.append(chunk)
                    if len(selected) >= MAX_RETRIEVED:
                        break
    else:
        selected = [chunk for _, chunk in candidate_scores[:MAX_RETRIEVED]]

    if not selected:
        return []
    if not any(score > 0 for score, _ in candidate_scores):
        return []

    support = _ANSWERABILITY_CACHE.get(question)
    if support is None:
        support = _llm_says_supported(question, selected)
        if support is not None:
            _ANSWERABILITY_CACHE[question] = support
    if support is False:
        return []
    return selected[:MAX_RETRIEVED]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
