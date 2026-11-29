"""Reproduce the Task 5 one-change-at-a-time public-set ablation."""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import hw4


VARIANTS = [
    ("B0", False, False, False, False, False, False, False),
    ("V1", True,  False, False, False, False, False, False),
    ("V2", True,  True,  False, False, False, False, False),
    ("V3", True,  True,  True,  False, False, False, False),
    ("V4", True,  True,  True,  True,  False, False, False),
    ("V5", True,  True,  True,  True,  True,  False, False),
    ("V6", True,  True,  True,  True,  True,  True,  False),
    ("V7", True,  True,  True,  True,  True,  True,  True),
]


def legacy_chunks(file_name: str, html: str, convert_tables: bool) -> list[Document]:
    company, year, doc_type, _ = hw4._document_metadata(file_name, html)
    hw4._KNOWN_COMPANIES.setdefault(hw4._company_name_key(company), company)
    soup = BeautifulSoup(html, "html.parser")
    if convert_tables:
        for table in list(soup.find_all("table")):
            table.replace_with(NavigableString(hw4.table_to_text(str(table))))
    text = soup.get_text("\n", strip=True)
    splitter = RecursiveCharacterTextSplitter()
    metadata = {"source": file_name, "company": company, "fiscal_year": year, "doc_type": doc_type}
    return [
        Document(page_content=piece, metadata=dict(metadata))
        for piece in splitter.split_text(text)
        if piece.strip()
    ]


def compatible_year(doc_type: str, doc_year: int, requested_year: int | None) -> bool:
    if requested_year is None:
        return True
    if doc_type == "annual_report":
        return doc_year in {requested_year, requested_year + 1}
    if doc_type == "earnings_call":
        return doc_year <= requested_year <= doc_year + 1
    if doc_type == "research_report":
        return doc_year <= requested_year <= doc_year + 2
    return True


def retrieve_for_variant(
    chunks: list[Document],
    bm25: hw4.BM25Index,
    question: str,
    *,
    parse_and_filter: bool,
    better_tokenizer: bool,
    query_expansion: bool,
    comparison_balance: bool,
) -> tuple[list[Document], dict | None]:
    parsed = hw4.parse_query(question) if parse_and_filter else None
    if not parse_and_filter:
        tokens = question.lower().split()
        scores = bm25.get_scores(tokens)
        ranked = sorted(enumerate(chunks), key=lambda item: float(scores[item[0]]), reverse=True)
        return [chunk for _, chunk in ranked[:hw4.MAX_RETRIEVED]], parsed

    companies = parsed.get("companies") or []
    company_keys = {hw4._company_name_key(name) for name in companies}
    requested_type = parsed.get("doc_type")
    requested_year = parsed.get("fiscal_year")
    positions = []
    for position, chunk in enumerate(chunks):
        meta = chunk.metadata
        if company_keys and hw4._company_name_key(meta.get("company", "")) not in company_keys:
            continue
        if requested_type and meta.get("doc_type") != requested_type:
            continue
        year = hw4.as_year(meta.get("fiscal_year"))
        if year is not None and requested_type and not compatible_year(requested_type, year, requested_year):
            continue
        positions.append(position)

    if better_tokenizer:
        query = hw4._tokenize(question)
        if query_expansion:
            query = hw4._expanded_query_tokens(question)
    else:
        query = question.lower().split()
    scores = bm25.get_scores(query)
    ranked = [(float(scores[position]), chunks[position]) for position in positions]
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not comparison_balance or len(companies) < 2:
        return [chunk for _, chunk in ranked[:hw4.MAX_RETRIEVED]], parsed

    grouped: dict[str, list[tuple[float, Document]]] = {}
    for score, chunk in ranked:
        key = hw4._company_name_key(chunk.metadata.get("company", ""))
        grouped.setdefault(key, []).append((score, chunk))
    selected: list[Document] = []
    for company in companies:
        group = grouped.get(hw4._company_name_key(company), [])
        table_chunks = [item for item in group if hw4._contains_table_rows(item[1])]
        if table_chunks:
            best_table = max(
                table_chunks,
                key=lambda item: (
                    hw4._table_metric_overlap(question, item[1], companies),
                    item[0],
                ),
            )
            selected.append(best_table[1])
        elif group:
            selected.append(group[0][1])
    for rank in range(3):
        for company in companies:
            group = grouped.get(hw4._company_name_key(company), [])
            if rank < len(group) and group[rank][1] not in selected:
                selected.append(group[rank][1])
                if len(selected) >= hw4.MAX_RETRIEVED:
                    break
        if len(selected) >= hw4.MAX_RETRIEVED:
            break
    if len(selected) < hw4.MAX_RETRIEVED:
        for _, chunk in ranked:
            if chunk not in selected:
                selected.append(chunk)
                if len(selected) >= hw4.MAX_RETRIEVED:
                    break
    return selected, parsed


def evaluate(data_folder: Path, output_dir: Path) -> list[dict[str, Any]]:
    corpus = hw4.load_corpus(data_folder / "corpus")
    questions = hw4.load_json(data_folder / "questions.json")
    gold = hw4.load_json(data_folder / "ground_truth.json")
    docs_meta = hw4.load_json(data_folder / "docs.json")
    tables = hw4.load_json(data_folder / "tables.json")
    output_dir.mkdir(parents=True, exist_ok=True)
    hw4._KNOWN_COMPANIES.clear()
    hw4._PARSE_CACHE.clear()
    api_enabled = bool(os.environ.get("DEEPSEEK_API_KEY", "").strip())

    summaries: list[dict[str, Any]] = []
    for name, convert_tables, smart_chunks, parse_filter, better_tokenizer, query_expansion, balance, abstain in VARIANTS:
        hw4._ANSWERABILITY_CACHE.clear()
        if smart_chunks:
            chunks_by_file = {file: hw4.chunk_document(file, html) for file, html in corpus.items()}
        else:
            chunks_by_file = {
                file: legacy_chunks(file, html, convert_tables) for file, html in corpus.items()
            }
        chunks = [chunk for file in sorted(chunks_by_file) for chunk in chunks_by_file[file]]
        tokenized = [
            hw4._tokenize(chunk.page_content) or ["document"] if better_tokenizer
            else chunk.page_content.lower().split() or ["document"]
            for chunk in chunks
        ]
        bm25 = hw4.BM25Index(tokenized)
        final_index = hw4.build_index(chunks) if abstain else None

        table_scores = []
        for table in tables:
            if convert_tables:
                output = hw4.table_to_text(table["html"])
            else:
                output = BeautifulSoup(table["html"], "html.parser").get_text(" ", strip=True)
            table_scores.append(hw4.table_score(output, table))

        doc_passes = 0
        for file_name, meta in docs_meta.items():
            doc_passes += not hw4.document_problems(
                chunks_by_file.get(file_name), None, meta, file_name
            )

        rows = []
        for qid, question in questions.items():
            if abstain:
                retrieved = hw4.retrieve(final_index, question)
                parsed = hw4.parse_query(question)
            else:
                retrieved, parsed = retrieve_for_variant(
                    chunks,
                    bm25,
                    question,
                    parse_and_filter=parse_filter,
                    better_tokenizer=better_tokenizer,
                    query_expansion=query_expansion,
                    comparison_balance=balance,
                )
            reference = gold[qid]
            answerable = bool(reference["evidence"])
            hit = hw4.retrieval_hit(retrieved, reference) if answerable else ""
            valid = (
                isinstance(retrieved, list)
                and len(retrieved) <= hw4.MAX_RETRIEVED
                and all(chunk in chunks for chunk in retrieved)
            )
            rows.append(
                {
                    "id": qid,
                    "category": reference["category"],
                    "answerable": answerable,
                    "parsed": json.dumps(parsed, ensure_ascii=False) if parsed is not None else "",
                    "parse_score": hw4.parse_score(parsed, reference) if parsed is not None else 0.0,
                    "retrieved_sources": ";".join(sorted({c.metadata.get("source", "") for c in retrieved})),
                    "valid": valid,
                    "retrieval_hit": hit,
                    "answer": "",
                    "correct": "",
                }
            )

        if api_enabled:
            def make_answer(row: dict[str, Any]) -> str:
                return hw4.generate(questions[row["id"]], retrieved_by_id[row["id"]])

            retrieved_by_id = {}
            for qid, question in questions.items():
                if abstain:
                    retrieved_by_id[qid] = hw4.retrieve(final_index, question)
                else:
                    retrieved_by_id[qid], _ = retrieve_for_variant(
                        chunks,
                        bm25,
                        question,
                        parse_and_filter=parse_filter,
                        better_tokenizer=better_tokenizer,
                        query_expansion=query_expansion,
                        comparison_balance=balance,
                    )
            with ThreadPoolExecutor(max_workers=8) as pool:
                answers = list(pool.map(make_answer, rows))
            for row, answer in zip(rows, answers):
                row["answer"] = answer
                row["correct"] = hw4.answer_correct(answer, gold[row["id"]])
        else:
            print(f"{name}: DEEPSEEK_API_KEY unavailable; skipping Task 4 generation.")

        answerable_rows = [row for row in rows if row["answerable"]]
        unanswerable_rows = [row for row in rows if not row["answerable"]]
        kept = sum(bool(row["retrieved_sources"]) for row in answerable_rows) / max(len(answerable_rows), 1)
        rejected = sum(not row["retrieved_sources"] for row in unanswerable_rows) / max(len(unanswerable_rows), 1)
        recall = sum(bool(row["retrieval_hit"]) for row in answerable_rows) / max(len(answerable_rows), 1)
        non_empty = sum(row["valid"] and bool(row["retrieved_sources"]) for row in answerable_rows) / max(len(answerable_rows), 1)
        parse_mean = sum(row["parse_score"] for row in rows) / max(len(rows), 1)
        accuracy = (
            sum(bool(row["correct"]) for row in rows) / len(rows)
            if all(row["correct"] != "" for row in rows)
            else None
        )
        points = {
            "Task 1.1": 8 * sum(table_scores) / max(len(table_scores), 1),
            "Task 1.2": 7 * doc_passes / max(len(docs_meta), 1),
            "Task 2.1": 5 * non_empty,
            "Task 2.2": 10 * parse_mean,
            "Task 2.3": 15 * hw4.clip((recall - hw4.RECALL_ZERO) / (hw4.RECALL_FULL - hw4.RECALL_ZERO)),
            # V7's added evidence verifier is API-backed. Without a valid configured key,
            # retrieve() falls back to V6 behavior, so do not label that as a V7 Task 3 score.
            "Task 3": None if abstain and not api_enabled else 10 * hw4.clip(kept + rejected - 1),
        }
        if accuracy is not None:
            points["Task 4"] = 20 * accuracy
        summary = {
            "variant": name,
            **{key: round(value, 3) if value is not None else "" for key, value in points.items()},
            "recall_at_5": round(recall, 4),
            "kept_answerable": round(kept, 4),
            "rejected_unanswerable": round(rejected, 4),
            "answer_accuracy": round(accuracy, 4) if accuracy is not None else "",
            "answerability_verifier": (
                "DeepSeek" if abstain and api_enabled else
                "not run (same retrieval as V6)" if abstain else
                "disabled"
            ),
        }
        summaries.append(summary)
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        task3_text = f"{points['Task 3']:.2f}" if points["Task 3"] is not None else "not run"
        print(
            f"{name}: Task 1.1={points['Task 1.1']:.2f}, Task 1.2={points['Task 1.2']:.2f}, "
            f"2.1={points['Task 2.1']:.2f}, 2.2={points['Task 2.2']:.2f}, "
            f"2.3={points['Task 2.3']:.2f}, 3={task3_text}, recall@5={recall:.1%}"
        )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FTEC5660 HW4 public-set ablation.")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--output-dir", default="ablation_results")
    args = parser.parse_args()
    evaluate(Path(args.data_folder), Path(args.output_dir))


if __name__ == "__main__":
    main()
