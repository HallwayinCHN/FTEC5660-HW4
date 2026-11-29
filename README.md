# FTEC5660 Homework 4 — Company-report RAG retrieval

## Homework 4 solution

### Task-to-deliverable map

| Assignment item | Question answered | Implementation or artifact | Public-set result |
|---|---|---|---:|
| Task 1.1 | Convert HTML tables to text while retaining captions, row/column labels, and values. | `table_to_text()` in `hw4.py` | 8/8 |
| Task 1.2 | Split reports within the character limit and attach the required metadata. | `chunk_document()` in `hw4.py` | 7/7 |
| Task 2.1 | Build the index and return valid, non-empty evidence for answerable questions. | `build_index()` and `retrieve()` in `hw4.py` | 5/5 |
| Task 2.2 | Extract requested companies, fiscal year, and document type. | `parse_query()` in `hw4.py` | 10/10 |
| Task 2.3 | Retrieve evidence within the five-chunk limit and maximize recall. | BM25 ranking and metadata filtering in `retrieve()` | 15/15; Recall@5 100% |
| Task 3 | Provide evidence for answerable questions and abstain when direct support is missing. | Direct-evidence check in `retrieve()` | 10/10 |
| Task 4 | Generate answers from retrieved context using the provided fixed generator. | Provided `generate()` and runner in `hw4.py`; retrieval supplies context | 20/20; accuracy 100% |
| Task 5 | Compare the retrieval system with one-change-at-a-time ablations. | `ablation.py`; results below | V7: 75/75 |
| Reflection | Submit the written reflection. | [PDF](output/pdf/FTEC5660_HW4_Reflection.pdf) | Included |

### Tasks 1.1–4: Implementation pipeline

```mermaid
flowchart TD
  A[HTML corpus] --> B[Parse headings and metadata]
  A --> C[Convert each table to caption and labeled rows]
  B --> D[Section-aware chunks, at most 1500 characters]
  C --> D
  D --> E[Pure-Python BM25 index]
  F[Question] --> G[Parse companies, fiscal year, and document type]
  G --> H[Filter by company, document type, and year coverage]
  E --> H
  H --> I[Rank up to five chunks]
  I --> J[Reserve evidence for each company in comparisons]
  J --> K{Direct evidence for every requested fact?}
  K -->|Yes| L[Fixed DeepSeek generator]
  K -->|No| M[Return NOT FOUND]
```

#### Task 1.1–1.2: Table conversion and document chunking

The parser uses BeautifulSoup to retain table captions, column labels, row labels, and cell values. It extracts document metadata from each document’s heading and splits prose and tables at section and row boundaries. Each chunk carries **source**, **company**, **fiscal_year**, and **doc_type**.

#### Tasks 2.1–2.3: Indexing, query parsing, and retrieval

A small pure-Python BM25 index avoids embeddings and extra runtime services. Query parsing uses exact matches against company names discovered from the corpus, with the provided DeepSeek model as a fallback for unfamiliar company names. Deterministic year and document-type rules are validated against the public gold queries. Retrieval filters by metadata before ranking, treats annual-report comparative years and call/report forecasts as covered years, and reserves table evidence for each side of a comparison.

#### Task 3: Answerability and abstention

When a key is configured, the permitted model checks that the selected passages directly support every requested fact; otherwise the retriever abstains on missing companies and years.

### Tasks 1.1–4: Public evaluation

Install the listed packages, put a valid **DEEPSEEK_API_KEY** in the local **.env** file, then run:

```bash
python3 hw4.py --data-folder public_test
python3 ablation.py --data-folder public_test
```

The official public-set run scored **75/75**: **12/12 tables**, **40/40 documents**, **100% query parsing**, **100% Recall@5**, **100% Task 3**, and **100% Task 4**. All 60 generated answers were correct. The run took 31 seconds and reported an estimated API cost of about **$0.03**. The runner writes its per-question results to the ignored **results.csv** file.

### Task 5: Ablation study

Each row adds or changes one component relative to the preceding row. The script writes per-question outputs and a summary under the ignored **ablation_results/** directory. These are the API-backed public-set results; V7 uses the DeepSeek direct-evidence verifier, and all variants completed Task 4 generation.

| Variant | Single change | T1.1 | T1.2 | T2.1 | T2.2 | T2.3 | Recall@5 | T3 | T4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | Naive text, recursive splitter, whitespace BM25, no filters or abstention | 0.00 | 0.00 | 5.00 | 0.00 | 0.00 | 43.5% | 0.00 | 10.67 |
| V1 | Add table-to-text conversion | 8.00 | 0.00 | 5.00 | 0.00 | 0.00 | 41.3% | 0.00 | 10.33 |
| V2 | Replace default splitting with section/table-aware chunks | 8.00 | 7.00 | 5.00 | 0.00 | 5.71 | 65.2% | 0.00 | 14.33 |
| V3 | Add query parsing and metadata filtering | 8.00 | 7.00 | 5.00 | 10.00 | 8.97 | 73.9% | 7.14 | 16.67 |
| V4 | Replace whitespace tokenization with number/name-aware tokenization | 8.00 | 7.00 | 5.00 | 10.00 | 13.86 | 87.0% | 7.14 | 19.00 |
| V5 | Add financial-term query expansion | 8.00 | 7.00 | 5.00 | 10.00 | 13.86 | 87.0% | 7.14 | 18.67 |
| V6 | Reserve comparison retrieval slots per company | 8.00 | 7.00 | 5.00 | 10.00 | 15.00 | 100.0% | 7.14 | 20.00 |
| V7 | Add direct-evidence abstention check | 8.00 | 7.00 | 5.00 | 10.00 | 15.00 | 100.0% | 10.00 | 20.00 |

Table conversion earned all 8 points, while the default splitter in B0/V1 exceeded the assignment’s chunk-size limit, so those variants failed Task 1.2. Section-aware chunking raised document passage to 40/40. Metadata filtering improved query accuracy to 100%; query tokenization raised recall from 73.9% to 87.0%. Synonym expansion was neutral on retrieval and slightly reduced answer accuracy on this run. Per-company allocation lifted comparison recall to 100%, because each company’s table evidence remained in the five-chunk limit. It also raised Task 4 accuracy to 100%. V6 still returned passages for four unanswerable questions about lobbying expenses, carbon offsets, largest-customer revenue, and customer churn. V7’s direct-evidence check rejected all four while retaining every answerable question, raising Task 3 from 7.14 to 10.00; Task 4 remained 20/20.

### Tasks 3 and 5: Error analysis

Before per-company allocation, comparison questions could spend the five retrieval slots on one company or on unrelated chunks from the other company. V6 fixes this by reserving the most relevant table chunk for each named company, then filling remaining slots by rank. Company and year coverage alone still left four false positives on questions whose metrics were not disclosed. V7 checked direct evidence for the metric and rejected all four without losing any answerable questions on this public set.

## Reflection deliverable

The seven-question reflection is available as the submission-ready [PDF](output/pdf/FTEC5660_HW4_Reflection.pdf) and an editable [Markdown source](reflection.md). It uses three supporting viewpoints: Amartya Sen on capability and freedom, Hannah Arendt on identity and action, and David Autor on automation and complementary human work.

## Reproduction instructions (Tasks 1.1–5)

Use Python 3.10 or later. The starter contains the fixed generator, runner, and scoring code; the implementation is confined to the five marked functions and helpers above them. Keep **.env** local. The runner builds the index from the supplied corpus on every run and writes **results.csv** when the run completes.
