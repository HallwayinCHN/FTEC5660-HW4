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
| Task 5 (15 pts) | Measure one-change-at-a-time ablations and explain their effects. | `ablation.py` and the report below | Included; TA-assessed |
| Task 6 (10 pts) | Respond to the seven reflection questions. | [PDF](output/pdf/FTEC5660_HW4_Reflection.pdf); [editable source](reflection.md) | Included |

### Task 5: Pipeline figure and description (Tasks 1.1–4)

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

`table_to_text()` converts each HTML table into captioned rows that keep the row label, each value, and its column header (Task 1.1); `chunk_document()` splits prose by section and tables by row, adds a short section context, and attaches source, company, fiscal year, and document type metadata while enforcing the 1,500-character limit (Task 1.2). A pure-Python BM25 index is built over those chunks (Task 2.1). `parse_query()` identifies every named company, the requested fiscal year, and document type (Task 2.2); `retrieve()` filters on those metadata fields, ranks at most five chunks, and reserves comparison evidence for each named company to improve recall (Task 2.3). It returns no chunks when a requested company or compatible year is absent, no query terms match, or, when configured, the permitted DeepSeek evidence check finds the requested facts unsupported (Task 3). Otherwise, the provided fixed generator receives the retrieved passages with metadata headers and produces the answer (Task 4). This design preserves table context, reduces cross-company and cross-year matches, keeps comparisons within the retrieval limit, and prevents unsupported evidence from reaching the generator.

### Task 5: Ablation study and report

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

V1's table conversion raised Task 1.1 from 0/8 to 8/8, but B0 and V1 kept the default splitter, whose chunks exceeded the assignment limit and failed Task 1.2. V2's section and table-row chunking passed all 40 document checks and increased recall from 41.3% to 65.2% by keeping related evidence together. V3's query parsing achieved 10/10 and its metadata filters raised recall to 73.9% by separating companies, years, and document types. V4's number- and name-aware tokenization raised recall to 87.0%; V5's query expansion did not improve recall and slightly lowered Task 4 accuracy (19.00 to 18.67 points). V6's per-company allocation raised recall to 100% and Task 4 to 20/20 because comparison questions retained table evidence for both companies within the five-chunk limit. V7's direct-evidence check raised Task 3 from 7.14 to 10.00 by rejecting unsupported questions while retaining every answerable question.

### Task 5: Error analysis (Task 3 abstention)

Before per-company allocation, comparison questions could spend the five retrieval slots on one company or on unrelated chunks from the other company. V6 fixes this by reserving the most relevant table chunk for each named company, then filling remaining slots by rank. Company and year coverage alone still left four false positives on questions whose metrics were not disclosed. V7 rejected all 14 unanswerable questions, including those four, while retaining every answerable question on this public set.

### Tasks 1.1–4: Public evaluation

The public-set run scored **75/75 across Tasks 1.1–4**: **12/12 tables**, **40/40 documents**, **100% query parsing**, **100% Recall@5**, **100% Task 3**, and **100% Task 4**. All 60 generated answers were correct. The run took 31 seconds and reported an estimated API cost of about **$0.03**. The runner writes its per-question results to the ignored **results.csv** file.

### Tasks 1.1–5: Reproduction instructions

Install the listed packages, put a valid **DEEPSEEK_API_KEY** in the local **.env** file, then run:

```bash
python3 hw4.py --data-folder public_test
python3 ablation.py --data-folder public_test
```

Use Python 3.10 or later. The starter contains the fixed generator, runner, and scoring code; the implementation is confined to the five marked functions and helpers above them. Keep **.env** local. The runner builds the index from the supplied corpus on every run and writes **results.csv** when the run completes.

## Task 6: Reflection

The seven-question reflection is available as the submission-ready [PDF](output/pdf/FTEC5660_HW4_Reflection.pdf) and an editable [Markdown source](reflection.md). It uses three supporting viewpoints: Amartya Sen on capability and freedom, Hannah Arendt on identity and action, and David Autor on automation and complementary human work.
