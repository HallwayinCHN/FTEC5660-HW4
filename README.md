# FTEC5660 Homework 4

## Task-to-deliverable map

| Assignment item | Question answered | Implementation or artifact | Public-set result |
|---|---|---|---:|
| Task 1.1 | Convert each HTML table to text while retaining its caption, row labels, column labels, and values. | `table_to_text()` in `hw4.py` | 8/8 |
| Task 1.2 | Split each report into chunks within the character limit and attach the required metadata. | `chunk_document()` in `hw4.py` | 7/7 |
| Task 2.1 | Build the corpus index and return valid, non-empty evidence for answerable questions. | `build_index()` and `retrieve()` in `hw4.py` | 5/5 |
| Task 2.2 | Extract the requested companies, fiscal year, and document type from each question. | `parse_query()` in `hw4.py` | 10/10 |
| Task 2.3 | Retrieve evidence in the five-chunk limit and maximize recall on answerable questions. | BM25 ranking and metadata filtering in `retrieve()` | 15/15; Recall@5 100% |
| Task 3 | Return evidence for answerable questions and abstain when the corpus lacks direct support. | Direct-evidence check in `retrieve()` | 10/10 |
| Task 4 | Generate answers using the starter's fixed DeepSeek generator and retrieved context. | `generate()` and runner in `hw4.py` (provided code); retrieval implementation supplies its context | 20/20; accuracy 100% |
| Task 5 | Compare the retrieval system through one-change-at-a-time ablations. | `ablation.py` and results below | V7: 75/75 |
| Reflection | Submit the written reflection. | [PDF](output/pdf/FTEC5660_HW4_Reflection.pdf) | Included |

## Task 5 - Ablation study

Each variant adds one component relative to the preceding variant. B0 is the baseline. V1-V7 add table conversion, section-aware chunking, query parsing and filters, improved tokenization, query expansion, comparison allocation, and direct-evidence abstention, respectively. Scores are points for each task; Recall@5 is shown as a diagnostic.

| Variant | Added component | T1.1 | T1.2 | T2.1 | T2.2 | T2.3 | Recall@5 | T3 | T4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | Baseline: naive text, default splitter, whitespace BM25 | 0.00 | 0.00 | 5.00 | 0.00 | 0.00 | 43.5% | 0.00 | 10.67 |
| V1 | Table-to-text conversion | 8.00 | 0.00 | 5.00 | 0.00 | 0.00 | 41.3% | 0.00 | 10.33 |
| V2 | Section-aware and table-row chunking | 8.00 | 7.00 | 5.00 | 0.00 | 5.71 | 65.2% | 0.00 | 14.33 |
| V3 | Query parsing and metadata filters | 8.00 | 7.00 | 5.00 | 10.00 | 8.97 | 73.9% | 7.14 | 16.67 |
| V4 | Number- and name-aware tokenization | 8.00 | 7.00 | 5.00 | 10.00 | 13.86 | 87.0% | 7.14 | 19.00 |
| V5 | Financial-term query expansion | 8.00 | 7.00 | 5.00 | 10.00 | 13.86 | 87.0% | 7.14 | 18.67 |
| V6 | Reserve comparison evidence for each company | 8.00 | 7.00 | 5.00 | 10.00 | 15.00 | 100.0% | 7.14 | 20.00 |
| V7 | Direct-evidence abstention check | 8.00 | 7.00 | 5.00 | 10.00 | 15.00 | 100.0% | 10.00 | 20.00 |

Section-aware chunking passed all 40 document checks. Query parsing reached 100%; improved tokenization and comparison allocation raised Recall@5 to 100%. V6 still returned chunks for four unanswerable questions. V7 rejected all 14 unanswerable questions while retaining evidence for every answerable question, raising Task 3 from 7.14 to 10.00. Query expansion did not improve recall and slightly reduced Task 4 accuracy in this run.
