# Report writing guide — Mini Project 3

The assignment asks for a report of **no more than 10 pages**. Use this as a guide, not as text to submit without checking your own results. Replace every bracketed item with the values and screenshots from your own notebook run.

## Suggested title

**A PyTorch-Based Emergency Procedures Assistant Using Document Retrieval and Evidence-Based Abstention**

## 1. Introduction and problem statement

Emergency procedure documents can be long and contain instructions for different incident types. A user may not know which section to consult. The goal of this project is to create an English-language assistant that locates relevant guidance in the supplied PDF documents and presents the evidence with its source.

The assignment specifies the *Emergency Procedures Guidelines* PDF as the main knowledge source. Accordingly, the Lee College *Emergency Procedures Guidelines (2025–2026)* file is treated as the primary source. The Hawaii Department of Education, Ogden-Weber Technical College, and NIH documents are supplementary sources. They describe different institutions and should not be treated as if their local instructions or emergency telephone numbers apply to the same campus.

A retrieval-based design was selected instead of unconstrained text generation. The assistant displays passages copied from the source documents and includes the document name and physical PDF page. When the strongest match is below a configured threshold, the assistant abstains rather than inventing an answer. This design is suitable for a safety-information prototype because the user can inspect the original evidence.

**Architecture choice:** a small feed-forward neural network implemented in PyTorch is trained to rank question–passage pairs. TF-IDF features are used as part of the input because the corpus is small and the task depends strongly on matching important terms such as *fire*, *tornado*, *shooter*, and *hazardous materials*. Page-heading features help the model identify a relevant section.

## 2. Dataset and preprocessing

### 2.1 Sources

Describe the four PDFs and their roles:

| PDF file | Institution/document | Use in project |
|---|---|---|
| `er-procedures-guidelines.pdf` | Lee College Emergency Procedures Guidelines (2025–2026) | Primary source |
| `Emergency Procedures Guide.pdf` | Hawaii Department of Education Emergency Procedures Guide (2009) | Supplementary, older source |
| `Emergency-Procedures-Guide.pdf` | Ogden-Weber Technical College Emergency Procedures Guide | Supplementary source |
| `Workplace-Emergency-Procedures.pdf` | NIH Workplace Emergency Procedures | Supplementary source |

The main Lee College guide includes topics such as reporting emergencies, medical emergencies, active threats, severe weather, hazardous materials, utility outages, and fire/evacuation. Mention the topic sections that are used in your demonstration, and cite their PDF pages in the retrieved results.

### 2.2 Cleaning and chunking

Text was extracted page by page with PyMuPDF. Repeated whitespace was normalized. The extracted text was split into overlapping passages of 125 words with a 25-word overlap. This keeps passages small enough for retrieval while preserving some context around chunk boundaries.

Each passage stores metadata: source filename, source title, institution, source role, page heading, and physical PDF page number. The physical PDF page number includes the cover page. Duplicate text passages were removed.

The current supplied files produced **88 pages with selectable text and 249 passages** in the prepared corpus. Confirm these counts after you rerun the notebook; they can change if you add or remove PDFs or alter chunk size.

### 2.3 Question-passage training data

The PDFs do not include a ready-made labelled question-answer dataset. To train a small model, template-based questions were created from important words in each passage. Each passage has a training query and a differently worded validation query. The training target is the passage from which the query was created.

For each positive pair, five hard negatives were selected from lexically similar but incorrect passages and one additional random negative was sampled. This creates a weakly supervised dataset. Be transparent that the questions are synthetic and that they are not a substitute for real user testing.

## 3. Architecture and training

### 3.1 Input features

The PyTorch network receives eight features for each question–passage pair:

1. TF-IDF cosine similarity.
2. Query-term coverage in the passage.
3. IDF-weighted query-term coverage.
4. Passage-term overlap.
5. Bigram overlap.
6. Query/page-heading overlap.
7. Exact heading-match indicator.
8. Passage-length feature.

The vectorizer uses unigrams and bigrams. A custom stop-word list is used so that important emergency terms are not accidentally removed.

### 3.2 Network architecture

The network is a multilayer perceptron:

`8 input features → Linear(32) → ReLU → Dropout(0.15) → Linear(16) → ReLU → Dropout(0.10) → Linear(1)`

The final output is a relevance logit. It is used to rank passages; it is not a calibrated probability. An additional heading-match bonus and a small primary-source preference are applied during ranking, helping a matching section title and the required Lee College source receive appropriate importance.

### 3.3 Training configuration

Report the exact values printed by your notebook:

| Setting | Value |
|---|---:|
| Loss | Binary cross-entropy with logits |
| Optimizer | AdamW |
| Learning rate | 0.01 |
| Batch size | 128 |
| Epochs | 35 |
| Weight decay | 0.001 |
| Random seed | 42 |
| Hard negatives per query | 5 |
| Random negatives per query | 1 |

Include the training-loss graph generated in the notebook. Discuss whether the loss decreases and whether there are signs of overfitting. The notebook does not use a separate human-labelled validation set, so avoid claiming that the loss alone proves real-world accuracy.

## 4. Evaluation and critical analysis

### 4.1 Retrieval metrics

The notebook reports:

- **Recall@1:** proportion of validation questions for which the intended passage is ranked first.
- **Recall@3:** proportion for which it appears in the first three results.
- **MRR:** average reciprocal rank of the intended passage.

Compare the PyTorch ranker with the TF-IDF baseline. Insert the actual table from your notebook:

| Model | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| TF-IDF baseline | [value] | [value] | [value] |
| PyTorch ranker | [value] | [value] | [value] |

The validation queries were generated from the same passages that are indexed. Therefore, these numbers measure retrieval under controlled alternate wording; they do **not** demonstrate performance on unseen documents or real-world questions. Discuss this limitation explicitly.

### 4.2 Manual question test

Use the manual questions in the notebook (fire, active shooter, hazardous materials spill, medical emergency, tornado, suspicious package, and power outage). For each one, inspect the top passage and confirm that the topic and instructions actually match the question. Add at least two more questions written by you.

For each example, record the question, the retrieved document, PDF page, and whether the result is relevant. Use screenshots of the dashboard for two or three representative examples.

### 4.3 Unknown-question behaviour

The notebook also tests out-of-scope questions, such as Wi-Fi password, cafeteria menu, and sports results. The assistant should return an abstention message when it cannot find sufficient evidence. Explain that the threshold is a heuristic chosen from a small probe set, not a guarantee. A larger manually labelled test set would be needed for stronger confidence.

### 4.4 Limitations

Discuss at least these points:

- The training questions are synthetic and may not reflect how users naturally ask questions.
- The four PDFs come from different organizations and include documents from different years. A result from a supplementary source may not apply to the user's own institution.
- The system retrieves exact text rather than generating a fluent summary. This reduces invented content but means a user may need to read more than one passage.
- TF-IDF and word-overlap features may miss questions phrased with vocabulary that is not present in the PDFs.
- The ranking score is not a probability. The refusal threshold needs additional human-labelled testing.
- The tool is an academic prototype, not an emergency service or a replacement for official local procedures.

## 5. Originality and creative contribution

The original contribution is the combination of:

1. A PyTorch trainable pairwise ranking network.
2. Passage-level retrieval with source and PDF page citations.
3. Page-heading matching to improve section-level retrieval.
4. A refusal mechanism for questions without reliable evidence.
5. A Streamlit dashboard for live demonstration.
6. A comparison with a TF-IDF baseline and manual in-scope/out-of-scope tests.

Explain why these decisions are useful for a safety-information assistant.

## 6. Conclusion

Summarize what you implemented, which metrics you obtained, whether the manual examples worked, and what you would improve next. A sensible future improvement is to collect a small, human-verified set of real questions and correct source passages, then retrain and recalibrate the model using those examples.

## 7. AI-use disclosure (required by the project brief)

The assignment permits AI assistance for understanding concepts, debugging, and documentation, but requires you to state which parts were assisted and include the exact prompts used. Adapt the following honestly; do not claim this is a complete prompt list unless it is.

> AI assistance was used to help understand the project requirements, plan the document-retrieval workflow, explain PyTorch concepts, draft code structure, identify debugging issues, and prepare report descriptions. The code was run and tested by the student, and the retrieved passages and final report claims were reviewed against the original PDF documents.
>
> Exact prompt used in this conversation:
>
> “guide me step by step to solve this mini-project
> - explain each step in simple words
> - give me the python code as notebook form
> - give me pref description of each step to put it in the report”

Add every other exact AI prompt you actually submitted for this project, and accurately identify whether AI helped with code, data preparation, or documentation. The student remains responsible for understanding and verifying the final work.

---

## Suggested 10-page layout

1. Title page and short abstract (about 0.5 page).
2. Introduction/problem statement and architecture justification (1 page).
3. Dataset and sources (1 page).
4. Preprocessing and chunking (1 page).
5. PyTorch architecture and training (1.5 pages).
6. Metrics and baseline comparison (1 page).
7. Manual tests and dashboard screenshots (1.5 pages).
8. Originality, limitations, and safety considerations (1 page).
9. Conclusion and AI-use disclosure (0.5–1 page).

Keep the report within the 10-page maximum stated in the assignment.
