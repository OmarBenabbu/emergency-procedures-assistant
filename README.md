# Emergency Procedures Assistant (Mini Project 3)

This project builds a small document-grounded assistant using PyTorch. It retrieves relevant passages from emergency-procedure PDFs and displays the source document and physical PDF page number. It does **not** generate new emergency instructions.

## Project structure

```text
emergency_assistant_project/
├── data/                         # Four uploaded emergency-guidance PDFs
├── notebooks/
│   └── Emergency_Procedures_Assistant.ipynb
├── src/
│   └── assistant_core.py          # PDF extraction, chunking, PyTorch model, retrieval
├── artifacts/                    # Created by running the notebook
├── app.py                        # Streamlit mini-dashboard
├── requirements.txt
├── report_guide.md               # Report-ready descriptions and outline
└── README.md
```

## Data sources

- **Primary source:** `er-procedures-guidelines.pdf` — Lee College Emergency Procedures Guidelines (2025–2026), as required by the project brief.
- Supplementary: Hawaii Department of Education Emergency Procedures Guide (2009).
- Supplementary: Ogden-Weber Technical College Emergency Procedures Guide.
- Supplementary: NIH Workplace Emergency Procedures.

These guides describe different institutions. Do not treat their phone numbers, campus locations, or local arrangements as interchangeable. The assistant preserves the source name and PDF page with every retrieved passage.

## 1. Prepare the environment

Use a Python environment (Python 3.10 or newer is recommended). From this project folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\\Scripts\\activate     # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run the notebook

```bash
jupyter notebook notebooks/Emergency_Procedures_Assistant.ipynb
```

Run the notebook cells from top to bottom. It extracts the PDFs, makes page-aware text chunks, prepares synthetic training questions, trains the PyTorch ranker, evaluates it against a TF-IDF baseline, calibrates an abstention threshold using the manual test questions, and saves files under `artifacts/`.

## 3. Run the dashboard

After the notebook has created the artifacts:

```bash
python -m streamlit run app.py
```

Streamlit will print a local URL. Open that URL in your browser.

## Model in simple terms

1. PyMuPDF extracts searchable text page by page.
2. Each page becomes overlapping text chunks; each chunk remembers its PDF file and page number.
3. A TF-IDF vectorizer calculates lexical similarity and the system also calculates word-overlap and heading-match features.
4. A small PyTorch MLP learns to score a question-passage pair. Positive pairs are generated from each passage; hard negatives are selected from lexically similar but incorrect passages, with one additional random negative.
5. The highest-ranked passages are returned with their citations. If the top ranking score is below the threshold, the assistant abstains.

The synthetic questions are weak supervision generated from the documents. They are not real user questions. The notebook therefore includes a separate manually written test set and an out-of-scope test set. Report both kinds of evaluation honestly.

## Important limitations

- This is an extractive retrieval assistant, not a generative chatbot. It shows source text instead of paraphrasing emergency instructions.
- The score is a ranking logit, not a probability or a guarantee of correctness.
- The uploaded PDFs come from multiple organizations, including older material. The user must verify whether a source applies to their own institution and jurisdiction.
- PDF page citations refer to the physical page number in the PDF file (including cover pages).
- A scanned PDF page with no selectable text would need OCR; the current corpus extraction checks for missing text but does not silently OCR it.
- This prototype is for coursework and must not be used as a substitute for official emergency procedures or emergency services.
