# College FAQ RAG Chatbot

A Streamlit chatbot that answers questions from the College FAQ dataset using retrieval-augmented generation (RAG). It embeds FAQ records locally, retrieves the closest records with FAISS, and sends only the selected question and retrieved context to the configured Groq model.

## Problem statement

College information is often distributed across individual FAQ entries. This project provides a conversational interface for finding relevant answers from the original 250-record dataset or an optional user-supplied CSV, while instructing the language model not to answer from general knowledge.

## Key features

- Loads and cleans FAQ data with required `question` and `answer` columns and an optional `category` column.
- Uses `General` for missing or blank categories; removes records with missing or blank questions/answers and removes duplicate records.
- Creates normalized embeddings with `sentence-transformers/all-MiniLM-L6-v2` and ranks results using a FAISS inner-product index.
- Uses the original College FAQ dataset by default. A separate CSV upload can be selected temporarily without changing the original file.
- Caches indexes by dataset content fingerprint; original and uploaded datasets use separate caches. Changed CSV content triggers a rebuild, while unchanged content reuses its index.
- Maintains chat history separately for each selected dataset during the Streamlit session.
- Requests source labels in generated responses and displays the actual retrieved question, answer, similarity score, and whether the model cited that source. A citation is retained only when the complete generated sentence matches a sentence in that source's answer; retrieval rank and score are not used to approve citations.
- Provides an Evaluation page that runs questions through the selected RAG pipeline, compares the results with expected answers, and exports a CSV.
- Returns the configured refusal sentence when no records are retrieved or the best similarity score is below the initial `0.30` threshold.

The `0.30` threshold is a heuristic that needs validation against the dataset; it does not guarantee factual sufficiency. A retrieved source or a high similarity score is not proof that every generated claim is supported.

## Technology stack

- Python
- Streamlit
- Pandas
- Sentence Transformers
- NumPy
- FAISS CPU (`IndexFlatIP`)
- Groq Python SDK
- `python-dotenv`

The default Groq model is `openai/gpt-oss-120b`. Set `GROQ_MODEL` to override it.

## RAG architecture and workflow

1. The default pipeline reads `data/college_faq.csv`; uploaded CSV files are parsed from in-memory bytes and are not written over the original dataset.
2. The loader validates `question` and `answer`, accepts an optional `category`, trims text, uses `General` for missing categories, drops incomplete FAQ rows, and removes duplicates.
3. Each row is converted into a labeled `Category`, `Question`, and `Answer` document.
4. The embedding model creates normalized vectors, which are added to a FAISS `IndexFlatIP`.
5. For each chat or evaluation question, retrieval returns up to three `(document, similarity_score)` pairs.
6. If the best similarity score is below `0.30`, the pipeline returns exactly `I could not find this information in the provided dataset.` without calling Groq. Otherwise, Groq receives the question and retrieved document text with context-only instructions and source labels.
7. The UI validates model source labels against the retrieved results before displaying them. Source numbers refer to the current retrieved ranking, not permanent row numbers in the CSV.

The uploaded CSV is held in Streamlit memory and its records are embedded locally. The complete uploaded file is not sent to Groq; only retrieved context for an individual submitted question is included in the existing model request. The embedding model may be downloaded from its configured model host on first use.

## Project folder structure

```text
Rag ChatBot/
├── data/
│   ├── college_faq.csv
│   └── college_faq.csv.original.bak
├── app.py
├── evaluation.py
├── pipeline_cache.py
├── rag_pipeline.py
├── source_citations.py
├── test_bonus_features.py
├── test_rag_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── test_report.md
```

## Installation

The project has been validated with Python 3.12. From the project directory, create and activate a virtual environment, then install the listed dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Environment variable configuration

Copy `.env.example` to `.env` in the project root:

```powershell
Copy-Item .env.example .env
```

Configure the local `.env` file:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`. The application loads `.env` relative to the project directory. Do not commit `.env`; `.gitignore` excludes it.

## Run the Streamlit application

With the virtual environment active and from the project directory:

```powershell
streamlit run app.py
```

### Use the original or upload a CSV

The **Original College FAQ Dataset** is selected by default. To use another dataset, choose **Upload and use another CSV** in the sidebar and select a `.csv` file containing `question` and `answer` columns. A `category` column is optional. Invalid schemas and empty datasets are reported in the app; blank questions/answers and duplicate records are removed, and missing categories use `General`.

The original dataset is read-only from the application's perspective. Switching between datasets selects a separate content-fingerprinted pipeline and dataset-specific conversation history. Select the original dataset in the sidebar to return to it.

### Source citations

Generated responses are asked to cite retrieved records as `[Source 1]`, `[Source 2]`, and so on, using sentence wording from the source answer. The expandable **Retrieved sources** section shows each actual retrieved record's original question, answer, and similarity score. A citation is shown as valid only when its complete claim matches a sentence in that record's answer (ignoring case and punctuation). Unknown or unsupported labels are removed; similarity ranking alone never validates a citation. This conservative check may leave a paraphrased but otherwise supported claim uncited.

### Evaluation dashboard

Choose **Evaluation** in the sidebar, enter one or more question/expected-answer pairs in the table, and select **Run evaluation**. The app uses the selected dataset's real retrieval and answer-generation pipeline. Generation can make Groq API requests; automated tests mock these requests.

The dashboard reports:

- **Successful/failed retrievals:** whether the top retrieved answer matches the expected answer after case-folding and whitespace normalization.
- **Answer exact-match rate:** whether generated answers match the expected answer after the same normalization.
- **Answer token F1:** word overlap between the generated and expected answers.

These are strict text-based metrics. Token overlap and similarity scores do not establish semantic correctness. Evaluation results can be downloaded as CSV.

## Testing

Run all tests with either runner:

```powershell
python -m unittest discover -s . -p "test_*.py" -v
python -m pytest -q -p no:cacheprovider
```

Tests cover data loading and cleaning, embeddings/index/retrieval behavior, dataset-specific caching, source citation validation, evaluation metrics and CSV serialization, and mocked Groq behavior. They do not make live Groq requests.

## Example questions and expected behavior

The original dataset includes questions about admissions, fees, examinations, student accounts, residence, and other college topics. For a relevant question, the chatbot retrieves up to three records and responds using the selected context. The expandable source section shows the records and scores. If there is no retrieved context or the best score is below `0.30`, it returns exactly:

> I could not find this information in the provided dataset.

The threshold is a retrieval heuristic, and the model's source labels do not independently prove factual entailment.

## Screenshots

### 1. Chatbot Interface
![Chatbot Interface](screenshots/01_chatbot.png)

### 2. CSV Dataset Upload
![CSV Upload](screenshots/02_csv_upload.png)

### 3. Source Citations
![Source Citations](screenshots/03_source_citations.png)
