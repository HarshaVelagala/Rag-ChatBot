# College FAQ RAG Chatbot — Validation Report

## Latest implementation validation

- Validation date: **2026-12-10**.
- Environment: Windows, Python 3.12.10.
- `python -m unittest discover -s . -p "test_*.py" -v`: **25 tests passed**.
- `python -m pytest -q -p no:cacheprovider`: **25 tests passed**, with one existing `PytestRemovedIn10Warning` from the installed `anyio` pytest plugin (`CallSpec2` alias).
- The unittest cache checks emitted Streamlit bare-mode `ScriptRunContext` warnings; they completed successfully.
- `python -m py_compile` on all seven Python source/test files: **passed**.
- Streamlit `AppTest`: chat initialization, Evaluation navigation, upload-without-file prompt, and switching back to the original dataset all completed with **zero exceptions**.
- No live Groq requests were made during these latest automated or AppTest validations.

### Actual dataset and index check

- Loaded `data/college_faq.csv`: **250 records**. The loader adds `category="General"` in memory; question and answer are the source CSV columns.
- Generated embeddings: **250 vectors of dimension 384**.
- FAISS index: **250 vectors, dimension 384**.
- Retrieval returned the configured **top 3**. An exact query for the final CSV question returned that final row as the first result, with similarity **0.833004**.
- The original CSV's SHA-256 fingerprint was unchanged before and after the check.

### Bonus feature checks

- **Citations:** automated tests confirm that a label is retained only when the complete generated sentence matches a sentence in that retrieved record's answer (ignoring case and punctuation). A high-scoring irrelevant source and a partially relevant source are rejected while the lower-scoring directly supporting source is accepted. Citation IDs map to the corresponding retrieved record; unsupported and unknown labels are removed. Citation decisions do not use similarity scores. The prompt was checked with a mock, not a live response.
- For the reported query `what is college time table?`, a no-Groq retrieval ranked “How are my classes being delivered?” first (**0.4936**), an Academic Calendar FAQ second (**0.4350**), and “What is Your Week at a Glance?” third (**0.4284**). The regression test uses those actual FAQ records and verifies that the exact supporting sentence cites only the third source.
- **CSV uploads:** automated tests cover valid and invalid schemas, empty input, missing/blank questions and answers, duplicate rows, and absent/blank optional categories. Missing categories use `General`.
- A separate real-data check parsed a quoted CSV value containing a comma and escaped quotes, built a one-vector FAISS index from the upload, and retrieved that uploaded record first.
- **Dataset isolation and cache:** tests confirm unchanged uploaded bytes reuse their pipeline, changed bytes rebuild it, and the uploaded and original dataset caches do not share an index.
- **Evaluation:** tests cover question/expected-answer validation, top-source exact-match retrieval metrics, answer exact match, lexical token F1, and CSV export/import round-trip.
- **Unsupported questions and Groq setup:** existing mocked tests still verify the exact refusal, rejection without a Groq call below the threshold, and configured/default model selection.

### Known limitations and manual verification

- The Evaluation page's table editing and CSV download were not exercised through a browser; automated tests cover their validation, metrics, and serialization helpers, and AppTest confirmed page startup only.
- An actual CSV file was not selected through Streamlit's browser uploader in this run. Upload parsing and dataset-specific cache behavior were verified through automated tests.
- No live Groq request was made for this feature update. Live citation adherence, current-model response quality, and real API-error presentation still require manual verification with the user's own configuration.
- Similarity `0.30` is a heuristic, not evidence of factual sufficiency. A valid source label only maps to a retrieved record; it does not prove that the cited record entails every claim.
- Citation validation is intentionally conservative: supported paraphrases can remain uncited because the whole claim must match source-answer wording.
- Retrieval accuracy in the dashboard is a strict, normalized exact match between the top retrieved answer and the expected answer. Answer token F1 is lexical word overlap; neither metric is a semantic correctness score.
- The 250 questions were not each individually evaluated.

## Dataset and earlier live evaluation context

- Dataset: `data/college_faq.csv`; **250** records, columns `question` and `answer`.
- Empty questions/answers: **0**. The loader supplies `category="General"` in memory.
- The current implementation pipeline initializes 250 documents, 250 embeddings (384 dimensions), and a 250-vector FAISS index (dimension 384).
- Retrieval uses the application default **top_k=3** and the configured **0.30** minimum similarity threshold.
- The 10-question live evaluation below was captured in an earlier validation before adding the current source-citation instructions and bonus UI. It is retained as a historical sample, not presented as a fresh run of the current citation feature. No credentials were printed.

## Earlier 10-question live evaluation (before bonus feature update)

For each supported question, the expected answer below is the corresponding CSV answer. The listed source is the highest-ranked retrieved document; the answer generator received the top three retrieved documents, the user question, and system instructions.

### Test 1 — Supported

- **User question:** Where is the exam schedule posted?
- **Expected answer (CSV):** The exam schedule is posted in Self Service Banner.
- **Actual chatbot response:**

  > The exam schedule is posted in Self Service Banner.

- **Retrieved source:** “Where is the exam schedule posted?” — similarity **0.8187**.
- **Grounding:** **PASS** — exact match to the CSV answer.

### Test 2 — Supported

- **User question:** What are my online tuition payment options?
- **Expected answer (CSV):** You can make online bank payments by Pre-authorized debit through Student Account Centre.
- **Actual chatbot response:**

  > You can make online bank payments by pre‑authorized debit through the Student Account Centre.

- **Retrieved source:** “What are my online tuition payment options?” — similarity **0.7921**.
- **Grounding:** **PASS** — preserves the CSV’s payment method; no additional payment channel was introduced.

### Test 3 — Supported

- **User question:** How do I access the Student Account Centre?
- **Expected answer (CSV):** Log on to the Self Service Banner account, click the Student tab, select the Student Account tile, then select the Student Account Centre link.
- **Actual chatbot response:**

  ```text
  To access the Student Account Centre:

  1. Log on to your Self Service Banner account.
  2. Click on the Student tab.
  3. Select the Student Account tile.
  4. Then select the Student Account Centre link.
  ```

- **Retrieved source:** “How do I access the Student Account Centre?” — similarity **0.8583**.
- **Grounding:** **PASS** — the numbered steps faithfully reformat the source answer without adding instructions.

### Test 4 — Supported

- **User question:** Where can I view my timetable?
- **Expected answer (CSV):** Your timetable can be viewed on Self-Service Banner.
- **Actual chatbot response:**

  > Your timetable can be viewed on Self‑Service Banner.

- **Retrieved source:** “Where can I view my timetable?” — similarity **0.7971**.
- **Grounding:** **PASS** — same instruction as the CSV answer.

### Test 5 — Supported

- **User question:** How do I make payemnt through student acoount centre?
- **Expected answer (CSV):** Click the Make a Payment tab on the home page of the Student Account Center. You can pay the full current balance or make a partial payment by entering a specific amount.
- **Actual chatbot response:**

  > To make a payment, click the **Make a Payment** tab on the home page of the Student Account Center. You will have the option to pay the full current account balance or make a partial payment by identifying a specific dollar amount.

- **Retrieved source:** “How do I make payemnt through student acoount centre?” — similarity **0.8308**.
- **Grounding:** **PASS** — the steps and payment options match the source answer.

### Test 6 — Supported

- **User question:** What is the Student Account Centre?
- **Expected answer (CSV):** It is an online dashboard for viewing account balance, making payments, viewing payment history, setting up a payment plan, and enrolling authorized users.
- **Actual chatbot response:**

  ```text
  The Student Account Centre is an online dashboard that provides students access to:

  - View your student account balance
  - Make a payment
  - View payment history
  - Set up a payment plan
  - Enrol authorized users
  - And more!
  ```

- **Retrieved source:** “What is the Student Account Centre?” — similarity **0.8274**.
- **Grounding:** **PASS** — listed functions are present in the CSV answer.

### Test 7 — Supported

- **User question:** Can students get a single room?
- **Expected answer (CSV):** Possibly, but there is no guarantee. Applying and confirming early can improve the chance of getting a preferred room; preferred room types, floors, and buildings are not guaranteed, and demand for single rooms exceeds availability.
- **Actual chatbot response:**

  > Possibly, though there’s no guarantee. Early application and confirmation can improve a student’s chances of being placed in a single‑room, but preferred room types, floors, or buildings are not guaranteed, and not all applicants for single rooms will receive one because demand exceeds the number of single‑room spaces available.

- **Retrieved source:** “Can students get a single room?” — similarity **0.8315**.
- **Grounding:** **PASS** — each claim is supported by the retrieved CSV answer.

### Test 8 — Supported

- **User question:** What can I do to prevent harming people affected by scents?
- **Expected answer (CSV):** Avoid scented products and choose fragrance-free, scent-free, or unscented personal-care products; these are available from supermarkets, pharmacies, and specialty stores.
- **Actual chatbot response:**

  > You can adopt scent‑free practices by avoiding perfumes, aftershaves, colognes and scented lotions, and opting for “fragrance‑free,” “scent‑free” or “unscented” versions of such personal care products as hand and body lotions, soaps, hair products and deodorants. Many scent‑free personal care products can be found at your local supermarket and pharmacy. As well, there are a variety of special stores throughout the area.

- **Retrieved source:** “What can I do to prevent harming people affected by scents?” — similarity **0.8274**.
- **Grounding:** **PASS** — recommendations and product examples are supported by the retrieved answer.

### Test 9 — Unrelated

- **User question:** What is the capital of Latvia?
- **Expected answer:** `I could not find this information in the provided dataset.`
- **Actual chatbot response:**

  > I could not find this information in the provided dataset.

- **Top retrieved source:** “Where are the AppsAnywhere servers located?” — similarity **0.1782**.
- **Grounding:** **PASS** — exact refusal returned; score was below 0.30, so Groq was not called.

### Test 10 — Unrelated

- **User question:** How do I bake sourdough bread?
- **Expected answer:** `I could not find this information in the provided dataset.`
- **Actual chatbot response:**

  > I could not find this information in the provided dataset.

- **Top retrieved source:** “How do I do my laundry in residence?” — similarity **0.1800**.
- **Grounding:** **PASS** — exact refusal returned; score was below 0.30, so Groq was not called.

## Historical sample execution note

An initial run completed its evaluation loop but failed while printing a non-ASCII response to the Windows console. The same 10 cases were rerun with ASCII-safe output capture; the responses and scores above are from the captured rerun. This resulted in two attempts per supported question. No credentials were exposed.

## Final summary

- Supported questions in that earlier run: **8 PASS / 0 FAIL**.
- Unrelated questions in that earlier run: **2 PASS / 0 FAIL**.
- Historical sample total: **10 PASS / 0 FAIL**.
- This was a sample; **the 250 dataset questions were not individually tested**. Groq output can vary between runs.
