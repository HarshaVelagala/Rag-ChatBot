"""Streamlit interface for the college FAQ chatbot."""

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation import (
    evaluate_case,
    evaluation_results_csv,
    summarize_evaluation,
    validate_evaluation_cases,
)
from pipeline_cache import (
    content_fingerprint,
    dataset_fingerprint,
    initialize_pipeline,
    initialize_uploaded_pipeline,
)
from rag_pipeline import (
    DEFAULT_MIN_SIMILARITY,
    generate_answer,
    retrieve_documents,
)
from source_citations import build_retrieved_sources, resolve_source_citations


DATASET_PATH = Path(__file__).resolve().parent / "data" / "college_faq.csv"


def _safe_error_message(error):
    message = str(error)
    if "GROQ_API_KEY" in message:
        return "GROQ_API_KEY environment variable is required."
    if isinstance(error, RuntimeError) and "changed during initialization" not in message:
        return "The Groq answer service failed. Check its configuration and retry."
    return message


def _display_message(message):
    with st.chat_message(message["role"]):
        if message.get("is_error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])

        retrieved = message.get("sources", [])
        if not retrieved:
            return

        cited_numbers = message.get("cited_source_numbers", ())
        invalid_numbers = message.get("invalid_source_numbers", ())
        sources = build_retrieved_sources(retrieved, cited_numbers)
        with st.expander("Retrieved sources"):
            if cited_numbers:
                labels = ", ".join(f"Source {number}" for number in cited_numbers)
                st.caption(f"Sources cited in the answer: {labels}.")
            else:
                if message.get("context_sent_to_groq"):
                    st.caption(
                        "No valid source citation was returned. These retrieved "
                        "records were supplied as context; the top-ranked record is "
                        "not a confirmed citation."
                    )
                else:
                    st.caption(
                        "No valid source citation was returned. These records were "
                        "retrieved but not sent to Groq because they did not meet "
                        f"the {DEFAULT_MIN_SIMILARITY:.2f} similarity threshold."
                    )
            if invalid_numbers:
                st.warning(
                    "Unsupported or unknown source labels were removed because "
                    "they did not verify against the cited record's answer."
                )
            for source in sources:
                if source.cited:
                    status = "cited in answer"
                elif source.source_number == 1:
                    status = (
                        "highest similarity; not explicitly cited"
                        if message.get("context_sent_to_groq")
                        else "highest similarity; not sent to Groq"
                    )
                else:
                    status = (
                        "retrieved context sent to Groq"
                        if message.get("context_sent_to_groq")
                        else "retrieved result; not sent to Groq"
                    )
                score = (
                    f"{source.similarity_score:.3f}"
                    if source.similarity_score is not None
                    else "not available"
                )
                st.caption(
                    f"Source {source.source_number} · similarity {score} · {status}"
                )
                st.markdown(f"**Original question:** {source.question}")
                st.markdown(f"**Retrieved answer:** {source.answer}")


def _render_evaluation_page(dataset_key, index, documents):
    st.header("Evaluation")
    st.write(
        "Enter questions and expected answers, then run them through the selected "
        "dataset's retrieval and answer-generation pipeline."
    )
    st.info(
        "Each submitted question may send that question and its retrieved top-three "
        "context to Groq. The full dataset is not sent."
    )

    input_rows = pd.DataFrame(
        [{"question": "", "expected_answer": ""}],
        columns=["question", "expected_answer"],
    )
    with st.form(f"evaluation_form_{dataset_key}"):
        edited_rows = st.data_editor(
            input_rows,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key=f"evaluation_cases_{dataset_key}",
        )
        run_evaluation = st.form_submit_button("Run evaluation")

    results_by_dataset = st.session_state.setdefault("evaluation_results_by_dataset", {})
    if run_evaluation:
        try:
            cases = validate_evaluation_cases(edited_rows.to_dict(orient="records"))
        except ValueError as error:
            st.error(str(error))
        else:
            results = []
            with st.spinner("Running evaluation through the selected dataset..."):
                for case_number, case in enumerate(cases, start=1):
                    retrieved = []
                    try:
                        retrieved = retrieve_documents(
                            case["question"], index, documents
                        )
                        actual_answer = generate_answer(case["question"], retrieved)
                    except (OSError, RuntimeError, TypeError, ValueError) as error:
                        result = evaluate_case(
                            case["question"],
                            case["expected_answer"],
                            "",
                            retrieved,
                        )
                        result["generation_status"] = "ERROR"
                        result["generation_error"] = type(error).__name__
                        results.append(result)
                        st.error(
                            f"Answer generation failed for evaluation row "
                            f"{case_number}: {_safe_error_message(error)}"
                        )
                        break

                    safe_answer, _, _ = resolve_source_citations(
                        actual_answer, retrieved
                    )
                    results.append(
                        evaluate_case(
                            case["question"],
                            case["expected_answer"],
                            safe_answer,
                            retrieved,
                        )
                    )
            results_by_dataset[dataset_key] = results

    results = results_by_dataset.get(dataset_key, [])
    if not results:
        return

    summary = summarize_evaluation(results)
    metrics = st.columns(5)
    metrics[0].metric("Total questions", summary["total_questions"])
    metrics[1].metric("Successful retrievals", summary["successful_retrievals"])
    metrics[2].metric("Failed retrievals", summary["failed_retrievals"])
    metrics[3].metric(
        "Retrieval accuracy (exact match)",
        f'{summary["retrieval_accuracy_percent"]:.1f}%',
    )
    metrics[4].metric(
        "Answer exact-match rate",
        f'{summary["answer_exact_match_percent"]:.1f}%',
    )
    st.metric(
        "Mean answer token F1 (lexical only)",
        f'{summary["mean_answer_token_f1"]:.3f}',
    )
    st.caption(
        "Retrieval success means the top retrieved answer matches the expected "
        "answer after case-folding and whitespace normalization. Answer exact match "
        "and token F1 are separate text-based measures; token F1 measures word "
        "overlap only, and neither metric establishes semantic correctness."
    )
    st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)
    st.download_button(
        "Download evaluation results as CSV",
        data=evaluation_results_csv(results),
        file_name="college_faq_evaluation.csv",
        mime="text/csv",
        key=f"evaluation_export_{dataset_key}",
    )


st.set_page_config(page_title="College FAQ Chatbot", layout="centered")
st.title("College FAQ Chatbot")

with st.sidebar:
    page = st.radio("Page", ["Chat", "Evaluation"], key="active_page")
    dataset_choice = st.radio(
        "Dataset",
        [
            "Original College FAQ Dataset",
            "Upload and use another CSV",
        ],
        index=0,
        key="dataset_choice",
    )
    uploaded_file = None
    if dataset_choice == "Upload and use another CSV":
        st.caption("CSV must contain question and answer columns; category is optional.")
        uploaded_file = st.file_uploader(
            "Choose a CSV dataset",
            type=["csv"],
            accept_multiple_files=False,
            key="faq_csv_upload",
        )


if dataset_choice == "Original College FAQ Dataset":
    try:
        fingerprint = dataset_fingerprint(DATASET_PATH)
        documents, index = initialize_pipeline(str(DATASET_PATH), fingerprint)
    except (
        FileNotFoundError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        st.error(f"Could not initialize the FAQ chatbot: {_safe_error_message(error)}")
        st.stop()
    dataset_key = f"original:{fingerprint}"
    st.caption(f"Using the original College FAQ dataset with {len(documents)} records.")
else:
    if uploaded_file is None:
        st.info("Upload a CSV file to use a separate FAQ dataset.")
        st.stop()

    csv_content = uploaded_file.getvalue()
    fingerprint = content_fingerprint(csv_content)
    try:
        documents, index = initialize_uploaded_pipeline(csv_content, fingerprint)
    except (
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        st.error(f"Could not load the uploaded dataset: {_safe_error_message(error)}")
        st.stop()
    dataset_key = f"upload:{fingerprint}"
    st.caption(f"Using uploaded dataset with {len(documents)} valid FAQ records.")

st.caption("Retrieved context is the only FAQ content sent to the configured Groq model.")

history_by_dataset = st.session_state.setdefault("messages_by_dataset", {})
messages = history_by_dataset.setdefault(dataset_key, [])
st.session_state.messages = messages

if page == "Chat":
    st.header("Chat")
    st.caption("Ask questions using information from the selected FAQ dataset.")

    for saved_message in messages:
        _display_message(saved_message)

    question = st.chat_input("Ask a question about the college")
    if question:
        user_message = {"role": "user", "content": question}
        messages.append(user_message)
        _display_message(user_message)

        retrieved_documents = []
        context_sent_to_groq = False
        try:
            with st.spinner("Searching the FAQ..."):
                retrieved_documents = retrieve_documents(question, index, documents)
                context_sent_to_groq = bool(retrieved_documents) and max(
                    score for _, score in retrieved_documents
                ) >= DEFAULT_MIN_SIMILARITY
                answer = generate_answer(question, retrieved_documents)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            assistant_message = {
                "role": "assistant",
                "content": _safe_error_message(error),
                "sources": retrieved_documents,
                "is_error": True,
                "context_sent_to_groq": (
                    context_sent_to_groq and "GROQ_API_KEY" not in str(error)
                ),
            }
        else:
            safe_answer, cited_numbers, invalid_numbers = resolve_source_citations(
                answer, retrieved_documents
            )
            assistant_message = {
                "role": "assistant",
                "content": safe_answer,
                "sources": retrieved_documents,
                "cited_source_numbers": cited_numbers,
                "invalid_source_numbers": invalid_numbers,
                "context_sent_to_groq": context_sent_to_groq,
            }

        messages.append(assistant_message)
        _display_message(assistant_message)
else:
    _render_evaluation_page(dataset_key, index, documents)
