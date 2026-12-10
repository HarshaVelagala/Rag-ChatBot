import io
import unittest
from pathlib import Path

import pandas as pd

from evaluation import (
    evaluate_case,
    evaluation_results_csv,
    summarize_evaluation,
    validate_evaluation_cases,
)
from pipeline_cache import dataset_fingerprint
from rag_pipeline import load_dataset, prepare_documents
from source_citations import build_retrieved_sources, resolve_source_citations


class SourceCitationTests(unittest.TestCase):
    def test_citations_resolve_only_to_actual_retrieved_records(self):
        retrieved = [
            (
                "Category: Fees\nQuestion: What is the fee?\nAnswer: The fee is $10.",
                0.91,
            ),
            (
                "Category: Fees\nQuestion: When is it due?\nAnswer: It is due in June.",
                0.82,
            ),
        ]

        answer, valid, invalid = resolve_source_citations(
            "The fee is $10. [Source 1] [Source 99] [source 2].",
            retrieved,
        )
        sources = build_retrieved_sources(retrieved, valid)

        self.assertIn("[Source 1]", answer)
        self.assertNotIn("[Source 2]", answer)
        self.assertNotIn("[Source 99]", answer)
        self.assertEqual(valid, (1,))
        self.assertEqual(invalid, (99, 2))
        self.assertEqual(sources[0].question, "What is the fee?")
        self.assertEqual(sources[0].answer, "The fee is $10.")
        self.assertEqual(sources[0].similarity_score, 0.91)
        self.assertTrue(sources[0].cited)
        self.assertFalse(sources[1].cited)

    def test_only_directly_supporting_source_is_cited_not_high_score_or_partial_match(self):
        dataset = load_dataset(Path(__file__).parent / "data" / "college_faq.csv")
        questions = [
            "How are my classes being delivered?",
            "What is the SMU Academic Calendar? Why do I need it? How do I get one?",
        ]
        rows = [
            dataset[dataset["question"] == question].iloc[0]
            for question in questions
        ]
        rows.append(
            dataset[
                dataset["question"].str.contains("Your Week at a Glance", case=False)
            ].iloc[0]
        )
        documents = prepare_documents(pd.DataFrame(rows).reset_index(drop=True))
        retrieved = list(zip(documents, (0.99, 0.91, 0.82)))

        answer, valid, invalid = resolve_source_citations(
            "Your Week at a Glance is a weekly schedule of all your classes. "
            "[Source 1] [Source 2] [Source 3]",
            retrieved,
        )
        sources = build_retrieved_sources(retrieved, valid)

        self.assertIn("[Source 3]", answer)
        self.assertNotIn("[Source 1]", answer)
        self.assertNotIn("[Source 2]", answer)
        self.assertEqual(valid, (3,))
        self.assertEqual(invalid, (1, 2))
        self.assertFalse(sources[0].cited)
        self.assertFalse(sources[1].cited)
        self.assertTrue(sources[2].cited)

    def test_unlabeled_answer_does_not_invent_a_citation(self):
        answer, valid, invalid = resolve_source_citations(
            "A response without references.",
            [("Category: General\nQuestion: Q?\nAnswer: A.", 0.5)],
        )

        self.assertEqual(answer, "A response without references.")
        self.assertEqual(valid, ())
        self.assertEqual(invalid, ())


class EvaluationTests(unittest.TestCase):
    def test_validation_requires_question_and_expected_answer(self):
        self.assertEqual(
            validate_evaluation_cases(
                [
                    {"question": "", "expected_answer": ""},
                    {"question": "When?", "expected_answer": "In June."},
                ]
            ),
            [{"question": "When?", "expected_answer": "In June."}],
        )
        with self.assertRaisesRegex(ValueError, "both a question and expected answer"):
            validate_evaluation_cases(
                [{"question": "When?", "expected_answer": ""}]
            )
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_evaluation_cases([{"question": "", "expected_answer": ""}])

    def test_metrics_and_csv_export_are_separate_and_round_trip(self):
        retrieved = [
            (
                'Category: Fees\nQuestion: What is the fee?\nAnswer: The fee is "$10".',
                0.9,
            )
        ]
        result = evaluate_case(
            "What is the fee?",
            'The fee is "$10".',
            'The fee is "$10". [Source 1]',
            retrieved,
        )

        summary = summarize_evaluation([result])
        self.assertTrue(result["retrieval_exact_match"])
        self.assertTrue(result["answer_exact_match"])
        self.assertEqual(result["top_source_answer"], 'The fee is "$10".')
        self.assertEqual(result["answer_token_f1"], 1.0)
        self.assertEqual(summary["successful_retrievals"], 1)
        self.assertEqual(summary["failed_retrievals"], 0)
        self.assertEqual(summary["retrieval_accuracy_percent"], 100.0)
        self.assertEqual(summary["answer_exact_match_percent"], 100.0)

        exported = pd.read_csv(io.BytesIO(evaluation_results_csv([result])))
        self.assertEqual(exported.loc[0, "question"], "What is the fee?")
        self.assertEqual(exported.loc[0, "expected_answer"], 'The fee is "$10".')
        self.assertAlmostEqual(exported.loc[0, "answer_token_f1"], 1.0)


class OriginalDatasetTests(unittest.TestCase):
    def test_original_dataset_still_loads_without_being_modified(self):
        dataset_path = Path(__file__).parent / "data" / "college_faq.csv"
        fingerprint_before = dataset_fingerprint(dataset_path)

        dataset = load_dataset(dataset_path)

        fingerprint_after = dataset_fingerprint(dataset_path)
        self.assertEqual(len(dataset), 250)
        self.assertEqual(list(dataset.columns), ["category", "question", "answer"])
        self.assertTrue((dataset["category"] == "General").all())
        self.assertEqual(fingerprint_before, fingerprint_after)


if __name__ == "__main__":
    unittest.main()
