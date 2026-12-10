import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import faiss
from groq import APIError

import rag_pipeline
import pipeline_cache


class RagPipelineTests(unittest.TestCase):
    def test_load_dataset_cleans_whitespace_duplicates_and_incomplete_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "faq.csv"
            csv_path.write_text(
                " category , question , answer \n"
                " Library , What are the hours? , Check the library notice. \n"
                "Library,What are the hours?,Check the library notice.\n"
                ",Missing category,This row uses the fallback category.\n"
                "Fees,   ,Blank question row.\n"
                "Fees,No answer,   \n",
                encoding="utf-8",
            )

            dataset = rag_pipeline.load_dataset(csv_path)

        self.assertEqual(list(dataset.columns), ["category", "question", "answer"])
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.iloc[0]["category"], "Library")
        self.assertEqual(dataset.iloc[0]["question"], "What are the hours?")
        self.assertEqual(dataset.iloc[1]["category"], "General")
        self.assertEqual(dataset.iloc[1]["question"], "Missing category")

    def test_load_dataset_reports_missing_file_invalid_columns_and_empty_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            invalid_csv = root / "invalid.csv"
            invalid_csv.write_text(
                "topic,question\nGeneral,Where?\n",
                encoding="utf-8",
            )
            empty_csv = root / "empty.csv"
            empty_csv.write_text(
                "category,question,answer\n",
                encoding="utf-8",
            )

            with self.assertRaises(FileNotFoundError):
                rag_pipeline.load_dataset(root / "missing.csv")
            with self.assertRaisesRegex(ValueError, "required column"):
                rag_pipeline.load_dataset(invalid_csv)
            with self.assertRaisesRegex(ValueError, "no valid FAQ"):
                rag_pipeline.load_dataset(empty_csv)

    def test_load_dataset_from_csv_bytes_cleans_upload_and_defaults_category(self):
        uploaded_csv = (
            b"question,answer\n"
            b"  How to apply?  ,  Submit the form.  \n"
            b"How to apply?,Submit the form.\n"
            b",No question\n"
            b"Missing answer,\n"
        )

        dataset = rag_pipeline.load_dataset_from_csv_bytes(uploaded_csv)

        self.assertEqual(len(dataset), 1)
        self.assertEqual(list(dataset.columns), ["category", "question", "answer"])
        self.assertEqual(dataset.iloc[0].to_dict(), {
            "category": "General",
            "question": "How to apply?",
            "answer": "Submit the form.",
        })

    def test_load_dataset_from_csv_bytes_reports_invalid_and_empty_uploads(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            rag_pipeline.load_dataset_from_csv_bytes(b"")
        with self.assertRaisesRegex(ValueError, "required column"):
            rag_pipeline.load_dataset_from_csv_bytes(b"topic,answer\nLibrary,Hours\n")
        with self.assertRaisesRegex(ValueError, "no valid FAQ"):
            rag_pipeline.load_dataset_from_csv_bytes(b"question,answer\n,\n")
        with self.assertRaises(TypeError):
            rag_pipeline.load_dataset_from_csv_bytes("question,answer")

    def test_blank_category_in_optional_column_uses_general_fallback(self):
        dataset = rag_pipeline.load_dataset_from_csv_bytes(
            b"category,question,answer\n,Question?,Answer.\nFees,Another?,Yes.\n"
        )

        self.assertEqual(dataset.loc[0, "category"], "General")
        self.assertEqual(dataset.loc[1, "category"], "Fees")

    def test_uploaded_csv_preserves_quoted_commas_and_quotes(self):
        dataset = rag_pipeline.load_dataset_from_csv_bytes(
            b'question,answer,category\n'
            b'"How do I pay, online?","Use the ""Student Account"" page.",Fees\n'
        )

        self.assertEqual(dataset.loc[0, "question"], "How do I pay, online?")
        self.assertEqual(dataset.loc[0, "answer"], 'Use the "Student Account" page.')

    def test_prepare_documents_formats_faq_fields(self):
        dataset = pd.DataFrame(
            [{"category": "Library", "question": "When open?", "answer": "Weekdays."}]
        )

        self.assertEqual(
            rag_pipeline.prepare_documents(dataset),
            ["Category: Library\nQuestion: When open?\nAnswer: Weekdays."],
        )
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            rag_pipeline.prepare_documents(pd.DataFrame())

    def test_create_embeddings_uses_cached_model_and_returns_float32(self):
        model = Mock()
        model.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float64)

        with patch.object(rag_pipeline, "_get_embedding_model", return_value=model):
            embeddings = rag_pipeline.create_embeddings(["FAQ document"])

        self.assertEqual(embeddings.dtype, np.float32)
        model.encode.assert_called_once_with(
            ["FAQ document"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def test_build_vector_index_adds_all_vectors(self):
        embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        index = rag_pipeline.build_vector_index(embeddings)

        self.assertIsInstance(index, faiss.IndexFlatIP)
        self.assertEqual(index.d, 2)
        self.assertEqual(index.ntotal, 2)

    def test_retrieve_documents_maps_scores_to_ranked_documents(self):
        index = rag_pipeline.build_vector_index(
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        )
        query_embedding = np.array([[0.0, 1.0]], dtype=np.float32)
        documents = ["First document", "Second document"]

        with patch.object(
            rag_pipeline, "create_embeddings", return_value=query_embedding
        ):
            results = rag_pipeline.retrieve_documents(
                "Question?", index, documents, top_k=2
            )

        self.assertEqual(results[0][0], "Second document")
        self.assertAlmostEqual(results[0][1], 1.0)
        self.assertEqual(results[1][0], "First document")
        self.assertAlmostEqual(results[1][1], 0.0)

    def test_generate_answer_uses_configured_model_and_retrieved_context(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  Grounded answer.  "))]
        )
        retrieved = [("Retrieved FAQ text.", 0.9)]

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "mock-model"},
            clear=True,
        ):
            with patch.object(rag_pipeline, "Groq", return_value=client):
                answer = rag_pipeline.generate_answer("User question?", retrieved)

        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(answer, "Grounded answer.")
        self.assertEqual(request["model"], "mock-model")
        self.assertIn("Retrieved FAQ text.", request["messages"][1]["content"])
        self.assertIn("[Source 1]", request["messages"][1]["content"])
        self.assertIn("[Source 1]", request["messages"][0]["content"])
        self.assertIn("User question?", request["messages"][1]["content"])
        self.assertNotIn("0.9", request["messages"][1]["content"])

    def test_generate_answer_uses_default_model_when_unconfigured(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer."))]
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(rag_pipeline, "Groq", return_value=client):
                rag_pipeline.generate_answer("Question?", [("Context.", 0.9)])

        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            "openai/gpt-oss-120b",
        )

    def test_generate_answer_refuses_empty_or_low_similarity_context_without_groq(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(rag_pipeline, "Groq") as groq_client:
                self.assertEqual(
                    rag_pipeline.generate_answer("Question?", []),
                    "I could not find this information in the provided dataset.",
                )
                self.assertEqual(
                    rag_pipeline.generate_answer("Question?", [("Context.", 0.1)]),
                    "I could not find this information in the provided dataset.",
                )

        groq_client.assert_not_called()

    def test_generate_answer_reports_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                rag_pipeline.generate_answer("Question?", [("Context.", 0.9)])

    def test_generate_answer_surfaces_groq_api_errors(self):
        client = Mock()
        client.chat.completions.create.side_effect = APIError(
            "mock API failure",
            request=None,
            body=None,
        )

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True):
            with patch.object(rag_pipeline, "Groq", return_value=client):
                with self.assertRaisesRegex(RuntimeError, "Groq chat completion failed"):
                    rag_pipeline.generate_answer("Question?", [("Context.", 0.9)])


class PipelineCacheTests(unittest.TestCase):
    def setUp(self):
        pipeline_cache.initialize_pipeline.clear()
        pipeline_cache.initialize_uploaded_pipeline.clear()

    def tearDown(self):
        pipeline_cache.initialize_pipeline.clear()
        pipeline_cache.initialize_uploaded_pipeline.clear()

    def test_unchanged_dataset_reuses_cached_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "faq.csv"
            csv_path.write_text("question,answer\nQuestion?,Answer.\n", encoding="utf-8")
            fingerprint = pipeline_cache.dataset_fingerprint(csv_path)
            dataset = pd.DataFrame(
                [{"category": "General", "question": "Question?", "answer": "Answer."}]
            )
            documents = ["FAQ document"]
            embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
            index = object()

            with patch.object(
                pipeline_cache, "load_dataset", return_value=dataset
            ) as load_dataset:
                with patch.object(
                    pipeline_cache, "prepare_documents", return_value=documents
                ) as prepare_documents:
                    with patch.object(
                        pipeline_cache, "create_embeddings", return_value=embeddings
                    ) as create_embeddings:
                        with patch.object(
                            pipeline_cache, "build_vector_index", return_value=index
                        ) as build_vector_index:
                            first = pipeline_cache.initialize_pipeline(
                                str(csv_path), fingerprint
                            )
                            second = pipeline_cache.initialize_pipeline(
                                str(csv_path), fingerprint
                            )

        self.assertIs(first, second)
        load_dataset.assert_called_once()
        prepare_documents.assert_called_once_with(dataset)
        create_embeddings.assert_called_once_with(documents)
        build_vector_index.assert_called_once_with(embeddings)

    def test_changed_dataset_content_rebuilds_cached_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "faq.csv"
            csv_path.write_text("question,answer\nQuestion 1,Answer 1\n", encoding="utf-8")
            first_fingerprint = pipeline_cache.dataset_fingerprint(csv_path)
            first_stat = csv_path.stat()

            first_dataset = pd.DataFrame(
                [{"category": "General", "question": "Question 1", "answer": "Answer 1"}]
            )
            second_dataset = pd.DataFrame(
                [{"category": "General", "question": "Question 2", "answer": "Answer 2"}]
            )
            first_index = object()
            second_index = object()
            embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

            with patch.object(
                pipeline_cache,
                "load_dataset",
                side_effect=[first_dataset, second_dataset],
            ) as load_dataset:
                with patch.object(
                    pipeline_cache,
                    "prepare_documents",
                    side_effect=[["First document"], ["Second document"]],
                ) as prepare_documents:
                    with patch.object(
                        pipeline_cache, "create_embeddings", return_value=embeddings
                    ) as create_embeddings:
                        with patch.object(
                            pipeline_cache,
                            "build_vector_index",
                            side_effect=[first_index, second_index],
                        ) as build_vector_index:
                            first_result = pipeline_cache.initialize_pipeline(
                                str(csv_path), first_fingerprint
                            )
                            cached_result = pipeline_cache.initialize_pipeline(
                                str(csv_path), first_fingerprint
                            )

                            csv_path.write_text(
                                "question,answer\nQuestion 2,Answer 2\n",
                                encoding="utf-8",
                            )
                            os.utime(
                                csv_path,
                                ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns),
                            )
                            self.assertEqual(
                                csv_path.stat().st_size, first_stat.st_size
                            )
                            self.assertEqual(
                                csv_path.stat().st_mtime_ns, first_stat.st_mtime_ns
                            )
                            second_fingerprint = pipeline_cache.dataset_fingerprint(
                                csv_path
                            )
                            second_result = pipeline_cache.initialize_pipeline(
                                str(csv_path), second_fingerprint
                            )

        self.assertNotEqual(first_fingerprint, second_fingerprint)
        self.assertIs(first_result, cached_result)
        self.assertIsNot(first_result[1], second_result[1])
        self.assertEqual(load_dataset.call_count, 2)
        self.assertEqual(prepare_documents.call_count, 2)
        self.assertEqual(create_embeddings.call_count, 2)
        self.assertEqual(build_vector_index.call_count, 2)

    def test_uploaded_dataset_cache_is_separate_and_reuses_unchanged_content(self):
        csv_content = b"question,answer\nUploaded question?,Uploaded answer.\n"
        fingerprint = pipeline_cache.content_fingerprint(csv_content)
        original_path = Path(__file__).parent / "data" / "college_faq.csv"
        original_fingerprint = pipeline_cache.dataset_fingerprint(original_path)
        original_index = object()
        uploaded_index = object()
        dataset = pd.DataFrame(
            [{"category": "General", "question": "Uploaded?", "answer": "Uploaded."}]
        )

        with patch.object(
            pipeline_cache, "load_dataset", return_value=dataset
        ) as load_original:
            with patch.object(
                pipeline_cache,
                "load_dataset_from_csv_bytes",
                return_value=dataset,
            ) as load_uploaded:
                with patch.object(
                    pipeline_cache,
                    "prepare_documents",
                    return_value=["Document"],
                ):
                    with patch.object(
                        pipeline_cache,
                        "create_embeddings",
                        return_value=np.array([[1.0, 0.0]], dtype=np.float32),
                    ):
                        with patch.object(
                            pipeline_cache,
                            "build_vector_index",
                            side_effect=[original_index, uploaded_index],
                        ):
                            original = pipeline_cache.initialize_pipeline(
                                str(original_path), original_fingerprint
                            )
                            first_upload = pipeline_cache.initialize_uploaded_pipeline(
                                csv_content, fingerprint
                            )
                            second_upload = pipeline_cache.initialize_uploaded_pipeline(
                                csv_content, fingerprint
                            )

        self.assertIsNot(original[1], first_upload[1])
        self.assertIs(first_upload, second_upload)
        load_original.assert_called_once()
        load_uploaded.assert_called_once()

    def test_changed_uploaded_content_rebuilds_index(self):
        first_csv = b"question,answer\nFirst?,First answer.\n"
        second_csv = b"question,answer\nSecond?,Second answer.\n"
        first_fingerprint = pipeline_cache.content_fingerprint(first_csv)
        second_fingerprint = pipeline_cache.content_fingerprint(second_csv)
        dataset = pd.DataFrame(
            [{"category": "General", "question": "Question?", "answer": "Answer."}]
        )
        first_index = object()
        second_index = object()

        with patch.object(
            pipeline_cache,
            "load_dataset_from_csv_bytes",
            return_value=dataset,
        ) as load_uploaded:
            with patch.object(
                pipeline_cache, "prepare_documents", return_value=["Document"]
            ):
                with patch.object(
                    pipeline_cache,
                    "create_embeddings",
                    return_value=np.array([[1.0, 0.0]], dtype=np.float32),
                ):
                    with patch.object(
                        pipeline_cache,
                        "build_vector_index",
                        side_effect=[first_index, second_index],
                    ):
                        first = pipeline_cache.initialize_uploaded_pipeline(
                            first_csv, first_fingerprint
                        )
                        second = pipeline_cache.initialize_uploaded_pipeline(
                            second_csv, second_fingerprint
                        )

        self.assertIsNot(first[1], second[1])
        self.assertEqual(load_uploaded.call_count, 2)


if __name__ == "__main__":
    unittest.main()
