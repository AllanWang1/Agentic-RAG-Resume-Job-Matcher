from threading import Barrier, Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from services.rag.multi_agent.agents import analyzer, shortlist
from services.rag.multi_agent.orchestrator import orchestrator


class ParallelAnalysisTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(shortlist, "embed_texts", return_value=[[1.0]]))
        self.search = self.enterContext(patch.object(shortlist, "QdrantStorage")).return_value.search_sources
        self.load_chunks = self.enterContext(
            patch.object(analyzer, "QdrantStorage")
        ).return_value.get_source_chunks
        self.review = self.enterContext(patch.object(shortlist, "review_job_postings"))
        self.parse = self.enterContext(patch.object(analyzer.client.chat.completions, "parse"))

    def test_empty_shortlist_skips_workers(self):
        self.search.return_value = []
        result = orchestrator.invoke({"question": "Find jobs"})
        self.assertEqual(result, {"shortlist": [], "analyses": []})
        self.load_chunks.assert_not_called()
        self.parse.assert_not_called()

    def test_workers_overlap_and_results_follow_shortlist_order(self):
        postings = [
            dict(source_id=name, filename=name, excerpt=name, score=0.9)
            for name in ["Python", "SQL"]
        ]
        self.search.return_value = postings
        self.review.return_value = SimpleNamespace(selected=[2, 1], next_query=None)
        both_workers_started = Barrier(2, timeout=5)
        python_review_started = Event()

        def load_posting(source_id):
            both_workers_started.wait()
            if source_id == "SQL":
                self.assertTrue(python_review_started.wait(5))
                return []
            return ["Python"]

        def review_posting(**request):
            python_review_started.set()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])

        self.load_chunks.side_effect = load_posting
        self.parse.side_effect = review_posting
        result = orchestrator.invoke({"question": "Find jobs"})
        self.assertEqual(set(result), {"shortlist", "analyses"})
        self.assertEqual(result["shortlist"], postings[::-1])
        self.assertEqual([item["source_id"] for item in result["analyses"]], ["SQL", "Python"])
        self.assertIn("unavailable", result["analyses"][0]["issues"][0])
        self.assertIn("declined", result["analyses"][1]["issues"][0])

    def test_single_job_preserves_verified_resume_evidence(self):
        self.search.return_value = [
            dict(source_id="job", filename="job.pdf", excerpt="Python required", score=1.0)
        ]
        self.review.return_value = SimpleNamespace(selected=[1], next_query=None)
        self.load_chunks.return_value = ["Python required"]
        assessment = analyzer.RequirementAssessment(
            category="technical_skills", priority="required", job_quote="Python required",
            resume_quote="Used Python", status="met", explanation="Direct experience."
        )
        decision = analyzer.AnalysisDecision(requirements=[assessment], needs_more_chunks=False)
        self.parse.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=decision))]
        )
        resume = SimpleNamespace(payload={"text": "Used Python"}, vector=[1.0])
        with patch.object(shortlist, "get_resume", return_value=resume):
            result = orchestrator.invoke({
                "question": "Find jobs", "resume_id": "00000000-0000-0000-0000-000000000001"
            })
        analysis = result["analyses"][0]
        self.assertTrue(analysis["complete"])
        self.assertEqual(analysis["requirements"][0].status, "met")
