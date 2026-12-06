"""Exercise batch status, confirmation, recovery and ordered assembly."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

# Use the same SQL Server stand-in as the existing persistence tests.
import test_persist_match  # noqa: F401
from backend.batch_media import parse_clock
from backend.routers import batches, processing


class BatchTests(TestCase):
    def setUp(self):
        work = self.enterContext(TemporaryDirectory())
        self.root = Path(work)
        self.enterContext(patch.object(batches, "ROOT", self.root / "batches"))
        self.enterContext(patch.object(processing, "_jobs", {}))
        self.queue = self.enterContext(patch.object(processing.job_queue, "submit"))
        app = FastAPI()
        app.include_router(batches.router)
        self.client = self.enterContext(TestClient(app))

    def upload(self, *names):
        response = self.client.post("/api/batches", files=[
            ("videos", (name, b"clip data", "video/mp4")) for name in names
        ])
        self.assertEqual(response.status_code, 202, response.text)
        batch_id = response.json()["batch_id"]
        return batch_id, batches._load(batch_id)["chunks"]

    def complete(self, chunk, match_id):
        processing._set_job(chunk["job_id"], status="completed", result={
            "match_id": match_id, "score_sheet": [], "event_counts": {"goal": 1},
            "clips": [{"url": "/api/processing/clips/unused/goal-01.mp4"}],
        })

    def test_reel_waits_for_all_and_orders_by_clock_before_upload_order(self):
        batch_id, chunks = self.upload("untimed.mp4", "later.mov", "earlier.mp4")
        state = batches._load(batch_id)
        state["chunks"][1]["clock"] = {"period": 2, "seconds": 3300}
        state["chunks"][2]["clock"] = {"period": 1, "seconds": 300}
        batches._save(state)
        for index, chunk in enumerate(chunks[:2]):
            self.complete(chunk, index + 1)
        self.assertEqual(self.client.get(f"/api/batches/{batch_id}").json()["status"], "processing")

        self.complete(chunks[2], 3)
        self.assertEqual(batches._load(batch_id)["status"], "assembling")
        self.queue.assert_called_with(batches._assemble, batch_id)

        def write_reel(inputs, output):
            self.assertEqual([path.parent.name for path in inputs], [
                chunks[2]["job_id"], chunks[1]["job_id"], chunks[0]["job_id"],
            ])
            output.write_bytes(b"combined reel")

        with patch.object(batches, "combine_highlights", side_effect=write_reel):
            batches._assemble(batch_id)
        result = self.client.get(f"/api/batches/{batch_id}").json()
        self.assertEqual(result["order"], [chunks[i]["chunk_id"] for i in (2, 1, 0)])
        self.assertEqual(result["chunks"][2]["match_id"], 3)
        self.assertEqual(self.client.get(result["reel_url"]).content, b"combined reel")
        self.assertFalse(any(path.suffix in {".mp4", ".mov"} and path.name != "highlight.mp4"
                             for path in batches._folder(batch_id).iterdir()))

    def test_failed_chunk_retains_source_and_retry_or_exclude_unblocks_batch(self):
        batch_id, (first, second) = self.upload("first.mp4", "second.mp4")
        path = f"/api/batches/{batch_id}/chunks/{second['chunk_id']}"
        processing._set_job(second["job_id"], status="failed")
        self.complete(first, 1)
        with patch.object(batches, "_recover_match", return_value=False):
            self.assertEqual(self.client.post(f"{path}/retry").status_code, 202)
        attempt = batches._load(batch_id)["chunks"][1]
        self.assertNotEqual(attempt["job_id"], second["job_id"])
        self.assertTrue((batches._folder(batch_id) / attempt["source"]).is_file())
        processing._set_job(attempt["job_id"], status="failed")
        self.assertEqual(self.client.post(f"{path}/exclude").status_code, 200)
        self.assertEqual(batches._load(batch_id)["status"], "assembling")

    def test_team_confirmation_validates_the_same_teams_and_allows_kit_swap(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4")
        for chunk in chunks:
            processing._set_job(
                chunk["job_id"], status="awaiting_team_confirmation",
                detected_team_colors=[[0, 0, 0], [255, 255, 255]],
            )
        first, second = (
            f"/api/batches/{batch_id}/chunks/{chunk['chunk_id']}/teams" for chunk in chunks
        )
        with patch.object(processing, "_confirmed_team_names", side_effect=[
            ("Chelsea", "Everton"), ("Chelsea", "Arsenal"), ("Everton", "Chelsea"),
        ]):
            payload = {"team_1_id": 1, "team_2_id": 2}
            self.assertEqual(self.client.post(first, json=payload).status_code, 202)
            self.assertEqual(self.client.post(second, json=payload).status_code, 422)
            self.assertEqual(self.client.post(second, json=payload).status_code, 202)

    def test_interrupted_chunks_become_retryable_after_restart(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4")
        self.complete(chunks[0], 21)
        processing._jobs.clear()
        with patch.object(batches, "_recover_match", return_value=False):
            batches.restore_batches()
        state = batches._load(batch_id)
        self.assertEqual(state["chunks"][0]["match_id"], 21)
        self.assertEqual(state["chunks"][1]["status"], "failed")
        self.assertTrue(batches._source(state, state["chunks"][1]).is_file())

    def test_stoppage_time_is_in_the_correct_half(self):
        self.assertEqual(parse_clock("45+2:13"), (1, 2833, "45+2:13"))
        self.assertEqual(parse_clock("90+3:20"), (2, 5600, "90+3:20"))
        self.assertIsNone(parse_clock("45:90"))
