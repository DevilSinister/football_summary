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

    def current(self, batch_id, index):
        return batches._load(batch_id)["chunks"][index]

    def test_reel_waits_for_all_and_orders_by_clock_before_upload_order(self):
        batch_id, chunks = self.upload("untimed.mp4", "later.mov", "earlier.mp4")
        self.assertEqual(self.queue.call_count, 1)
        self.assertEqual([chunk["status"] for chunk in chunks], ["queued", "pending", "pending"])
        for index in range(2):
            if index == 1:
                state = batches._load(batch_id)
                state["chunks"][1]["clock"] = {"period": 2, "seconds": 3300}
                batches._save(state)
            self.complete(self.current(batch_id, index), index + 1)
        self.assertEqual(self.client.get(f"/api/batches/{batch_id}").json()["status"], "processing")

        state = batches._load(batch_id)
        state["chunks"][2]["clock"] = {"period": 1, "seconds": 300}
        batches._save(state)
        self.complete(self.current(batch_id, 2), 3)
        chunks = batches._load(batch_id)["chunks"]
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
        self.complete(first, 1)
        second = self.current(batch_id, 1)
        processing._set_job(second["job_id"], status="failed")
        with patch.object(batches, "_recover_match", return_value=False):
            self.assertEqual(self.client.post(f"{path}/retry").status_code, 202)
        attempt = batches._load(batch_id)["chunks"][1]
        self.assertNotEqual(attempt["job_id"], second["job_id"])
        self.assertTrue((batches._folder(batch_id) / attempt["source"]).is_file())
        processing._set_job(attempt["job_id"], status="failed")
        self.assertEqual(self.client.post(f"{path}/exclude").status_code, 200)
        self.assertEqual(batches._load(batch_id)["status"], "assembling")

    def test_confirmed_teams_are_reused_when_kit_order_swaps(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4")
        first = chunks[0]
        processing._set_job(
            first["job_id"], status="awaiting_team_confirmation",
            detected_team_colors=[[0, 0, 0], [255, 255, 255]],
        )
        path = f"/api/batches/{batch_id}/chunks/{first['chunk_id']}/teams"
        with patch.object(processing, "_confirmed_team_names", return_value=("Chelsea", "Everton")):
            self.assertEqual(self.client.post(path, json={"team_1_id": 1, "team_2_id": 2}).status_code, 202)
        self.assertIsNone(self.current(batch_id, 1)["job_id"])
        self.complete(first, 1)
        second = self.current(batch_id, 1)
        processing._set_job(
            second["job_id"], status="awaiting_team_confirmation",
            detected_team_colors=[[250, 250, 250], [5, 5, 5]],
        )
        job = processing._job_snapshot(second["job_id"])
        self.assertEqual((job["team_a_name"], job["team_b_name"]), ("Everton", "Chelsea"))
        self.queue.assert_called_with(processing._process_job, second["job_id"])

    def test_different_kits_require_review_with_the_same_teams(self):
        batch_id, (first, _) = self.upload("first.mp4", "second.mp4")
        with patch.object(processing, "_confirmed_team_names", side_effect=[
            ("Chelsea", "Everton"), ("Chelsea", "Arsenal"), ("Everton", "Chelsea"),
        ]):
            payload = {"team_1_id": 1, "team_2_id": 2}
            processing._set_job(
                first["job_id"], status="awaiting_team_confirmation",
                detected_team_colors=[[0, 0, 0], [255, 255, 255]],
            )
            url = f"/api/batches/{batch_id}/chunks/{first['chunk_id']}/teams"
            self.assertEqual(self.client.post(url, json=payload).status_code, 202)
            self.complete(first, 1)
            second = self.current(batch_id, 1)
            processing._set_job(
                second["job_id"], status="awaiting_team_confirmation",
                detected_team_colors=[[255, 0, 0], [0, 0, 255]],
            )
            url = f"/api/batches/{batch_id}/chunks/{second['chunk_id']}/teams"
            self.assertEqual(self.current(batch_id, 1)["status"], "awaiting_team_confirmation")
            self.assertEqual(self.client.post(url, json=payload).status_code, 422)
            self.assertEqual(self.client.post(url, json=payload).status_code, 202)

    def test_summary_grows_with_each_video_and_retains_event_clip_links(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4", "third.mp4")
        url = f"/api/batches/{batch_id}/summary"
        self.assertEqual(self.client.get(url).status_code, 409)

        def saved(match_id, _db):
            return {
                "match": {"matchId": match_id},
                "teams": [{"teamId": i, "teamName": str(i)} for i in (1, 2)],
                "play": [
                    {"playId": match_id * 10 + 1, "teamId": 1, "score": match_id},
                    {"playId": match_id * 10 + 2, "teamId": 2, "score": 0},
                ],
                "events": [{
                    "eventId": match_id, "eventType": "goal", "timeSec": 2.5,
                    "clipFileLocation": f"/clips/{match_id}.mp4",
                }],
                "occurBy": [{"eventId": match_id, "playId": match_id * 10 + 1}],
                "players": [],
            }

        self.assertEqual(len(chunks), 3)
        with patch.object(processing, "get_saved_match_summary", side_effect=saved):
            for index in range(3):
                self.complete(self.current(batch_id, index), index + 1)
                summary = self.client.get(url).json()
                ids = list(range(1, index + 2))
                self.assertEqual([event["videoIndex"] for event in summary["events"]], ids)
                self.assertEqual([event["clipFileLocation"] for event in summary["events"]],
                                 [f"/clips/{match_id}.mp4" for match_id in ids])
                self.assertEqual([row["playId"] for row in summary["occurBy"]], [11] * len(ids))
                self.assertEqual(summary["play"][0]["score"], len(ids))
                self.assertIsNone(summary["reelUrl"])

    def test_match_list_and_numeric_summary_group_saved_batch_videos(self):
        database = test_persist_match._fake_database
        database.Base.metadata.create_all(database.engine)
        self.addCleanup(database.Base.metadata.drop_all, database.engine)
        batch_id, _ = self.upload("first.mp4", "second.mp4")
        goal = {
            "event": "goal", "frame": 100, "team_name": "Real Madrid",
            "scorer": {"team_name": "Real Madrid", "jersey_number": 7},
        }

        def save(job_id, source):
            job = test_persist_match.PersistMatchTests._job()
            job.update(job_id=job_id, video_path=str(source))
            return processing._persist_match(job, [goal], fps=25, final_score={1: 1, 2: 0})

        ids = []
        for index in range(2):
            chunk = self.current(batch_id, index)
            ids.append(save(chunk["job_id"], batches._folder(batch_id) / chunk["source"]))
            self.complete(chunk, ids[-1])
        single = save("standalone", "standalone.mp4")

        with database.SessionLocal() as db:
            results = processing.get_matches(db=db)
            by_id = {row["matchId"]: row for row in results}
            self.assertEqual(set(by_id), {ids[0], single})
            self.assertEqual(by_id[ids[0]]["batchId"], batch_id)
            self.assertEqual(by_id[ids[0]]["teams"][0]["score"], 2)
            self.assertNotIn("batchId", by_id[single])
            for match_id in ids:
                summary = processing.get_match_summary(match_id, db)
                self.assertEqual(summary["match"]["matchId"], ids[0])
                self.assertEqual([event["videoIndex"] for event in summary["events"]], [1, 2])
                self.assertEqual(summary["play"][0]["score"], 2)

    def test_first_successful_video_checkpoints_reference_for_later_jobs(self):
        batch_id, (first, _) = self.upload("first.mp4", "second.mp4")
        references = {"everton": {7: [0.5, 0.5]}}
        processing._set_job(
            first["job_id"], status="completed", collected_player_reference=references,
            result={"match_id": 1, "event_counts": {}, "score_sheet": [], "clips": []},
        )
        second = self.current(batch_id, 1)
        job = processing._job_snapshot(second["job_id"])
        self.assertFalse(job["collect_player_reference"])
        self.assertEqual(job["player_reference"], references)
        self.assertEqual(batches._load(batch_id)["player_reference"], {"everton": {"7": [0.5, 0.5]}})

    def test_interrupted_chunks_become_retryable_after_restart(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4", "third.mp4")
        self.complete(chunks[0], 21)
        processing._jobs.clear()
        with patch.object(batches, "_recover_match", return_value=False):
            batches.restore_batches()
        state = batches._load(batch_id)
        self.assertEqual(state["chunks"][0]["match_id"], 21)
        self.assertEqual(state["chunks"][1]["status"], "failed")
        self.assertTrue(batches._source(state, state["chunks"][1]).is_file())
        self.assertEqual(state["chunks"][2]["status"], "pending")
        self.assertIsNone(state["chunks"][2]["job_id"])

    def test_stoppage_time_is_in_the_correct_half(self):
        self.assertEqual(parse_clock("45+2:13"), (1, 2833, "45+2:13"))
        self.assertEqual(parse_clock("90+3:20"), (2, 5600, "90+3:20"))
        self.assertIsNone(parse_clock("45:90"))
