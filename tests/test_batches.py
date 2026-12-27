"""Exercise batch status, confirmation, recovery and ordered assembly."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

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

    def test_complete_highlights_uses_event_files_from_both_jobs_even_with_a_chunk_reel(self):
        batch_id, (first, _) = self.upload("first.mp4", "second.mp4")
        self.complete(first, 1)
        second = self.current(batch_id, 1)
        with patch.object(processing, "_reel", return_value={"url": "/old/reel.mp4"}):
            processing._set_job(second["job_id"], status="completed", result={
                "match_id": 2, "score_sheet": [], "event_counts": {"goal": 1, "foul": 1},
                "clips": [
                    {"url": "/api/processing/clips/second/goal-01.mp4"},
                    {"url": "/api/processing/clips/second/foul-02.mp4"},
                    {"url": "/api/processing/clips/second/foul-02.mp4"},
                ],
            })

        with patch.object(batches, "combine_highlights") as combine:
            batches._assemble(batch_id)
        combine.assert_called_once_with([
            processing.CLIP_DIR / first["job_id"] / "goal-01.mp4",
            processing.CLIP_DIR / second["job_id"] / "goal-01.mp4",
            processing.CLIP_DIR / second["job_id"] / "foul-02.mp4",
        ], batches._folder(batch_id) / "highlight.mp4")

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

    def test_first_clip_with_both_kits_is_the_only_one_sampled(self):
        self.check_single_confirmation(use_fallback=False)

    def test_second_clip_supplies_missing_kit_before_single_confirmation(self):
        self.check_single_confirmation(use_fallback=True)

    def check_single_confirmation(self, *, use_fallback):
        with patch.object(batches, "load_features", return_value={
            "batch_uploads": True, "batch_confirm_teams_once": True,
        }):
            batch_id, (first, second, _) = self.upload("first.mp4", "second.mp4", "third.mp4")
        state = batches._load(batch_id)
        first_path, second_path = (batches._source(state, clip) for clip in (first, second))

        def sample(color, size):
            return processing.TeamSample(
                color=np.asarray(color), crop=np.zeros((size, size, 3), dtype=np.uint8),
                sharpness=100.0,
            )

        white = [sample([255, 255, 255], 40) for _ in range(24)]
        black = [sample([0, 0, 0], 40) for _ in range(24)]
        second_samples = [sample([255, 255, 255], 80) for _ in range(24)] + black
        samples = [white, second_samples] if use_fallback else [white + black]
        with (
            patch.object(batches, "load_features", return_value={}),
            patch.object(processing, "_sample_team_kits", side_effect=samples) as sample_kits,
            patch.object(processing, "render_team_sample") as render_sample,
            patch.object(processing.cv2, "imwrite", return_value=True),
        ):
            batches._detect(batch_id, first["chunk_id"], first["job_id"])
            expected = [call(str(first_path))]
            if use_fallback:
                expected.append(call(second_path))
            self.assertEqual(sample_kits.call_args_list, expected)
            status = self.client.get(f"/api/batches/{batch_id}").json()
            self.assertEqual(status["active_chunk_id"], first["chunk_id"])
            self.assertTrue(status["confirm_teams_once"])
            self.assertEqual(status["chunks"][0]["status"], "awaiting_team_confirmation")
            self.assertEqual(len(status["chunks"][0]["team_candidates"]), 2)
            self.assertEqual([clip["status"] for clip in status["chunks"][1:]], ["pending", "pending"])
            self.assertIsNone(self.current(batch_id, 1)["job_id"])
            colors = processing._job_snapshot(first["job_id"])["detected_team_colors"]
            white_index = colors.index([255, 255, 255])
            rendered = render_sample.call_args_list
            self.assertIn(id(rendered[white_index * processing.TEAM_SAMPLE_IMAGES_PER_TEAM].args[0]),
                          {id(sample) for sample in white})

            path = f"/api/batches/{batch_id}/chunks/{first['chunk_id']}/teams"
            payload = {"team_1_id": 1, "team_2_id": 2}
            with patch.object(processing, "_confirmed_team_names", return_value=("Chelsea", "Everton")):
                self.assertEqual(self.client.post(path, json=payload).status_code, 202)
            confirmed = processing._job_snapshot(first["job_id"])
            self.complete(first, 1)

            for index in (1, 2):
                clip = self.current(batch_id, index)
                batches._detect(batch_id, clip["chunk_id"], clip["job_id"])
                job = processing._job_snapshot(clip["job_id"])
                for field in ("team_a_name", "team_b_name", "team_a_color", "team_b_color"):
                    self.assertEqual(job[field], confirmed[field])
                self.assertIsNone(job["team_candidates"])
                self.queue.assert_called_with(processing._process_job, clip["job_id"])
                url = f"/api/batches/{batch_id}/chunks/{clip['chunk_id']}/teams"
                self.assertEqual(self.client.post(url, json=payload).status_code, 409)
                self.complete(clip, index + 1)
            self.assertEqual(sample_kits.call_args_list, expected)

    def test_default_batch_resamples_later_kits_and_allows_confirmation(self):
        batch_id, (first, _, _) = self.upload("first.mp4", "second.mp4", "third.mp4")
        self.assertFalse(batches._load(batch_id)["confirm_teams_once"])

        def detect(job_id, *, fallback_video):
            self.assertIsNone(fallback_video)
            processing._set_job(
                job_id, status="awaiting_team_confirmation",
                detected_team_colors=next(colors),
            )

        colors = iter([
            [[0, 0, 0], [255, 255, 255]],
            [[250, 250, 250], [5, 5, 5]],
            [[255, 0, 0], [0, 0, 255]],
        ])
        payload = {"team_1_id": 1, "team_2_id": 2}
        with (
            patch.object(batches, "load_features", return_value={}),
            patch.object(processing, "_detect_team_candidates", side_effect=detect) as sample_kits,
            patch.object(processing, "_confirmed_team_names", return_value=("Chelsea", "Everton")),
        ):
            batches._detect(batch_id, first["chunk_id"], first["job_id"])
            path = f"/api/batches/{batch_id}/chunks/{first['chunk_id']}/teams"
            self.assertEqual(self.client.post(path, json=payload).status_code, 202)
            self.complete(first, 1)

            second = self.current(batch_id, 1)
            batches._detect(batch_id, second["chunk_id"], second["job_id"])
            job = processing._job_snapshot(second["job_id"])
            self.assertEqual((job["team_a_name"], job["team_b_name"]), ("Everton", "Chelsea"))
            self.complete(second, 2)

            third = self.current(batch_id, 2)
            batches._detect(batch_id, third["chunk_id"], third["job_id"])
            self.assertEqual(self.current(batch_id, 2)["status"], "awaiting_team_confirmation")
            path = f"/api/batches/{batch_id}/chunks/{third['chunk_id']}/teams"
            self.assertEqual(self.client.post(path, json=payload).status_code, 202)
            self.assertEqual(sample_kits.call_count, 3)

    def test_summary_grows_with_each_video_and_retains_event_clip_links(self):
        batch_id, chunks = self.upload("first.mp4", "second.mp4", "third.mp4")
        url = f"/api/batches/{batch_id}/summary"
        self.assertEqual(self.client.get(url).status_code, 409)

        def saved(match_id, _db):
            return {
                "match": {"matchId": match_id},
                "teams": [{"teamId": i, "teamName": str(i)} for i in (1, 2)],
                "play": [
                    {"playId": match_id * 10 + 1, "teamId": 1, "score": 1},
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

        goal["actors"] = [
            {**goal["scorer"], "role": "scorer"},
            {"role": "assister", "team_name": "Real Madrid", "jersey_number": 10},
        ]
        foul = {"event": "foul", "frame": 80, "team_name": "Real Madrid"}

        def save(job_id, source, event):
            job = test_persist_match.PersistMatchTests._job()
            job.update(job_id=job_id, video_path=str(source))
            return processing._persist_match(job, [event], fps=25, final_score={1: 5, 2: 0})

        ids = []
        for index, event in enumerate((goal, foul)):
            chunk = self.current(batch_id, index)
            ids.append(save(chunk["job_id"], batches._folder(batch_id) / chunk["source"], event))
            self.complete(chunk, ids[-1])
        single = save("standalone", "standalone.mp4", goal)

        with database.SessionLocal() as db:
            results = processing.get_matches(db=db)
            by_id = {row["matchId"]: row for row in results}
            self.assertEqual(set(by_id), {ids[0], single})
            self.assertEqual(by_id[ids[0]]["batchId"], batch_id)
            self.assertEqual(by_id[ids[0]]["teams"][0]["score"], 1)
            self.assertEqual(by_id[single]["teams"][0]["score"], 1)
            self.assertEqual(processing.get_match_summary(single, db)["play"][0]["score"], 1)
            self.assertNotIn("batchId", by_id[single])
            for match_id in ids:
                summary = processing.get_match_summary(match_id, db)
                self.assertEqual(summary["match"]["matchId"], ids[0])
                self.assertEqual([event["videoIndex"] for event in summary["events"]], [1, 2])
                self.assertEqual([event["eventType"] for event in summary["events"]], ["goal", "foul"])
                self.assertEqual(summary["play"][0]["score"], 1)

            from backend.routers import match_changes
            from backend.models import Match, User
            import bcrypt

            user = User(username="owner", email="owner@example.com",
                        password_hash=bcrypt.hashpw(b"demo", bcrypt.gensalt(4)).decode())
            db.add(user)
            db.flush()
            for part_id in ids:
                db.get(Match, part_id).user_id = user.user_id
            db.commit()
            state = batches._load(batch_id)
            state["status"] = "completed"
            batches._save(state)
            payload = match_changes.ScoreUpdate(teams=[
                {"teamId": team["teamId"], "score": score}
                for team, score in zip(by_id[ids[0]]["teams"], [0, 4])
            ])
            from fastapi import HTTPException
            with self.assertRaises(HTTPException):
                match_changes.delete_match(ids[0], user.user_id + 1, db)
            match_changes.edit_score(ids[1], payload, user.user_id, db)
            changed = processing.get_matches(user.user_id, db)[0]
            self.assertEqual([team["score"] for team in changed["teams"]], [0, 4])
            self.assertEqual([play["score"] for play in batches.merged_summary(state, db)["play"]], [0, 4])
            match_changes.delete_match(ids[0], user.user_id, db)
            self.assertEqual([row["matchId"] for row in processing.get_matches(db=db)], [single])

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
