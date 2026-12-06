"""Cover recap facts, service errors and the saved-match endpoint."""

import json
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

import test_persist_match  # noqa: F401
from backend import written_summary
from backend.routers import processing

GOALS = {"detect_goals": True, "goal_scorer_name": True, "assister_name": True}


def saved_match():
    return {
        "teams": [{"teamId": 1, "teamName": "Chelsea"}],
        "play": [{"playId": 1, "teamId": 1, "score": 5}],
        "events": [
            {"eventId": 1, "eventType": "goal", "timeSec": 19.2, "description": "unused"},
            {"eventId": 2, "eventType": "yellow_card", "timeSec": 4},
        ],
        "occurBy": [
            {"eventId": 1, "playId": 1, "teamName": None,
             "role": "assister", "detectedPlayerName": "Pedro Neto"},
            {"eventId": 1, "playId": 1, "teamName": None,
             "role": "scorer", "detectedPlayerName": "Cole Palmer"},
        ],
    }


def model_reply(lead, event_ids, **extra):
    request = httpx.Request("POST", written_summary.CHAT_URL)
    return httpx.Response(200, request=request, json={
        "message": {"content": json.dumps({"lead": lead, "event_ids": event_ids, **extra})},
    })


class WrittenSummaryTests(unittest.TestCase):
    def test_facts_use_confirmed_roles_and_enabled_saved_events(self):
        facts = written_summary.clip_facts(saved_match(), GOALS)
        self.assertEqual(facts, {
            "teams": ["Chelsea"],
            "recorded_event_counts": {"goal": 1},
            "selected_events": [{
                "type": "goal", "clip_time_seconds": 19, "team": "Chelsea",
                "players": {"assister": "Pedro Neto", "scorer": "Cole Palmer"},
            }],
        })

    def test_empty_clip_needs_no_model(self):
        with patch.object(written_summary.httpx, "post") as post:
            model, text = written_summary.generate(saved_match(), {"detect_goals": False})
        self.assertIsNone(model)
        self.assertIn("no match events", text)
        post.assert_not_called()

    def test_rejects_unrecorded_events_and_ignores_model_prose(self):
        with patch.object(written_summary.httpx, "post", return_value=model_reply("action", [5])):
            with self.assertRaises(written_summary.HTTPException) as raised:
                written_summary.generate(saved_match(), GOALS)
        self.assertEqual(raised.exception.status_code, 502)
        with patch.object(
            written_summary.httpx, "post",
            return_value=model_reply("player", [1], invented="The crowd went wild."),
        ):
            _, recap = written_summary.generate(saved_match(), GOALS)
        self.assertIn("Cole Palmer", recap)
        self.assertNotIn("crowd", recap)

    def test_builds_different_leads_and_connects_the_saved_incidents(self):
        match = saved_match()
        match["teams"].append({"teamId": 2, "teamName": "Everton"})
        match["play"].append({"playId": 2, "teamId": 2, "score": 2})
        for event in match["events"]:
            event["videoIndex"] = event["eventId"]
        match["occurBy"].append({
            "eventId": 2, "playId": 2, "teamName": None,
            "role": "player", "detectedPlayerName": "Jordan Pickford",
        })
        with patch.object(
            written_summary.httpx, "post",
            side_effect=[model_reply("score", [1, 2]), model_reply("player", [2, 1])],
        ) as post:
            _, score_first = written_summary.generate(match, {**GOALS, "detect_cards": True})
            _, player_first = written_summary.generate(match, {**GOALS, "detect_cards": True})
        self.assertTrue(score_first.startswith("The score stood at Chelsea 5–2 Everton"))
        self.assertTrue(player_first.startswith("Cole Palmer"))
        self.assertIn("Pedro Neto supplying the assist", score_first)
        self.assertIn("\n\nJordan Pickford was shown a yellow card.", score_first)
        for recap in (score_first, player_first):
            self.assertNotRegex(recap.lower(), r"\b(video|footage|captured|detected|picked up|recorded)\b")
        payload = post.call_args.kwargs["json"]
        facts = json.loads(payload["messages"][1]["content"])
        self.assertEqual(facts["recorded_score"], {"Chelsea": 5, "Everton": 2})
        self.assertEqual([(event["id"], event["type"]) for event in facts["selected_events"]],
                         [(1, "goal"), (2, "yellow_card")])
        self.assertNotIn("sentence_options_by_event", facts)

    def test_summary_endpoint_uses_saved_facts_and_handles_retry(self):
        app = FastAPI()
        app.include_router(processing.router)
        request = httpx.Request("POST", written_summary.CHAT_URL)
        reply = model_reply("player", [1])
        with TestClient(app) as client, patch.object(
            processing, "get_match_summary", return_value=saved_match(),
        ) as get_match, patch.object(
            processing, "load_features", return_value={**GOALS, "written_summary": True},
        ), patch.object(
            written_summary.httpx, "post",
            side_effect=[httpx.ConnectError("offline", request=request), reply],
        ) as post:
            first = client.post("/api/matches/42/written-summary")
            second = client.post("/api/matches/42/written-summary")
        self.assertEqual(first.status_code, 503)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(second.json()["match_id"], 42)
        self.assertIn("Cole Palmer", second.json()["summary"])
        self.assertEqual(get_match.call_args.args[0], 42)
        self.assertEqual(post.call_args.args[0], written_summary.CHAT_URL)
        messages = post.call_args_list[1].kwargs["json"]["messages"]
        self.assertIn("Cole Palmer", messages[1]["content"])
        self.assertNotIn("unused", messages[1]["content"])

    def test_endpoint_applies_current_name_and_event_flags_to_the_same_saved_match(self):
        match = saved_match()
        match["events"].append({"eventId": 3, "eventType": "save", "timeSec": 30})
        match["occurBy"].append({
            "eventId": 3, "playId": 1, "teamName": None,
            "role": "goalkeeper", "detectedPlayerName": "Robert Sanchez",
        })
        app = FastAPI()
        app.include_router(processing.router)
        first_reply = model_reply("action", [1])
        second_reply = model_reply("action", [1, 2])
        flags = {**GOALS, "written_summary": True, "assister_name": False, "goal_scorer_name": False}
        with (
            TestClient(app) as client,
            patch.object(processing, "get_match_summary", return_value=match),
            patch.object(processing, "load_features", return_value=flags),
            patch.object(written_summary.httpx, "post", side_effect=[first_reply, second_reply]) as post,
        ):
            first = client.post("/api/matches/42/written-summary")
            first_prompt = post.call_args_list[0].kwargs["json"]["messages"][1]["content"]
            flags["detect_saves"] = True
            second = client.post("/api/matches/42/written-summary")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        for name in ("Pedro Neto", "Cole Palmer", "Robert Sanchez"):
            self.assertNotIn(name, first_prompt)
        self.assertEqual(first.json()["summary"], "Chelsea found the net.")
        second_prompt = post.call_args_list[1].kwargs["json"]["messages"][1]["content"]
        self.assertIn("Robert Sanchez", second_prompt)
        self.assertIn("Robert Sanchez made a save", second.json()["summary"])
