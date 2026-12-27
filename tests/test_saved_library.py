"""Exercise the Flutter library routes with isolated SQLite and a stub recap writer."""
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import test_persist_match
from backend.database import get_db
from backend.models import Base, Match, Play, Team, Player, Event, Occurrence
from backend.routers import users, library, processing, match_changes
from backend import written_summary


class LibraryTests(TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine)
        self.enterContext(patch.object(processing, "SessionLocal", factory))

        def database():
            with factory() as db:
                yield db

        app = FastAPI()
        app.dependency_overrides[get_db] = database
        for routes in (users, library, processing, match_changes):
            app.include_router(routes.router)
        self.client = self.enterContext(TestClient(app))
        login = {"email": "test@example.com", "password": "example-password"}
        registered = self.client.post("/api/users/register", json={**login, "username": "demo"})
        self.assertEqual(registered.status_code, 201, registered.text)
        token = self.client.post("/api/users/login", json=login).json()["token"]
        self.headers = {"Authorization": "Bearer " + token}
        with factory() as db:
            team = Team(team_name="City")
            db.add_all([team, Team(team_name="Rovers")])
            db.flush()
            db.add(Player(team_id=team.team_id, jersey_no=7, name="Alex"))
            match = Match(user_id=1, plays=[Play(team_id=1, score=1), Play(team_id=2, score=0)])
            db.add(match)
            db.flush()
            goal = Event(event_type="goal", match_id=match.match_id)
            db.add(goal)
            db.flush()
            db.add(Occurrence(event_id=goal.event_id, play_id=match.plays[0].play_id,
                              detected_team_name="City", role="scorer"))
            db.commit()

    def test_session_favorites_and_recap(self):
        c = self.client
        self.assertEqual(c.get("/api/users/session", headers=self.headers).json()["userId"], 1)
        self.assertEqual(c.get("/api/players/roster").json()[0]["name"], "Alex")
        self.assertEqual(c.get("/api/matches?guest=true").json(), [])
        self.assertEqual(c.get("/api/matches?user_id=1").json()[0]["eventCount"], 1)
        path = "/api/favorites/match:1"
        self.assertEqual(c.put(path).status_code, 401)
        for _ in range(2):
            self.assertEqual(c.put(path, headers=self.headers).json(), ["match:1"])
        self.assertEqual(c.delete(path, headers=self.headers).json(), [])
        c.put(path, headers=self.headers)
        recap = "/api/matches/1/written-summary"
        with patch.object(written_summary, "generate", return_value=("test", "City scored.")) as writer:
            self.assertEqual(c.post(recap + "?team=City").status_code, 200)
            self.assertEqual(c.get(recap + "?team=City").json()["summary"], "City scored.")
            self.assertIsNone(c.get(recap).json()["summary"])
            self.assertEqual(c.post(recap + "?team=Other").status_code, 422)
            writer.assert_called_once()
        self.assertEqual(c.delete("/api/matches/1", auth=("1","example-password")).status_code, 204)
        self.assertEqual(c.get("/api/favorites", headers=self.headers).json(), [])
        self.assertEqual(c.post("/api/users/logout", headers=self.headers).status_code, 204)
        self.assertEqual(c.get("/api/users/session", headers=self.headers).status_code, 401)
