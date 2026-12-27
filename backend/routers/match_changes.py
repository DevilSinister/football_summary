"""Owner-only changes to completed match results."""
import bcrypt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Event, Match, Occurrence, User
from . import batches
from .. import recaps
from feature_flags import load_features

router = APIRouter(prefix="/api", tags=["matches"])
credentials = HTTPBasic()


class TeamScore(BaseModel):
    teamId: int = Field(strict=True, gt=0)
    score: int = Field(strict=True, ge=0, le=999)


class ScoreUpdate(BaseModel):
    teams: list[TeamScore] = Field(min_length=2, max_length=2)


def owner_id(login: HTTPBasicCredentials = Depends(credentials), db: Session = Depends(get_db)):
    user = db.get(User, int(login.username)) if login.username.isdecimal() and len(login.username) <= 10 else None
    try:
        valid = user and bcrypt.checkpw(login.password.encode(), user.password_hash.encode())
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(401, "Check your account password.")
    return user.user_id


def _parts(db, match_id, owner):
    match = db.get(Match, match_id)
    if not match or match.user_id != owner:
        raise HTTPException(404, "Match not found for this account.")
    link = batches.match_batch(match, {})
    if not link:
        return [match]
    state, _ = link
    if state["status"] not in ("completed", "assembly_failed"):
        raise HTTPException(409, "Wait for all videos to finish.")
    parts = []
    for chunk in state["chunks"]:
        if chunk["excluded"]:
            continue
        part = db.get(Match, chunk["match_id"]) if chunk.get("match_id") else None
        if not part or part.user_id != owner or part.job_id != chunk["job_id"]:
            raise HTTPException(409, "The batch has changed. Refresh match history.")
        parts.append(part)
    if match not in parts:
        raise HTTPException(409, "Refresh match history.")
    return parts


def _card(parts):
    link = batches.match_batch(parts[0], {})
    return f"batch:{link[0]['batch_id']}" if link else f"match:{parts[0].match_id}"


@router.patch("/matches/{match_id}")
def edit_score(match_id: int, change: ScoreUpdate, owner: int = Depends(owner_id),
               db: Session = Depends(get_db)):
    with batches.LOCK:
        parts = _parts(db, match_id, owner)
        recaps.clear(db, _card(parts))
        scores = {item.teamId: item.score for item in change.teams}
        plays = [play for part in parts for play in part.plays if play.team_id is not None]
        if len(scores) != 2 or set(scores) != {play.team_id for play in plays}:
            raise HTTPException(422, "Choose the two teams saved with this match.")
        # Store each combined total once, regardless of clip playback order.
        for play in plays:
            play.manual_score = scores.pop(play.team_id, None)
        db.commit()
    return change


@router.delete("/batches/{batch_id}", status_code=204)
def delete_batch(batch_id: str, owner: int = Depends(owner_id), db: Session = Depends(get_db)):
    with batches.LOCK:
        state = batches._load(batch_id)
        part_id = next((c["match_id"] for c in state["chunks"] if not c["excluded"] and c.get("match_id")), None)
        if not part_id or _card(_parts(db, part_id, owner)) != f"batch:{batch_id}":
            raise HTTPException(404, "Saved batch not found.")
        delete_match(part_id, owner, db)


@router.delete("/matches/{match_id}", status_code=204)
def delete_match(match_id: int, owner: int = Depends(owner_id), db: Session = Depends(get_db)):
    with batches.LOCK:
        parts = _parts(db, match_id, owner)
        if not load_features()["delete_match"]:
            raise HTTPException(403, "Deletion is disabled.")
        recaps.clear(db, _card(parts), deleting=True)
        events = select(Event.event_id).where(Event.match_id.in_([part.match_id for part in parts]))
        db.execute(delete(Occurrence).where(Occurrence.event_id.in_(events)))
        for part in parts:
            db.delete(part)
        db.commit()
