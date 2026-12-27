"""Keep one recap per match and selected team, invalidated when the facts change."""
import json
from hashlib import sha256
from fastapi import HTTPException
from sqlalchemy import delete
from . import written_summary
from .models import Bookmark, SavedRecap


def clear(db, card, deleting=False):
    db.execute(delete(SavedRecap).where(SavedRecap.card == card))
    if deleting:
        db.execute(delete(Bookmark).where(Bookmark.card == card))


def paragraph(db, summary, flags, team, generate):
    if not flags["written_summary"]:
        raise HTTPException(409, "Written summaries are disabled on the server.")
    team = team.strip()
    if team:
        names = {row["teamId"]: row["teamName"] for row in summary["teams"]}
        if team not in names.values():
            raise HTTPException(422, "Select a team from this match.")
        plays = {row["playId"]: names.get(row["teamId"]) for row in summary["play"]}
        owners = {}
        for actor in summary["occurBy"]:
            owners.setdefault(actor["eventId"], plays.get(actor["playId"]) or actor.get("teamName"))
        summary = {**summary, "events": [event for event in summary["events"]
                   if (owners.get(event["eventId"]) or event.get("teamName")) == team]}
    if not flags.get("save_written_summary"):
        if not generate:
            return {"summary": None}
        model, text = written_summary.generate(summary, flags)
        return {"model": model, "summary": text}
    card = ("batch:" + summary["batchId"] if summary.get("batchId")
            else f"match:{summary['match']['matchId']}")
    facts = written_summary.clip_facts(summary, flags)
    fingerprint = sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()
    if not generate:
        saved = db.get(SavedRecap, (card, team))
        return {"summary": saved.paragraph if saved and saved.fingerprint == fingerprint else None}
    db.rollback()
    model, text = written_summary.generate(summary, flags)
    from .routers.batches import LOCK
    with LOCK:
        db.merge(SavedRecap(card=card, team=team, fingerprint=fingerprint, paragraph=text))
        db.commit()
    return {"model": model, "summary": text}
