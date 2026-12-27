"""Saved match library and player reference data."""
from hashlib import sha256

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from feature_flags import load_features
from ..database import get_db
from ..models import Bookmark, Player, Team
from . import batches, processing, users, players

router = APIRouter(prefix="/api")


def bookmark_owner(session=Depends(users.current_session), guest: str | None = Header(None, alias="X-Guest-Key")):
    flags = load_features()
    if not flags["favorite_matches"]:
        raise HTTPException(403, "Favorites are disabled.")
    if session and flags["favorite_matches_backend"]:
        return f"user:{session.user_id}"
    if guest and not flags["authentication"] and flags["guest_favorites_backend"]:
        return "guest:" + sha256(guest.encode()).hexdigest()
    raise HTTPException(401, "Please sign in again to sync favorites.")


@router.get("/favorites")
def favorites(owner: str = Depends(bookmark_owner), db: Session = Depends(get_db)):
    return list(db.scalars(select(Bookmark.card).where(Bookmark.owner == owner)))


@router.put("/favorites/{card}")
def bookmark(card: str, owner: str = Depends(bookmark_owner), db: Session = Depends(get_db)):
    with batches.LOCK:
        user_id = int(owner.split(":")[1]) if owner.startswith("user:") else None
        matches = processing.get_matches(user_id=user_id, db=db, guest=user_id is None)
        keys = {f"batch:{m['batchId']}" if m.get("batchId") else f"match:{m['matchId']}" for m in matches}
        if card not in keys:
            raise HTTPException(404, "Match no longer available.")
        if not db.get(Bookmark, (owner, card)):
            db.add(Bookmark(owner=owner, card=card))
            db.commit()
        return favorites(owner, db)


@router.delete("/favorites/{card}")
def remove_bookmark(card: str, owner: str = Depends(bookmark_owner), db: Session = Depends(get_db)):
    with batches.LOCK:
        row = db.get(Bookmark, (owner, card))
        if row:
            db.delete(row)
            db.commit()
        return favorites(owner, db)


@router.get("/players/roster")
@router.get("/players/roster-teams")
def roster(db: Session = Depends(get_db)):
    rows = db.execute(select(Player, Team).join(Team, Player.team_id == Team.team_id)
                      .where(Player.name.is_not(None)).order_by(Player.name))
    return [{"playerId": player.player_id, "name": player.name, "jerseyNo": player.jersey_no,
             "teamId": team.team_id, "team": team.team_name} for player, team in rows if player.name]


@router.get("/players/{player_id}/reference-images/{image_id}")
def reference_photo(player_id: int, image_id: str, db: Session = Depends(get_db)):
    player = players._player(db, player_id)
    gallery = players.PlayerGallery()
    for path in gallery.list_images(player.team.team_name, player.jersey_no):
        if players.Path(path).stem == image_id:
            return FileResponse(path, media_type="image/jpeg")
    raise HTTPException(404, "Photo not found.")
