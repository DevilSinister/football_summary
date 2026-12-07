"""Group existing analysis jobs into one durable, ordered highlight batch."""

import json
import logging
import re
from datetime import datetime, timezone
from math import dist
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select

from feature_flags import load_features
from scoreboard import paddle_ocr_fn
from team_assigner.calibration import bgr_to_lab

from ..batch_media import combine_highlights, ordered_chunks, read_clock
from .. import written_summary
from ..database import SessionLocal
from ..models import Match
from ..schemas import TeamConfirmationRequest
from . import processing

router = APIRouter(prefix="/api/batches", tags=["batches"])
ROOT = processing.UPLOAD_DIR / "batches"
MAX_CHUNKS = 20
FORMATS = {".mp4", ".mov", ".avi", ".mkv"}
LOCK = RLock()
log = logging.getLogger(__name__)
JOB_FIELDS = ("status", "stage", "progress_percent", "team_candidates", "error", "detections")


def _folder(batch_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", batch_id):
        raise HTTPException(404, "Batch not found.")
    return ROOT / batch_id


def _load(batch_id: str) -> dict:
    path = _folder(batch_id) / "state.json"
    if not path.is_file():
        raise HTTPException(404, "Batch not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def match_batch(match: Match, manifests: dict) -> tuple[dict, int] | None:
    """Find the manifest that owns a saved video, including earlier batches."""
    source = Path((match.source_video or "").replace("\\", "/"))
    batch_id = source.parent.name
    if source.parent.parent.name != "batches" or not re.fullmatch(r"[a-f0-9]{32}", batch_id):
        return None
    if batch_id not in manifests:
        try:
            with LOCK:
                manifests[batch_id] = _load(batch_id)
        except HTTPException as error:
            if error.status_code != 404:
                raise
            manifests[batch_id] = None
    state = manifests[batch_id]
    if state:
        for chunk in state["chunks"]:
            if not chunk["excluded"] and chunk["job_id"] == match.job_id and chunk["source"] == source.name:
                return state, chunk["index"]
    return None


def _save(state: dict) -> None:
    folder = _folder(state["batch_id"])
    temporary = folder / "state.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    temporary.replace(folder / "state.json")


def _chunk(state: dict, chunk_id: str) -> dict:
    for row in state["chunks"]:
        if row["chunk_id"] == chunk_id:
            return row
    raise HTTPException(404, "Chunk not found.")


def _source(state: dict, chunk: dict) -> Path:
    return _folder(state["batch_id"]) / chunk["source"]


def _remove_source(state: dict, chunk: dict) -> None:
    try:
        _source(state, chunk).unlink(missing_ok=True)
    except OSError:
        log.exception("Could not remove batch source %s", chunk["chunk_id"])


def _schedule_reel(state: dict) -> None:
    included = ordered_chunks(state["chunks"])
    if state["status"] != "processing" or not included:
        return
    if any(chunk["status"] != "completed" for chunk in included):
        return
    state.update(status="assembling", error=None)
    _save(state)
    processing.job_queue.submit(_assemble, state["batch_id"])


def _advance(state: dict) -> None:
    """Start only the first unfinished video. A failed video pauses the queue."""
    if "active_chunk_id" in state and state["status"] == "processing":
        if state["active_chunk_id"] is not None:
            return
        for chunk in state["chunks"]:
            if chunk["excluded"] or chunk["status"] == "completed":
                continue
            if chunk["status"] == "pending":
                _create_chunk_job(state, chunk)
                state["active_chunk_id"] = chunk["chunk_id"]
                _save(state)
                processing.job_queue.submit(
                    _detect, state["batch_id"], chunk["chunk_id"], chunk["job_id"],
                )
            return
    _schedule_reel(state)


def _match_kits(reference: dict, colors: list) -> tuple[str, str] | None:
    names = reference["names"]
    original = [bgr_to_lab(rgb[::-1]) for rgb in reference["colors"]]
    current = [bgr_to_lab(rgb[::-1]) for rgb in colors]
    direct = [dist(current[i], original[i]) for i in range(2)]
    swapped = [dist(current[i], original[1 - i]) for i in range(2)]
    # Both kits must be close to the reference and the pairing unambiguous.
    if max(direct) <= 18 and sum(swapped) - sum(direct) >= 12:
        return names[0], names[1]
    if max(swapped) <= 18 and sum(direct) - sum(swapped) >= 12:
        return names[1], names[0]
    return None


def _record_job(batch_id: str, chunk_id: str, job: dict) -> None:
    with LOCK:
        state = _load(batch_id)
        chunk = _chunk(state, chunk_id)
        if chunk["job_id"] != job["job_id"] or chunk["excluded"]:
            return
        if job["status"] == chunk["status"]:
            return
        chunk.update({key: job.get(key) for key in JOB_FIELDS})
        if job["status"] == "completed":
            result = job["result"]
            chunk.update(
                match_id=result["match_id"],
                score_sheet=result["score_sheet"],
                event_counts=result["event_counts"],
                highlight_files=_highlight_files(
                    [clip["url"] for clip in result["clips"]],
                ),
                team_candidates=None,
            )
            if job.get("collect_player_reference"):
                state.setdefault("player_reference", job.get("collected_player_reference", {}))
        if job["status"] in ("completed", "failed") and state.get("active_chunk_id") == chunk_id:
            state["active_chunk_id"] = None
        _save(state)
        if job["status"] == "completed":
            _remove_source(state, chunk)
            _advance(state)
        if (
            not state.get("confirm_teams_once")
            and job["status"] == "awaiting_team_confirmation"
            and state.get("kit_reference")
        ):
            names = _match_kits(state["kit_reference"], job["detected_team_colors"])
            if names:
                processing._queue_analysis(job["job_id"], names, batch=True)


def _create_chunk_job(state: dict, chunk: dict) -> None:
    batch_id, chunk_id = state["batch_id"], chunk["chunk_id"]

    def observe(job: dict) -> None:
        _record_job(batch_id, chunk_id, job)

    chunk.update(
        job_id=processing._create_job(
            _source(state, chunk), state["user_id"], observer=observe,
            collect_player_reference=not any(row["status"] == "completed" for row in state["chunks"]),
            player_reference=state.get("player_reference"),
        ),
        status="queued", stage="In queue", progress_percent=0,
        error=None, team_candidates=None, clock=None,
    )


def _detect(batch_id: str, chunk_id: str, job_id: str) -> None:
    with LOCK:
        state = _load(batch_id)
        chunk = _chunk(state, chunk_id)
        path = _source(state, chunk)
        confirm_teams_once = state.get("confirm_teams_once", False)
        reference = state.get("kit_reference") if confirm_teams_once else None
        fallback_video = None
        if confirm_teams_once and reference is None:
            fallback = next((
                row for row in state["chunks"]
                if row["index"] > chunk["index"] and not row["excluded"]
            ), None)
            if fallback is not None:
                fallback_video = _source(state, fallback)
    read_scoreboard = load_features().get("read_scoreboard")
    processing._set_job(
        job_id, status="preparing",
        stage="Reading match clock" if read_scoreboard else "Preparing video",
        progress_percent=10,
    )
    clock = None
    if read_scoreboard:
        try:
            engine = processing.model_cache.paddle_ocr()
            if engine is not None:
                clock = read_clock(path, paddle_ocr_fn(engine))
        except Exception:
            log.warning("Broadcast clock unavailable for chunk %s", chunk_id, exc_info=True)
    if clock:
        with LOCK:
            state = _load(batch_id)
            _chunk(state, chunk_id)["clock"] = clock
            _save(state)
    if reference:
        processing._queue_analysis(job_id, reference["names"], batch=True, kit_colors=reference["colors"])
    else:
        processing._detect_team_candidates(job_id, fallback_video=fallback_video)


def _highlight_files(event_urls: list[str | None]) -> list[str]:
    # Merged events can share a clip. Deduplicate within this clip's job only.
    names = (url.rsplit("/", 1)[-1] for url in event_urls if url)
    return list(dict.fromkeys(name for name in names if processing._SAFE_CLIP_NAME.fullmatch(name)))


def _assemble(batch_id: str) -> None:
    try:
        with LOCK:
            state = _load(batch_id)
            chunks = ordered_chunks(state["chunks"])
        paths = [
            processing.CLIP_DIR / chunk["job_id"] / name
            for chunk in chunks for name in chunk["highlight_files"]
        ]
        if paths:
            combine_highlights(paths, _folder(batch_id) / "highlight.mp4")
        with LOCK:
            state = _load(batch_id)
            state.update(
                status="completed",
                order=[chunk["chunk_id"] for chunk in chunks],
                reel_url=f"/api/batches/{batch_id}/highlight" if paths else None,
            )
            _save(state)
    except Exception:
        log.exception("Batch %s highlight assembly failed", batch_id)
        with LOCK:
            state = _load(batch_id)
            state.update(
                status="assembly_failed",
                error="Could not build Complete Highlights. Check that FFmpeg and the clip files are available.",
            )
            _save(state)


@router.post("", status_code=202)
async def submit_batch(videos: list[UploadFile] = File(...), user_id: int | None = Form(None)):
    features = load_features()
    if not features.get("batch_uploads"):
        raise HTTPException(409, "Multiple-video analysis is disabled.")
    if not 2 <= len(videos) <= MAX_CHUNKS:
        raise HTTPException(422, f"Choose between 2 and {MAX_CHUNKS} videos from the same match.")
    formats = [Path(video.filename or "").suffix.lower() for video in videos]
    if any(suffix not in FORMATS for suffix in formats):
        raise HTTPException(415, "Choose MP4, MOV, AVI, or MKV videos.")

    batch_id = uuid4().hex
    folder = _folder(batch_id)
    folder.mkdir(parents=True)
    written = []
    state = {
        "batch_id": batch_id, "user_id": user_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "processing", "chunks": [], "teams": None,
        "confirm_teams_once": features.get("batch_confirm_teams_once", False),
        "order": [], "reel_url": None, "error": None, "active_chunk_id": None,
    }
    try:
        for index, (video, suffix) in enumerate(zip(videos, formats)):
            chunk_id = uuid4().hex
            source = folder / f"{chunk_id}{suffix}"
            written.append(source)
            size = 0
            with source.open("wb") as output:
                while data := await video.read(1024 * 1024):
                    size += len(data)
                    if size > processing.MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"Video {index + 1} exceeds the 2 GB limit.")
                    output.write(data)
            if not size:
                raise HTTPException(422, f"Video {index + 1} is empty.")
            state["chunks"].append({
                "chunk_id": chunk_id, "index": index, "source": source.name,
                "name": Path(video.filename.replace("\\", "/")).name,
                "excluded": False, "match_id": None, "score_sheet": [],
                "event_counts": {}, "highlight_files": [], "status": "pending",
                "job_id": None, "stage": "In queue", "progress_percent": 0,
                "clock": None, "error": None, "team_candidates": None,
            })
        _save(state)
    except BaseException:
        for source in written:
            source.unlink(missing_ok=True)
        (folder / "state.tmp").unlink(missing_ok=True)
        folder.rmdir()
        raise
    finally:
        for video in videos:
            await video.close()

    with LOCK:
        _advance(state)
    return {"batch_id": batch_id, "status": state["status"]}


@router.get("/{batch_id}")
def batch_status(batch_id: str):
    with LOCK:
        state = _load(batch_id)
        # If a worker could not checkpoint a terminal update, try again before
        # reporting completion with a missing saved match or reel.
        for chunk in state["chunks"]:
            live = processing._job_snapshot(chunk["job_id"])
            if (
                live and not chunk["excluded"]
                and live["status"] in ("completed", "failed")
                and live["status"] != chunk["status"]
            ):
                _record_job(batch_id, chunk["chunk_id"], live)
        state = _load(batch_id)
        fields = (
            "chunk_id", "index", "name", "status", "stage", "progress_percent",
            "clock", "error", "excluded", "team_candidates", "match_id",
            "score_sheet", "event_counts",
        )
        chunks = []
        for chunk in state["chunks"]:
            row = {key: chunk[key] for key in fields}
            live = processing._job_snapshot(chunk["job_id"])
            if (
                live and live["status"] not in ("completed", "failed")
                and row["status"] not in ("completed", "failed") and not row["excluded"]
            ):
                row.update({key: live.get(key) for key in JOB_FIELDS})
            chunks.append(row)
        return {
            **{key: state[key] for key in ("batch_id", "status", "error", "reel_url", "order")},
            "active_chunk_id": state.get("active_chunk_id"),
            "confirm_teams_once": state.get("confirm_teams_once", False),
            "team_names": (state.get("kit_reference") or {}).get("names") or state["teams"],
            "chunks": chunks,
        }


def merged_summary(state: dict, db) -> dict:
    chunks = [
        chunk for chunk in ordered_chunks(state["chunks"])
        if chunk["status"] == "completed" and chunk["match_id"] is not None
    ]
    if not chunks:
        raise HTTPException(409, "The first video is still being analyzed.")
    teams, plays, players = {}, {}, {}
    events, occurrences = [], []
    best_scores, goal_counts = {}, {}
    match = None
    team_order = []
    first_index = min(chunk["index"] for chunk in chunks)
    for chunk in chunks:
        summary = processing.get_saved_match_summary(chunk["match_id"], db)
        if chunk["index"] == first_index:
            match = summary["match"]
            team_order = [
                play["teamId"] for play in sorted(summary["play"], key=lambda row: row["playId"])
                if play["teamId"] is not None
            ]
        teams.update({team["teamId"]: team for team in summary["teams"]})
        players.update({player["playerId"]: player for player in summary["players"]})
        plays_by_id = {play["playId"]: play for play in summary["play"]}
        for play in summary["play"]:
            team_id = play["teamId"]
            plays.setdefault(team_id, play)
            best_scores[team_id] = max(best_scores.get(team_id, 0), play["score"] or 0)
        primary_actor = {}
        for row in summary["occurBy"]:
            primary_actor.setdefault(row["eventId"], row)
            play = plays_by_id.get(row["playId"])
            occurrences.append({
                **row, "playId": plays[play["teamId"]]["playId"] if play else None,
            })
        for event in sorted(summary["events"], key=lambda row: row["timeSec"] or 0):
            events.append({**event, "videoIndex": chunk["index"] + 1})
            actor = primary_actor.get(event["eventId"], {})
            play = plays_by_id.get(actor.get("playId"))
            if event["eventType"] == "goal" and play:
                team_id = play["teamId"]
                goal_counts[team_id] = goal_counts.get(team_id, 0) + 1

    for team_id, play in plays.items():
        # Saved scores can already be cumulative broadcast scores.
        play["score"] = max(best_scores[team_id], goal_counts.get(team_id, 0))
    return {
        "match": match,
        "batchId": state["batch_id"],
        "reelUrl": state["reel_url"],
        "teams": [teams[team_id] for team_id in dict.fromkeys([*team_order, *teams]) if team_id in teams],
        "play": list(plays.values()),
        "events": events,
        "occurBy": occurrences,
        "players": list(players.values()),
    }


@router.get("/{batch_id}/summary")
def batch_summary(batch_id: str):
    with LOCK:
        state = _load(batch_id)
    with SessionLocal() as db:
        return merged_summary(state, db)


@router.post("/{batch_id}/written-summary")
def write_batch_summary(batch_id: str):
    features = load_features()
    if not features["written_summary"]:
        raise HTTPException(409, "Written summaries are disabled on the server.")
    model, recap = written_summary.generate(batch_summary(batch_id), features)
    return {"model": model, "summary": recap}


@router.post("/{batch_id}/chunks/{chunk_id}/teams", status_code=202)
def confirm_chunk(batch_id: str, chunk_id: str, payload: TeamConfirmationRequest):
    with LOCK:
        state = _load(batch_id)
        chunk = _chunk(state, chunk_id)
        if (
            (state.get("confirm_teams_once") and state.get("kit_reference"))
            or chunk["excluded"]
            or chunk["status"] != "awaiting_team_confirmation"
        ):
            raise HTTPException(409, "This chunk is no longer awaiting team confirmation.")
        names = processing._confirmed_team_names(payload)
        teams = sorted(name.casefold() for name in names)
        if len(set(teams)) != 2:
            raise HTTPException(422, "Choose a different team for each kit.")
        if state["teams"] and teams != state["teams"]:
            raise HTTPException(422, "Choose the same two teams for every chunk. Kit order may differ.")
        job = processing._job_snapshot(chunk["job_id"])
        colors = job.get("detected_team_colors") if job else None
        if not colors or len(colors) != 2:
            raise HTTPException(409, "Detected team colors are unavailable.")
        state["teams"] = teams
        if "active_chunk_id" in state:
            state.setdefault("kit_reference", {"names": names, "colors": colors})
        _save(state)
        return processing._queue_analysis(chunk["job_id"], names, batch=True)


def _recover_match(chunk: dict) -> bool:
    with SessionLocal() as db:
        match = db.scalar(select(Match).where(Match.job_id == chunk["job_id"]))
        if match is None:
            return False
        summary = processing.get_saved_match_summary(match.match_id, db)
    plays = {play["teamId"]: play["score"] for play in summary["play"]}
    counts: dict[str, int] = {}
    for event in summary["events"]:
        kind = event["eventType"]
        counts[kind] = counts.get(kind, 0) + 1
    chunk.update(
        status="completed", stage="Analysis complete", progress_percent=100,
        error=None, team_candidates=None, match_id=match.match_id, event_counts=counts,
        score_sheet=[
            {"team_name": team["teamName"], "score": plays.get(team["teamId"], 0)}
            for team in summary["teams"]
        ],
        highlight_files=_highlight_files(
            [event["clipFileLocation"] for event in sorted(
                summary["events"], key=lambda event: event["timeSec"] or 0,
            )],
        ),
    )
    return True


@router.post("/{batch_id}/chunks/{chunk_id}/retry", status_code=202)
def retry_chunk(batch_id: str, chunk_id: str):
    with LOCK:
        state = _load(batch_id)
        chunk = _chunk(state, chunk_id)
        if chunk["status"] != "failed" or chunk["excluded"]:
            raise HTTPException(409, "Only a failed included chunk can be retried.")
        if _recover_match(chunk):
            _save(state)
            _remove_source(state, chunk)
            _advance(state)
            return {"status": chunk["status"]}
        if not _source(state, chunk).is_file():
            raise HTTPException(409, "The source video is missing. Select it in a new batch.")
        sequential = "active_chunk_id" in state
        if sequential:
            chunk.update(status="pending", error=None)
        else:
            _create_chunk_job(state, chunk)
        _save(state)
        if sequential:
            _advance(state)
        else:
            processing.job_queue.submit(_detect, batch_id, chunk_id, chunk["job_id"])
        return {"status": chunk["status"]}


@router.post("/{batch_id}/chunks/{chunk_id}/exclude")
def exclude_chunk(batch_id: str, chunk_id: str):
    with LOCK:
        state = _load(batch_id)
        chunk = _chunk(state, chunk_id)
        if chunk["status"] != "failed" or chunk["excluded"]:
            raise HTTPException(409, "Only a failed included chunk can be excluded.")
        if len(ordered_chunks(state["chunks"])) <= 1:
            raise HTTPException(409, "Keep at least one chunk in the batch.")
        chunk.update(excluded=True, stage="Excluded")
        _save(state)
        _remove_source(state, chunk)
        _advance(state)
        return {"status": "excluded"}


@router.post("/{batch_id}/retry-highlight", status_code=202)
def retry_highlight(batch_id: str):
    with LOCK:
        state = _load(batch_id)
        if state["status"] != "assembly_failed":
            raise HTTPException(409, "The combined highlight has no failed attempt to retry.")
        state["status"] = "processing"
        _schedule_reel(state)
        return {"status": state["status"]}


@router.get("/{batch_id}/highlight")
def highlight(batch_id: str):
    with LOCK:
        state = _load(batch_id)
        path = _folder(batch_id) / "highlight.mp4"
        if state["status"] != "completed" or not state["reel_url"] or not path.is_file():
            raise HTTPException(404, "Combined highlight is unavailable.")
    return FileResponse(path, media_type="video/mp4")


def restore_batches() -> None:
    with LOCK:
        for manifest in ROOT.glob("*/state.json"):
            try:
                state = _load(manifest.parent.name)
                for chunk in state["chunks"]:
                    if chunk["status"] not in ("pending", "completed", "failed") and not chunk["excluded"]:
                        if not _recover_match(chunk):
                            chunk.update(
                                status="failed", stage="Interrupted",
                                error="The server restarted. Retry this chunk to continue.",
                            )
                if "active_chunk_id" in state:
                    state["active_chunk_id"] = None
                if state["status"] == "assembling":
                    state.update(
                        status="assembly_failed",
                        error="The server restarted while building Complete Highlights. Retry to continue.",
                    )
                _save(state)
                for chunk in state["chunks"]:
                    if chunk["excluded"] or chunk["status"] == "completed":
                        _remove_source(state, chunk)
                _advance(state)
            except Exception:
                log.exception("Could not restore batch %s", manifest.parent.name)
