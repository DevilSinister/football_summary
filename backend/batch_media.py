"""Read broadcast clocks and join highlights from different source formats."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from highlights.encoder import concat_clips, ffmpeg_binary, probe

_CLOCK = re.compile(r"(?<![\d:])(\d{1,3})(?:\s*\+\s*(\d{1,2}))?\s*:\s*([0-5]\d)(?![\d:])")


def parse_clock(text):
    match = _CLOCK.search(text)
    if match is None:
        return None
    minute, added, second = match.groups()
    minute = int(minute)
    if minute > 130 or (added is not None and minute not in (45, 90, 105, 120)):
        return None
    period = 1 + sum(minute > boundary for boundary in (45, 90, 105))
    return period, (minute + int(added or 0)) * 60 + int(second), match.group()


def read_clock(path, ocr):
    """Confirm a clock with two advancing readings from the same screen area."""
    capture = cv2.VideoCapture(str(path))
    readings = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        for offset in (0, 1, 2, 4, 8, 12, 20, 30):
            if offset >= duration:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(offset * fps))
            ok, frame = capture.read()
            if not ok:
                continue
            region = frame[: max(1, frame.shape[0] // 4)]
            if region.shape[1] < 1280:
                scale = 1280 / region.shape[1]
                region = cv2.resize(region, None, fx=scale, fy=scale)
            height, width = region.shape[:2]
            for text, confidence, box in ocr(region):
                clock = parse_clock(text) if confidence >= 0.75 else None
                if clock is None:
                    continue
                period, seconds, label = clock
                x, y = box[0] / width, box[1] / height
                for previous in readings:
                    p_period, p_seconds, p_label, p_offset, px, py = previous
                    if (
                        period == p_period
                        and offset > p_offset
                        and seconds > p_seconds
                        and abs((seconds - p_seconds) - (offset - p_offset)) <= 2
                        and abs(x - px) < 0.08
                        and abs(y - py) < 0.05
                    ):
                        return {
                            "period": period,
                            "seconds": max(0, p_seconds - p_offset),
                            "label": p_label,
                        }
                readings.append((period, seconds, label, offset, x, y))
    finally:
        capture.release()
    return None


def ordered_chunks(chunks):
    def order(chunk):
        clock = chunk["clock"]
        if clock:
            return (0, clock["period"], clock["seconds"], chunk["index"])
        return (1, 0, 0, chunk["index"])

    return sorted((chunk for chunk in chunks if not chunk["excluded"]), key=order)


def combine_highlights(paths: list[Path], destination: Path):
    """Normalize resolution, frame rate and audio before joining the clips."""
    ffmpeg = ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to build the combined highlight.")
    with TemporaryDirectory(prefix="render-", dir=destination.parent) as scratch:
        folder = Path(scratch)
        normalized = []
        for index, path in enumerate(paths):
            info = probe(str(path))
            if info is None:
                raise RuntimeError("A chunk highlight is missing or could not be read.")
            target = folder / f"{index}.mp4"
            command = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path)]
            if not info.has_audio:
                command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            command += [
                "-map", "0:v:0", "-map", "0:a:0" if info.has_audio else "1:a:0",
                "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25",
                "-af", "apad", "-shortest",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-ac", "2", str(target),
            ]
            subprocess.run(command, capture_output=True, check=True, timeout=1800)
            normalized.append(str(target))
        combined = folder / "combined.mp4"
        if not concat_clips(normalized, str(combined)):
            raise RuntimeError("FFmpeg could not join the chunk highlights.")
        combined.replace(destination)
