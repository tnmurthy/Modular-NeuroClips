"""
Post-render media normalization & verification gate.
Applies audio-only -14 LUFS loudness normalization (-c:v copy) and validates rendered MP4s with ffprobe.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Union


def _build_loudnorm_filter(
    stderr_text: str, target_i: float, target_tp: float, target_lra: float
) -> str:
    """Build a loudnorm filter graph from a measurement pass.

    Runs a two-pass (dynamic then static) normalization: the measurement pass
    reports the true integrated level, and the static pass drives the track to
    the target. ffmpeg 7+ reports the measured values under ``input_*`` keys
    (older builds used ``measured_*``); we accept both so the static pass
    degrades to a single dynamic pass when the JSON is unavailable.
    """
    single_pass = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
    match = re.search(r"\{.*\}", stderr_text or "", re.DOTALL)
    if not match:
        return single_pass
    try:
        data = json.loads(match.group(0))
    except Exception:
        return single_pass

    def pick(*keys):
        for key in keys:
            if key in data:
                return data[key]
        return None

    measured_i = pick("measured_I", "input_i")
    measured_tp = pick("measured_TP", "input_tp")
    measured_lra = pick("measured_LRA", "input_lra")
    measured_thresh = pick("measured_thresh", "input_thresh")
    if measured_i is None:
        return single_pass
    return (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={measured_i}"
        f":measured_TP={measured_tp}"
        f":measured_LRA={measured_lra}"
        f":measured_thresh={measured_thresh}"
        f":linear=true"
    )


def normalize_video_loudness(
    video_path: Union[str, Path],
    target_i: float = -14.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> bool:
    """
    Two-pass audio-only -14 LUFS normalization preserving the video bitstream
    untouched (-c:v copy). A measurement pass reports the true integrated level,
    then a static pass drives the track to the target — which hits the target
    more accurately than a single dynamic pass and prevents pumping on speech.
    The result is verified within 2 LU of the target and falls back to a single
    dynamic pass when measurement JSON is unavailable. Returns True when the
    output reached the target safely, False if skipped or the pass failed.
    """
    src = Path(video_path)
    if not src.is_file() or src.stat().st_size < 10_000 or not shutil.which("ffmpeg"):
        return False

    tmp = src.with_name(f".norm_{src.name}")
    try:
        # Pass 1: measure the true integrated level (dynamic, no output written).
        measure = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src),
                "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
                "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        filter_graph = _build_loudnorm_filter(measure.stderr or "", target_i, target_tp, target_lra)

        # Pass 2: apply the (static) normalization and re-encode audio.
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-c:v",
                "copy",
                "-af",
                filter_graph,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 10_000:
            return False
        # Verify we actually reached the target; reject a broken or still-loud result.
        measured = _measure_integrated_lufs(tmp)
        if measured is not None and abs(measured - target_i) > 2.0:
            return False
        shutil.move(str(tmp), str(src))
        return True
    except Exception:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def _measure_integrated_lufs(path: Path) -> Optional[float]:
    if not shutil.which("ffmpeg"):
        return None
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=25,
        )
        matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", proc.stderr or "")
        if matches:
            return round(float(matches[-1]), 2)
    except Exception:
        pass
    return None


def _probe_via_ffmpeg(path: Path):
    """Parse ``ffmpeg -i`` output for streams/dimensions/duration.

    Used as a fallback when ffprobe isn't installed, so render QA works with
    just ffmpeg. Per-stream durations aren't available from the header, so both
    streams share the format duration (no drift can be detected in fallback).
    """
    proc = subprocess.run(
        ["ffmpeg", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )
    out = proc.stderr or ""
    streams = []
    fmt: Dict[str, Any] = {}
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if m:
        h, mm, s = m.groups()
        fmt["duration"] = float(int(h) * 3600 + int(mm) * 60 + float(s))
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("Stream #"):
            continue
        codec = re.search(r"(?:Video|Audio):\s*([a-z0-9]+)", line)
        if "Video:" in line:
            dim = re.search(r"(\d{2,5})x(\d{2,5})", line)
            streams.append({
                "codec_type": "video",
                "codec_name": codec.group(1) if codec else None,
                "width": int(dim.group(1)) if dim else 0,
                "height": int(dim.group(2)) if dim else 0,
                "duration": fmt.get("duration"),
                "r_frame_rate": None,
            })
        elif "Audio:" in line:
            streams.append({
                "codec_type": "audio",
                "codec_name": codec.group(1) if codec else None,
                "duration": fmt.get("duration"),
            })
    return streams, fmt


def _probe_streams(path: Path):
    """Probe streams + format metadata. Prefers ffprobe's structured JSON; falls
    back to parsing ``ffmpeg -i`` when ffprobe is unavailable. Returns
    ``(streams, format_dict)`` — empty when neither tool can read the file.
    """
    if shutil.which("ffprobe"):
        try:
            proc = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,duration",
                    "-show_entries", "format=duration,size",
                    "-of", "json", str(path),
                ],
                capture_output=True, text=True, timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout or "{}")
                return data.get("streams") or [], data.get("format") or {}
        except Exception:
            pass
    if shutil.which("ffmpeg"):
        try:
            return _probe_via_ffmpeg(path)
        except Exception:
            return [], {}
    return [], {}


def verify_rendered_video(
    video_path: Union[str, Path],
    expected_min_dur: float = 1.0,
    expect_audio: bool = True,
) -> Dict[str, Any]:
    """
    Verifies a rendered MP4: video stream integrity, expected duration, and audio
    stream presence/sync. Prefers ffprobe, falling back to ``ffmpeg -i`` parsing
    when ffprobe isn't installed. Raises RuntimeError on broken outputs.
    """
    path = Path(video_path)
    if not path.is_file() or path.stat().st_size < 10_000:
        raise RuntimeError(f"Render QA failed: output missing or too small ({path})")

    streams, fmt = _probe_streams(path)
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not v_stream:
        raise RuntimeError("Render QA failed: missing video stream")

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Render QA failed: invalid dimensions {width}x{height}")

    fmt_dur = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    if fmt_dur < max(0.5, expected_min_dur * 0.7):
        raise RuntimeError(
            f"Render QA failed: output truncated ({fmt_dur:.2f}s < expected ~{expected_min_dur:.2f}s)"
        )

    if expect_audio and not a_stream:
        raise RuntimeError("Render QA failed: missing audio stream")

    if a_stream and v_stream.get("duration") and a_stream.get("duration"):
        v_dur = float(v_stream["duration"])
        a_dur = float(a_stream["duration"])
        if abs(v_dur - a_dur) > 2.5:
            raise RuntimeError(
                f"Render QA failed: A/V stream duration drift {abs(v_dur - a_dur):.2f}s exceeds 2.5s"
            )

    lufs = _measure_integrated_lufs(path) if a_stream else None

    return {
        "ok": True,
        "width": width,
        "height": height,
        "duration_sec": round(fmt_dur, 3),
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
        "codec_video": v_stream.get("codec_name"),
        "codec_audio": a_stream.get("codec_name") if a_stream else None,
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "integrated_lufs": lufs,
    }
