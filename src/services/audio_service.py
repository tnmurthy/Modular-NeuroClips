"""
Audio and media utility service.
Provides neural speech synthesis, prosody adjustments, format conversion,
lightweight narration translation, and asset path resolution.
"""
import os
import re
import json
import shutil
import asyncio
import threading
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import OUTPUT_DIR, ASSETS_DIR


def strip_speech_tags(text: str) -> str:
    """Removes inline director tags for clean caption rendering."""
    cleaned = re.sub(r"\[pause\s+[^\]]+\]", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[(emphasis|protip)\]", " ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def probe_audio_duration(audio_path: Path) -> float:
    """Measures exact audio duration in seconds via ffprobe, returning 0.0 on failure."""
    p = Path(audio_path)
    if not p.is_file() or p.stat().st_size == 0:
        return 0.0
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(p),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            return max(0.0, float(res.stdout.strip()))
    except Exception:
        pass
    return 0.0


def _proportional_word_timings(text: str, total_duration: float) -> List[Dict[str, Any]]:
    words = strip_speech_tags(text).split()
    if not words or total_duration <= 0:
        return []
    total_chars = sum(max(1, len(w)) for w in words)
    timings: List[Dict[str, Any]] = []
    cursor = 0.0
    for idx, word in enumerate(words):
        share = total_duration * (max(1, len(word)) / total_chars)
        end = total_duration if idx == len(words) - 1 else min(total_duration, cursor + share)
        timings.append({
            "text": word,
            "start_sec": round(cursor, 3),
            "end_sec": round(end, 3),
        })
        cursor = end
    return timings


def generate_voiceover_with_timings_sync(
    text: str,
    voice: str,
    speech_rate: float,
    output_path: Path,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    voice_provider: str = "edge_tts",
    elevenlabs_api_key: Optional[str] = None,
    elevenlabs_voice_id: Optional[str] = "21m00Tcm4TlvDq8ikWAM",
    stability: float = 0.75,
    similarity_boost: float = 0.75,
) -> Dict[str, Any]:
    """
    Synthesizes speech audio and captures word-level timestamps (`WordBoundary` via Edge-TTS
    or proportional fallback) alongside ffprobe-measured duration.
    """
    clean_text = text.strip()
    if not clean_text:
        return {"ok": False, "path": None, "duration_sec": 0.0, "word_timings": []}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. ElevenLabs Neural Provider
    if voice_provider == "elevenlabs" and elevenlabs_api_key and elevenlabs_api_key.strip():
        try:
            voice_id = elevenlabs_voice_id or "21m00Tcm4TlvDq8ikWAM"
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            headers = {
                "xi-api-key": elevenlabs_api_key.strip(),
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            }
            raw_script = re.sub(r"\[pause\s+\w+\]", " ... ", clean_text, flags=re.IGNORECASE)
            raw_script = re.sub(r"\[emphasis\]", "", raw_script, flags=re.IGNORECASE)
            payload = {
                "text": raw_script,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": float(stability),
                    "similarity_boost": float(similarity_boost),
                    "style": 0.0,
                    "use_speaker_boost": True,
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                audio_data = resp.read()
                if audio_data and len(audio_data) > 500:
                    output_path.write_bytes(audio_data)
                    dur = probe_audio_duration(output_path) or max(2.5, len(clean_text.split()) / 2.4)
                    return {
                        "ok": True,
                        "path": str(output_path),
                        "duration_sec": dur,
                        "word_timings": _proportional_word_timings(clean_text, dur),
                    }
        except Exception as e:
            print(f"[ElevenLabs Warning] Synthesis error ({e}). Falling back to Edge-TTS.")

    # 2. Edge-TTS with WordBoundary extraction
    try:
        import edge_tts

        rate_str = f"{int((speech_rate - 1.0) * 100):+d}%"
        formatted_text = re.sub(r"\[pause\s+(\d+)m?s?\]", r" ... ", clean_text, flags=re.IGNORECASE)
        formatted_text = re.sub(r"\[emphasis\]", "", formatted_text, flags=re.IGNORECASE)
        formatted_text = re.sub(r"\[protip\]", "Pro tip: ", formatted_text, flags=re.IGNORECASE)

        word_events: List[Dict[str, Any]] = []

        async def _save_tts():
            try:
                communicate = edge_tts.Communicate(
                    formatted_text, voice, rate=rate_str, pitch=pitch, volume=volume, boundary="WordBoundary"
                )
            except TypeError:
                communicate = edge_tts.Communicate(
                    formatted_text, voice, rate=rate_str, pitch=pitch, volume=volume
                )
            audio_buf = bytearray()
            async for chunk in communicate.stream():
                ctype = chunk.get("type")
                if ctype == "audio":
                    audio_buf.extend(chunk.get("data", b""))
                elif ctype == "WordBoundary":
                    start_sec = float(chunk.get("offset", 0)) / 10_000_000.0
                    dur_sec = float(chunk.get("duration", 0)) / 10_000_000.0
                    wtext = str(chunk.get("text", "")).strip()
                    if wtext:
                        word_events.append({
                            "text": wtext,
                            "start_sec": round(start_sec, 3),
                            "end_sec": round(start_sec + max(0.08, dur_sec), 3),
                        })
            if audio_buf:
                output_path.write_bytes(bytes(audio_buf))

        _tts_err: Dict[str, Exception] = {}

        def _tts_runner():
            try:
                asyncio.run(_save_tts())
            except Exception as exc:
                _tts_err["err"] = exc

        _t = threading.Thread(target=_tts_runner, daemon=True)
        _t.start()
        _t.join(timeout=180)
        if _t.is_alive():
            raise TimeoutError("edge-tts did not complete within 180s")
        if "err" in _tts_err:
            raise _tts_err["err"]

        if output_path.exists() and output_path.stat().st_size > 500:
            dur = probe_audio_duration(output_path) or (
                word_events[-1]["end_sec"] if word_events else max(2.5, len(clean_text.split()) / 2.4)
            )
            return {
                "ok": True,
                "path": str(output_path),
                "duration_sec": dur,
                "word_timings": word_events or _proportional_word_timings(clean_text, dur),
            }
    except Exception as e:
        print(f"[TTS Error] Edge-TTS error ({e}). Trying local fallback.")

    # 3. pyttsx3 Local Fallback
    try:
        import pyttsx3

        tts_engine = pyttsx3.init()
        tts_engine.save_to_file(strip_speech_tags(clean_text), str(output_path))
        tts_engine.runAndWait()
        if output_path.exists() and output_path.stat().st_size > 100:
            dur = probe_audio_duration(output_path) or max(2.5, len(clean_text.split()) / 2.4)
            return {
                "ok": True,
                "path": str(output_path),
                "duration_sec": dur,
                "word_timings": _proportional_word_timings(clean_text, dur),
            }
    except Exception:
        pass

    return {"ok": False, "path": None, "duration_sec": 0.0, "word_timings": []}


def concat_audio_files(audio_paths: List[Path], output_path: Path) -> bool:
    """Concatenates per-scene audio tracks into a unified master narration track."""
    valid = [Path(p) for p in audio_paths if p and Path(p).is_file() and Path(p).stat().st_size > 100]
    if not valid:
        return False
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(valid) == 1:
        output_path.write_bytes(valid[0].read_bytes())
        return True

    list_file = output_path.parent / f"concat_aud_{output_path.stem}.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in valid), encoding="utf-8")
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100",
                str(output_path),
            ],
            capture_output=True,
            timeout=60,
        )
        return res.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 100
    finally:
        list_file.unlink(missing_ok=True)


def _measure_duration_seconds(audio_path: Path) -> float:
    """Measures audio duration in seconds via ffmpeg's header parse.

    Prefers ffprobe when present but falls back to parsing ``ffmpeg -i`` output
    so duration measurement works even on machines without ffprobe.
    """
    p = Path(audio_path)
    if not p.is_file() or p.stat().st_size == 0:
        return 0.0
    if shutil.which("ffprobe"):
        try:
            res = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
                capture_output=True, text=True, timeout=10,
            )
            if res.returncode == 0 and res.stdout.strip():
                return max(0.0, float(res.stdout.strip()))
        except Exception:
            pass
    try:
        res = subprocess.run(["ffmpeg", "-i", str(p), "-f", "null", "-"],
                             capture_output=True, text=True, timeout=20)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
        if m:
            h, mm, s = m.groups()
            return max(0.0, int(h) * 3600 + int(mm) * 60 + float(s))
    except Exception:
        pass
    return 0.0


def pad_audio_to_duration(audio_path: Path, target_sec: float) -> bool:
    """Pads the end of an audio file with silence to ``target_sec`` (never trims).

    Removes trailing dead air when the concatenated master narration is shorter
    than the composition's scene region. Guarded: no-ops when the track is
    already at/over the target or when the duration can't be measured, so it
    never makes an existing render worse. Returns True when padding was applied.
    """
    p = Path(audio_path)
    if not p.is_file() or p.stat().st_size < 100 or target_sec <= 0:
        return False
    if shutil.which("ffmpeg") is None:
        return False
    actual = _measure_duration_seconds(p)
    if actual <= 0 or target_sec - actual <= 0.05:
        return False  # already long enough (or unmeasurable) — leave it untouched
    tmp = p.with_name(f".pad_{p.name}")
    pad_dur = round(target_sec - actual, 3)
    try:
        res = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(p),
                "-af", f"apad=pad_dur={pad_dur}",
                "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100",
                str(tmp),
            ],
            capture_output=True,
            timeout=60,
        )
        if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 100:
            tmp.replace(p)
            return True
        return False
    except Exception:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def generate_voiceover_audio_sync(
    text: str,
    voice: str,
    speech_rate: float,
    output_path: Path,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    voice_provider: str = "edge_tts",
    elevenlabs_api_key: Optional[str] = None,
    elevenlabs_voice_id: Optional[str] = "21m00Tcm4TlvDq8ikWAM",
    stability: float = 0.75,
    similarity_boost: float = 0.75,
) -> bool:
    """Backward-compatible boolean wrapper around generate_voiceover_with_timings_sync."""
    res = generate_voiceover_with_timings_sync(
        text=text,
        voice=voice,
        speech_rate=speech_rate,
        output_path=output_path,
        pitch=pitch,
        volume=volume,
        voice_provider=voice_provider,
        elevenlabs_api_key=elevenlabs_api_key,
        elevenlabs_voice_id=elevenlabs_voice_id,
        stability=stability,
        similarity_boost=similarity_boost,
    )
    return bool(res.get("ok"))


def convert_audio_format(input_path: Path, target_format: str, output_path: Path) -> bool:
    """Converts synthesized audio to target format (MP3, WAV, M4A/AAC, OGG, FLAC) using ffmpeg."""
    target_format = target_format.lower().replace(".", "").strip()
    cmd = ["ffmpeg", "-y", "-i", str(input_path)]
    if target_format == "wav":
        cmd.extend(["-c:a", "pcm_s16le", "-ar", "44100"])
    elif target_format in ["m4a", "aac"]:
        cmd.extend(["-c:a", "aac", "-b:a", "256k"])
    elif target_format == "ogg":
        cmd.extend(["-c:a", "libvorbis", "-q:a", "6"])
    elif target_format == "flac":
        cmd.extend(["-c:a", "flac"])
    elif target_format == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "256k"])
    else:
        cmd.extend(["-c:a", "copy"])
    cmd.append(str(output_path))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return res.returncode == 0 and output_path.exists()


def translate_narration_text(text: str, target_lang: str) -> str:
    """Translates narration text into the target dubbing language using lightweight translation endpoint."""
    if target_lang == "en-US" or not text.strip():
        return text

    target_code = target_lang.split("-")[0]
    encoded = urllib.parse.quote(text[:450])
    try:
        url = f"https://api.mymemory.translated.net/get?q={encoded}&langpair=en|{target_code}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
            translated = data.get("responseData", {}).get("translatedText")
            if translated and len(translated) > 3:
                return translated
    except Exception as e:
        print(f"[Translation Notice] Using source text ({e})")
    return text


def resolve_video_path(url_or_path: Optional[str]) -> Optional[str]:
    """Resolves a video URL (static asset or render) to an absolute local filesystem path."""
    if not url_or_path:
        return None
    s = str(url_or_path).strip()
    if not s:
        return None
    if s.startswith("/static_assets/"):
        p = ASSETS_DIR / s.replace("/static_assets/", "")
        return str(p) if p.exists() else None
    if s.startswith("/static_renders/"):
        p = OUTPUT_DIR / s.replace("/static_renders/", "")
        return str(p) if p.exists() else None
    p = Path(s)
    if p.exists():
        return str(p)
    alt = ASSETS_DIR / p.name
    if alt.exists():
        return str(alt)
    return None
