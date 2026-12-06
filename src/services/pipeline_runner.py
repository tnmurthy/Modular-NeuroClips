"""
Unified pipeline execution runner.
Deduplicates generation logic across direct prompt and custom storyboard workflows.
"""
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import OUTPUT_DIR, ASSETS_DIR, RESOLUTION_PROFILES, get_resolution_dimensions
from src.pipeline import MediaGenerationEngine, VRAMGuard
from src.compiler import compile_final_video, generate_srt_subtitles
from src.services.audio_service import (
    concat_audio_files,
    generate_voiceover_with_timings_sync,
    translate_narration_text,
    resolve_video_path,
    pad_audio_to_duration,
)
from src.services.director_decisions import decide_scene_direction, resolve_theme_preset
from src.services.render_qa import normalize_video_loudness, verify_rendered_video
from src.services.job_manager import job_manager
from src.services.video_generation_service import VideoGenerationService


def run_production_pipeline(
    job_id: str,
    title: str,
    art_style: str,
    scenes: List[Dict[str, Any]],
    resolution: str = "16:9_hd",
    language: str = "en-US",
    voice: str = "en-IN-NeerjaNeural",
    speech_rate: float = 1.0,
    compiler_engine: str = "remotion",
    avatar_persona: str = "maya_fintech",
    avatar_layout: str = "pip_bottom_right",
    burn_subtitles: bool = True,
    auto_clean: bool = False,
    intro_video_url: Optional[str] = None,
    outro_video_url: Optional[str] = None,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    voice_provider: str = "edge_tts",
    elevenlabs_api_key: Optional[str] = None,
    elevenlabs_voice_id: Optional[str] = None,
    stability: float = 0.75,
    similarity_boost: float = 0.75,
    topic: Optional[str] = None,
    output_type: str = "video",
    motion_graphics: bool = True,
    background_music: bool = False,
    voiceover_script: Optional[str] = None,
    reference_media_url: Optional[str] = None,
) -> None:
    """Executes full production workflow for a given job and scene list."""
    job = job_manager.get_job(job_id)
    if not job:
        return

    width, height = get_resolution_dimensions(resolution)
    engine = MediaGenerationEngine()

    if auto_clean:
        for old_f in list(OUTPUT_DIR.glob("scene_*.*")) + list(OUTPUT_DIR.glob("audio_*.*")):
            try:
                old_f.unlink(missing_ok=True)
            except Exception:
                pass

    try:
        # Multi-Language Dubbing
        if language != "en-US":
            job_manager.log_milestone(
                job_id, "scripting", f"Translating script into {language}...", 22, f"Dubbing narration into {language}"
            )
            for sc in scenes:
                raw_narr = sc.get("narration", "")
                if raw_narr:
                    sc["narration"] = translate_narration_text(raw_narr, language)

        # MILESTONE 2 (AUDIO-FIRST): Synthesize TTS & measure real durations BEFORE rendering visuals
        # This eliminates scene-vs-narration drift, audio loops, and mid-sentence cutoffs.
        is_silent_requested = (voiceover_script is not None and not voiceover_script.strip())
        audio_file = OUTPUT_DIR / f"audio_{job_id}.mp3"
        has_master_audio = False
        narration_text = ""

        if is_silent_requested:
            burn_subtitles = False
            for sc in scenes:
                sc["narration"] = ""
                sc["word_timings"] = []
            job_manager.log_milestone(
                job_id, "voiceover", "Silent mode active (Zero narration requested)", 28, "Zero voiceover synthesized"
            )
        else:
            scene_has_narration = any(bool((s.get("narration") or "").strip()) for s in scenes)
            explicit_script = voiceover_script.strip() if (voiceover_script and voiceover_script.strip()) else ""

            if explicit_script and (not scene_has_narration or explicit_script != (topic or "").strip()):
                narration_text = explicit_script
                job_manager.log_milestone(
                    job_id, "voiceover", f"Synthesizing voiceover ({voice}, {speech_rate}x)...", 26, f"Measuring audio timings for '{title}'"
                )
                tts_res = generate_voiceover_with_timings_sync(
                    text=explicit_script,
                    voice=voice,
                    speech_rate=speech_rate,
                    output_path=audio_file,
                    pitch=pitch,
                    volume=volume,
                    voice_provider=voice_provider,
                    elevenlabs_api_key=elevenlabs_api_key,
                    elevenlabs_voice_id=elevenlabs_voice_id,
                    stability=stability,
                    similarity_boost=similarity_boost,
                )
                if tts_res.get("ok"):
                    has_master_audio = True
                    job["audio_paths"] = [str(audio_file)]
                    total_audio_dur = max(3.0, float(tts_res.get("duration_sec") or 4.0))
                    per_scene_dur = round((total_audio_dur / max(1, len(scenes))) + 0.15, 2)
                    all_words = tts_res.get("word_timings") or []
                    # Split word_timings across scenes by cumulative time windows that
                    # match each scene's actual playback duration, so captions stay
                    # aligned when a scene is floored to the 2.5s minimum; the last
                    # window absorbs any trailing words.
                    cum_start = 0.0
                    for i, sc in enumerate(scenes):
                        sc["duration_seconds"] = max(2.5, per_scene_dur)
                        win_start = cum_start
                        win_end = cum_start + sc["duration_seconds"]
                        sc_words = [
                            {
                                "text": w["text"],
                                "start_sec": round(max(0.0, w["start_sec"] - win_start), 3),
                                "end_sec": round(max(0.05, w["end_sec"] - win_start), 3),
                            }
                            for w in all_words
                            if win_start <= float(w.get("start_sec", 0.0)) < win_end
                        ]
                        sc["word_timings"] = sc_words
                        sc["narration"] = " ".join(w["text"] for w in sc_words)
                        cum_start = win_end
            else:
                if not scene_has_narration and (topic or title):
                    scenes[0]["narration"] = topic or title
                job_manager.log_milestone(
                    job_id, "voiceover", f"Synthesizing scene audio ({voice}, {speech_rate}x)...", 26, f"Per-scene WordBoundary alignment for '{title}'"
                )
                scene_audio_files: List[Path] = []
                narr_parts: List[str] = []
                for idx, sc in enumerate(scenes, start=1):
                    sc_narr = (sc.get("narration") or "").strip()
                    if not sc_narr:
                        sc["word_timings"] = []
                        continue
                    narr_parts.append(sc_narr)
                    sc_audio_path = OUTPUT_DIR / f"audio_{job_id}_s{idx}.mp3"
                    tts_res = generate_voiceover_with_timings_sync(
                        text=sc_narr,
                        voice=voice,
                        speech_rate=speech_rate,
                        output_path=sc_audio_path,
                        pitch=pitch,
                        volume=volume,
                        voice_provider=voice_provider,
                        elevenlabs_api_key=elevenlabs_api_key,
                        elevenlabs_voice_id=elevenlabs_voice_id,
                        stability=stability,
                        similarity_boost=similarity_boost,
                    )
                    if tts_res.get("ok"):
                        scene_audio_files.append(sc_audio_path)
                        measured = float(tts_res.get("duration_sec") or sc.get("duration_seconds", 4.0))
                        sc["duration_seconds"] = max(2.5, round(measured + 0.35, 2))
                        sc["word_timings"] = tts_res.get("word_timings") or []
                    else:
                        sc["word_timings"] = []
                narration_text = " ".join(narr_parts)
                if scene_audio_files and concat_audio_files(scene_audio_files, audio_file):
                    has_master_audio = True
                    job["audio_paths"] = [str(audio_file)]
                if not narration_text:
                    burn_subtitles = False

        # Pad the master narration to the composition's scene region so the
        # per-scene timing padding (+0.35s/scene) doesn't leave trailing dead air
        # before the end card. No-op when the track is already long enough.
        if has_master_audio:
            scene_region = sum(float(sc.get("duration_seconds", 4.0)) for sc in scenes)
            pad_audio_to_duration(audio_file, scene_region)

        # DIRECTOR DECISION PASS: assign non-repetitive scene archetypes, mascot pose/layout & camera FX
        decide_scene_direction(
            scenes,
            width=width,
            height=height,
            avatar_persona=avatar_persona,
            avatar_layout=avatar_layout,
            art_style=art_style,
        )

        # MILESTONES 3 & 4: KEYFRAMES & ANIMATION (Matched strictly to measured scene durations)
        clip_paths: List[str] = []
        keyframe_paths: List[str] = []
        total = max(1, len(scenes))
        vgs = VideoGenerationService()
        is_remotion = (compiler_engine or "remotion").strip().lower() == "remotion"
        used_stock_ids = set()

        for idx, scene in enumerate(scenes, start=1):
            job["processed_scenes"] = idx
            job_manager.pipeline_state["processed_scenes"] = idx

            v_type = scene.get("video_source_type", "ai_generated")
            v_url = scene.get("video_source_url", "")
            dur = float(scene.get("duration_seconds", 4))
            vis_prompt = scene.get("visual_prompt", "")
            mot_prompt = scene.get("motion_prompt", "Slow cinematic camera pan")
            scene_id = scene.get("scene_id", idx)
            scene_output_type = scene.get("output_type") or output_type
            scene_motion = scene.get("motion_graphics", motion_graphics)

            resolved_v_path = resolve_video_path(v_url) if (v_type == "uploaded_video" and v_url) else None

            ref_image_path = None
            if not resolved_v_path and reference_media_url and idx == 1:
                ref_candidate = Path(reference_media_url)
                if not ref_candidate.is_absolute():
                    c1 = OUTPUT_DIR / ref_candidate.name
                    c2 = ASSETS_DIR / ref_candidate.name
                    if c1.exists():
                        ref_candidate = c1
                    elif c2.exists():
                        ref_candidate = c2
                if ref_candidate.exists():
                    ext = ref_candidate.suffix.lower()
                    if ext in [".mp4", ".mov", ".mkv", ".webm"]:
                        resolved_v_path = str(ref_candidate)
                    elif ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
                        ref_image_path = str(ref_candidate)

            if resolved_v_path:
                base_p = 35 + int(((idx - 0.5) / total) * 45)
                job_manager.log_milestone(
                    job_id, "keyframes", f"Extracting frame from video asset {idx}/{total}...", base_p, f"Scene {idx}: Using video clip -> {Path(resolved_v_path).name}"
                )
                kf_path = str(OUTPUT_DIR / f"scene_{scene_id}_{job_id}_keyframe.png")
                engine.extract_video_thumbnail(resolved_v_path, Path(kf_path), width=width, height=height)
                keyframe_paths.append(kf_path)
                job["keyframe_paths"] = keyframe_paths

                anim_p = 35 + int((idx / total) * 45)
                job_manager.log_milestone(
                    job_id, "animation", f"Normalizing video clip {idx}/{total}...", anim_p, f"Scene {idx}: Conforming video ({dur}s, {width}x{height})"
                )
                clip_path = engine.prepare_existing_video_clip(
                    resolved_v_path, scene_id, job_id=job_id, target_duration=dur, width=width, height=height
                )
                clip_paths.append(clip_path)
                job["clip_paths"] = clip_paths

            elif scene_output_type == "slide":
                base_p = 35 + int(((idx - 0.5) / total) * 45)
                job_manager.log_milestone(
                    job_id, "keyframes", f"Composing instructional slide {idx}/{total}...", base_p, f"Scene {idx}: Instructional Slide -> {vis_prompt[:50]}..."
                )
                kf_path = str(OUTPUT_DIR / f"slide_{job_id}_scene_{scene_id}.png")
                slide_title = scene.get("title") or f"Concept #{scene_id}: {title[:30]}"
                engine.generate_instructional_slide(
                    title=slide_title,
                    content=scene.get("narration") or vis_prompt or title,
                    output_path=Path(kf_path),
                    resolution=resolution
                )
                keyframe_paths.append(kf_path)
                job["keyframe_paths"] = keyframe_paths

                anim_p = 35 + int((idx / total) * 45)
                if output_type == "slide":
                    job_manager.log_milestone(
                        job_id, "animation", f"Formatted slide presentation {idx}/{total}...", anim_p, f"Scene {idx}: Instructional slide card ready"
                    )
                else:
                    if is_remotion:
                        job_manager.log_milestone(
                            job_id, "animation", f"Staging Remotion slide {idx}/{total}...", anim_p, f"Scene {idx}: Remotion motion slide ({dur}s)"
                        )
                        clip_paths.append("")
                    else:
                        job_manager.log_milestone(
                            job_id, "animation", f"Rendering slide presentation {idx}/{total}...", anim_p, f"Scene {idx}: Instructional slide ({dur}s)"
                        )
                        clip_path = engine.generate_video_clip(
                            kf_path, mot_prompt, scene_id, job_id=job_id, width=width, height=height,
                            force_refresh=True, motion_graphics=scene_motion, duration_sec=dur
                        )
                        clip_paths.append(clip_path)
                    job["clip_paths"] = clip_paths

            else:
                base_p = 35 + int(((idx - 0.5) / total) * 45)
                job_manager.log_milestone(
                    job_id, "keyframes", f"Synthesizing visual {idx}/{total}...", base_p, f"Scene {idx}: Visual Prompt -> {vis_prompt[:60]}..."
                )
                kf_path = vgs.adapter.generate_keyframe(
                    prompt=vis_prompt,
                    reference_media_path=ref_image_path,
                    width=width,
                    height=height,
                    art_style=art_style,
                    scene_id=scene_id,
                    job_id=job_id,
                    used_ids=used_stock_ids,
                )
                keyframe_paths.append(kf_path)
                job["keyframe_paths"] = keyframe_paths

                anim_p = 35 + int((idx / total) * 45)
                job_manager.log_milestone(
                    job_id, "animation", f"Preparing scene {idx}/{total} ({dur}s)...", anim_p, f"Scene {idx}: Motion -> {mot_prompt[:50]}..."
                )
                stock_clip_path = OUTPUT_DIR / f"scene_{scene_id}_{job_id}_clip.mp4"
                stock_hit = None
                if not ref_image_path and scene.get("visual_mode", "broll") == "broll":
                    stock_hit = vgs.adapter.try_fetch_stock_broll_clip(
                        prompt=vis_prompt,
                        output_clip_path=stock_clip_path,
                        duration_sec=dur,
                        width=width,
                        height=height,
                        trim_with_ffmpeg=not is_remotion,
                        used_ids=used_stock_ids,
                    )
                if stock_hit:
                    clip_path = stock_hit
                elif is_remotion:
                    # Remotion animates full-res keyframes natively without FFmpeg zoompan pre-encoding
                    clip_path = ""
                else:
                    clip_path = engine.generate_video_clip(
                        kf_path, mot_prompt, scene_id, job_id=job_id, width=width, height=height,
                        force_refresh=True, motion_graphics=scene_motion, duration_sec=dur
                    )
                clip_paths.append(clip_path)
                job["clip_paths"] = clip_paths

        # SRT SUBTITLE GENERATION (uses real per-scene durations + WordBoundary timings)
        srt_file = OUTPUT_DIR / f"subtitles_{job_id}.srt"
        if is_silent_requested or not narration_text.strip():
            burn_subtitles = False
            srt_file.write_text("", encoding="utf-8")
            job["srt_path"] = str(srt_file)
        else:
            scenes_data = [
                {
                    "scene_id": sc.get("scene_id", i + 1),
                    "narration": sc.get("narration", ""),
                    "duration_seconds": sc.get("duration_seconds", 4),
                    "word_timings": sc.get("word_timings") or [],
                }
                for i, sc in enumerate(scenes)
            ]
            generate_srt_subtitles(scenes_data, srt_file, width=width, height=height)
            job["srt_path"] = str(srt_file)

        # MILESTONE 5: COMPILATION & FINALIZATION
        if output_type == "slide":
            job_manager.log_milestone(
                job_id,
                "compilation",
                "Instructional slides finalized",
                95,
                f"Generated {len(keyframe_paths)} instructional slides with synchronized audio ({language}). Video compilation skipped per Slide mode.",
            )
            primary_slide = keyframe_paths[0] if keyframe_paths else str(OUTPUT_DIR / f"slide_{job_id}_deck.png")
            job["slide_paths"] = keyframe_paths
            job["output_type"] = "slide"
            job_manager.complete_job(job_id, primary_slide)
            return

        job_manager.log_milestone(
            job_id,
            "compilation",
            f"Compiling via {compiler_engine.upper()} engine...",
            88,
            f"Executing multi-layer compositing (subtitles: {burn_subtitles}, avatar: {avatar_persona}, bgm: {background_music})",
        )
        output_filename = f"prod_{job_id}_{int(time.time())}.mp4"
        audio_param = str(audio_file) if (has_master_audio and audio_file.exists() and audio_file.stat().st_size > 100) else None

        avatar_img_path = None
        if avatar_persona == "custom_upload":
            custom_p = OUTPUT_DIR / "custom_avatar.png"
            if custom_p.exists():
                avatar_img_path = str(custom_p)

        theme_preset = resolve_theme_preset(art_style)
        remotion_meta = {
            "title": title,
            "art_style_preset": art_style,
            "theme_preset": theme_preset,
            "avatar_persona": avatar_persona,
            "scenes": [
                {
                    "scene_id": sc.get("scene_id", i + 1),
                    "title": sc.get("title", ""),
                    "keyframe_path": keyframe_paths[i] if i < len(keyframe_paths) else "",
                    "end_frame_path": sc.get("end_frame_path", ""),
                    "clip_path": clip_paths[i] if i < len(clip_paths) else "",
                    "visual_prompt": sc.get("visual_prompt", ""),
                    "motion_prompt": sc.get("motion_prompt", ""),
                    "narration": sc.get("narration", ""),
                    "output_type": sc.get("output_type") or output_type,
                    "duration_seconds": sc.get("duration_seconds", 4),
                    "word_timings": sc.get("word_timings") or [],
                    "archetype": sc.get("archetype", "hook"),
                    "visual_mode": sc.get("visual_mode", "broll"),
                    "mascot_layout": sc.get("mascot_layout", "hidden"),
                    "mascot_emotion": sc.get("mascot_emotion", "neutral"),
                    "camera_fx": sc.get("camera_fx", "slow_drift"),
                    "theme_preset": sc.get("theme_preset", theme_preset),
                    "critical_text": sc.get("critical_text") or [],
                }
                for i, sc in enumerate(scenes)
            ],
        }

        final_video = compile_final_video(
            clip_paths,
            output_filename=output_filename,
            audio_path=audio_param,
            engine=compiler_engine,
            avatar_image_path=avatar_img_path,
            avatar_layout=avatar_layout,
            burn_subtitles=burn_subtitles,
            srt_path=str(srt_file),
            remotion_metadata=remotion_meta,
            intro_video_path=resolve_video_path(intro_video_url),
            outro_video_path=resolve_video_path(outro_video_url),
            width=width,
            height=height,
            background_music=background_music,
        )

        # Normalize audio loudness (-14 LUFS, -c:v copy) & verify with ffprobe QA gate
        if audio_param or background_music:
            normalize_video_loudness(final_video)
        expected_total_dur = sum(float(sc.get("duration_seconds", 4)) for sc in scenes)
        qa_report = verify_rendered_video(
            final_video,
            expected_min_dur=max(1.0, expected_total_dur * 0.8),
            expect_audio=bool(audio_param or background_music),
        )
        job["qa_report"] = qa_report
        lufs_str = f" | {qa_report['integrated_lufs']} LUFS" if qa_report.get("integrated_lufs") is not None else ""
        job_manager.log_milestone(
            job_id,
            "compilation",
            "Post-render QA verified",
            96,
            f"[QA Gate] {qa_report['width']}x{qa_report['height']} {qa_report['duration_sec']}s ({qa_report['codec_video']}/{qa_report['codec_audio']}{lufs_str})",
        )

        # Persist Recreate sidecar (.meta.json) + render learning log (render_log.jsonl)
        try:
            import json
            sidecar_data = {
                "job_id": job_id,
                "title": title,
                "topic": topic or title,
                "art_style": art_style,
                "theme_preset": theme_preset,
                "resolution": resolution,
                "width": width,
                "height": height,
                "language": language,
                "voice": voice,
                "speech_rate": speech_rate,
                "compiler_engine": compiler_engine,
                "avatar_persona": avatar_persona,
                "avatar_layout": avatar_layout,
                "burn_subtitles": burn_subtitles,
                "background_music": background_music,
                "motion_graphics": motion_graphics,
                "output_type": output_type,
                "created_at": time.time(),
                "scenes": [
                    {
                        "scene_id": sc.get("scene_id", i + 1),
                        "title": sc.get("title", ""),
                        "visual_prompt": sc.get("visual_prompt", ""),
                        "motion_prompt": sc.get("motion_prompt", ""),
                        "narration": sc.get("narration", ""),
                        "archetype": sc.get("archetype"),
                        "mascot_layout": sc.get("mascot_layout"),
                        "mascot_emotion": sc.get("mascot_emotion"),
                        "duration_seconds": sc.get("duration_seconds", 4),
                    }
                    for i, sc in enumerate(scenes)
                ],
            }
            Path(f"{final_video}.meta.json").write_text(
                json.dumps(sidecar_data, indent=2), encoding="utf-8"
            )
            log_line = {
                "job_id": job_id,
                "title": title,
                "theme": theme_preset,
                "resolution": resolution,
                "engine": compiler_engine,
                "persona": avatar_persona,
                "scene_count": len(scenes),
                "total_duration_sec": round(sum(float(s.get("duration_seconds", 4)) for s in scenes), 2),
                "created_at": time.time(),
            }
            with open(OUTPUT_DIR / "render_log.jsonl", "a", encoding="utf-8") as lf:
                lf.write(json.dumps(log_line) + "\n")
        except Exception:
            pass

        # MILESTONE 6: COMPLETE
        job_manager.complete_job(job_id, final_video)

    except Exception as exc:
        job_manager.fail_job(job_id, str(exc))
        VRAMGuard.cleanup()
