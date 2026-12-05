import React from "react";
import {
  AbsoluteFill,
  Img,
  OffthreadVideo,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { SceneData } from "./MainVideo";
import { Subtitles } from "./Subtitles";
import { SpeedLines } from "./SpeedLines";
import { AnimeMascot } from "./AnimeMascot";
import { resolveTheme } from "./themes";

const resolveSrc = (raw?: string): string => {
  if (!raw) return "";
  return /^(https?:|data:|file:)/i.test(raw) ? raw : staticFile(raw);
};

function extractStatBadges(scene: SceneData): string[] {
  if (scene.critical_text && scene.critical_text.length > 0) {
    return scene.critical_text.slice(0, 2);
  }
  const combined = `${scene.title || ""} ${scene.narration || ""}`;
  const matches =
    combined.match(/(?:₹|[$€])\s?\d[\d,.]*\s?(?:L\+|K\+|M\+|Cr\+)?|\b\d{2,4}\+|%/gi) || [];
  return Array.from(new Set(matches.map((m) => m.replace(/\s+/g, "")))).slice(0, 2);
}

function extractFeaturePills(title: string): string[] {
  const parts = title
    .split(/[•|,]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 2 && s.length <= 28);
  return parts.length >= 2 ? parts.slice(0, 3) : [];
}

/** Smoothly counts up numeric tokens (e.g. ₹4L+ -> ₹0L+..₹4L+, 150+ -> 0..150+) without overshoot. */
const AnimatedStatValue: React.FC<{ token: string; progress: number }> = ({ token, progress }) => {
  const m = token.match(/^([^\d]*)(\d+(?:\.\d+)?)(.*)$/);
  if (!m) return <>{token}</>;
  const [, prefix, numStr, suffix] = m;
  const target = parseFloat(numStr);
  if (!Number.isFinite(target) || progress >= 0.99) return <>{token}</>;
  const val = numStr.includes(".")
    ? (target * progress).toFixed(1)
    : String(Math.max(1, Math.round(target * progress)));
  return <>{`${prefix}${val}${suffix}`}</>;
};

export const Scene: React.FC<{
  scene: SceneData;
  sceneIndex: number;
  totalScenes?: number;
  burnSubtitles?: boolean;
  hasAvatarOverlay?: boolean;
  avatarPersona?: string;
  mascotSprites?: Record<string, string>;
  themePreset?: string;
}> = ({
  scene,
  sceneIndex,
  totalScenes = 4,
  burnSubtitles = true,
  hasAvatarOverlay = false,
  avatarPersona = "maya_fintech",
  mascotSprites = {},
  themePreset = "digital_grid",
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames, width, height } = useVideoConfig();
  const isPortrait = height > width;
  const currentSec = frame / Math.max(1, fps);
  const theme = resolveTheme(scene.theme_preset || themePreset);

  const words = scene.word_timings || [];
  const isSpeaking =
    words.length > 0
      ? words.some((w) => currentSec >= w.start_sec - 0.06 && currentSec <= w.end_sec + 0.08)
      : Boolean((scene.narration || "").trim());

  const clipSrc = resolveSrc(scene.clip_path);
  const keyframeSrc = resolveSrc(scene.keyframe_path);
  const endFrameSrc = resolveSrc(scene.end_frame_path);

  const enterSpring = spring({
    frame,
    fps,
    config: { damping: 20, stiffness: 150, overshootClamping: true },
  });
  const countProgress = interpolate(frame, [2, 22], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const fadeIn =
    theme.transition === "dissolve"
      ? interpolate(frame, [0, 12], [0.1, 1], { extrapolateRight: "clamp" })
      : interpolate(frame, [0, 5], [0.55, 1], { extrapolateRight: "clamp" });
  const fadeOut = interpolate(
    frame,
    [Math.max(1, durationInFrames - 6), durationInFrames],
    [1, 0.78],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const mode = sceneIndex % 3;
  const driftScale =
    mode === 1
      ? interpolate(frame, [0, durationInFrames], [1.1, 1.01], { extrapolateRight: "clamp" })
      : interpolate(frame, [0, durationInFrames], [1.01, 1.1], { extrapolateRight: "clamp" });
  const whipBonus = scene.camera_fx === "whip_zoom" ? 1.09 : 1.04;
  const punchScale = interpolate(enterSpring, [0, 1], [whipBonus, 1.0]);
  const translateX =
    mode === 2 ? interpolate(frame, [0, durationInFrames], [-14, 14], { extrapolateRight: "clamp" }) : 0;

  // Optional Start -> End frame morph transition when end_frame_path is provided
  const endFrameOpacity = endFrameSrc
    ? interpolate(frame, [Math.round(durationInFrames * 0.4), Math.round(durationInFrames * 0.85)], [0, 1], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
      })
    : 0;

  const isSlide = scene.output_type === "slide" || scene.visual_mode === "slide_diagram";
  const isLast = sceneIndex === totalScenes - 1;
  const rawTitle = (scene.title || `Scene ${sceneIndex + 1}`).trim();
  const statBadges = extractStatBadges(scene);
  const featurePills = extractFeaturePills(rawTitle);

  const archetype: "hook" | "stat" | "pills" | "cta" | "workflow" =
    scene.archetype ||
    (sceneIndex === 0
      ? "hook"
      : statBadges.length > 0 && sceneIndex === 1
      ? "stat"
      : isLast
      ? "cta"
      : featurePills.length >= 2
      ? "pills"
      : "hook");

  const showSpeedLines = scene.camera_fx === "speed_lines" && !isSlide;
  const mascotLayout = scene.mascot_layout || "hidden";
  const mascotEmotion = scene.mascot_emotion || "neutral";

  // L3 progress bar fill (0 -> 100% across scene)
  const progressPct = interpolate(frame, [0, Math.max(1, durationInFrames)], [4, 100], {
    extrapolateRight: "clamp",
  });

  // L5 arrival effect (1-frame flash for high-energy cuts, sweep line for grid wipes)
  const flashOpacity =
    sceneIndex > 0 && (theme.transition === "white_flash" || theme.transition === "snap_cut") && frame < 3
      ? interpolate(frame, [0, 2], [0.35, 0], { extrapolateRight: "clamp" })
      : 0;
  const wipeX =
    sceneIndex > 0 && theme.transition === "grid_wipe" && frame < 10
      ? interpolate(frame, [0, 9], [0, width * 1.15], { extrapolateRight: "clamp" })
      : -1;

  const slideBullets = (scene.narration || scene.visual_prompt || "")
    .split(/[.!?]\s+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 4);

  const tickerText =
    statBadges.length > 0
      ? statBadges.join("  •  ")
      : rawTitle.replace(/\s+/g, " ");

  return (
    <AbsoluteFill style={{ overflow: "hidden", backgroundColor: "#050814", opacity: fadeIn * fadeOut }}>
      {/* L1: High-res Keyframe + Optional Start-to-End Frame Morph */}
      {keyframeSrc && (
        <Img
          src={keyframeSrc}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            filter: "contrast(1.10) saturate(0.98) brightness(0.80)",
            transform: `scale(${driftScale * punchScale}) translateX(${translateX}px)`,
          }}
        />
      )}
      {endFrameSrc && (
        <Img
          src={endFrameSrc}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            opacity: endFrameOpacity,
            filter: "contrast(1.10) saturate(0.98) brightness(0.80)",
            transform: `scale(${driftScale})`,
          }}
        />
      )}

      {/* L1B: Native HD Stock B-Roll */}
      {clipSrc && (
        <OffthreadVideo
          src={clipSrc}
          muted
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            filter: "contrast(1.10) saturate(0.98) brightness(0.80)",
            transform: `scale(${punchScale})`,
          }}
        />
      )}

      {/* L1C: Gentle caption scrim — center image kept bright (was heavy full-frame wash + radial vignette) */}
      <AbsoluteFill
        style={{
          background:
            "linear-gradient(to bottom, rgba(5, 8, 20, 0.66) 0%, rgba(5, 8, 20, 0) 24%, rgba(5, 8, 20, 0) 60%, rgba(5, 8, 20, 0.78) 100%)",
        }}
      />
      <AbsoluteFill
        style={{
          backgroundImage: `linear-gradient(${theme.gridColor} 1px, transparent 1px), linear-gradient(90deg, ${theme.gridColor} 1px, transparent 1px)`,
          backgroundSize: `${theme.gridSize}px ${theme.gridSize}px`,
          pointerEvents: "none",
        }}
      />

      {/* L5A: Manga Speed-Lines Impulse on Hook / Stat Beats */}
      {showSpeedLines && <SpeedLines accentColor={theme.accent} />}

      {/* Instructional Slide Layout */}
      {isSlide && (
        <AbsoluteFill
          style={{
            background: "rgba(5, 8, 20, 0.7)",
            padding: isPortrait ? "54px 28px" : "56px 72px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            gap: 18,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div style={{ width: 6, height: 34, borderRadius: 4, backgroundColor: theme.accent }} />
            <div
              style={{
                color: "#f8fafc",
                fontSize: isPortrait ? 28 : 38,
                fontWeight: 800,
                fontFamily: theme.fontFamily,
                lineHeight: 1.2,
              }}
            >
              {rawTitle}
            </div>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12, paddingLeft: 18 }}>
            {slideBullets.map((line, i) => {
              const opacity = interpolate(frame, [i * 10, i * 10 + 12], [0, 1], {
                extrapolateLeft: "clamp",
                extrapolateRight: "clamp",
              });
              return (
                <div
                  key={i}
                  style={{
                    opacity,
                    color: "#e2e8f0",
                    fontSize: isPortrait ? 18 : 24,
                    fontFamily: theme.fontFamily,
                    lineHeight: 1.4,
                    display: "flex",
                    alignItems: "flex-start",
                    gap: 10,
                  }}
                >
                  <span style={{ color: theme.accent, fontWeight: 700 }}>&bull;</span>
                  <span>{line}</span>
                </div>
              );
            })}
          </div>
        </AbsoluteFill>
      )}

      {/* L2 & L3: 5-Layer Motion-Design Overlays (Video / Reel Mode) */}
      {!isSlide && (
        <AbsoluteFill
          style={{
            padding: isPortrait ? "58px 28px 180px" : "44px 56px 120px",
            display: "flex",
            flexDirection: "column",
            justifyContent: isPortrait ? "flex-start" : "space-between",
            gap: 16,
            pointerEvents: "none",
          }}
        >
          {/* Top Eyebrow + Scene Progress Line (FILLS 0 -> 100%) */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 12,
              opacity: enterSpring,
            }}
          >
            <div
              style={{
                padding: "5px 12px",
                borderRadius: 999,
                background: `${theme.accent}26`,
                border: `1px solid ${theme.accent}70`,
                color: "#e0f2fe",
                fontSize: isPortrait ? 12 : 13,
                fontWeight: 800,
                letterSpacing: 1.8,
                fontFamily: "Inter, system-ui, sans-serif",
              }}
            >
              {`0${sceneIndex + 1} / 0${Math.max(1, totalScenes)}`}
            </div>
            <div
              style={{
                flex: 1,
                maxWidth: 160,
                height: 3,
                borderRadius: 3,
                background: "rgba(148, 163, 184, 0.2)",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: `${progressPct}%`,
                  height: "100%",
                  background: `linear-gradient(90deg, ${theme.accent}, ${theme.accent2})`,
                }}
              />
            </div>
          </div>

          {/* L2 Hero Block */}
          <div
            style={{
              opacity: enterSpring,
              transform: `translateY(${Math.round(interpolate(enterSpring, [0, 1], [16, 0]))}px)`,
              maxWidth: isPortrait ? "100%" : mascotLayout === "hidden" ? "86%" : "64%",
            }}
          >
            {archetype === "stat" && statBadges.length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginBottom: 16 }}>
                {statBadges.map((stat, si) => {
                  const statSpring = spring({
                    frame: Math.max(0, frame - si * 5),
                    fps,
                    config: { damping: 18, stiffness: 160, overshootClamping: true },
                  });
                  return (
                    <div
                      key={stat}
                      style={{
                        transform: `scale(${interpolate(statSpring, [0, 1], [0.88, 1])})`,
                        padding: isPortrait ? "12px 20px" : "14px 24px",
                        borderRadius: 16,
                        background: `linear-gradient(135deg, ${theme.accent}40, ${theme.accent2}38)`,
                        border: `1.5px solid ${theme.accent}88`,
                        color: "#ffffff",
                        fontSize: isPortrait ? 34 : 44,
                        fontWeight: 900,
                        fontFamily: theme.fontFamily,
                        boxShadow: "0 12px 28px rgba(0, 0, 0, 0.45)",
                      }}
                    >
                      <AnimatedStatValue token={stat} progress={countProgress} />
                    </div>
                  );
                })}
              </div>
            )}

            <h2
              style={{
                margin: 0,
                color: "#f8fafc",
                fontSize: isPortrait ? 33 : 44,
                fontWeight: 900,
                letterSpacing: "-0.02em",
                lineHeight: 1.15,
                fontFamily: theme.fontFamily,
                textShadow: "0 6px 24px rgba(0, 0, 0, 0.72)",
              }}
            >
              {rawTitle}
            </h2>

            {/* L3 Supporting Cards (CASCADE Staggered Reveal) */}
            {(archetype === "pills" || archetype === "workflow") && featurePills.length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginTop: 16 }}>
                {featurePills.map((pill, pi) => {
                  const pSpring = spring({
                    frame: Math.max(0, frame - (pi + 1) * 5),
                    fps,
                    config: { damping: 20, stiffness: 160, overshootClamping: true },
                  });
                  return (
                    <div
                      key={pill}
                      style={{
                        opacity: pSpring,
                        transform: `translateY(${Math.round(interpolate(pSpring, [0, 1], [12, 0]))}px)`,
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        padding: "9px 15px",
                        borderRadius: 12,
                        background: "rgba(9, 13, 24, 0.78)",
                        border: `1px solid ${theme.accent}44`,
                        color: "#e2e8f0",
                        fontSize: isPortrait ? 15 : 17,
                        fontWeight: 700,
                        fontFamily: theme.fontFamily,
                      }}
                    >
                      <span style={{ width: 7, height: 7, borderRadius: 99, backgroundColor: theme.accent }} />
                      <span>{pill}</span>
                    </div>
                  );
                })}
              </div>
            )}

            {archetype === "cta" && (
              <div
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 10,
                  marginTop: 16,
                  padding: "10px 22px",
                  borderRadius: 999,
                  background: `linear-gradient(90deg, ${theme.accent}, ${theme.accent2})`,
                  color: "#ffffff",
                  fontSize: isPortrait ? 16 : 18,
                  fontWeight: 800,
                  letterSpacing: 0.4,
                  fontFamily: theme.fontFamily,
                  boxShadow: `0 10px 26px ${theme.accent}55`,
                }}
              >
                <span>Register &amp; Build Today</span>
                <span>&rarr;</span>
              </div>
            )}
          </div>
        </AbsoluteFill>
      )}

      {/* L4: Full-Screen Data Info Bar on [NO AVATAR] scenes */}
      {!isSlide && mascotLayout === "hidden" && tickerText && (
        <div
          style={{
            position: "absolute",
            bottom: isPortrait ? "21%" : 28,
            left: isPortrait ? 28 : 56,
            right: isPortrait ? 28 : 56,
            padding: "8px 14px",
            borderRadius: 10,
            background: "rgba(5, 8, 20, 0.72)",
            borderLeft: `3px solid ${theme.accent}`,
            color: "#cbd5e1",
            fontSize: isPortrait ? 12 : 13,
            fontWeight: 700,
            letterSpacing: 1.1,
            textTransform: "uppercase",
            fontFamily: "Inter, system-ui, sans-serif",
            overflow: "hidden",
            whiteSpace: "nowrap",
            textOverflow: "ellipsis",
            pointerEvents: "none",
          }}
        >
          {tickerText}
        </div>
      )}

      {/* Director-Guided Stabilized Anime Presenter Mascot (hidden on pure B-roll rotation scenes) */}
      {!isSlide && mascotLayout !== "hidden" && (
        <AnimeMascot
          persona={avatarPersona}
          emotion={mascotEmotion}
          layout={mascotLayout}
          isSpeaking={isSpeaking}
          mascotSprites={mascotSprites}
        />
      )}

      {/* Word-Synced Pop Captions */}
      {burnSubtitles && scene.narration && (
        <Subtitles
          text={scene.narration}
          wordTimings={scene.word_timings}
          hasAvatarOverlay={hasAvatarOverlay && mascotLayout !== "hidden"}
        />
      )}

      {/* L5B: Theme Transition Flash / Grid Wipe Overlay */}
      {flashOpacity > 0 && (
        <AbsoluteFill style={{ backgroundColor: "#ffffff", opacity: flashOpacity, pointerEvents: "none" }} />
      )}
      {wipeX >= 0 && (
        <div
          style={{
            position: "absolute",
            top: 0,
            bottom: 0,
            left: wipeX - 18,
            width: 36,
            background: `linear-gradient(90deg, transparent, ${theme.accent}66, transparent)`,
            pointerEvents: "none",
          }}
        />
      )}
    </AbsoluteFill>
  );
};
