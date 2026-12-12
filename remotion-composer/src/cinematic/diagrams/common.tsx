import React, { useEffect, useId, useState } from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  continueRender,
  delayRender,
  interpolate,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

import { loadSpaceGrotesk } from "../../lib/localFonts";
import { resolveAsset } from "../../lib/resolveAsset";
import type { CinematicTone } from "../types";

export const { fontFamily } = loadSpaceGrotesk(["400", "500", "700"]);

export const DEFAULT_ACCENT = "#86d8ff";
export const INK = "#f6f4ee";
export const INK_MUTED = "rgba(246,244,238,0.74)";
export const INK_FAINT = "rgba(246,244,238,0.42)";
export const HAIRLINE = "rgba(246,244,238,0.16)";
export const FRAME_W = 1920;
export const FRAME_H = 1080;
/** Burned captions sit in the bottom band; keep diagrams above it. */
export const CAPTION_SAFE = 180;

export const EASE_OUT = Easing.bezier(0.22, 1, 0.36, 1);
export const EASE_IN_OUT = Easing.bezier(0.65, 0, 0.35, 1);

export const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value));

/** 0..1 progress of `frame` through [start, end], clamped and eased. */
export const prog = (
  frame: number,
  start: number,
  end: number,
  easing: (t: number) => number = EASE_OUT,
): number =>
  interpolate(frame, [start, Math.max(start + 1, end)], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing,
  });

export interface DiagramClock {
  frame: number;
  duration: number;
  /** Builds finish by this frame (~70% of the scene) and then hold. */
  active: number;
}

export const useDiagramClock = (): DiagramClock => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  return {
    frame,
    duration: durationInFrames,
    active: Math.max(24, Math.round(durationInFrames * 0.7)),
  };
};

/** Deterministic 0..1 pseudo-random value for a seed. */
export const hash01 = (seed: number): number => {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return x - Math.floor(x);
};

export const hashString = (text: string): number => {
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
};

/** A finite number from loosely typed data, else the fallback. */
export const num = (value: unknown, fallback: number): number => {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value))) {
    return Number(value);
  }
  return fallback;
};

export const str = (value: unknown, fallback = ""): string =>
  typeof value === "string" ? value : typeof value === "number" ? String(value) : fallback;

export const list = <T,>(value: unknown): T[] => (Array.isArray(value) ? (value as T[]) : []);

/** Locale-independent thousands grouping (headless Chrome locale varies). */
export const formatNumber = (value: number, decimals: number): string => {
  const fixed = Math.abs(value).toFixed(decimals);
  const [whole, frac] = fixed.split(".");
  const grouped = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const sign = value < 0 && Number(fixed) !== 0 ? "-" : "";
  return `${sign}${grouped}${frac ? `.${frac}` : ""}`;
};

/** Rough rendered width of a Space Grotesk string, for layout decisions. */
export const textWidth = (text: string, fontSize: number, tracking = 0): number =>
  text.length * fontSize * (0.56 + tracking);

/**
 * Natural size of an image, holding the frame until it is known so the first
 * captured frame already has the final layout.
 */
export const useImageSize = (src: string | undefined): { w: number; h: number } | null => {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [handle] = useState(() => (src ? delayRender(`Measuring diagram image ${src}`) : null));

  useEffect(() => {
    if (!src || handle === null) return undefined;
    let done = false;
    const finish = (next: { w: number; h: number } | null) => {
      if (done) return;
      done = true;
      if (next) setSize(next);
      // Released after React commits the measured layout.
      requestAnimationFrame(() => continueRender(handle));
    };
    const img = new Image();
    img.onload = () => finish({ w: img.naturalWidth || 1, h: img.naturalHeight || 1 });
    img.onerror = () => finish(null);
    img.src = resolveAsset(src);
    return () => {
      done = true;
      continueRender(handle);
    };
  }, [src, handle]);

  return size;
};

/** Contain-fit rectangle of an image of `size` inside the frame. */
export const containRect = (size: { w: number; h: number }) => {
  const scale = Math.min(FRAME_W / size.w, FRAME_H / size.h);
  const w = size.w * scale;
  const h = size.h * scale;
  return { x: (FRAME_W - w) / 2, y: (FRAME_H - h) / 2, w, h };
};

const TONE_CORE: Record<CinematicTone, string> = {
  cold: "rgba(10,20,32,0.92)",
  steel: "rgba(14,18,24,0.92)",
  void: "rgba(4,6,9,0.95)",
  neutral: "rgba(16,16,18,0.92)",
};

/** Film grain: animated fractal noise, seeded by frame so it is deterministic. */
export const Grain: React.FC<{ opacity?: number }> = ({ opacity = 0.07 }) => {
  const frame = useCurrentFrame();
  const id = useId().replace(/:/g, "");
  return (
    <AbsoluteFill style={{ pointerEvents: "none", opacity, mixBlendMode: "screen" }}>
      <svg width="100%" height="100%">
        <filter id={`grain-${id}`}>
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.9"
            numOctaves={2}
            seed={frame % 7}
            stitchTiles="stitch"
          />
          <feColorMatrix type="saturate" values="0" />
        </filter>
        <rect width="100%" height="100%" filter={`url(#grain-${id})`} />
      </svg>
    </AbsoluteFill>
  );
};

/** Faint deterministic star field for the space diagrams. */
export const Starfield: React.FC<{ count?: number; seed?: number }> = ({
  count = 140,
  seed = 7,
}) => {
  const frame = useCurrentFrame();
  return (
    <svg
      width={FRAME_W}
      height={FRAME_H}
      viewBox={`0 0 ${FRAME_W} ${FRAME_H}`}
      style={{ position: "absolute", inset: 0 }}
    >
      {new Array(count).fill(0).map((_, i) => {
        const x = hash01(seed + i * 3.1) * FRAME_W;
        const y = hash01(seed + i * 7.7) * FRAME_H;
        const base = 0.08 + hash01(seed + i * 1.3) * 0.32;
        const twinkle = 0.75 + 0.25 * Math.sin(frame * 0.05 + i);
        const r = 0.5 + hash01(seed + i * 5.9) * 1.0;
        return <circle key={i} cx={x} cy={y} r={r} fill={INK} opacity={base * twinkle} />;
      })}
    </svg>
  );
};

/**
 * Shared ground for every diagram: dark tone plate (optionally over a dimmed
 * backdrop still), scan lines, vignette, grain; fades in and out.
 */
export const DiagramPlate: React.FC<{
  tone?: CinematicTone;
  backdropSrc?: string;
  children: React.ReactNode;
}> = ({ tone = "cold", backdropSrc, children }) => {
  const { frame, duration } = useDiagramClock();
  const opacity = Math.min(
    prog(frame, 0, 10, Easing.linear),
    1 - prog(frame, duration - 14, duration, Easing.linear),
  );
  return (
    <AbsoluteFill style={{ backgroundColor: "#020407", fontFamily }}>
      <AbsoluteFill style={{ opacity }}>
        {backdropSrc ? (
          <Img
            src={resolveAsset(backdropSrc)}
            style={{
              position: "absolute",
              width: "100%",
              height: "100%",
              objectFit: "cover",
              transform: "scale(1.08)",
              filter: "blur(6px) brightness(0.32) saturate(0.55)",
            }}
          />
        ) : null}
        <AbsoluteFill
          style={{
            background: `radial-gradient(ellipse at 50% 44%, ${TONE_CORE[tone]} 0%, rgba(2,4,8,0.96) 62%, rgba(0,0,0,1) 100%)`,
            opacity: backdropSrc ? 0.82 : 1,
          }}
        />
        <AbsoluteFill
          style={{
            background:
              "repeating-linear-gradient(180deg, rgba(255,255,255,0.022) 0px, rgba(255,255,255,0.022) 1px, transparent 2px, transparent 6px)",
            opacity: 0.5,
          }}
        />
        {children}
        <AbsoluteFill
          style={{
            background:
              "radial-gradient(ellipse at center, transparent 58%, rgba(0,0,0,0.55) 100%)",
            pointerEvents: "none",
          }}
        />
        <Grain />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

/** Small uppercase caption line at the top of the frame. */
export const Kicker: React.FC<{ text?: string; accent: string }> = ({ text, accent }) => {
  const { frame } = useDiagramClock();
  if (!text) return null;
  const t = prog(frame, 4, 22);
  return (
    <div
      style={{
        position: "absolute",
        top: 78,
        left: 0,
        right: 0,
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
        gap: 18,
        opacity: t,
        transform: `translateY(${(1 - t) * -8}px)`,
        fontFamily,
        fontSize: 24,
        fontWeight: 500,
        letterSpacing: "0.28em",
        textTransform: "uppercase",
        color: INK_MUTED,
        textShadow: "0 1px 3px rgba(0,0,0,0.8)",
      }}
    >
      <span style={{ width: 36 * t, height: 1, background: accent, boxShadow: `0 0 10px ${accent}` }} />
      <span>{text}</span>
      <span style={{ width: 36 * t, height: 1, background: accent, boxShadow: `0 0 10px ${accent}` }} />
    </div>
  );
};

/** "Source: <name>" citation, bottom-right above the caption band. */
export const SourceLine: React.FC<{ name?: string }> = ({ name }) => {
  const { frame } = useDiagramClock();
  if (!name) return null;
  return (
    <div
      style={{
        position: "absolute",
        right: 96,
        bottom: CAPTION_SAFE + 18,
        opacity: prog(frame, 16, 34) * 0.9,
        fontFamily,
        fontSize: 22,
        fontWeight: 400,
        letterSpacing: "0.06em",
        color: INK_FAINT,
        textShadow: "0 1px 2px rgba(0,0,0,0.85)",
      }}
    >
      {`Source: ${name}`}
    </div>
  );
};

/**
 * SVG glow filter; reference with `url(#<id>)`. The region is in frame units:
 * the default bounding-box region is empty for a horizontal line, which would
 * make the filtered line vanish.
 */
export const GlowFilter: React.FC<{ id: string; blur?: number }> = ({ id, blur = 4 }) => (
  <filter id={id} filterUnits="userSpaceOnUse" x={-200} y={-200} width={FRAME_W + 400} height={FRAME_H + 400}>
    <feGaussianBlur stdDeviation={blur} result="blur" />
    <feMerge>
      <feMergeNode in="blur" />
      <feMergeNode in="SourceGraphic" />
    </feMerge>
  </filter>
);
