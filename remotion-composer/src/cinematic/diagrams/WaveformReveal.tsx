import React, { useId } from "react";
import { AbsoluteFill, Easing, Img } from "remotion";

import { resolveAsset } from "../../lib/resolveAsset";
import type { WaveformRevealDiagram } from "../types";
import {
  CAPTION_SAFE,
  FRAME_H,
  FRAME_W,
  GlowFilter,
  INK,
  INK_MUTED,
  fontFamily,
  prog,
  str,
  useDiagramClock,
} from "./common";

const SCAN_ROWS = 72;
const WAVE_STEP = 6;

/** Deterministic "audio": layered sines under a slowly breathing envelope. */
const waveY = (x: number, frame: number, amplitude: number): number => {
  const t = x / FRAME_W;
  const envelope = 0.35 + 0.65 * Math.abs(Math.sin(t * Math.PI * 3.2 + 0.6)) * (0.6 + 0.4 * Math.sin(t * 19 + frame * 0.05));
  const carrier =
    Math.sin(x * 0.085 + frame * 0.32) * 0.55 +
    Math.sin(x * 0.031 - frame * 0.11) * 0.3 +
    Math.sin(x * 0.197 + frame * 0.57) * 0.15;
  return carrier * envelope * amplitude;
};

/**
 * An audio waveform sweeps across, then reads the picture out line by line:
 * the waveform rides the scan edge down while the image decodes behind it.
 */
export const WaveformReveal: React.FC<{
  diagram: WaveformRevealDiagram;
  src?: string;
  accent: string;
}> = ({ diagram, src, accent }) => {
  const { frame, duration, active } = useDiagramClock();
  const id = useId().replace(/:/g, "");
  const label = str(diagram.label);

  // The waveform crosses the frame and holds a beat before it starts reading.
  const sweep = prog(frame, 2, active * 0.34, Easing.bezier(0.45, 0, 0.55, 1));
  const decodeStart = active * 0.44;
  const decodeEnd = active * 0.97;
  const decode = src ? prog(frame, decodeStart, decodeEnd, Easing.linear) : 0;
  const rows = Math.floor(decode * SCAN_ROWS);
  const edgeY = (rows / SCAN_ROWS) * FRAME_H;
  const dock = src ? prog(frame, decodeStart - 6, decodeStart + 14, Easing.bezier(0.65, 0, 0.35, 1)) : 0;
  const waveCenter = FRAME_H * 0.46 + (edgeY - FRAME_H * 0.46) * dock;
  const amplitude = 130 - 92 * dock;
  const waveOut = src ? 1 - prog(frame, decodeEnd - 4, decodeEnd + 16, Easing.linear) : 1;
  const kenBurns = 1 + 0.06 * prog(frame, decodeStart, duration, Easing.bezier(0.33, 0, 0.67, 1));
  const done = decode >= 1;

  const points: string[] = [];
  for (let x = 0; x <= FRAME_W * sweep; x += WAVE_STEP) {
    points.push(`${x},${(waveCenter + waveY(x, frame, amplitude)).toFixed(1)}`);
  }

  const imageStyle: React.CSSProperties = {
    position: "absolute",
    width: "100%",
    height: "100%",
  };

  return (
    <>
      {src ? (
        <AbsoluteFill style={{ transform: `scale(${kenBurns})` }}>
          <AbsoluteFill style={{ clipPath: `inset(0 0 ${100 - (edgeY / FRAME_H) * 100}% 0)` }}>
            <Img
              src={resolveAsset(src)}
              style={{ ...imageStyle, objectFit: "cover", transform: "scale(1.15)", filter: "blur(28px) brightness(0.4) saturate(0.8)" }}
            />
            <Img
              src={resolveAsset(src)}
              style={{ ...imageStyle, objectFit: "contain", filter: "contrast(1.05) saturate(0.9) brightness(0.96)" }}
            />
            {/* Freshly decoded rows glow, then settle. */}
            <AbsoluteFill
              style={{
                background: `linear-gradient(180deg, transparent ${Math.max(0, edgeY - 90)}px, ${accent}38 ${edgeY}px)`,
                mixBlendMode: "screen",
                opacity: done ? 0 : 1,
              }}
            />
          </AbsoluteFill>
        </AbsoluteFill>
      ) : null}

      <svg width={FRAME_W} height={FRAME_H} viewBox={`0 0 ${FRAME_W} ${FRAME_H}`} style={{ position: "absolute", inset: 0 }}>
        <defs>
          <GlowFilter id={`glow-${id}`} blur={5} />
        </defs>
        {src && decode > 0 && !done ? (
          <line x1={0} y1={edgeY} x2={FRAME_W} y2={edgeY} stroke={accent} strokeWidth={1.5} opacity={0.85} filter={`url(#glow-${id})`} />
        ) : null}
        <polyline
          points={points.join(" ")}
          fill="none"
          stroke={accent}
          strokeWidth={2.2}
          strokeLinejoin="round"
          opacity={waveOut * (0.55 + 0.45 * (1 - dock))}
          filter={`url(#glow-${id})`}
        />
        {sweep < 1 && points.length ? (
          <circle
            cx={FRAME_W * sweep}
            cy={waveCenter + waveY(FRAME_W * sweep, frame, amplitude)}
            r={5}
            fill={INK}
            filter={`url(#glow-${id})`}
          />
        ) : null}
      </svg>

      {/* Readout: what is being decoded and how far along it is. */}
      <div
        style={{
          position: "absolute",
          left: 96,
          bottom: CAPTION_SAFE + 18,
          display: "flex",
          alignItems: "baseline",
          gap: 22,
          fontFamily,
          // Gone once the picture is whole, so nothing sits over the image.
          opacity: prog(frame, 6, 24) * (src ? 1 - prog(frame, decodeEnd + 8, decodeEnd + 24) : 1),
          textShadow: "0 1px 3px rgba(0,0,0,0.9)",
        }}
      >
        <span style={{ fontSize: 22, letterSpacing: "0.3em", color: accent, fontWeight: 500 }}>
          {!src ? "SIGNAL" : done ? "DECODED" : decode > 0 ? "DECODING" : "RECEIVING"}
        </span>
        {src && decode > 0 ? (
          <span style={{ fontSize: 22, letterSpacing: "0.12em", color: INK, fontVariantNumeric: "tabular-nums" }}>
            {`${String(Math.round(decode * 100)).padStart(3, "0")}%`}
          </span>
        ) : null}
        {label ? (
          <span style={{ fontSize: 26, letterSpacing: "0.04em", color: INK_MUTED }}>{label}</span>
        ) : null}
      </div>
    </>
  );
};
