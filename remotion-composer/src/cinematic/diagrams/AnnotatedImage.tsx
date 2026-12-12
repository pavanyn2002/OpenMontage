import React from "react";
import { AbsoluteFill, Easing, Img } from "remotion";

import { resolveAsset } from "../../lib/resolveAsset";
import type { AnnotatedImageDiagram, ImageAnnotation } from "../types";
import {
  CAPTION_SAFE,
  FRAME_H,
  FRAME_W,
  INK,
  clamp,
  containRect,
  fontFamily,
  list,
  num,
  prog,
  str,
  textWidth,
  useDiagramClock,
  useImageSize,
} from "./common";

const LABEL_SIZE = 30;
const ELBOW = 64;
const RUN = 74;
const EDGE = 64;

interface Callout {
  cx: number;
  cy: number;
  radius: number;
  /** One line, or two when one would run off the frame. */
  lines: string[];
  start: { x: number; y: number };
  elbow: { x: number; y: number };
  end: { x: number; y: number };
  side: 1 | -1;
}

const PUSH = 0.06;
const LINE_HEIGHT = 36;

/** Split a label into two lines at the space nearest its middle. */
const twoLines = (label: string): string[] => {
  const spaces = [...label.matchAll(/ /g)].map((m) => m.index ?? 0);
  if (!spaces.length) return [label];
  const cut = spaces.reduce((best, i) => (Math.abs(i - label.length / 2) < Math.abs(best - label.length / 2) ? i : best));
  return [label.slice(0, cut), label.slice(cut + 1)];
};

/**
 * Leader from the circle's rim out to a label that stays inside the frame,
 * checked where the push-in (scale about `focus`) finally carries it.
 */
const layoutCallout = (
  a: ImageAnnotation,
  rect: ReturnType<typeof containRect>,
  focusX: number,
): Callout => {
  const cx = rect.x + clamp(num(a.x, 0.5), 0, 1) * rect.w;
  const cy = rect.y + clamp(num(a.y, 0.5), 0, 1) * rect.h;
  const radius = clamp(num(a.r, 0.08), 0.02, 0.4) * FRAME_H;
  const label = str(a.label);
  const finalX = (x: number) => focusX + (x - focusX) * (1 + PUSH);
  const fits = (side: 1 | -1, lines: string[]) => {
    const width = Math.max(...lines.map((l) => textWidth(l, LABEL_SIZE, 0.02)));
    const reach = radius * 0.707 + ELBOW + RUN + 14 + width;
    return side === -1 ? finalX(cx - reach) >= EDGE : finalX(cx + reach) <= FRAME_W - EDGE;
  };
  // Preferred side (away from the centre) on one line, then on two, then flipped.
  const preferred: 1 | -1 = cx < FRAME_W / 2 ? -1 : 1;
  const options: Array<[1 | -1, string[]]> = [
    [preferred, [label]],
    [preferred, twoLines(label)],
    [preferred === 1 ? -1 : 1, [label]],
    [preferred === 1 ? -1 : 1, twoLines(label)],
  ];
  const [side, lines] = options.find(([sd, ls]) => fits(sd, ls)) ?? options[1];
  // Leaders rise unless that would leave the top of the frame.
  const up = cy - radius * 0.707 - ELBOW > 130;
  const vy = up ? -1 : 1;
  const start = { x: cx + side * radius * 0.707, y: cy + vy * radius * 0.707 };
  const elbow = { x: start.x + side * ELBOW, y: clamp(start.y + vy * ELBOW, 120, FRAME_H - CAPTION_SAFE - 20) };
  const end = { x: elbow.x + side * RUN, y: elbow.y };
  return { cx, cy, radius, lines, start, elbow, end, side };
};

/** The image with a slow push-in; circles, leaders and labels drawn on in turn. */
export const AnnotatedImage: React.FC<{
  diagram: AnnotatedImageDiagram;
  src?: string;
  accent: string;
}> = ({ diagram, src, accent }) => {
  const { frame, duration, active } = useDiagramClock();
  const size = useImageSize(src);
  const annotations = list<ImageAnnotation>(diagram.annotations).filter(
    (a) => a && typeof a === "object",
  );
  const rect = size ? containRect(size) : { x: 0, y: 0, w: FRAME_W, h: FRAME_H };
  // Push in toward the annotations' centroid.
  const points = annotations.map((a) => ({
    x: rect.x + clamp(num(a.x, 0.5), 0, 1) * rect.w,
    y: rect.y + clamp(num(a.y, 0.5), 0, 1) * rect.h,
  }));
  const focusX = points.length ? points.reduce((s, p) => s + p.x, 0) / points.length : FRAME_W / 2;
  const focusY = points.length ? points.reduce((s, p) => s + p.y, 0) / points.length : FRAME_H / 2;
  const callouts = annotations.map((a) => layoutCallout(a, rect, focusX));
  const push = 1 + PUSH * prog(frame, 0, duration, Easing.bezier(0.33, 0, 0.67, 1));
  const n = Math.max(1, callouts.length);
  const slot = (active * 0.84) / n;

  return (
    <AbsoluteFill style={{ transform: `scale(${push})`, transformOrigin: `${focusX}px ${focusY}px` }}>
      {src ? (
        <>
          <Img
            src={resolveAsset(src)}
            style={{
              position: "absolute",
              width: "100%",
              height: "100%",
              objectFit: "cover",
              transform: "scale(1.15)",
              filter: "blur(28px) brightness(0.36) saturate(0.75)",
            }}
          />
          <Img
            src={resolveAsset(src)}
            style={{
              position: "absolute",
              width: "100%",
              height: "100%",
              objectFit: "contain",
              filter: "contrast(1.04) saturate(0.85) brightness(0.84)",
            }}
          />
        </>
      ) : null}
      <AbsoluteFill style={{ background: "rgba(2,4,8,0.12)" }} />

      <svg width={FRAME_W} height={FRAME_H} viewBox={`0 0 ${FRAME_W} ${FRAME_H}`} style={{ position: "absolute", inset: 0 }}>
        {size
          ? callouts.map((c, i) => {
              const t0 = active * 0.12 + i * slot;
              const ring = prog(frame, t0, t0 + Math.min(24, slot * 0.45), Easing.bezier(0.65, 0, 0.35, 1));
              const lead = prog(frame, t0 + slot * 0.3, t0 + slot * 0.3 + Math.min(14, slot * 0.3), Easing.linear);
              const text = prog(frame, t0 + slot * 0.5, t0 + slot * 0.5 + 14);
              const anchor = c.side === 1 ? "start" : "end";
              // Lines centre on the leader; the index number sits above them.
              const firstBaseline = c.end.y + 11 - ((c.lines.length - 1) * LINE_HEIGHT) / 2;
              return (
                <g key={i}>
                  <circle
                    cx={c.cx}
                    cy={c.cy}
                    r={c.radius}
                    fill="none"
                    stroke="rgba(2,4,8,0.55)"
                    strokeWidth={5}
                    opacity={ring}
                  />
                  <circle
                    cx={c.cx}
                    cy={c.cy}
                    r={c.radius}
                    fill="none"
                    stroke={accent}
                    strokeWidth={2}
                    pathLength={1}
                    strokeDasharray="1 1"
                    strokeDashoffset={1 - ring}
                    transform={`rotate(-90 ${c.cx} ${c.cy})`}
                    style={{ filter: `drop-shadow(0 0 6px ${accent})` }}
                  />
                  <polyline
                    points={`${c.start.x},${c.start.y} ${c.elbow.x},${c.elbow.y} ${c.end.x},${c.end.y}`}
                    fill="none"
                    stroke={accent}
                    strokeWidth={1.4}
                    pathLength={1}
                    strokeDasharray="1 1"
                    strokeDashoffset={1 - lead}
                  />
                  <circle cx={c.end.x} cy={c.end.y} r={3} fill={accent} opacity={lead >= 1 ? 1 : 0} />
                  <text
                    x={c.end.x + c.side * 14}
                    y={firstBaseline - 29}
                    textAnchor={anchor}
                    fill={accent}
                    fontFamily={fontFamily}
                    fontSize={18}
                    fontWeight={500}
                    letterSpacing="0.24em"
                    opacity={text}
                    paintOrder="stroke"
                    stroke="rgba(2,4,8,0.8)"
                    strokeWidth={4}
                  >
                    {String(i + 1).padStart(2, "0")}
                  </text>
                  <text
                    x={c.end.x + c.side * 14}
                    y={firstBaseline}
                    textAnchor={anchor}
                    fill={INK}
                    fontFamily={fontFamily}
                    fontSize={LABEL_SIZE}
                    fontWeight={500}
                    letterSpacing="0.02em"
                    opacity={text}
                    paintOrder="stroke"
                    stroke="rgba(2,4,8,0.82)"
                    strokeWidth={6}
                  >
                    {c.lines.map((line, k) => (
                      <tspan key={k} x={c.end.x + c.side * 14} dy={k === 0 ? 0 : LINE_HEIGHT}>
                        {line}
                      </tspan>
                    ))}
                  </text>
                </g>
              );
            })
          : null}
      </svg>
    </AbsoluteFill>
  );
};
