import React, { useId } from "react";
import { Easing } from "remotion";

import type { TimelineDiagram, TimelineEvent } from "../types";
import {
  FRAME_H,
  FRAME_W,
  GlowFilter,
  HAIRLINE,
  INK,
  INK_MUTED,
  clamp,
  fontFamily,
  list,
  num,
  prog,
  str,
  useDiagramClock,
} from "./common";

const AXIS_Y = 470;
const X0 = 220;
const X1 = 1700;
const LABEL_W = 250;

/**
 * Event positions as 0..1 along the axis: proportional to the year when every
 * year is numeric, but never closer than a label's width; else evenly spaced.
 */
const positions = (events: TimelineEvent[]): number[] => {
  const n = events.length;
  if (n === 1) return [0.5];
  const years = events.map((e) => num(e.year, NaN));
  const even = events.map((_, i) => i / (n - 1));
  const span = years[n - 1] - years[0];
  if (years.some((y) => !Number.isFinite(y)) || !(span > 0)) return even;
  const raw = years.map((y) => clamp((y - years[0]) / span, 0, 1));
  const minGap = Math.min((LABEL_W + 20) / (X1 - X0), 1 / (n - 1));
  const out: number[] = [];
  raw.forEach((p, i) => out.push(i === 0 ? 0 : Math.max(p, out[i - 1] + minGap)));
  const last = out[n - 1];
  return last > 1 ? out.map((p) => p / last) : out;
};

/** Axis with events appearing as a marker travels to the highlighted one. */
export const Timeline: React.FC<{ diagram: TimelineDiagram; accent: string }> = ({
  diagram,
  accent,
}) => {
  const { frame, active } = useDiagramClock();
  const id = useId().replace(/:/g, "");
  const events = list<TimelineEvent>(diagram.events).filter((e) => e && typeof e === "object").slice(0, 9);
  const n = events.length;
  const pos = positions(events);
  const target = clamp(Math.round(num(diagram.highlight_index, n - 1)), 0, Math.max(0, n - 1));
  const xAt = (p: number) => X0 + (X1 - X0) * p;

  const axisIn = prog(frame, 2, active * 0.22, Easing.bezier(0.65, 0, 0.35, 1));
  const travelStart = active * 0.2;
  const travelEnd = active * 0.95;
  const travel = prog(frame, travelStart, travelEnd, Easing.bezier(0.45, 0, 0.55, 1));
  const markerP = (pos[0] ?? 0) + ((pos[target] ?? 0) - (pos[0] ?? 0)) * travel;
  const arrived = prog(frame, travelEnd, travelEnd + 22, Easing.linear);

  // Events up to the target appear as the marker reaches them; any after it
  // follow in sequence once it has arrived.
  const appearAt = (i: number): number => {
    if (i <= target) {
      const span = (pos[target] ?? 0) - (pos[0] ?? 0);
      const frac = span > 0 ? ((pos[i] ?? 0) - (pos[0] ?? 0)) / span : 0;
      return travelStart + frac * (travelEnd - travelStart) * 0.92;
    }
    return travelEnd * 0.8 + (i - target) * 8;
  };

  return (
    <>
      <svg width={FRAME_W} height={FRAME_H} viewBox={`0 0 ${FRAME_W} ${FRAME_H}`} style={{ position: "absolute", inset: 0 }}>
        <defs>
          <GlowFilter id={`glow-${id}`} blur={5} />
          <linearGradient id={`axis-${id}`} x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor={INK} stopOpacity={0} />
            <stop offset="8%" stopColor={INK} stopOpacity={0.22} />
            <stop offset="92%" stopColor={INK} stopOpacity={0.22} />
            <stop offset="100%" stopColor={INK} stopOpacity={0} />
          </linearGradient>
        </defs>
        <rect x={X0 - 120} y={AXIS_Y - 0.75} width={(X1 - X0 + 240) * axisIn} height={1.5} fill={`url(#axis-${id})`} />
        <line
          x1={xAt(pos[0] ?? 0)}
          y1={AXIS_Y}
          x2={xAt(markerP)}
          y2={AXIS_Y}
          stroke={accent}
          strokeWidth={2.5}
          opacity={travel > 0 ? 0.9 : 0}
          filter={`url(#glow-${id})`}
        />
        {events.map((_, i) => {
          const t = prog(frame, appearAt(i), appearAt(i) + 14);
          const x = xAt(pos[i]);
          const hit = i === target;
          return (
            <g key={i} opacity={t}>
              <line x1={x} y1={AXIS_Y - 16} x2={x} y2={AXIS_Y} stroke={hit ? accent : INK} strokeWidth={1.5} strokeOpacity={hit ? 1 : 0.45} />
              <circle cx={x} cy={AXIS_Y} r={hit ? 6 : 4.5} fill={hit ? accent : INK} opacity={hit ? 1 : 0.85} />
            </g>
          );
        })}
        {n > 0 && travel > 0 ? (
          <>
            <circle cx={xAt(markerP)} cy={AXIS_Y} r={18} fill="none" stroke={accent} strokeOpacity={0.35} />
            <circle cx={xAt(markerP)} cy={AXIS_Y} r={7} fill={INK} filter={`url(#glow-${id})`} />
          </>
        ) : null}
        {arrived > 0 && arrived < 1 ? (
          <circle cx={xAt(pos[target] ?? 0)} cy={AXIS_Y} r={18 + arrived * 50} fill="none" stroke={accent} strokeWidth={1.5} opacity={1 - arrived} />
        ) : null}
      </svg>

      {events.map((event, i) => {
        const t = prog(frame, appearAt(i), appearAt(i) + 16);
        const x = xAt(pos[i]);
        const hit = i === target;
        const glow = hit ? prog(frame, travelEnd - 6, travelEnd + 12) : 0;
        return (
          <React.Fragment key={i}>
            <div
              style={{
                position: "absolute",
                left: x - LABEL_W / 2,
                width: LABEL_W,
                top: AXIS_Y - 108,
                height: 80,
                display: "flex",
                alignItems: "flex-end",
                justifyContent: "center",
                opacity: t,
                transform: `translateY(${(1 - t) * 12}px)`,
                fontFamily,
                fontSize: 52 + glow * 12,
                fontWeight: 500,
                lineHeight: 1,
                fontVariantNumeric: "tabular-nums",
                color: hit ? accent : INK,
                textShadow: hit ? `0 0 ${24 * glow}px ${accent}88, 0 2px 4px rgba(0,0,0,0.6)` : "0 2px 4px rgba(0,0,0,0.6)",
              }}
            >
              {str(event.year)}
            </div>
            <div
              style={{
                position: "absolute",
                left: x - LABEL_W / 2,
                width: LABEL_W,
                top: AXIS_Y + 36,
                textAlign: "center",
                opacity: t,
                transform: `translateY(${(1 - t) * -8}px)`,
                fontFamily,
                fontSize: 27,
                fontWeight: hit ? 500 : 400,
                lineHeight: 1.3,
                letterSpacing: "0.02em",
                color: hit ? INK : INK_MUTED,
                textShadow: "0 1px 3px rgba(0,0,0,0.75)",
              }}
            >
              {str(event.label)}
            </div>
          </React.Fragment>
        );
      })}
    </>
  );
};
