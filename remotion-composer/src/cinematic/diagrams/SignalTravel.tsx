import React, { useId } from "react";
import { Easing } from "remotion";

import type { SignalTravelDiagram } from "../types";
import {
  FRAME_H,
  FRAME_W,
  GlowFilter,
  HAIRLINE,
  INK,
  Starfield,
  clamp,
  fontFamily,
  num,
  prog,
  str,
  useDiagramClock,
} from "./common";

const LINE_Y = 500;
const LEFT_X = 330;
const RIGHT_X = 1590;
const TAIL = 180;

const isEarth = (label: string): boolean => /earth|home|ground|station|dsn/i.test(label);

const EarthGlyph: React.FC<{ x: number; accent: string; gradId: string }> = ({ x, accent, gradId }) => (
  <g>
    <circle cx={x} cy={LINE_Y} r={34} fill="none" stroke={HAIRLINE} strokeWidth={1} />
    <circle cx={x} cy={LINE_Y} r={17} fill={`url(#${gradId})`} stroke={accent} strokeOpacity={0.7} strokeWidth={1.2} />
  </g>
);

/** A small probe: body, boom and a dish facing along the line. */
const ProbeGlyph: React.FC<{ x: number; facing: 1 | -1; accent: string }> = ({ x, facing, accent }) => (
  <g stroke={INK} strokeWidth={1.1} fill="none" strokeLinecap="round" transform={`translate(${x} ${LINE_Y}) scale(1.35) translate(${-x} ${-LINE_Y})`}>
    <circle cx={x} cy={LINE_Y} r={25} stroke={HAIRLINE} strokeWidth={0.8} />
    <path
      d={`M ${x + facing * 4} ${LINE_Y - 16} Q ${x + facing * 16} ${LINE_Y} ${x + facing * 4} ${LINE_Y + 16}`}
      stroke={accent}
      strokeWidth={1.8}
    />
    <line x1={x + facing * 4} y1={LINE_Y} x2={x + facing * 13} y2={LINE_Y} />
    <rect x={x - 5} y={LINE_Y - 5} width={10} height={10} transform={`rotate(45 ${x} ${LINE_Y})`} fill={INK} stroke="none" />
    <line x1={x - facing * 6} y1={LINE_Y} x2={x - facing * 22} y2={LINE_Y - 10} strokeWidth={1} />
  </g>
);

/** Two endpoints far apart on a line, light pulses crossing between them. */
export const SignalTravel: React.FC<{ diagram: SignalTravelDiagram; accent: string }> = ({
  diagram,
  accent,
}) => {
  const { frame, active } = useDiagramClock();
  const id = useId().replace(/:/g, "");
  const fromLabel = str(diagram.from_label);
  const toLabel = str(diagram.to_label);
  const travelLabel = str(diagram.travel_label);
  const pulses = clamp(Math.round(num(diagram.pulses, 3)), 1, 6);
  const reverse = diagram.direction === "from";
  // from_label always sits on the left; direction only flips the travel.
  const startX = reverse ? RIGHT_X : LEFT_X;
  const endX = reverse ? LEFT_X : RIGHT_X;
  const sign = reverse ? -1 : 1;

  const lineIn = prog(frame, 4, active * 0.2, Easing.bezier(0.65, 0, 0.35, 1));
  const glyphIn = prog(frame, active * 0.08, active * 0.24);
  const travel = active * 0.5;
  const gap = Math.min(active * 0.07, (active * 0.3) / pulses);
  const departAt = (i: number) => active * 0.22 + i * gap;
  const firstArrival = departAt(0) + travel;
  const labelIn = prog(frame, firstArrival, firstArrival + 18);

  const glyph = (label: string, x: number, facing: 1 | -1) =>
    isEarth(label) ? (
      <EarthGlyph x={x} accent={accent} gradId={`earth-${id}`} />
    ) : (
      <ProbeGlyph x={x} facing={facing} accent={accent} />
    );

  const halfSpan = ((RIGHT_X - LEFT_X) / 2) * lineIn;
  const midX = (LEFT_X + RIGHT_X) / 2;

  return (
    <>
      <Starfield seed={11} />
      <svg width={FRAME_W} height={FRAME_H} viewBox={`0 0 ${FRAME_W} ${FRAME_H}`} style={{ position: "absolute", inset: 0 }}>
        <defs>
          <GlowFilter id={`glow-${id}`} blur={5} />
          <radialGradient id={`earth-${id}`} cx="35%" cy="35%" r="75%">
            <stop offset="0%" stopColor="#bfe9ff" />
            <stop offset="45%" stopColor="#2f7fb3" />
            <stop offset="100%" stopColor="#08263c" />
          </radialGradient>
        </defs>

        {/* Path: draws outward from the middle, with fine distance ticks. */}
        <line x1={midX - halfSpan} y1={LINE_Y} x2={midX + halfSpan} y2={LINE_Y} stroke={HAIRLINE} strokeWidth={1.5} />
        {new Array(41).fill(0).map((_, i) => {
          const x = LEFT_X + ((RIGHT_X - LEFT_X) * i) / 40;
          if (Math.abs(x - midX) > halfSpan || i === 0 || i === 40) return null;
          const major = i % 10 === 0;
          return (
            <line key={i} x1={x} y1={LINE_Y - (major ? 9 : 4)} x2={x} y2={LINE_Y + (major ? 9 : 4)} stroke={HAIRLINE} strokeWidth={1} />
          );
        })}

        {/* Pulses: comet heads with tails, ripples at departure and arrival. */}
        {new Array(pulses).fill(0).map((_, i) => {
          const t0 = departAt(i);
          const p = prog(frame, t0, t0 + travel, Easing.bezier(0.45, 0, 0.55, 1));
          const departRing = prog(frame, t0, t0 + 24, Easing.linear);
          const arriveRing = prog(frame, t0 + travel, t0 + travel + 26, Easing.linear);
          const headX = startX + (endX - startX) * p;
          const tailX = headX - sign * TAIL * Math.min(1, p * 4) * (1 - arriveRing);
          const moving = p > 0 && p < 1;
          return (
            <g key={i}>
              {departRing > 0 && departRing < 1 ? (
                <circle cx={startX} cy={LINE_Y} r={34 + departRing * 46} fill="none" stroke={accent} strokeWidth={1.2} opacity={(1 - departRing) * 0.6} />
              ) : null}
              {moving ? (
                <>
                  {/* User-space gradient: a horizontal line has no bbox height. */}
                  <linearGradient id={`tail-${id}-${i}`} gradientUnits="userSpaceOnUse" x1={tailX} x2={headX} y1={0} y2={0}>
                    <stop offset="0%" stopColor={accent} stopOpacity={0} />
                    <stop offset="100%" stopColor={accent} stopOpacity={0.95} />
                  </linearGradient>
                  <line x1={tailX} y1={LINE_Y} x2={headX} y2={LINE_Y} stroke={`url(#tail-${id}-${i})`} strokeWidth={3} filter={`url(#glow-${id})`} />
                  <circle cx={headX} cy={LINE_Y} r={5.5} fill={INK} filter={`url(#glow-${id})`} />
                </>
              ) : null}
              {arriveRing > 0 && arriveRing < 1 ? (
                <circle cx={endX} cy={LINE_Y} r={34 + arriveRing * 56} fill="none" stroke={accent} strokeWidth={1.4} opacity={(1 - arriveRing) * 0.75} />
              ) : null}
            </g>
          );
        })}

        <g opacity={glyphIn}>
          {glyph(fromLabel, LEFT_X, 1)}
          {glyph(toLabel, RIGHT_X, -1)}
        </g>

        {/* Dimension line under the travel label, revealed on arrival. */}
        {travelLabel ? (
          <g opacity={labelIn} stroke={accent} strokeWidth={1} strokeOpacity={0.55}>
            <line x1={LEFT_X + 60} y1={LINE_Y - 70} x2={RIGHT_X - 60} y2={LINE_Y - 70} />
            <line x1={LEFT_X + 60} y1={LINE_Y - 78} x2={LEFT_X + 60} y2={LINE_Y - 62} />
            <line x1={RIGHT_X - 60} y1={LINE_Y - 78} x2={RIGHT_X - 60} y2={LINE_Y - 62} />
          </g>
        ) : null}
      </svg>

      {[
        { label: fromLabel, x: LEFT_X },
        { label: toLabel, x: RIGHT_X },
      ].map(({ label, x }) => (
        <div
          key={x}
          style={{
            position: "absolute",
            left: x - 260,
            width: 520,
            top: LINE_Y + 62,
            textAlign: "center",
            opacity: glyphIn,
            fontFamily,
            fontSize: 30,
            fontWeight: 500,
            letterSpacing: "0.2em",
            textTransform: "uppercase",
            color: INK,
            textShadow: "0 1px 3px rgba(0,0,0,0.8)",
          }}
        >
          {label}
        </div>
      ))}

      {travelLabel ? (
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            top: LINE_Y - 172,
            textAlign: "center",
            opacity: labelIn,
            transform: `translateY(${(1 - labelIn) * 14}px)`,
            fontFamily,
            fontSize: 60,
            fontWeight: 500,
            letterSpacing: "0.01em",
            color: INK,
            textShadow: `0 0 36px ${accent}33, 0 2px 4px rgba(0,0,0,0.7)`,
          }}
        >
          {travelLabel}
        </div>
      ) : null}
    </>
  );
};
