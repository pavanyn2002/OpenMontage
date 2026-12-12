import React, { useId } from "react";
import { Easing } from "remotion";

import type { SolarMapBody, SolarMapDiagram, SolarMapPath } from "../types";
import {
  FRAME_H,
  FRAME_W,
  GlowFilter,
  INK,
  INK_FAINT,
  INK_MUTED,
  Starfield,
  fontFamily,
  list,
  num,
  prog,
  str,
  textWidth,
  useDiagramClock,
} from "./common";
import { Point, cumulativeLengths, smoothThrough, toPathD, truncate } from "./geometry";

const CX = 900;
const CY = 492;
/** Vertical squash of the orbital plane: a slightly tilted top-down view. */
const TILT = 0.56;
const SUN_R = 40;
const MAX_R = 600;
// Default positions spiral clockwise outward: the innermost body sits well
// behind the next so a transfer arc sweeps around the Sun instead of hooking.
const ANGLE_START = 210;
const FIRST_STEP = 98;
const ANGLE_STEP = 38;
const BOUNDS = { left: 70, right: 1850, top: 110, bottom: 860 };
const PATH_COLORS = ["", "#f2c98f", "#c7b6ff", "#9fe6c2"];

interface PlacedBody {
  name: string;
  r: number;
  angle: number;
  plane: Point;
  screen: Point;
}

const toScreen = (p: Point): Point => ({ x: CX + p.x, y: CY - p.y * TILT });
const polar = (r: number, deg: number): Point => ({
  x: r * Math.cos((deg * Math.PI) / 180),
  y: r * Math.sin((deg * Math.PI) / 180),
});
const inBounds = (p: Point): boolean =>
  p.x >= BOUNDS.left && p.x <= BOUNDS.right && p.y >= BOUNDS.top && p.y <= BOUNDS.bottom;

/** Orbits on a square-root scale so Neptune fits; angles spiral by orbit order. */
const placeBodies = (bodies: SolarMapBody[]): PlacedBody[] => {
  const valid = bodies
    .filter((b) => b && str(b.name) && num(b.orbit_au, 0) > 0)
    .slice()
    .sort((a, b) => num(a.orbit_au, 0) - num(b.orbit_au, 0));
  const maxAu = Math.max(...valid.map((b) => num(b.orbit_au, 1)), 1);
  return valid.map((b, i) => {
    const r = SUN_R + (MAX_R - SUN_R) * Math.sqrt(num(b.orbit_au, 1) / maxAu);
    const angle = num(b.angle_deg, ANGLE_START - (i === 0 ? 0 : FIRST_STEP + (i - 1) * ANGLE_STEP));
    const plane = polar(r, angle);
    return { name: str(b.name), r, angle, plane, screen: toScreen(plane) };
  });
};

const findBody = (bodies: PlacedBody[], name: string): PlacedBody | undefined =>
  bodies.find((b) => b.name.toLowerCase() === name.trim().toLowerCase());

const LABEL_SIZE = 24;
const LABEL_GAP = 16;

/** Where a path label sits at the head: ahead of it, flipped back inside the frame. */
const labelPlacement = (head: Point, heading: number, width: number) => {
  const dx = Math.cos(heading);
  const dy = Math.sin(heading);
  const ahead = dx >= 0 ? head.x + LABEL_GAP + width <= BOUNDS.right : head.x - LABEL_GAP - width >= BOUNDS.left;
  const right = ahead ? dx >= 0 : dx < 0;
  // Beside the line of travel, on the side it is not coming from.
  const y = head.y + (dy > 0.15 ? LABEL_SIZE + 6 : dy < -0.15 ? -10 : 8);
  return { x: head.x + (right ? LABEL_GAP : -LABEL_GAP), y, anchor: right ? "start" : "end" } as const;
};

/** Earth, then the via bodies, then out along exit_angle, leaving room for the label. */
const buildTrajectory = (bodies: PlacedBody[], path: SolarMapPath, labelW: number) => {
  const start = findBody(bodies, "Earth") ?? bodies[0];
  const via = list<string>(path.via)
    .map((name) => findBody(bodies, str(name)))
    .filter((b): b is PlacedBody => Boolean(b) && b !== start);
  const stops = [start, ...via].filter(Boolean) as PlacedBody[];
  const last = stops[stops.length - 1];
  const exitDeg = num(path.exit_angle_deg, last.angle);
  const dir = polar(1, exitDeg);
  let reach = MAX_R * 0.45;
  const exitAt = (len: number): Point => ({ x: last.plane.x + dir.x * len, y: last.plane.y + dir.y * len });
  const fits = (p: Point): boolean =>
    inBounds(p) &&
    (dir.x >= 0 ? p.x + LABEL_GAP + labelW <= BOUNDS.right : p.x - LABEL_GAP - labelW >= BOUNDS.left);
  while (reach > 60 && !fits(toScreen(exitAt(reach)))) reach *= 0.92;
  const planePoints = [...stops.map((b) => b.plane), exitAt(reach)];
  // Depart along the start body's orbital motion (the spiral runs clockwise).
  const a = (start.angle * Math.PI) / 180;
  const motion = { x: Math.sin(a), y: -Math.cos(a) };
  const lead = toScreen({ x: start.plane.x - motion.x * start.r * 2, y: start.plane.y - motion.y * start.r * 2 });
  const { samples, knots } = smoothThrough(planePoints.map(toScreen), 48, lead);
  const lengths = cumulativeLengths(samples);
  return { samples, knots, lengths, stops };
};

const BODY_LABEL_SIZE = 20;

/**
 * A body's name goes in whichever corner beside its dot lies farthest from
 * every trajectory, so the paths never run through the labels.
 */
const bodyLabelPlacement = (body: PlacedBody, avoid: Point[]) => {
  const w = textWidth(body.name, BODY_LABEL_SIZE, 0.16);
  const candidates = [
    { dx: 16, dy: -12, anchor: "start" as const },
    { dx: 16, dy: 26, anchor: "start" as const },
    { dx: -16, dy: -12, anchor: "end" as const },
    { dx: -16, dy: 26, anchor: "end" as const },
  ];
  const clearance = (c: (typeof candidates)[number]) => {
    const cx = body.screen.x + c.dx + (c.anchor === "start" ? w / 2 : -w / 2);
    const cy = body.screen.y + c.dy - 7;
    let best = Infinity;
    for (const q of avoid) {
      // Distance to the label box, not its centre.
      const ox = Math.max(0, Math.abs(q.x - cx) - w / 2);
      const oy = Math.max(0, Math.abs(q.y - cy) - 10);
      best = Math.min(best, Math.hypot(ox, oy));
    }
    return best;
  };
  return candidates.reduce((a, b) => (clearance(b) > clearance(a) + 2 ? b : a));
};

/** Top-down solar system with trajectories drawn on and a year counter. */
export const SolarMap: React.FC<{ diagram: SolarMapDiagram; accent: string }> = ({
  diagram,
  accent,
}) => {
  const { frame, duration, active } = useDiagramClock();
  const id = useId().replace(/:/g, "");
  const bodies = placeBodies(list<SolarMapBody>(diagram.bodies));
  const paths = bodies.length
    ? list<SolarMapPath>(diagram.paths).filter((p) => p && typeof p === "object")
    : [];
  const yearFrom = num(diagram.year_from, NaN);
  const yearTo = num(diagram.year_to, NaN);
  const showYears = Number.isFinite(yearFrom) && Number.isFinite(yearTo);

  const trajectories = paths.map((path) => {
    const label = str(path.label).toUpperCase();
    const labelW = textWidth(label, LABEL_SIZE, 0.16);
    return { path, label, labelW, ...buildTrajectory(bodies, path, labelW) };
  });
  const allSamples = trajectories.flatMap((t) => t.samples.filter((_, i) => i % 3 === 0));

  const drawStart = active * 0.3;
  const drawEnd = active * 0.98;
  const yearP = prog(frame, drawStart, drawEnd, Easing.bezier(0.45, 0, 0.55, 1));
  const bodiesIn = prog(frame, active * 0.12, active * 0.32);
  const drift = 1 + 0.035 * prog(frame, 0, duration, Easing.linear);

  return (
    <>
      <Starfield seed={23} count={170} />
      <svg
        width={FRAME_W}
        height={FRAME_H}
        viewBox={`0 0 ${FRAME_W} ${FRAME_H}`}
        style={{ position: "absolute", inset: 0, transform: `scale(${drift})`, transformOrigin: `${CX}px ${CY}px` }}
      >
        <defs>
          <GlowFilter id={`glow-${id}`} blur={4} />
          <radialGradient id={`sun-${id}`}>
            <stop offset="0%" stopColor="#fff4dc" stopOpacity={1} />
            <stop offset="18%" stopColor="#ffd59a" stopOpacity={0.9} />
            <stop offset="100%" stopColor="#ffb766" stopOpacity={0} />
          </radialGradient>
        </defs>

        {bodies.map((b, i) => {
          const t0 = active * (0.02 + i * 0.04);
          const drawn = prog(frame, t0, t0 + active * 0.26, Easing.bezier(0.65, 0, 0.35, 1));
          return (
            <ellipse
              key={`orbit-${b.name}`}
              cx={CX}
              cy={CY}
              rx={b.r}
              ry={b.r * TILT}
              fill="none"
              stroke={INK}
              strokeOpacity={0.15}
              strokeWidth={1.2}
              pathLength={1}
              strokeDasharray="1 1"
              strokeDashoffset={1 - drawn}
              transform={`rotate(180 ${CX} ${CY})`}
            />
          );
        })}

        <circle cx={CX} cy={CY} r={70} fill={`url(#sun-${id})`} opacity={0.9 * bodiesIn + 0.1} />
        <circle cx={CX} cy={CY} r={8} fill="#fff1d6" />

        {trajectories.map(({ path, label, labelW, samples, knots, lengths, stops }, k) => {
          if (samples.length < 2) return null;
          const color = str(path.color) || PATH_COLORS[k % PATH_COLORS.length] || accent;
          const start = drawStart + k * active * 0.08;
          const p = prog(frame, start, drawEnd, Easing.bezier(0.45, 0, 0.55, 1));
          const { points, head, heading } = truncate(samples, lengths, p);
          const total = lengths[lengths.length - 1];
          const drawnLen = p * total;
          const place = labelPlacement(head, heading, labelW);
          return (
            <g key={`path-${k}`}>
              <path d={toPathD(points)} fill="none" stroke={color} strokeWidth={2.4} strokeLinecap="round" filter={`url(#glow-${id})`} />
              {stops.slice(1).map((stop, j) => {
                const knotLen = lengths[knots[j + 1]];
                const ring = Math.max(0, Math.min(1, (drawnLen - knotLen) / (total * 0.08)));
                if (ring <= 0 || ring >= 1) return null;
                return (
                  <circle key={stop.name} cx={stop.screen.x} cy={stop.screen.y} r={7 + ring * 22} fill="none" stroke={color} strokeWidth={1.2} opacity={1 - ring} />
                );
              })}
              {p > 0 ? (
                <>
                  <circle cx={head.x} cy={head.y} r={5} fill={INK} filter={`url(#glow-${id})`} />
                  <text
                    x={place.x}
                    y={place.y}
                    textAnchor={place.anchor}
                    fill={color}
                    fontFamily={fontFamily}
                    fontSize={LABEL_SIZE}
                    fontWeight={500}
                    letterSpacing="0.16em"
                    opacity={prog(frame, start, start + 14)}
                    paintOrder="stroke"
                    stroke="rgba(2,4,8,0.85)"
                    strokeWidth={5}
                  >
                    {label}
                  </text>
                </>
              ) : null}
            </g>
          );
        })}

        {bodies.map((b) => {
          const place = bodyLabelPlacement(b, allSamples);
          return (
            <g key={`body-${b.name}`} opacity={bodiesIn}>
              <circle cx={b.screen.x} cy={b.screen.y} r={5.5} fill={INK} />
              <circle cx={b.screen.x} cy={b.screen.y} r={10} fill="none" stroke={INK} strokeOpacity={0.25} />
              <text
                x={b.screen.x + place.dx}
                y={b.screen.y + place.dy}
                textAnchor={place.anchor}
                fill={INK_MUTED}
                fontFamily={fontFamily}
                fontSize={BODY_LABEL_SIZE}
                fontWeight={500}
                letterSpacing="0.16em"
                paintOrder="stroke"
                stroke="rgba(2,4,8,0.8)"
                strokeWidth={4}
              >
                {b.name.toUpperCase()}
              </text>
            </g>
          );
        })}
      </svg>

      {showYears ? (
        <div
          style={{
            position: "absolute",
            right: 120,
            top: 118,
            textAlign: "right",
            fontFamily,
            opacity: prog(frame, drawStart - 10, drawStart + 8),
          }}
        >
          <div style={{ fontSize: 20, letterSpacing: "0.3em", color: INK_FAINT }}>YEAR</div>
          <div
            style={{
              fontSize: 84,
              fontWeight: 500,
              lineHeight: 1.05,
              color: INK,
              fontVariantNumeric: "tabular-nums",
              textShadow: `0 0 30px ${accent}33`,
            }}
          >
            {Math.round(yearFrom + (yearTo - yearFrom) * yearP)}
          </div>
        </div>
      ) : null}
    </>
  );
};
