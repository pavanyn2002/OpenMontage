import React from "react";

import type { WordGridDiagram } from "../types";
import {
  HAIRLINE,
  INK,
  clamp,
  fontFamily,
  hash01,
  list,
  num,
  prog,
  str,
  useDiagramClock,
} from "./common";

const AREA = { left: 200, right: 1720, top: 170, bottom: 860 };

const autoColumns = (n: number): number => {
  if (n <= 4) return Math.max(1, n);
  if (n <= 9) return 3;
  if (n <= 16) return 4;
  if (n <= 25) return 5;
  return 6;
};

/** Words appear scattered across a grid; highlighted words take the accent. */
export const WordGrid: React.FC<{ diagram: WordGridDiagram; accent: string }> = ({
  diagram,
  accent,
}) => {
  const { frame, active } = useDiagramClock();
  const words = list<unknown>(diagram.words).map((w) => str(w)).filter(Boolean).slice(0, 48);
  const highlight = new Set(list<unknown>(diagram.highlight).map((w) => str(w).toLowerCase()));
  const n = words.length;
  const cols = clamp(Math.round(num(diagram.columns, autoColumns(n))), 1, 8);
  const rows = Math.max(1, Math.ceil(n / cols));
  const cellW = (AREA.right - AREA.left) / cols;
  const cellH = Math.min(150, (AREA.bottom - AREA.top) / rows);
  const top = AREA.top + ((AREA.bottom - AREA.top) - cellH * rows) / 2;
  const longest = Math.max(1, ...words.map((w) => w.length));
  const fontSize = clamp(Math.min(cellH * 0.42, (cellW * 0.86) / (longest * 0.58)), 26, 72);

  // Scattered order: a fixed shuffle so the reveal never reads row by row.
  const order = words
    .map((_, i) => i)
    .sort((a, b) => hash01(a * 13.37 + n) - hash01(b * 13.37 + n));
  const rank = new Map(order.map((wordIndex, k) => [wordIndex, k]));
  const span = active * 0.62;
  const step = n > 1 ? span / (n - 1) : 0;
  const focus = highlight.size ? prog(frame, active * 0.8, active) : 0;
  const marksIn = prog(frame, 0, active * 0.25);

  return (
    <>
      {/* Registration marks at the grid intersections. */}
      <svg width={1920} height={1080} style={{ position: "absolute", inset: 0, opacity: marksIn }}>
        {new Array((cols + 1) * (rows + 1)).fill(0).map((_, i) => {
          const c = i % (cols + 1);
          const r = Math.floor(i / (cols + 1));
          const x = AREA.left + c * cellW;
          const y = top + r * cellH;
          return (
            <g key={i} stroke={HAIRLINE} strokeWidth={1}>
              <line x1={x - 6} y1={y} x2={x + 6} y2={y} />
              <line x1={x} y1={y - 6} x2={x} y2={y + 6} />
            </g>
          );
        })}
      </svg>

      {words.map((word, i) => {
        const col = i % cols;
        const row = Math.floor(i / cols);
        const start = active * 0.08 + (rank.get(i) ?? i) * step;
        const t = prog(frame, start, start + 18);
        const dx = (hash01(i * 3.7 + 1) - 0.5) * 46;
        const dy = (hash01(i * 5.3 + 2) - 0.5) * 34;
        const isHighlight = highlight.has(word.toLowerCase());
        const dim = isHighlight ? 1 : 1 - focus * 0.45;
        return (
          <div
            key={`${word}-${i}`}
            style={{
              position: "absolute",
              left: AREA.left + col * cellW,
              top: top + row * cellH,
              width: cellW,
              height: cellH,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              opacity: t * dim,
              transform: `translate(${(1 - t) * dx}px, ${(1 - t) * dy}px) scale(${0.94 + 0.06 * t + (isHighlight ? focus * 0.06 : 0)})`,
              filter: `blur(${(1 - t) * 8}px)`,
              fontFamily,
              fontSize,
              fontWeight: isHighlight ? 500 : 400,
              letterSpacing: "0.01em",
              color: isHighlight ? accent : INK,
              textShadow: isHighlight
                ? `0 0 ${18 + focus * 20}px ${accent}66, 0 1px 3px rgba(0,0,0,0.7)`
                : "0 1px 3px rgba(0,0,0,0.7)",
              whiteSpace: "nowrap",
            }}
          >
            {word}
          </div>
        );
      })}
    </>
  );
};
