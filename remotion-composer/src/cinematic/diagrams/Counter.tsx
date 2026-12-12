import React from "react";
import { Easing } from "remotion";

import type { CounterDiagram } from "../types";
import {
  HAIRLINE,
  INK,
  INK_FAINT,
  INK_MUTED,
  clamp,
  fontFamily,
  formatNumber,
  num,
  prog,
  str,
  useDiagramClock,
} from "./common";

const SCALE_WIDTH = 820;
const SCALE_TICKS = 10;

/** Decimals shown when the data does not say: those of the target value. */
const defaultDecimals = (to: number): number => {
  if (Number.isInteger(to)) return 0;
  const frac = String(to).split(".")[1] ?? "";
  return Math.min(2, frac.length);
};

/** The figure in bold; worded prefix/suffix ("billion km") lighter beside it. */
const ValueText: React.FC<{ prefix: string; digits: string; suffix: string }> = ({
  prefix,
  digits,
  suffix,
}) => {
  const worded = (text: string) => /[a-z]{2,}/i.test(text);
  return (
    <>
      {prefix ? <span style={{ fontWeight: worded(prefix) ? 400 : 700 }}>{prefix}</span> : null}
      <span style={{ fontWeight: 700 }}>{digits}</span>
      {suffix ? (
        <span style={{ fontWeight: worded(suffix) ? 400 : 700, color: worded(suffix) ? INK_MUTED : INK }}>
          {suffix}
        </span>
      ) : null}
    </>
  );
};

/** Big number counting from -> to, unit beside it, label and scale beneath. */
export const Counter: React.FC<{ diagram: CounterDiagram; accent: string }> = ({
  diagram,
  accent,
}) => {
  const { frame, active } = useDiagramClock();
  const from = num(diagram.from, 0);
  const to = num(diagram.to, 0);
  const decimals = clamp(Math.round(num(diagram.decimals, defaultDecimals(to))), 0, 6);
  const prefix = str(diagram.prefix);
  const suffix = str(diagram.suffix);
  const unit = str(diagram.unit);
  const label = str(diagram.label);

  // Long, decelerating count: the last digits settle rather than snap.
  const count = prog(frame, 10, active * 0.92, Easing.bezier(0.3, 0.1, 0.15, 1));
  const value = from + (to - from) * count;
  const finalText = `${prefix}${formatNumber(to, decimals)}${suffix}`;

  // Long strings ("24 billion km") shrink so the line never crowds the frame.
  const fontSize = clamp(1560 / (finalText.length * 0.6), 104, 210);
  const enter = prog(frame, 0, 24);
  const scaleIn = prog(frame, 14, active * 0.5);
  const labelIn = prog(frame, active * 0.45, active * 0.75);
  const unitIn = prog(frame, active * 0.3, active * 0.6);

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: 0,
        bottom: 180,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        fontFamily,
        color: INK,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "baseline",
          gap: 28,
          opacity: enter,
          transform: `translateY(${(1 - enter) * 24}px)`,
        }}
      >
        {/* Final value reserves the width so the count grows in place. */}
        <div
          style={{
            display: "grid",
            fontSize,
            lineHeight: 1,
            letterSpacing: "-0.02em",
            fontVariantNumeric: "tabular-nums",
            whiteSpace: "pre",
            textShadow: "0 0 48px rgba(134,216,255,0.16), 0 2px 4px rgba(0,0,0,0.6)",
          }}
        >
          <span style={{ gridArea: "1 / 1", visibility: "hidden" }}>
            <ValueText prefix={prefix} digits={formatNumber(to, decimals)} suffix={suffix} />
          </span>
          <span style={{ gridArea: "1 / 1", justifySelf: "end" }}>
            <ValueText prefix={prefix} digits={formatNumber(value, decimals)} suffix={suffix} />
          </span>
        </div>
        {unit ? (
          <span
            style={{
              opacity: unitIn,
              fontSize: Math.round(fontSize * 0.36),
              fontWeight: 400,
              letterSpacing: "0.04em",
              color: accent,
              textShadow: `0 0 22px ${accent}55`,
            }}
          >
            {unit}
          </span>
        ) : null}
      </div>

      {/* Measurement scale: a hairline ruler that fills as the count runs. */}
      <div style={{ position: "relative", width: SCALE_WIDTH, height: 44, marginTop: 46, opacity: scaleIn }}>
        <div style={{ position: "absolute", left: 0, right: 0, top: 14, height: 1, background: HAIRLINE }} />
        <div
          style={{
            position: "absolute",
            left: 0,
            top: 13,
            height: 3,
            width: SCALE_WIDTH * count,
            background: accent,
            boxShadow: `0 0 14px ${accent}`,
          }}
        />
        {new Array(SCALE_TICKS + 1).fill(0).map((_, i) => (
          <div
            key={i}
            style={{
              position: "absolute",
              left: (SCALE_WIDTH * i) / SCALE_TICKS,
              top: i % 5 === 0 ? 4 : 9,
              width: 1,
              height: i % 5 === 0 ? 22 : 12,
              background: i / SCALE_TICKS <= count + 1e-6 ? accent : HAIRLINE,
              opacity: i / SCALE_TICKS <= count + 1e-6 ? 0.9 : 1,
            }}
          />
        ))}
        <div
          style={{
            position: "absolute",
            left: SCALE_WIDTH * count,
            top: 8,
            width: 14,
            height: 14,
            marginLeft: -7,
            borderRadius: "50%",
            background: INK,
            boxShadow: `0 0 18px ${accent}, 0 0 4px ${INK}`,
          }}
        />
        <span style={{ position: "absolute", left: 0, top: 34, fontSize: 20, color: INK_FAINT, letterSpacing: "0.08em" }}>
          {`${prefix}${formatNumber(from, decimals)}`}
        </span>
        <span style={{ position: "absolute", right: 0, top: 34, fontSize: 20, color: INK_FAINT, letterSpacing: "0.08em" }}>
          {`${prefix}${formatNumber(to, decimals)}`}
        </span>
      </div>

      {label ? (
        <div
          style={{
            marginTop: 40,
            maxWidth: 1200,
            textAlign: "center",
            opacity: labelIn,
            transform: `translateY(${(1 - labelIn) * 12}px)`,
            fontSize: 42,
            fontWeight: 400,
            lineHeight: 1.25,
            letterSpacing: "0.02em",
            color: INK_MUTED,
            textShadow: "0 1px 3px rgba(0,0,0,0.7)",
          }}
        >
          {label}
        </div>
      ) : null}
    </div>
  );
};
