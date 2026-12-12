import React from "react";

import type { CinematicDiagram, CinematicDiagramScene, CinematicDiagramType } from "../types";
import { AnnotatedImage } from "./AnnotatedImage";
import { DEFAULT_ACCENT, DiagramPlate, Kicker, SourceLine } from "./common";
import { Counter } from "./Counter";
import { SignalTravel } from "./SignalTravel";
import { SolarMap } from "./SolarMap";
import { Timeline } from "./Timeline";
import { WaveformReveal } from "./WaveformReveal";
import { WordGrid } from "./WordGrid";

const DIAGRAM_TYPES: ReadonlySet<CinematicDiagramType> = new Set<CinematicDiagramType>([
  "counter",
  "signal_travel",
  "solar_map",
  "word_grid",
  "waveform_reveal",
  "annotated_image",
  "timeline",
]);

/** Diagrams drawn over their own image rather than a dimmed backdrop. */
const IMAGE_DIAGRAMS: ReadonlySet<CinematicDiagramType> = new Set<CinematicDiagramType>([
  "waveform_reveal",
  "annotated_image",
]);

/** True when the renderer can draw this diagram; anything else falls back to a title. */
export const isKnownDiagram = (diagram: unknown): diagram is CinematicDiagram =>
  typeof diagram === "object" &&
  diagram !== null &&
  DIAGRAM_TYPES.has((diagram as { type?: unknown }).type as CinematicDiagramType);

const DiagramBody: React.FC<{ diagram: CinematicDiagram; src?: string; accent: string }> = ({
  diagram,
  src,
  accent,
}) => {
  switch (diagram.type) {
    case "counter":
      return <Counter diagram={diagram} accent={accent} />;
    case "signal_travel":
      return <SignalTravel diagram={diagram} accent={accent} />;
    case "solar_map":
      return <SolarMap diagram={diagram} accent={accent} />;
    case "word_grid":
      return <WordGrid diagram={diagram} accent={accent} />;
    case "waveform_reveal":
      return <WaveformReveal diagram={diagram} src={src} accent={accent} />;
    case "annotated_image":
      return <AnnotatedImage diagram={diagram} src={src} accent={accent} />;
    case "timeline":
      return <Timeline diagram={diagram} accent={accent} />;
    default:
      return null;
  }
};

/** An animated documentary diagram, drawn deterministically from scene data. */
export const DiagramScene: React.FC<{ scene: CinematicDiagramScene }> = ({ scene }) => {
  const accent = scene.accent ?? DEFAULT_ACCENT;
  const ownImage = IMAGE_DIAGRAMS.has(scene.diagram.type);
  return (
    <DiagramPlate tone={scene.tone} backdropSrc={ownImage ? undefined : scene.src}>
      <DiagramBody diagram={scene.diagram} src={scene.src} accent={accent} />
      {ownImage && scene.label ? (
        // Keeps the kicker legible over a bright picture.
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            top: 0,
            height: 200,
            background: "linear-gradient(180deg, rgba(0,0,0,0.6) 0%, transparent 100%)",
          }}
        />
      ) : null}
      <Kicker text={scene.label} accent={accent} />
      <SourceLine name={scene.sourceName} />
    </DiagramPlate>
  );
};
