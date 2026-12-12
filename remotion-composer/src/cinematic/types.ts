import type { CaptionProps } from "../components/CaptionOverlay";
export type CinematicTone = "cold" | "steel" | "void" | "neutral";

export interface CinematicBaseScene {
  id: string;
  startSeconds: number;
  durationSeconds: number;
}

export interface CinematicVideoScene extends CinematicBaseScene {
  kind: "video";
  src: string;
  tone?: CinematicTone;
  trimBeforeSeconds?: number;
  trimAfterSeconds?: number;
  playbackRate?: number;
  filter?: string;
  fadeInFrames?: number;
  fadeOutFrames?: number;
}

export interface CinematicTitleScene extends CinematicBaseScene {
  kind: "title";
  text: string;
  accent?: string;
  intensity?: number;
  backgroundSrc?: string;
  /** Default "video"; stills cannot be decoded by OffthreadVideo. */
  backgroundKind?: "image" | "video";
  backgroundTrimBeforeSeconds?: number;
  backgroundTrimAfterSeconds?: number;
  variant?: "plate" | "overlay";
}

export interface CinematicStatScene extends CinematicBaseScene {
  kind: "stat";
  /** Headline number or value, e.g. "73%". */
  value: string;
  /** Short label under the value. */
  label?: string;
  /** Citation rendered as "Source: <name>". */
  sourceName?: string;
  accent?: string;
  backgroundSrc?: string;
  /** Default "video". */
  backgroundKind?: "image" | "video";
  backgroundTrimBeforeSeconds?: number;
  backgroundTrimAfterSeconds?: number;
}

export type CinematicImageAnimation =
  | "ken_burns"
  | "zoom_in"
  | "zoom_out"
  | "pan_left"
  | "pan_right"
  | "none";

/** A still (e.g. an archival photo) with a slow Ken Burns move. */
export interface CinematicImageScene extends CinematicBaseScene {
  kind: "image";
  src: string;
  /** Default "ken_burns": gentle zoom, direction varies by scene index. */
  animation?: CinematicImageAnimation;
  /** Zoom anchor, 0..1 across the frame (default centre). */
  focus?: { x: number; y: number };
  tone?: CinematicTone;
  filter?: string;
  fadeInFrames?: number;
  fadeOutFrames?: number;
}

export interface CounterDiagram {
  type: "counter";
  from?: number;
  to: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  unit?: string;
  label?: string;
}

export interface SignalTravelDiagram {
  type: "signal_travel";
  from_label: string;
  to_label: string;
  travel_label?: string;
  pulses?: number;
  /** "to" (default): from_label sends to to_label; "from": the reverse. */
  direction?: "to" | "from";
}

export interface SolarMapBody {
  name: string;
  orbit_au: number;
  /** Fixed position angle in degrees (0 = right, counter-clockwise). */
  angle_deg?: number;
}

export interface SolarMapPath {
  label: string;
  via: string[];
  exit_angle_deg?: number;
  color?: string;
}

export interface SolarMapDiagram {
  type: "solar_map";
  bodies: SolarMapBody[];
  paths?: SolarMapPath[];
  year_from?: number;
  year_to?: number;
}

export interface WordGridDiagram {
  type: "word_grid";
  words: string[];
  columns?: number;
  highlight?: string[];
}

export interface WaveformRevealDiagram {
  type: "waveform_reveal";
  label?: string;
}

export interface ImageAnnotation {
  /** 0..1 across the image. */
  x: number;
  /** 0..1 down the image. */
  y: number;
  /** Circle radius as a fraction of frame height. */
  r?: number;
  label: string;
}

export interface AnnotatedImageDiagram {
  type: "annotated_image";
  annotations: ImageAnnotation[];
}

export interface TimelineEvent {
  year: number | string;
  label: string;
}

export interface TimelineDiagram {
  type: "timeline";
  events: TimelineEvent[];
  /** Event the marker travels to; default the last. */
  highlight_index?: number;
}

export type CinematicDiagram =
  | CounterDiagram
  | SignalTravelDiagram
  | SolarMapDiagram
  | WordGridDiagram
  | WaveformRevealDiagram
  | AnnotatedImageDiagram
  | TimelineDiagram;

export type CinematicDiagramType = CinematicDiagram["type"];

/** An animated diagram drawn deterministically from `diagram` data. */
export interface CinematicDiagramScene extends CinematicBaseScene {
  kind: "diagram";
  diagram: CinematicDiagram;
  /** Image for waveform_reveal / annotated_image; a dim backdrop for the rest. */
  src?: string;
  /** Small caption line. */
  label?: string;
  /** Citation rendered as "Source: <name>". */
  sourceName?: string;
  accent?: string;
  tone?: CinematicTone;
}

export type CinematicScene =
  | CinematicVideoScene
  | CinematicTitleScene
  | CinematicStatScene
  | CinematicImageScene
  | CinematicDiagramScene;

export interface CinematicSoundtrack {
  src: string;
  volume?: number;
  trimBeforeSeconds?: number;
  trimAfterSeconds?: number;
  fadeInSeconds?: number;
  fadeOutSeconds?: number;
}

export interface CinematicWordCaption {
  word: string;
  startMs: number;
  endMs: number;
}

export interface CinematicCaptionConfig {
  words: CinematicWordCaption[];
  wordsPerPage?: number;
  fontSize?: number;
  color?: string;
  highlightColor?: string;
  backgroundColor?: string;
}

export interface CinematicRendererProps {
  [key: string]: unknown;
  scenes: CinematicScene[];
  titleFontSize?: number;
  titleWidth?: number;
  signalLineCount?: number;
  soundtrack?: CinematicSoundtrack;
  music?: CinematicSoundtrack;
  captions?: CinematicCaptionConfig;
  captionProps?: CaptionProps; // extra CaptionOverlay props
}
