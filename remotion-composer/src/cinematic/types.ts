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

export type CinematicScene =
  | CinematicVideoScene
  | CinematicTitleScene
  | CinematicStatScene
  | CinematicImageScene;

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
