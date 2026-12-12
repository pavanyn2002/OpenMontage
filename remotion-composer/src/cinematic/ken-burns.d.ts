import type { CinematicImageAnimation } from "./types";

export interface ImageMotion {
  startScale: number;
  endScale: number;
  /** Translation in percent of the frame. */
  startX: number;
  endX: number;
  startY: number;
  endY: number;
}

export function resolveImageMotion(
  animation: CinematicImageAnimation | undefined,
  sceneIndex: number,
): ImageMotion;
