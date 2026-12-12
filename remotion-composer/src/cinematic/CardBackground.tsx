import React from "react";
import { Img, OffthreadVideo } from "remotion";

import { resolveAsset } from "../lib/resolveAsset";

/**
 * Cover-fit background media for title and stat cards. A still (jpg/png/webp)
 * goes through <Img>: OffthreadVideo cannot decode it and fails the render.
 * Trim frames only apply to video.
 */
export const CardBackground: React.FC<{
  src: string;
  kind?: "image" | "video";
  trimBefore?: number;
  trimAfter?: number;
  filter: string;
}> = ({ src, kind = "video", trimBefore, trimAfter, filter }) => {
  const style: React.CSSProperties = {
    width: "100%",
    height: "100%",
    objectFit: "cover",
    filter,
  };
  if (kind === "image") {
    return <Img src={resolveAsset(src)} style={style} />;
  }
  return (
    <OffthreadVideo
      muted
      src={resolveAsset(src)}
      trimBefore={trimBefore}
      trimAfter={trimAfter}
      style={style}
    />
  );
};
