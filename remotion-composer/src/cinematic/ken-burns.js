/**
 * Ken Burns motion for CinematicRenderer image scenes.
 *
 * A motion is a start/end pair of scale and translation; translation is in
 * percent of the frame, applied as `translate(x%, y%) scale(s)`. Every pose
 * keeps |x|, |y| <= (s - 1) / 2 * 100 so the moving layer never reveals the
 * frame edge (at scale 1 the layer cannot move at all).
 *
 * Plain CommonJS so pytest can exercise it through `node -e` without a
 * TypeScript build, like trim-after.js.
 */

const pose = (scale, x, y) => ({ scale, x, y });

const motion = (from, to) => ({
  startScale: from.scale,
  endScale: to.scale,
  startX: from.x,
  endX: to.x,
  startY: from.y,
  endY: to.y,
});

// Default "ken_burns": a gentle 1.0 <-> 1.10 zoom with a slight drift. The
// variant cycles with the scene index so consecutive stills move differently.
const KEN_BURNS_VARIANTS = [
  motion(pose(1, 0, 0), pose(1.1, -2, -1)), // push in, drift up-left
  motion(pose(1, 0, 0), pose(1.1, 2, 1)), // push in, drift down-right
  motion(pose(1.1, 2, -1), pose(1, 0, 0)), // pull out from upper right
  motion(pose(1, 0, 0), pose(1.1, 2, -1.5)), // push in, drift up-right
];

const NAMED_MOTIONS = {
  zoom_in: motion(pose(1, 0, 0), pose(1.12, 0, 0)),
  zoom_out: motion(pose(1.12, 0, 0), pose(1, 0, 0)),
  pan_left: motion(pose(1.08, 3, 0), pose(1.08, -3, 0)),
  pan_right: motion(pose(1.08, -3, 0), pose(1.08, 3, 0)),
  none: motion(pose(1, 0, 0), pose(1, 0, 0)),
};

/**
 * Resolve the motion for an image scene.
 * @param {string | undefined} animation one of ken_burns, zoom_in, zoom_out,
 *   pan_left, pan_right, none; anything else falls back to ken_burns.
 * @param {number} sceneIndex position of the scene, picks the ken_burns variant.
 */
function resolveImageMotion(animation, sceneIndex) {
  if (animation && Object.prototype.hasOwnProperty.call(NAMED_MOTIONS, animation)) {
    return { ...NAMED_MOTIONS[animation] };
  }
  const index = Math.abs(Math.trunc(sceneIndex || 0)) % KEN_BURNS_VARIANTS.length;
  return { ...KEN_BURNS_VARIANTS[index] };
}

module.exports = { resolveImageMotion };
