/** Path math for progressively drawn curves (no @remotion/paths dependency). */

export interface Point {
  x: number;
  y: number;
}

const cubic = (p0: Point, c1: Point, c2: Point, p1: Point, t: number): Point => {
  const u = 1 - t;
  const a = u * u * u;
  const b = 3 * u * u * t;
  const c = 3 * u * t * t;
  const d = t * t * t;
  return {
    x: a * p0.x + b * c1.x + c * c2.x + d * p1.x,
    y: a * p0.y + b * c1.y + c * c2.y + d * p1.y,
  };
};

/**
 * Smooth curve through every point (uniform Catmull-Rom as cubic Beziers),
 * sampled into a polyline. `knots[i]` is the sample index of input point i.
 * `lead` is a phantom point before the first, setting the departure tangent.
 */
export const smoothThrough = (
  points: Point[],
  samplesPerSegment = 48,
  lead?: Point,
): { samples: Point[]; knots: number[] } => {
  if (points.length < 2) return { samples: [...points], knots: points.map((_, i) => i) };
  const samples: Point[] = [points[0]];
  const knots = [0];
  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = i === 0 && lead ? lead : points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const c1 = { x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6 };
    const c2 = { x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6 };
    for (let s = 1; s <= samplesPerSegment; s += 1) {
      samples.push(cubic(p1, c1, c2, p2, s / samplesPerSegment));
    }
    knots.push(samples.length - 1);
  }
  return { samples, knots };
};

/** Cumulative arc length at every sample. */
export const cumulativeLengths = (samples: Point[]): number[] => {
  const lengths = [0];
  for (let i = 1; i < samples.length; i += 1) {
    const dx = samples[i].x - samples[i - 1].x;
    const dy = samples[i].y - samples[i - 1].y;
    lengths.push(lengths[i - 1] + Math.hypot(dx, dy));
  }
  return lengths;
};

/** The first `fraction` of a polyline by length, and the point it ends on. */
export const truncate = (
  samples: Point[],
  lengths: number[],
  fraction: number,
): { points: Point[]; head: Point; heading: number } => {
  const total = lengths[lengths.length - 1] ?? 0;
  const target = Math.max(0, Math.min(1, fraction)) * total;
  const points: Point[] = [samples[0]];
  for (let i = 1; i < samples.length; i += 1) {
    if (lengths[i] >= target) {
      const span = lengths[i] - lengths[i - 1] || 1;
      const t = (target - lengths[i - 1]) / span;
      const head = {
        x: samples[i - 1].x + (samples[i].x - samples[i - 1].x) * t,
        y: samples[i - 1].y + (samples[i].y - samples[i - 1].y) * t,
      };
      points.push(head);
      const heading = Math.atan2(samples[i].y - samples[i - 1].y, samples[i].x - samples[i - 1].x);
      return { points, head, heading };
    }
    points.push(samples[i]);
  }
  const last = samples[samples.length - 1];
  const prev = samples[samples.length - 2] ?? last;
  return { points, head: last, heading: Math.atan2(last.y - prev.y, last.x - prev.x) };
};

export const toPathD = (points: Point[]): string =>
  points.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
