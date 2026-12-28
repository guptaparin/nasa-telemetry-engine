export type Span = [number, number];
export type Point = [number, number] | null;

export function linear([d0, d1]: Span, [r0, r1]: Span) {
  return (x: number) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
}

/** The values with 8% headroom; never zero height, however flat the signal. */
export function paddedDomain(values: number[], minSpan = 0.1): Span {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (lo > hi) return [-1, 1];
  const half = Math.max((hi - lo) / 2, minSpan / 2) * 1.08;
  const middle = (lo + hi) / 2;
  return [middle - half, middle + half];
}

export function linePath(points: Point[]): string {
  let d = "";
  let drawing = false;
  for (const p of points) {
    if (p) d += `${drawing ? "L" : "M"}${p[0]} ${p[1]}`;
    drawing = p !== null;
  }
  return d;
}

/** Round values inside the domain, about `count` of them. */
export function ticks([lo, hi]: Span, count: number): number[] {
  const rough = (hi - lo) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = power * ([1, 2, 2.5, 5, 10].find((m) => m * power >= rough) ?? 10);
  const out: number[] = [];
  for (let i = Math.ceil(lo / step); i * step <= hi; i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}
