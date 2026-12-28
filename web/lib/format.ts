export const fixed = (x: number | null | undefined, digits = 3) =>
  x === null || x === undefined ? "—" : x.toFixed(digits);

export const signed = (x: number | null | undefined, digits = 4) =>
  x === null || x === undefined ? "—" : `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(digits)}`;

export const sequence = (seq: number) => String(seq).padStart(6, "0");
