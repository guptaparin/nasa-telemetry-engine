import { fixed } from "@/lib/format";
import type { Interval } from "@/lib/results";

/** A number with its 95% interval under it, when the file has one. */
export function Value({ value, ci, digits = 3 }: { value: number | null; ci?: Interval; digits?: number }) {
  return (
    <td>
      <span>{fixed(value, digits)}</span>
      {ci && <small>{`${fixed(ci[0], digits)} to ${fixed(ci[1], digits)}`}</small>}
    </td>
  );
}

export const difference = (x: number, digits = 3) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(digits)}`;
