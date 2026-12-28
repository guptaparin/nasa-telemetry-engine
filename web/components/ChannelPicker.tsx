import type { ChannelInfo } from "@/lib/api";

export const splitName = (split: ChannelInfo["split"]) => (split === "dev" ? "DEV" : "HELD-OUT");

type Props = { channels: ChannelInfo[]; selected: string; onSelect: (id: string) => void };

export function ChannelPicker({ channels, selected, onSelect }: Props) {
  return (
    <label>
      Channel
      <select value={selected} onChange={(e) => onSelect(e.target.value)}>
        {channels.map((c) => (
          <option key={c.id} value={c.id}>
            {`${c.id} ${c.spacecraft} ${splitName(c.split)}`}
          </option>
        ))}
      </select>
    </label>
  );
}
