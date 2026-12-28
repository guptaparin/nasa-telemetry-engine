import { START_API } from "@/lib/api";

type Props =
  | { state: "loading" }
  | { state: "error"; status: number | null; detail: string };

/** What a view shows instead of data: loading, API offline, or a missing artifact. */
export function StatusState(props: Props) {
  if (props.state === "loading") {
    return (
      <p className="state" role="status">
        Loading
      </p>
    );
  }
  if (props.status === null) {
    return (
      <div className="state state-alarm" role="alert">
        <strong>API offline</strong>
        <p>Start it in the project folder with its virtual environment; this view reconnects by itself.</p>
        <code>{START_API}</code>
      </div>
    );
  }
  return (
    <div className="state state-caution" role="alert">
      <strong>{props.status === 503 ? "Missing artifact" : "The API refused the request"}</strong>
      <p>{props.detail}</p>
    </div>
  );
}
