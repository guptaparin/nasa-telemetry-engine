"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

import { StatusState } from "@/components/StatusState";
import { ApiError, apiFetch } from "@/lib/api";

type Connection = { state: "checking" | "online" | "offline" | "unready"; detail: string };

const Context = createContext<Connection>({ state: "online", detail: "" });

export const useConnection = () => useContext(Context);

/** Polls /api/health, so a stopped API is noticed even while nothing else is asking. */
export function ConnectionProvider({
  children,
  interval = 3000,
}: {
  children: ReactNode;
  interval?: number;
}) {
  const [connection, setConnection] = useState<Connection>({ state: "checking", detail: "" });

  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const check = async () => {
      let next: Connection = { state: "online", detail: "" };
      try {
        await apiFetch("/api/health");
      } catch (error) {
        const { status, message } = error as ApiError;
        next = { state: status === null ? "offline" : "unready", detail: message };
      }
      if (!live) return;
      setConnection((c) => (c.state === next.state && c.detail === next.detail ? c : next));
      timer = setTimeout(check, interval);
    };
    check();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [interval]);

  return <Context.Provider value={connection}>{children}</Context.Provider>;
}

/** Renders a view only while the API can serve it; otherwise says why. */
export function Connected({ children }: { children: ReactNode }) {
  const { state, detail } = useConnection();
  if (state === "checking") return <StatusState state="loading" />;
  if (state === "offline") return <StatusState state="error" status={null} detail={detail} />;
  if (state === "unready") return <StatusState state="error" status={503} detail={detail} />;
  return children;
}
