"use client";

import { useEffect, useState } from "react";

import { ApiError, apiFetch } from "@/lib/api";

export type Resource<T> =
  | { state: "loading" }
  | { state: "ready"; data: T }
  | { state: "error"; status: number | null; detail: string };

/** GET once per path, and again whenever `generation` changes. */
export function useResource<T>(path: string, generation = 0): Resource<T> {
  const key = `${path} ${generation}`;
  const [held, setHeld] = useState<{ key: string; result: Resource<T> } | null>(null);

  useEffect(() => {
    let live = true;
    apiFetch<T>(path)
      .then((data) => live && setHeld({ key, result: { state: "ready", data } }))
      .catch((error: ApiError) => {
        const result = { state: "error" as const, status: error.status, detail: error.message };
        if (live) setHeld({ key, result });
      });
    return () => {
      live = false;
    };
  }, [path, key]);

  return held?.key === key ? held.result : { state: "loading" };
}
