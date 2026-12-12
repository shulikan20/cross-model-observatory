"use client";
import { useEffect, useState } from "react";
import { get } from "./api";
export function useApi<T = any>(path: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!path) return;
    get<T>(path).then(setData).catch((e) => setError(String(e)));
  }, [path]);
  return { data, error };
}
