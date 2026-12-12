"use client";
import { useState } from "react";
import { useApi } from "@/lib/useApi";

export default function Findings() {
  const { data } = useApi<any[]>("/api/findings");
  const [q, setQ] = useState("");
  if (!data) return <p className="muted">loading…</p>;
  const shown = data.filter((f) => !q || f.body.toLowerCase().includes(q.toLowerCase())).reverse();
  return (
    <>
      <h2>Lab notebook (FINDINGS.md, newest first; entries are never edited)</h2>
      <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="filter…" />
      {shown.map((f, i) => (
        <details key={i} className="panel"><summary><b>{f.title}</b> {f.label && <span className="tag">{f.label}</span>}</summary>
          <pre>{f.body}</pre></details>))}
    </>
  );
}
