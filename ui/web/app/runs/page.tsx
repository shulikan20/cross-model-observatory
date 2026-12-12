"use client";
import Link from "next/link";
import { useApi } from "@/lib/useApi";

export default function Runs() {
  const { data } = useApi<any[]>("/api/runs");
  if (!data) return <p className="muted">loading…</p>;
  return (
    <>
      <h2>Runs</h2>
      <table><thead><tr><th>run</th><th>mode</th><th>status</th><th>commit</th><th>reproduce</th></tr></thead>
        <tbody>{data.map((r) => (
          <tr key={r.id}><td><Link href={`/runs/${r.id}`}>{r.id}</Link></td><td>{r.mode}</td><td>{r.status}</td>
            <td><code>{(r.git_commit || "").slice(0, 10)}</code></td><td><code>{r.reproduce}</code></td></tr>))}</tbody></table>
    </>
  );
}
