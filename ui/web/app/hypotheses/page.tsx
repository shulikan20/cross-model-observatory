"use client";
import Link from "next/link";
import { useApi } from "@/lib/useApi";

export default function Hypotheses() {
  const { data } = useApi<any[]>("/api/hypotheses");
  if (!data) return <p className="muted">loading…</p>;
  return (
    <>
      <h2>Hypothesis board</h2>
      <p className="muted">Statements, predictions and kill criteria are fixed when written; only status moves, with a dated note.</p>
      <table><thead><tr><th>id</th><th>statement</th><th>mode</th><th>prediction / kill criterion</th><th>status &amp; history</th><th>runs</th></tr></thead>
        <tbody>{data.map((h) => (
          <tr key={h.id} className="kind-hypothesis">
            <td>{h.id}<div className="muted">{h.family}</div></td>
            <td>{h.statement}<div className="muted">{h.findings_ref}</div></td>
            <td>{h.mode}</td>
            <td><div>{h.prediction}</div><div className="muted">kill: {h.kill_criterion}</div></td>
            <td><b>{h.status}</b>{h.history.map((s: any, i: number) => <div key={i} className="muted">{s.ts.slice(0, 16)} {s.status}: {s.note}</div>)}</td>
            <td>{h.runs.map((r: string) => <div key={r}><Link href={`/runs/${r}`}>{r}</Link></div>)}</td>
          </tr>))}</tbody></table>
    </>
  );
}
