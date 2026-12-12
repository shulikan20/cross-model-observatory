"use client";
import Link from "next/link";
import { useApi } from "@/lib/useApi";

export default function Overview() {
  const { data, error } = useApi<any>("/api/overview");
  if (error) return <p>API not reachable ({error}). Start it with <code>uvicorn ui.api.app:app --port 8000</code>.</p>;
  if (!data) return <p className="muted">loading…</p>;
  return (
    <>
      <h2>Overview</h2>
      <p className="muted">Colour key, kept separate everywhere:{" "}
        <span className="tag kind-observation">raw observation</span>{" "}
        <span className="tag kind-metric">derived metric</span>{" "}
        <span className="tag kind-interpretation">interpretation</span>{" "}
        <span className="tag kind-hypothesis">hypothesis</span>{" "}
        <span className="tag kind-external">external task graph</span></p>
      <div className="grid">
        <div className="panel kind-hypothesis"><b>Hypotheses</b>
          <ul>{Object.entries(data.hypotheses).map(([k, v]) => <li key={k}>{k}: {String(v)}</li>)}</ul>
          <Link href="/hypotheses">board →</Link></div>
        <div className="panel"><b>Jobs</b>
          <ul>{data.jobs.map((j: any) => <li key={j.id}>{j.id}: <b>{j.state}</b>{j.claim ? ` (${j.claim.worker})` : ""}</li>)}</ul>
          <Link href="/jobs">queue →</Link></div>
        <div className="panel kind-observation"><b>Latest runs</b> ({data.n_runs} total)
          <ul>{data.runs.map((r: any) => <li key={r.id}><Link href={`/runs/${r.id}`}>{r.id}</Link> <span className="muted">{r.mode} · {r.status}</span></li>)}</ul></div>
      </div>
    </>
  );
}
