"use client";
import { useState } from "react";
import { useApi } from "@/lib/useApi";
import { API } from "@/lib/api";

export default function Jobs() {
  const { data } = useApi<any>("/api/jobs");
  const [cmd, setCmd] = useState("");
  const [msg, setMsg] = useState("");
  const submit = async () => {
    const r = await fetch(`${API}/api/job-requests`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cmd }) });
    setMsg(r.ok ? "Request saved in jobs/requests/ (reviewed before it enters the queue)." : "failed");
  };
  if (!data) return <p className="muted">loading…</p>;
  return (
    <>
      <h2>Job queue</h2>
      <table><thead><tr><th>job</th><th>state</th><th>where</th><th>worker</th><th>command</th></tr></thead>
        <tbody>{data.jobs.map((j: any) => (
          <tr key={j.id}><td>{j.id}</td><td><b>{j.state}</b>{j.status?.minutes ? ` (${j.status.minutes} min)` : ""}</td><td>{j.where}</td>
            <td>{j.claim?.worker ?? j.status?.worker ?? ""}{j.claim ? <div className="muted">heartbeat {j.claim.heartbeat}</div> : null}</td>
            <td><code>{j.cmd}</code></td></tr>))}</tbody></table>
      <div className="panel"><b>Request a job</b>
        <div><input style={{ width: "70%" }} value={cmd} onChange={(e) => setCmd(e.target.value)} placeholder="python3 -m experiments.… --config …" />
          <button onClick={submit} disabled={!cmd}>request</button></div><div className="muted">{msg}</div></div>
    </>
  );
}
