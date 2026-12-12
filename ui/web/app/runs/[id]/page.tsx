"use client";
import { use, useState } from "react";
import { useApi } from "@/lib/useApi";

export default function Run({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const { data } = useApi<any>(`/api/runs/${id}`);
  const [file, setFile] = useState<string | null>(null);
  const { data: fileData } = useApi<any>(file ? `/api/runs/${id}/file?path=${encodeURIComponent(file)}` : null);
  if (!data) return <p className="muted">loading…</p>;
  return (
    <>
      <h2>{data.id}</h2>
      <p>{data.mode} · {data.status} · commit <code>{data.git_commit}</code></p>
      <p>Reproduce: <code>{data.reproduce}</code></p>
      {data.hypotheses.length > 0 && <p>Evidence for: {data.hypotheses.join(", ")}</p>}
      <div className="grid">
        <div className="panel kind-metric"><b>Summary (derived metrics)</b><pre>{JSON.stringify(JSON.parse(data.summary || "null"), null, 1)}</pre></div>
        <div className="panel"><b>Config</b><pre>{JSON.stringify(JSON.parse(data.config || "null"), null, 1)}</pre></div>
      </div>
      <div className="panel"><b>Files</b> (click a .json)
        <ul>{data.files.map((f: string) => <li key={f}>{f.endsWith(".json") ? <a href="#" onClick={(e) => { e.preventDefault(); setFile(f); }}>{f}</a> : f}</li>)}</ul>
        {fileData && <pre className="kind-observation">{JSON.stringify(fileData, null, 1).slice(0, 20000)}</pre>}
      </div>
      <div className="panel kind-observation"><b>Log (tail)</b><pre>{data.log_tail}</pre></div>
    </>
  );
}
