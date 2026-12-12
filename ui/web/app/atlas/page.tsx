"use client";
import { useEffect, useMemo, useState } from "react";
import { useApi } from "@/lib/useApi";
import Plot from "./Plot";

// Atlas: reads precomputed view files (runs/views/*.json) written by engine jobs; computes nothing.
// View schema "layer_matrix": {kind, models:[..], metrics:{name:{"A|B": [[...]]}}, functional:{...}}
// View schema "heatmaps": {kind, title, panels:[{title, x:[..], y:[..], z:[[..]], xlabel, ylabel}]}
// View schema "points": {kind, model, layers:[..], projections:{name:{layer:[[x,y],..]}}, labels:[..], meta:[{..}]}
export default function Atlas() {
  const { data: views } = useApi<string[]>("/api/views");
  const [name, setName] = useState<string | null>(null);
  useEffect(() => { if (views && views.length && !name) setName(views[0]); }, [views, name]);
  const { data: v } = useApi<any>(name ? `/api/views/${name}` : null);
  return (
    <>
      <h2>Atlas</h2>
      <p className="muted">Derived metrics from cached activations. Projections are switchable: no single 2-D picture is treated as the truth.</p>
      {views && views.length === 0 && <p>No view files yet (they appear when structure jobs finish).</p>}
      <select value={name ?? ""} onChange={(e) => setName(e.target.value)}>{(views ?? []).map((x) => <option key={x}>{x}</option>)}</select>
      {v?.kind === "layer_matrix" && <LayerMatrix v={v} />}
      {v?.kind === "points" && <Points v={v} />}
      {v?.kind === "heatmaps" && <Heatmaps v={v} />}
    </>
  );
}

function LayerMatrix({ v }: { v: any }) {
  const metrics = Object.keys(v.metrics);
  const [metric, setMetric] = useState(metrics[0]);
  const pairs = Object.keys(v.metrics[metric] ?? {});
  const [pair, setPair] = useState(pairs[0]);
  const z = v.metrics[metric]?.[pair];
  const [a, b] = (pair ?? "|").split("|");
  return (
    <div className="panel kind-metric">
      <select value={metric} onChange={(e) => setMetric(e.target.value)}>{metrics.map((m) => <option key={m}>{m}</option>)}</select>{" "}
      <select value={pair} onChange={(e) => setPair(e.target.value)}>{pairs.map((p) => <option key={p}>{p}</option>)}</select>
      {z && <Plot data={[{ z, type: "heatmap", colorscale: "Viridis" }]}
        layout={{ width: 640, height: 560, title: { text: `${metric}: ${a} (rows) vs ${b} (cols)` },
          xaxis: { title: { text: `${b} layer` } }, yaxis: { title: { text: `${a} layer` } } }} />}
      {v.functional?.[pair] && <div className="panel"><b>Functional measure at sampled cells</b><pre>{JSON.stringify(v.functional[pair], null, 1)}</pre></div>}
    </div>
  );
}

function Points({ v }: { v: any }) {
  const projs = Object.keys(v.projections);
  const [proj, setProj] = useState(projs[0]);
  const layers: number[] = v.layers;
  const [li, setLi] = useState(0);
  const [colorBy, setColorBy] = useState(Object.keys(v.meta[0] ?? {})[0] ?? "");
  const pts = v.projections[proj]?.[String(layers[li])] ?? [];
  const groups = useMemo(() => {
    const g: Record<string, number[]> = {};
    v.meta.forEach((m: any, i: number) => { const k = String(m[colorBy]); (g[k] ??= []).push(i); });
    return g;
  }, [v, colorBy]);
  return (
    <div className="panel kind-metric">
      <select value={proj} onChange={(e) => setProj(e.target.value)}>{projs.map((p) => <option key={p}>{p}</option>)}</select>{" "}
      colour by <select value={colorBy} onChange={(e) => setColorBy(e.target.value)}>{Object.keys(v.meta[0] ?? {}).map((k) => <option key={k}>{k}</option>)}</select>{" "}
      layer {layers[li]} <input type="range" min={0} max={layers.length - 1} value={li} onChange={(e) => setLi(+e.target.value)} />
      <Plot data={Object.entries(groups).map(([k, idx]) => ({ x: idx.map((i) => pts[i]?.[0]), y: idx.map((i) => pts[i]?.[1]),
        text: idx.map((i) => v.labels[i]), mode: "markers", type: "scattergl", name: k }))}
        layout={{ width: 900, height: 640, title: { text: `${v.model} · ${proj} · layer ${layers[li]}` } }} />
    </div>
  );
}

function Heatmaps({ v }: { v: any }) {
  const [pi, setPi] = useState(0);
  const p = v.panels?.[pi];
  return (
    <div className="panel kind-metric">
      <p className="muted">{v.title}</p>
      <select value={pi} onChange={(e) => setPi(+e.target.value)}>{(v.panels ?? []).map((q: any, i: number) => <option key={i} value={i}>{q.title}</option>)}</select>
      {p && <Plot data={[{ z: p.z, x: p.x, y: p.y, type: "heatmap", colorscale: "RdBu", reversescale: true, zmid: 0 }]}
        layout={{ width: 720, height: 360, title: { text: p.title },
          xaxis: { title: { text: p.xlabel } }, yaxis: { title: { text: p.ylabel } } }} />}
    </div>
  );
}
