"use client";
import dynamic from "next/dynamic";
import type { ComponentType } from "react";
type PlotProps = { data: any[]; layout?: any; config?: any };
const Plot = dynamic(async () => {
  const Plotly = (await import("plotly.js-dist-min")).default;
  const factory = (await import("react-plotly.js/factory")).default;
  return factory(Plotly) as ComponentType<PlotProps>;
}, { ssr: false }) as ComponentType<PlotProps>;
export default Plot;
