import React from "react";
import Plot from "react-plotly.js";

function SaliencyHeatmap({ heatmap, title, colorscale = "Jet", size = 400 }) {
  if (!heatmap || heatmap.length === 0) return null;

  return (
    <div style={{ width: `${size}px`, margin: "auto" }}>
      <Plot
        data={[
          {
            z: heatmap,          // 28x28 matrix
            type: "heatmap",
            colorscale,
          }
        ]}
        layout={{
          title: title ? { text: title } : undefined,
          width: size,
          height: size,
          xaxis: { visible: false },
          yaxis: { visible: false, autorange: "reversed" },
          margin: { l: 20, r: 20, t: title ? 40 : 20, b: 20 }
        }}
        config={{ displayModeBar: false }}
      />
    </div>
  );
}

export default SaliencyHeatmap;