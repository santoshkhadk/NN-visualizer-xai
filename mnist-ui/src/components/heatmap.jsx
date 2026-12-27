import React, { useRef, useState } from "react";
import Plot from "react-plotly.js";
import { postJson } from "../api";
import SaliencyHeatmap from "./SaliencyHeatmap";

const formatSigned = (value) =>
  typeof value === "number" ? `${value >= 0 ? "+" : ""}${value.toFixed(3)}` : "–";

function ExplainHeatmap({ canvasRef }) {
  const [pixelHeatmap, setPixelHeatmap] = useState([]);
  const [topNeuronMaps, setTopNeuronMaps] = useState([]);
  const [selectedNeuron, setSelectedNeuron] = useState(0);
  const [hiddenActivations, setHiddenActivations] = useState([]);
  const [topNeurons, setTopNeurons] = useState([]);
  const [neuronClassContribs, setNeuronClassContribs] = useState([]);
  const [outputProbs, setOutputProbs] = useState([]);
  const [predictedClass, setPredictedClass] = useState(null);

  // 🔥 NEW STATE for processed 28x28 image
  const [processedImage, setProcessedImage] = useState([]);

  // 🔹 IG-related states
  const [pixelIG, setPixelIG] = useState([]);
  const [neuronIG, setNeuronIG] = useState([]);
  const [topNeuronsIGMaps, setTopNeuronsIGMaps] = useState([]);
  const [topNeuronsIGIdx, setTopNeuronsIGIdx] = useState([]);

  const [deactivated, setDeactivated] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const latestRequest = useRef(0);

  const explainDigit = async (deactivate = deactivated) => {
    const requestId = ++latestRequest.current;
    setLoading(true);

    try {
      const result = await postJson("explain_digit", {
        image: canvasRef.current.toDataURL(),
        deactivate_neurons: deactivate
      });

      // A newer toggle was sent while this one was in flight
      if (requestId !== latestRequest.current) return;

      const exp = result.explanation;
      setError("");

      // 🔹 Existing feature states (do NOT remove)
      setPixelHeatmap(exp.pixel_heatmap || []);
      setTopNeuronMaps(exp.top_neuron_maps || []);
      setNeuronClassContribs(exp.neuron_class_contribs || []);
      setSelectedNeuron(0);
      setHiddenActivations(exp.hidden_activations?.[0] || []);
      setTopNeurons(exp.top_neurons || []);
      setOutputProbs(exp.output_probs);
      setPredictedClass(exp.predicted_class ?? null);
      setProcessedImage(result.processed_image || []);

      // 🔹 NEW IG features
      if (exp.pixel_ig) setPixelIG(exp.pixel_ig);
      if (exp.neuron_ig) setNeuronIG(exp.neuron_ig);
      if (exp.top_neurons_ig_maps) setTopNeuronsIGMaps(exp.top_neurons_ig_maps);
      if (exp.top_neurons_ig_idx) setTopNeuronsIGIdx(exp.top_neurons_ig_idx);
    } catch (err) {
      if (requestId === latestRequest.current) setError(err.message);
    } finally {
      if (requestId === latestRequest.current) setLoading(false);
    }
  };

  const getNeuronColors = () => {
    if (!hiddenActivations.length) return [];
    const top3 = new Set(topNeurons.slice(0, 3));
    return hiddenActivations.map((_, idx) => {
      if (deactivated.includes(idx)) return "gray";
      return top3.has(idx) ? "red" : "orange";
    });
  };

  const toggleDeactivate = (n) => {
    const next = deactivated.includes(n)
      ? deactivated.filter(x => x !== n)
      : [...deactivated, n];
    setDeactivated(next);
    explainDigit(next);
  };

  // Deactivated neurons drop out of the top list, so keep them selectable
  const neuronChoices = [...new Set([...topNeurons, ...deactivated])];

  return (
    <div style={{ marginTop: "20px" }}>
      <button onClick={() => explainDigit()} disabled={loading}>
        {loading ? "Explaining…" : "Explain Prediction"}
      </button>

      {error && <p role="alert" style={{ color: "#ff8080" }}>{error}</p>}

      {/* 🔥 SHOW PROCESSED 28x28 IMAGE */}
      {processedImage.length > 0 && (
        <div style={{ marginTop: "20px" }}>
          <h3>Processed 28×28 Image (Model Input)</h3>
          <SaliencyHeatmap heatmap={processedImage} colorscale="Greys" />
        </div>
      )}

      {pixelHeatmap.length > 0 && hiddenActivations.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: "40px", marginTop: "20px" }}>

          {/* LEFT COLUMN */}
          <div>
            <h3>Pixel Importance Heatmap</h3>
            <SaliencyHeatmap heatmap={pixelHeatmap} />

            <h4>Top Neuron Pixel Contributions</h4>
            <div style={{ marginBottom: "10px" }}>
              {topNeuronMaps.map((_, idx) => (
                <button
                  key={idx}
                  onClick={() => setSelectedNeuron(idx)}
                  style={{
                    marginRight: "5px",
                    color: "#111",
                    background: idx === selectedNeuron ? "#ff6666" : "#ccc"
                  }}
                >
                  Neuron {topNeurons[idx]}
                </button>
              ))}
            </div>

            <SaliencyHeatmap heatmap={topNeuronMaps[selectedNeuron]} />

            {/* 🔹 NEW IG Pixel Heatmap */}
            {pixelIG.length > 0 && (
              <div style={{ marginTop: "20px" }}>
                <h4>Integrated Gradients Pixel Heatmap</h4>
                <SaliencyHeatmap heatmap={pixelIG} colorscale="Viridis" />
              </div>
            )}

            {/* 🔹 IG Top Neurons Maps */}
            {topNeuronsIGMaps.length > 0 && (
              <div>
                <h4>Top Neuron IG Maps</h4>
                <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: "10px" }}>
                  {topNeuronsIGMaps.map((m, idx) => (
                    <SaliencyHeatmap
                      key={idx}
                      heatmap={m}
                      title={`Neuron ${topNeuronsIGIdx[idx] ?? idx}`}
                      colorscale="Viridis"
                      size={260}
                    />
                  ))}
                </div>
              </div>
            )}

          </div>

          {/* RIGHT COLUMN */}
          <div>
            <h3>Hidden Layer Activations</h3>
            <Plot
              data={[{
                y: hiddenActivations,
                type: "bar",
                marker: { color: getNeuronColors() }
              }]}
              layout={{
                width: 400,
                height: 400,
                yaxis: { title: { text: "Activation" } },
                xaxis: { title: { text: "Neuron Index" } },
                margin: { l: 50, r: 20, t: 20, b: 50 }
              }}
              config={{ displayModeBar: false }}
            />

            <p>
              <strong>Predicted class:</strong> {predictedClass}
              <br />
              <strong>Top neurons:</strong> {topNeurons.join(", ")}
            </p>

            <h4>Contribution to class {predictedClass}</h4>
            <ul style={{ listStyle: "none", padding: 0 }}>
              {topNeurons.map((n, idx) => (
                <li key={n}>
                  Neuron {n}: <strong>{formatSigned(neuronClassContribs[idx])}</strong>
                </li>
              ))}
            </ul>

            {neuronIG.length > 0 && (
              <div>
                <h4>Neuron Integrated Gradients</h4>
                <Plot
                  data={[{
                    y: neuronIG,
                    type: "bar",
                    marker: {
                      color: neuronIG.map((_, idx) =>
                        topNeuronsIGIdx.includes(idx) ? "red" : "steelblue"
                      )
                    }
                  }]}
                  layout={{
                    width: 400,
                    height: 300,
                    yaxis: { title: { text: "Attribution" } },
                    xaxis: { title: { text: "Neuron Index" } },
                    margin: { l: 50, r: 20, t: 20, b: 50 }
                  }}
                  config={{ displayModeBar: false }}
                />
                <p>
                  <strong>Top IG neurons:</strong>{" "}
                  {topNeuronsIGIdx
                    .map(n => `${n} (${formatSigned(neuronIG[n])})`)
                    .join(", ")}
                </p>
              </div>
            )}

            <div style={{ background: "#444", padding: "10px", borderRadius: "8px" }}>
              <h4>Deactivate Neurons</h4>
              {neuronChoices.map(n => (
                <label key={n} style={{ display: "block" }}>
                  <input
                    type="checkbox"
                    checked={deactivated.includes(n)}
                    onChange={() => toggleDeactivate(n)}
                  />
                  Neuron {n}
                </label>
              ))}
            </div>
          </div>
        </div>
      )}

      {outputProbs.length > 0 && (
        <div style={{ marginTop: "20px" }}>
          <h3>Output Probabilities</h3>
          <Plot
            data={[{
              x: [...Array(10).keys()],
              y: outputProbs.flat(),
              type: "bar",
              marker: { color: "green" }
            }]}
            layout={{
              width: 820,
              height: 300,
              yaxis: { title: { text: "Probability" } },
              xaxis: { title: { text: "Digit" } },
              margin: { l: 50, r: 20, t: 20, b: 50 }
            }}
            config={{ displayModeBar: false }}
          />
        </div>
      )}
    </div>
  );
}

export default ExplainHeatmap;