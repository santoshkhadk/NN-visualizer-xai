import React, { useRef, useState } from "react";
import Plot from "react-plotly.js";
import { postJson } from "../api";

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
  const latestRequest = useRef(0);

  const explainDigit = async (deactivate = deactivated) => {
    const requestId = ++latestRequest.current;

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
      <button onClick={() => explainDigit()}>Explain Prediction</button>

      {error && <p role="alert" style={{ color: "#ff8080" }}>{error}</p>}

      {/* 🔥 SHOW PROCESSED 28x28 IMAGE */}
      {processedImage.length > 0 && (
        <div style={{ marginTop: "20px" }}>
          <h3>Processed 28×28 Image (Model Input)</h3>
          <Plot
            data={[{
              z: processedImage,
              type: "heatmap",
              colorscale: "grey",
              interpolation: 'none',
              origin: 'upper',
            }]}
            layout={{
              width: 400,
              height: 400,
              xaxis: { visible: false },
              yaxis: { visible: false, autorange: "reversed" },
              margin: { l: 20, r: 20, t: 20, b: 20 }
            }}
            config={{ displayModeBar: false }}
          />
        </div>
      )}

      {pixelHeatmap.length > 0 && hiddenActivations.length > 0 && (
        <div style={{ display: "flex", gap: "40px", marginTop: "20px" }}>

          {/* LEFT COLUMN */}
          <div>
            <h3>Pixel Importance Heatmap</h3>
            <Plot
              data={[{ z: pixelHeatmap, type: "heatmap", colorscale: "Jet" }]}
              layout={{
                width: 400,
                height: 400,
                xaxis: { visible: false },
                yaxis: { visible: false, autorange: "reversed" },
                margin: { l: 20, r: 20, t: 20, b: 20 }
              }}
              config={{ displayModeBar: false }}
            />

            <h4>Top Neuron Pixel Contributions</h4>
            <div style={{ marginBottom: "10px" }}>
              {topNeuronMaps.map((_, idx) => (
                <button
                  key={idx}
                  onClick={() => setSelectedNeuron(idx)}
                  style={{
                    marginRight: "5px",
                    background: idx === selectedNeuron ? "#ff6666" : "#ccc"
                  }}
                >
                  Neuron {topNeurons[idx]}
                </button>
              ))}
            </div>

            {topNeuronMaps.length > 0 && topNeuronMaps[selectedNeuron] && (
              <Plot
                data={[{
                  z: topNeuronMaps[selectedNeuron],
                  type: "heatmap",
                  colorscale: "Jet"
                }]}
                layout={{
                  width: 400,
                  height: 400,
                  xaxis: { visible: false },
                  yaxis: { visible: false, autorange: "reversed" },
                  margin: { l: 20, r: 20, t: 20, b: 20 }
                }}
                config={{ displayModeBar: false }}
              />
            )}

            {/* 🔹 NEW IG Pixel Heatmap */}
            {pixelIG.length > 0 && (
              <div style={{ marginTop: "20px" }}>
                <h4>Integrated Gradients Pixel Heatmap</h4>
                <Plot
                  data={[{ z: pixelIG, type: "heatmap", colorscale: "Viridis" }]}
                  layout={{
                    width: 400,
                    height: 400,
                    xaxis: { visible: false },
                    yaxis: { visible: false, autorange: "reversed" },
                    margin: { l: 20, r: 20, t: 20, b: 20 }
                  }}
                  config={{ displayModeBar: false }}
                />
              </div>
            )}

            {/* 🔹 IG Top Neurons Maps */}
            {topNeuronsIGMaps.length > 0 && (
              <div>
                <h4>Top Neuron IG Maps</h4>
                <div style={{ display: "flex", gap: "10px" }}>
                  {topNeuronsIGMaps.map((m, idx) => (
                    <Plot
                      key={idx}
                      data={[{ z: m, type: "heatmap", colorscale: "Viridis" }]}
                      layout={{
                        width: 400,
                        height: 400,
                        xaxis: { visible: false },
                        yaxis: { visible: false, autorange: "reversed" },
                        margin: { l: 5, r: 5, t: 5, b: 5 }
                      }}
                      config={{ displayModeBar: false }}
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
                yaxis: { title: "Activation" },
                xaxis: { title: "Neuron Index" },
                margin: { l: 50, r: 20, t: 20, b: 50 }
              }}
              config={{ displayModeBar: false }}
            />

            <p>
              <strong>Predicted class:</strong> {predictedClass}
              <br />
              <strong>Top neurons:</strong> {topNeurons.join(", ")}
            </p>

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
              yaxis: { title: "Probability" },
              xaxis: { title: "Digit" },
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