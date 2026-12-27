import React, { useRef, useState } from "react";
import CanvasDraw from "./components/canva";
import PredictionList from "./components/predictionList";
import CorrectionBox from "./components/correctionBox";
import ExplainHeatmap from "./components/heatmap";
import { postJson } from "./api";

function App() {
  const canvasRef = useRef(null);
  const drawing = useRef(false);
  const [predictions, setPredictions] = useState(null);
  const [error, setError] = useState("");
  const [explainKey, setExplainKey] = useState(0);

  // An explanation describes one drawing and one set of weights, so it is
  // dropped (by remounting the panel) whenever either of them changes
  const dropExplanation = () => setExplainKey((k) => k + 1);

  const canvasPoint = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    // rect includes the border, the drawing surface starts inside it
    return [
      e.clientX - rect.left - canvas.clientLeft,
      e.clientY - rect.top - canvas.clientTop,
    ];
  };

  const startDrawing = (e) => {
    drawing.current = true;
    // Keep receiving moves and the release even if the pointer leaves the canvas
    e.currentTarget.setPointerCapture(e.pointerId);

    const ctx = canvasRef.current.getContext("2d");
    ctx.beginPath();
    ctx.moveTo(...canvasPoint(e));
    draw(e);
  };

  const stopDrawing = () => {
    drawing.current = false;
    canvasRef.current.getContext("2d").beginPath();
  };

  const draw = (e) => {
    if (!drawing.current) return;

    const ctx = canvasRef.current.getContext("2d");
    const [x, y] = canvasPoint(e);

    ctx.lineWidth = 15;
    ctx.lineCap = "round";
    ctx.strokeStyle = "white";

    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
  };

  const clearCanvas = () => {
    const ctx = canvasRef.current.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, 280, 280);
    setPredictions(null);
    setError("");
    dropExplanation();
  };

  const predictDigit = async () => {
    try {
      const result = await postJson("predict_digit", {
        image: canvasRef.current.toDataURL(),
      });
      setPredictions(result.predictions);
      setError("");
    } catch (e) {
      setPredictions(null);
      setError(e.message);
    }
  };

  return (
    <div style={{ textAlign: "center", color: "white", fontFamily: "sans-serif" }}>
      <h1>Draw a Digit</h1>

      <CanvasDraw
        canvasRef={canvasRef}
        startDrawing={startDrawing}
        stopDrawing={stopDrawing}
        draw={draw}
        predictDigit={predictDigit}
        clearCanvas={clearCanvas}
      />

      {error && <p role="alert" style={{ color: "#ff8080" }}>{error}</p>}

      <PredictionList predictions={predictions} />

      <CorrectionBox
        canvasRef={canvasRef}
        onTrained={() => {
          dropExplanation();
          predictDigit();
        }}
        onReset={() => {
          dropExplanation();
          if (predictions) predictDigit();
        }}
      />
      <ExplainHeatmap key={explainKey} canvasRef={canvasRef} />
    </div>
  );
}

export default App;