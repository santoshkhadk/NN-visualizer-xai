import React, { useRef, useState } from "react";
import CanvasDraw from "./components/canva";
import PredictionList from "./components/predictionList";
import CorrectionBox from "./components/correctionBox";
import ExplainHeatmap from "./components/heatmap";
import { postJson } from "./api";

function App() {
  const canvasRef = useRef(null);
  const [drawing, setDrawing] = useState(false);
  const [predictions, setPredictions] = useState(null);
  const [error, setError] = useState("");

  const startDrawing = () => setDrawing(true);

  const stopDrawing = () => {
    setDrawing(false);
    canvasRef.current.getContext("2d").beginPath();
  };

  const draw = (e) => {
    if (!drawing) return;

    const ctx = canvasRef.current.getContext("2d");
    const rect = canvasRef.current.getBoundingClientRect();

    ctx.lineWidth = 15;
    ctx.lineCap = "round";
    ctx.strokeStyle = "white";

    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
  };

  const clearCanvas = () => {
    const ctx = canvasRef.current.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, 280, 280);
    setPredictions(null);
    setError("");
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

      <CorrectionBox canvasRef={canvasRef} onTrained={predictDigit} />
      <ExplainHeatmap canvasRef={canvasRef} />
    </div>
  );
}

export default App;