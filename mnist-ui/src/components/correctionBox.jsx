import React, { useState } from "react";
import { postJson } from "../api";

export default function CorrectionBox({ canvasRef, onTrained, onReset }) {
  const [correctDigit, setCorrectDigit] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const sendCorrection = async () => {
    const label = Number(correctDigit);
    if (correctDigit === "" || !Number.isInteger(label) || label < 0 || label > 9) {
      setMsg("Enter the correct digit (0-9)");
      return;
    }

    setBusy(true);
    try {
      await postJson("correct_digit", {
        image: canvasRef.current.toDataURL(),
        label,
      });
      setMsg("✅ Model trained! (kept in memory until the server restarts)");
      setCorrectDigit("");
      onTrained && onTrained(); // re-predict
    } catch (e) {
      setMsg(`❌ ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  const resetModel = async () => {
    setBusy(true);
    try {
      await postJson("reset_model", {});
      setMsg("↩️ Corrections discarded, model is back to the saved weights");
      onReset && onReset();
    } catch (e) {
      setMsg(`❌ ${e.message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ marginTop: "20px", background: "#444", padding: "10px", borderRadius: "8px" }}>
      <h3>Wrong prediction?</h3>

      <input
        type="number"
        min="0"
        max="9"
        value={correctDigit}
        onChange={(e) => setCorrectDigit(e.target.value)}
        placeholder="Correct digit"
        style={{ padding: "6px", marginRight: "10px", width: "8em" }}
      />

      <button onClick={sendCorrection} disabled={busy}>Train Model</button>
      <button onClick={resetModel} disabled={busy} style={{ marginLeft: "10px" }}>
        Reset Model
      </button>

      {msg && <p>{msg}</p>}
    </div>
  );
}