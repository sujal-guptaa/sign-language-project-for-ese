import { useEffect, useRef, useState } from "react";
import {
  AslYoloRecognizer,
  type AslRecognitionDebug,
  type AslRecognitionSnapshot,
  type AslStableLetter,
} from "./model/aslYoloRecognizer";
import "./SigningPage.css";

type Status = "idle" | "starting" | "ready" | "error";

function isStartupMessage(message: string): boolean {
  return /permission|loading|camera open/i.test(message);
}

export function SigningPage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const recognizerRef = useRef<AslYoloRecognizer | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [message, setMessage] = useState("Open the camera, then hold an ASL letter sign in view.");
  const [draft, setDraft] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [debug, setDebug] = useState<AslRecognitionDebug | null>(null);

  useEffect(() => () => {
    void recognizerRef.current?.stop();
    recognizerRef.current = null;
  }, []);

  const stopCamera = () => {
    const recognizer = recognizerRef.current;
    recognizerRef.current = null;
    void recognizer?.stop();
    setCameraActive(false);
    setStatus("idle");
    setMessage("Camera stopped. Your recognized letters remain in the text area.");
  };

  const handleUpdate = (snapshot: AslRecognitionSnapshot) => {
    setMessage(snapshot.status);
    setDebug(snapshot.debug ?? null);
    if (snapshot.modelReady) {
      setStatus("ready");
    } else if (isStartupMessage(snapshot.status)) {
      setStatus("starting");
    }
  };

  const handleStableLetter = (letter: AslStableLetter) => {
    setDraft((current) => `${current}${letter.label}`);
  };

  const startCamera = async () => {
    const video = videoRef.current;
    if (!video || recognizerRef.current) return;

    const recognizer = new AslYoloRecognizer(video, handleUpdate, handleStableLetter);
    recognizerRef.current = recognizer;
    setCameraActive(true);
    setStatus("starting");
    setMessage("Opening camera and loading hand tracking and the ASL A–Z model…");
    try {
      await recognizer.start();
      if (recognizerRef.current === recognizer) setStatus("ready");
    } catch (error) {
      if (recognizerRef.current !== recognizer) return;
      recognizerRef.current = null;
      setCameraActive(false);
      setStatus("error");
      setMessage(error instanceof Error ? error.message : "Could not start sign recognition.");
    }
  };

  const busy = status === "starting";
  return (
    <main className="signing-page">
      <section className="signing-card">
        <p className="signing-eyebrow">ASL fingerspelling</p>
        <h1>Write by signing letters</h1>
        <p className="signing-intro">
          The camera tracks your hand landmarks and recognizes one held ASL letter. Lower your hand before signing the next letter.
        </p>

        <div className="signing-video-frame">
          <video ref={videoRef} muted playsInline aria-label="Local camera preview" />
          <div className="signing-crop-guide" aria-hidden="true" />
          {!cameraActive && <span className="signing-camera-placeholder">Camera preview</span>}
        </div>

        <div className="signing-controls">
          <button type="button" onClick={() => void startCamera()} disabled={busy || cameraActive}>
            Open camera
          </button>
          <button type="button" onClick={stopCamera} disabled={!cameraActive}>
            Stop camera
          </button>
        </div>

        <p className={`signing-status ${status === "error" ? "is-error" : ""}`} role="status">{message}</p>
        <label className="signing-draft-label" htmlFor="signing-draft">Recognized letters</label>
        <div style={{ display: "flex", alignItems: "stretch", gap: 8 }}>
          <textarea
            id="signing-draft"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            rows={4}
            style={{ flex: 1 }}
          />
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <button
              type="button"
              onClick={() => setDraft((current) => current && !/\s$/.test(current) ? `${current} ` : current)}
              aria-label="Add a space"
            >
              Space
            </button>
            <button
              type="button"
              onClick={() => setDraft((current) => Array.from(current).slice(0, -1).join(""))}
              aria-label="Delete the last character"
            >
              Backspace
            </button>
          </div>
        </div>
        <p className="signing-note">Show one hand clearly, hold each letter briefly, and lower your hand between letters.</p>
        <p className="signing-note">The model checks the full camera view first and uses hand coordinates for a closer retry when needed.</p>
        {import.meta.env.DEV && (
          <section
            aria-label="ASL recognition debug"
            style={{ marginTop: 16, padding: 12, border: "1px solid #b8c6d2", borderRadius: 9, fontFamily: "monospace" }}
          >
            <strong>Recognition debug</strong>
            <p style={{ margin: "8px 0 4px" }}>
              Hand box: {debug ? `${debug.handBoxHeightPercent.toFixed(1)}% of frame height` : "waiting"}
            </p>
            <p style={{ margin: "4px 0" }}>Input used: {debug?.inputSource ?? "waiting"}</p>
            <ol style={{ margin: "4px 0", paddingLeft: 22 }}>
              {(debug?.topPredictions ?? []).map((prediction) => (
                <li key={prediction.label}>
                  {prediction.label}: {(prediction.confidence * 100).toFixed(1)}%
                </li>
              ))}
            </ol>
          </section>
        )}
      </section>
    </main>
  );
}
