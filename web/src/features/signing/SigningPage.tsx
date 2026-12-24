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
  const [notice, setNotice] = useState("");
  const [debug, setDebug] = useState<AslRecognitionDebug | null>(null);
  const [trackBox, setTrackBox] = useState<AslRecognitionDebug["box"]>();

  useEffect(() => setNotice(""), [draft]);

  useEffect(() => () => {
    void recognizerRef.current?.stop();
    recognizerRef.current = null;
  }, []);

  const stopCamera = () => {
    const recognizer = recognizerRef.current;
    recognizerRef.current = null;
    void recognizer?.stop();
    setCameraActive(false);
    setDebug(null);
    setTrackBox(undefined);
    setStatus("idle");
    setMessage("Camera stopped. Your draft is saved on this page.");
  };

  const handleUpdate = (snapshot: AslRecognitionSnapshot) => {
    setMessage(snapshot.status);
    setDebug(snapshot.debug ?? null);
    if (!snapshot.handDetected) setTrackBox(undefined);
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

    // Ignore late results from a camera session that has already closed.
    const recognizer = new AslYoloRecognizer(video, snapshot => {
      if (recognizerRef.current === recognizer) handleUpdate(snapshot);
    }, handleStableLetter, box => { if (recognizerRef.current === recognizer) setTrackBox(box); });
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

  const top = debug?.topPredictions[0];
  const box = trackBox;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(draft);
      setNotice("Copied");
    } catch {
      setNotice("Select the text and copy manually.");
    }
  };

  return (
    <main className="studio">
      <header><strong><span className="logo">Ⅲ</span> Sign Studio</strong><small>ASL fingerspelling</small></header>
      <h1>Write by signing</h1>
      <p>Hold one letter steady. Lower your hand between letters. J and Z need motion and are not automatically added; type them in the text box.</p>
      <div className="workspace">
        <section className="card">
          <div className="row"><h2>Camera</h2><span className={status === "ready" ? "live" : ""}>● {status === "ready" ? "Live" : status === "starting" ? "Starting…" : "Offline"}</span></div>
          <div className="preview">
            <video ref={videoRef} muted playsInline aria-label="Local camera preview" />
            {box && <div className="track" style={{left: box.left+"%", top: box.top+"%", width: box.width+"%", height: box.height+"%"}} />}
            {!cameraActive && <div className="empty">
              <svg viewBox="0 0 100 100" width="98" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" aria-hidden="true">
                <path d="M8 26V10H24M76 10H92V26M8 74V90H24M76 90H92V74"/>
                <path d="M38 57V30a5 5 0 0 1 10 0v18-26a5 5 0 0 1 10 0v26-20a5 5 0 0 1 10 0v24-13a5 5 0 0 1 10 0v22a23 23 0 0 1-42 13L22 54q-2-10 8-6Z"/>
              </svg>
              <b>Camera is off</b><small>Video stays on your device</small>
            </div>}
          </div>
          <div className="controls"><button className="primary" onClick={cameraActive ? stopCamera : startCamera}>{cameraActive ? "Stop camera" : "Open camera"}</button>
            <span role="status" className={status === "error" ? "error" : ""}>{message}</span></div>
        </section>
        <section className="card draft">
          <div className="row"><h2>Live prediction</h2><span>{box ? "Hand detected" : "Waiting for hand"}</span></div>
          <div className="score"><strong>{top?.label ?? "–"}</strong>
            <div><div className="row">Confidence <b>{top ? (top.confidence * 100).toFixed(1)+"%" : "—"}</b></div>
              <progress max="1" value={top?.confidence ?? 0} aria-label="Prediction confidence" /></div>
          </div>
          <div className="row"><label htmlFor="letters">Recognized letters</label><span>{Array.from(draft).length} characters</span></div>
          <textarea id="letters" placeholder="Your letters will appear here…" value={draft} onChange={e => setDraft(e.target.value)} />
          <div className="keys">
            <button onClick={() => setDraft(d => d.trimEnd()+" ")} disabled={!draft.trim() || /\s$/.test(draft)}>Space</button>
            <button disabled={!draft} onClick={() => setDraft(d => Array.from(d).slice(0,-1).join(""))}>⌫ Backspace</button>
            <button disabled={!draft} onClick={() => setDraft("")}>Clear</button>
          </div>
          <button className="primary" disabled={!draft} onClick={copy}>Copy text</button>
          {notice && <span role="status">{notice}</span>}
        </section>
      </div>
      {import.meta.env.DEV && <details><summary>Recognition diagnostics</summary>
        <p>Hand height {debug?.handBoxHeightPercent.toFixed(1) ?? "0"}% · View {debug?.inputSource ?? "none"} · 70% minimum · 2 consecutive frames</p>
        {debug?.topPredictions.map(p => <b key={p.label}>{p.label} {(100*p.confidence).toFixed(1)}%　</b>)}
      </details>}
    </main>
  );
}
