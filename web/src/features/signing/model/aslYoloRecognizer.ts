import { matchesTrackedHand } from "./detectionGeometry";
import { HandAbsence } from "./handAbsence";
import { requiresMotion } from "./motionLetters";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import * as ort from "onnxruntime-web";

const IMAGE_SIZE = 512;
const SAMPLE_INTERVAL_MS = 1000 / 15;
const CONFIDENCE_THRESHOLD = 0.70;
const STABLE_PREDICTIONS_REQUIRED = 2;
const RELEASE_TO_REARM_MS = 350;

export interface AslStableLetter {
  label: string;
  confidence: number;
}

export interface AslRecognitionSnapshot {
  handDetected: boolean;
  status: string;
  prediction?: AslStableLetter;
  modelReady: boolean;
  debug?: AslRecognitionDebug;
}

export interface AslRecognitionDebug {
  topPredictions: AslStableLetter[];
  handBoxHeightPercent: number;
  box?: { left: number; top: number; width: number; height: number };
  inputSource: "full-frame" | "hand-crop" | "none";
}

interface ModelManifest {
  inputName: string;
  outputName: string;
  inputSize: number;
  confidenceThreshold: number;
  outputFormat: string;
}

type OnUpdate = (state: AslRecognitionSnapshot) => void;
type OnStableLetter = (letter: AslStableLetter) => void;
type FrameCrop = { x: number; y: number; width: number; height: number };
type HandCrop = FrameCrop & { box: AslRecognitionDebug["box"]; boxHeightPercent: number; bounds: FrameCrop };
type FramePrediction = {
  letter?: AslStableLetter;
  topPredictions?: AslStableLetter[];
  source?: "full-frame" | "hand-crop";
};

/** Runs the approved ASL detector in the browser; camera frames never leave this tab. */
export class AslYoloRecognizer {
  private stream?: MediaStream;
  private handLandmarker?: HandLandmarker;
  private session?: ort.InferenceSession;
  private manifest?: ModelManifest;
  private labels: string[] = [];
  private animationFrame = 0;
  private lastSampleAt = 0;
  private readonly handAbsence = new HandAbsence();
  private lastStableLabel = "";
  private stableCount = 0;
  private lockedUntilRelease = false;
  private inFlight = false;
  private stopped = true;
  private readonly frame = document.createElement("canvas");
  private readonly frameContext = this.frame.getContext("2d");
  private readonly input = new Float32Array(IMAGE_SIZE * IMAGE_SIZE * 3);
  private lastVideoTime = -1;
  private readonly canvas = document.createElement("canvas");
  private readonly context = this.canvas.getContext("2d", { willReadFrequently: true });

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly onUpdate: OnUpdate,
    private readonly onStableLetter: OnStableLetter,
    private readonly onTrack: (box: AslRecognitionDebug["box"]) => void = () => {},
  ) {
    this.canvas.width = IMAGE_SIZE;
    this.canvas.height = IMAGE_SIZE;
  }

  async start(): Promise<void> {
    this.stopped = false;
    this.onUpdate({ handDetected: false, status: "Requesting camera permission…", modelReady: false });

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });
      if (this.stopped) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();
      if (this.stopped) return;

      this.onUpdate({ handDetected: false, status: "Camera open. Loading hand tracking and the ASL A–Z model…", modelReady: false });
      // Serve matching local runtime assets so recognition also works offline.
      // Override only the binary; ONNX Runtime's bundled loader avoids public-folder imports in Vite.
      ort.env.wasm.wasmPaths = {
        wasm: `${import.meta.env.BASE_URL}runtime/onnxruntime/ort-wasm-simd-threaded.jsep.wasm`,
      };
      ort.env.wasm.numThreads = 1;
      const visionFiles = await FilesetResolver.forVisionTasks(
        `${import.meta.env.BASE_URL}runtime/mediapipe`,
      );
      if (this.stopped) return;
      const handLandmarker = await HandLandmarker.createFromOptions(visionFiles, {
        baseOptions: { modelAssetPath: `${import.meta.env.BASE_URL}models/hand_landmarker.task` },
        runningMode: "VIDEO",
        numHands: 1,
      });
      if (this.stopped) {
        handLandmarker.close();
        return;
      }
      this.handLandmarker = handLandmarker;
      await this.loadModel();
      if (!this.stopped) this.animationFrame = requestAnimationFrame(this.processFrame);
    } catch (error) {
      if (this.stopped) {
        await this.stop();
        return;
      }
      this.onUpdate({
        handDetected: false,
        status: error instanceof Error ? error.message : "Could not start ASL sign recognition.",
        modelReady: false,
      });
      await this.stop();
      throw error;
    }
  }

  async stop(): Promise<void> {
    this.stopped = true;
    cancelAnimationFrame(this.animationFrame);
    this.handLandmarker?.close();
    this.handLandmarker = undefined;
    this.session?.release();
    this.session = undefined;
    this.manifest = undefined;
    this.labels = [];
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    this.video.pause();
    this.video.srcObject = null;
  }

  private async loadModel(): Promise<void> {
    const root = `${import.meta.env.BASE_URL}models/asl-alphabet/`;
    const [manifestResponse, labelsResponse] = await Promise.all([
      fetch(`${root}manifest.json`),
      fetch(`${root}labels.json`),
    ]);
    if (!manifestResponse.ok || !labelsResponse.ok) {
      throw new Error("The ASL A–Z model files could not be loaded.");
    }

    const manifest = (await manifestResponse.json()) as ModelManifest;
    const labels = (await labelsResponse.json()) as string[];
    if (this.stopped) return;
    if (manifest.inputSize !== IMAGE_SIZE || manifest.outputFormat !== "xyxy-confidence-class"
      || labels.length !== 26 || !labels.every((label) => /^[A-Z]$/.test(label))) {
      throw new Error("The ASL model settings do not match the browser recognizer.");
    }

    const session = await ort.InferenceSession.create(
      `${root}asl_unified_letters_yolo11n_mp_best.onnx`,
      { executionProviders: ["wasm"] },
    );
    if (this.stopped) {
      await session.release();
      return;
    }
    this.session = session;
    this.manifest = manifest;
    this.labels = labels;
    this.onUpdate({ handDetected: false, status: "Camera ready. Show one ASL letter sign.", modelReady: true });
  }

  private processFrame = (timestamp: number): void => {
    if (this.stopped) return;
    this.animationFrame = requestAnimationFrame(this.processFrame);
    if (this.inFlight || timestamp - this.lastSampleAt < SAMPLE_INTERVAL_MS || !this.session || !this.handLandmarker) return;
    if (this.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !this.context) return;

    // Never count a repeated camera frame as a second confirmation.
    if (this.video.currentTime === this.lastVideoTime || !this.frameContext) return;
    this.lastVideoTime = this.video.currentTime;
    this.lastSampleAt = timestamp;
    this.inFlight = true;
    try {
      // Tracking and both detector views must see the same instant, even on slow devices.
      if (this.frame.width !== this.video.videoWidth || this.frame.height !== this.video.videoHeight) {
        this.frame.width = this.video.videoWidth;
        this.frame.height = this.video.videoHeight;
      }
      this.frameContext.drawImage(this.video, 0, 0);
      const result = this.handLandmarker.detectForVideo(this.frame, timestamp);
      const landmarks = result.landmarks[0];
      if (!landmarks) {
        this.onTrack(undefined);
        this.handleNoDetection(timestamp);
        this.inFlight = false;
        return;
      }

      this.handAbsence.reset();
      const handCrop = this.cropAroundHand(landmarks, this.video.videoWidth, this.video.videoHeight);
      this.onTrack(handCrop.box);
      void this.classifyFrame(handCrop)
      .then((result) => {
        if (this.stopped) return;
        const debug: AslRecognitionDebug = {
          box: handCrop.box,
          topPredictions: result.topPredictions ?? [],
          handBoxHeightPercent: handCrop.boxHeightPercent,
          inputSource: result.source ?? "none",
        };
        if (!result.letter) {
          // A visible hand with no class prediction also breaks the consecutive streak.
          this.lastStableLabel = "";
          this.stableCount = 0;
          this.onUpdate({
            handDetected: true,
            status: this.lockedUntilRelease
              ? "Lower your hand to sign again."
              : "Hand tracked, but the letter is unclear. Keep your whole hand in view and adjust its distance.",
            modelReady: true,
            debug,
          });
          return;
        }
        this.consumePrediction(result.letter, debug);
      })
      .catch((error: unknown) => {
        if (!this.stopped) {
          this.stableCount = 0;
          this.onUpdate({
            handDetected: false,
            status: error instanceof Error ? error.message : "ASL recognition failed for this frame.",
            modelReady: Boolean(this.session),
          });
        }
      })
      .finally(() => { this.inFlight = false; });
    } catch (error) {
      // A tracking error is not evidence that the hand stayed absent.
      this.handAbsence.reset();
      this.stableCount = 0;
      this.inFlight = false;
      if (!this.stopped) {
        this.onUpdate({
          handDetected: false,
          status: error instanceof Error ? error.message : "Hand tracking failed for this frame.",
          modelReady: Boolean(this.session),
          debug: { topPredictions: [], handBoxHeightPercent: 0, inputSource: "none" },
        });
      }
    }
  };

  private async classifyFrame(handCrop: HandCrop): Promise<FramePrediction> {
    const context = this.context;
    const session = this.session;
    const manifest = this.manifest;
    if (!context || !session || !manifest || !this.video.videoWidth || !this.video.videoHeight) return {};

    // Use the original full camera view first and retry weak results on the hand crop.
    const wide = await this.predictCrop({ x: 0, y: 0, width: this.frame.width, height: this.frame.height }, handCrop.bounds);
    if (this.stopped || (wide.letter?.confidence ?? 0) >= CONFIDENCE_THRESHOLD) {
      return { ...wide, source: "full-frame" };
    }
    const close = await this.predictCrop(handCrop, handCrop.bounds);
    return (close.letter?.confidence ?? 0) > (wide.letter?.confidence ?? 0)
      ? { ...close, source: "hand-crop" }
      : { ...wide, source: "full-frame" };
  }

  private async predictCrop(crop: FrameCrop, handBounds: FrameCrop): Promise<FramePrediction> {
    const context = this.context;
    const session = this.session;
    const manifest = this.manifest;
    if (!context || !session || !manifest) return {};

    // Preserve aspect ratio and use the same gray padding as YOLO letterboxing.
    const scale = Math.min(IMAGE_SIZE / crop.width, IMAGE_SIZE / crop.height);
    const width = Math.round(crop.width * scale);
    const height = Math.round(crop.height * scale);
    const left = Math.floor((IMAGE_SIZE - width) / 2);
    const top = Math.floor((IMAGE_SIZE - height) / 2);
    context.fillStyle = "rgb(114, 114, 114)";
    context.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);
    context.drawImage(this.frame, crop.x, crop.y, crop.width, crop.height, left, top, width, height);

    const pixels = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
    const planeSize = IMAGE_SIZE * IMAGE_SIZE;
    // Only one inference runs at a time, so reuse the RGB buffer.
    const input = this.input;
    for (let pixel = 0; pixel < planeSize; pixel += 1) {
      const source = pixel * 4;
      input[pixel] = pixels[source] / 255;
      input[planeSize + pixel] = pixels[source + 1] / 255;
      input[planeSize * 2 + pixel] = pixels[source + 2] / 255;
    }

    const tensor = new ort.Tensor("float32", input, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
    const outputs = await session.run({ [manifest.inputName]: tensor });
    if (this.stopped) return {};
    const output = outputs[manifest.outputName];
    const detections = output?.data as Float32Array | undefined;
    if (!output || !detections || output.dims.length !== 3 || output.dims[2] !== 6) {
      throw new Error("The ASL model returned an invalid detection result.");
    }

    // Group duplicate detector boxes by class so diagnostics show distinct letters.
    const bestByClass = new Map<number, number>();
    for (let offset = 0; offset < detections.length; offset += 6) {
      const confidence = detections[offset + 4];
      const classIndex = Math.round(detections[offset + 5]);
      if (!matchesTrackedHand(detections, offset, crop, handBounds, scale, left, top)) continue;
      if (confidence > 0 && classIndex >= 0 && classIndex < this.labels.length) {
        bestByClass.set(classIndex, Math.max(confidence, bestByClass.get(classIndex) ?? 0));
      }
    }
    const topPredictions = [...bestByClass.entries()]
      .map(([classIndex, confidence]) => ({ label: this.labels[classIndex], confidence }))
      .sort((left, right) => right.confidence - left.confidence)
      .slice(0, 3);

    return { letter: topPredictions[0], topPredictions };
  }

  private cropAroundHand(
    landmarks: Array<{ x: number; y: number }>,
    frameWidth: number,
    frameHeight: number,
  ): HandCrop {
    const minX = Math.min(...landmarks.map((point) => point.x)) * frameWidth;
    const maxX = Math.max(...landmarks.map((point) => point.x)) * frameWidth;
    const minY = Math.min(...landmarks.map((point) => point.y)) * frameHeight;
    const maxY = Math.max(...landmarks.map((point) => point.y)) * frameHeight;
    const handSize = Math.max(maxX - minX, maxY - minY);
    // A minimum crop keeps distant hands large enough to preserve useful detail.
    const cropSize = Math.max(handSize * 1.8, 0.3 * Math.min(frameWidth, frameHeight));
    const crop = this.clampSquareCrop((minX + maxX) / 2, (minY + maxY) / 2, cropSize, {
      x: 0,
      y: 0,
      width: frameWidth,
      height: frameHeight,
    });
    // Mirror the overlay to match the selfie preview only.
    const padding = handSize * 0.1;
    const x1 = Math.max(0, minX - padding);
    const y1 = Math.max(0, minY - padding);
    const x2 = Math.min(frameWidth, maxX + padding);
    const y2 = Math.min(frameHeight, maxY + padding);
    const box = { left: 100 * (1 - x2 / frameWidth), top: 100 * y1 / frameHeight, width: 100 * (x2 - x1) / frameWidth, height: 100 * (y2 - y1) / frameHeight };
    return { ...crop, box, boxHeightPercent: ((maxY - minY) / frameHeight) * 100, bounds: { x: x1, y: y1, width: x2 - x1, height: y2 - y1 } };
  }

  private clampSquareCrop(centerX: number, centerY: number, size: number, frame: FrameCrop): FrameCrop {
    const cropSize = Math.max(1, Math.min(size, frame.width, frame.height));
    const x = Math.max(frame.x, Math.min(frame.x + frame.width - cropSize, centerX - cropSize / 2));
    const y = Math.max(frame.y, Math.min(frame.y + frame.height - cropSize, centerY - cropSize / 2));
    return { x, y, width: cropSize, height: cropSize };
  }

  private handleNoDetection(timestamp: number): void {
    // A missing hand breaks the consecutive-prediction streak immediately.
    this.lastStableLabel = "";
    this.stableCount = 0;
    // Start the release timer at the first missing observation, not the last
    // tracked frame: inference may delay the next observation by hundreds of ms.
    if (this.handAbsence.reached(timestamp, RELEASE_TO_REARM_MS)) {
      this.lockedUntilRelease = false;
      this.onUpdate({
        handDetected: false,
        status: "Show one ASL letter clearly; lower your hand between letters.",
        modelReady: Boolean(this.session),
        debug: { topPredictions: [], handBoxHeightPercent: 0, inputSource: "none" },
      });
    } else if (this.lockedUntilRelease) {
      // Keep the waiting message current while a committed sign is being released.
      this.onUpdate({
        handDetected: false,
        status: "Keep your hand down briefly.",
        modelReady: Boolean(this.session),
        debug: { topPredictions: [], handBoxHeightPercent: 0, inputSource: "none" },
      });
    } else {
      this.onUpdate({ handDetected: false, status: "Show one hand in view.", modelReady: true });
    }
  }

  private consumePrediction(
    letter: AslStableLetter,
    debug: AslRecognitionDebug,
  ): void {
    if (requiresMotion(letter.label)) {
      // A single frame cannot identify motion letters; do not auto-commit a guess.
      this.lastStableLabel = "";
      this.stableCount = 0;
      this.onUpdate({
        handDetected: true,
        status: this.lockedUntilRelease ? "Lower your hand to sign again." : "J and Z need motion; type them manually.",
        prediction: letter,
        modelReady: true,
        debug,
      });
      return;
    }

    if (letter.confidence < CONFIDENCE_THRESHOLD) {
      // Low-confidence frames cannot count toward a stable sign.
      this.lastStableLabel = "";
      this.stableCount = 0;
      this.onUpdate(this.lockedUntilRelease
        ? {
          handDetected: true,
          status: `Lower your hand to sign again. Current prediction: ${letter.label} (${Math.round(letter.confidence * 100)}%).`,
          prediction: letter,
          modelReady: true,
          debug,
        }
        : {
          handDetected: true,
          status: `Unclear sign (${Math.round(letter.confidence * 100)}%). Try again or type.`,
          prediction: letter,
          modelReady: true,
          debug,
        });
      return;
    }

    if (!this.lockedUntilRelease) {
      // Require two consecutive confident frames of the same letter.
      if (letter.label === this.lastStableLabel) this.stableCount += 1;
      else {
        this.lastStableLabel = letter.label;
        this.stableCount = 1;
      }
      if (this.stableCount < STABLE_PREDICTIONS_REQUIRED) {
        this.onUpdate({
          handDetected: true,
          status: `Confirming ${letter.label} (${this.stableCount}/${STABLE_PREDICTIONS_REQUIRED}).`,
          prediction: letter,
          modelReady: true,
          debug,
        });
        return;
      }
      this.lockedUntilRelease = true;
      this.onStableLetter(letter);
      this.onUpdate({
        handDetected: true,
        status: `Added ${letter.label}. Lower your hand to sign again.`,
        prediction: letter,
        modelReady: true,
        debug,
      });
      return;
    }

    this.onUpdate({
      handDetected: true,
      status: `Lower your hand to sign again. Current prediction: ${letter.label} (${Math.round(letter.confidence * 100)}%).`,
      prediction: letter,
      modelReady: true,
      debug,
    });
  }
}
