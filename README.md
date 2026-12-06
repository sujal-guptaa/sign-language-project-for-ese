# Sign Language Writing Demo

A browser demo that uses a webcam to recognize ASL fingerspelling letters and build editable text. Camera processing and recognition run locally in the browser. This is an experimental fingerspelling demo, not a complete sign language translator.

## Run the web app

You need Node.js 22.12 or newer and npm.

```bash
git clone https://github.com/sujal-guptaa/sign-language-project-for-ese.git
cd sign-language-project-for-ese/web
npm install
npm run dev
```

Open the local address printed by Vite, usually `http://localhost:5173`, and allow camera access when prompted. Use **Open camera** to start recognition and **Stop camera** to release the webcam.

## What is included

- React and TypeScript web application
- ASL alphabet recognition model and its attribution
- Local MediaPipe hand-tracking and ONNX Runtime files
- Editable recognized-letter box, with Space and Backspace controls

Python is not required to run the web demo. The Python files in `ml-service/` are optional tools for collecting training samples and training or evaluating models.

## Limitations

- The model recognizes ASL fingerspelling letters; it does not recognize words or translate full sign language.
- Recognition can be incorrect. Check and edit the text before using it.
- Camera access is required. Browsers generally allow it on `localhost` or an HTTPS site.
- Recognition quality may vary with lighting, camera position, and signing style.

## Model credit

The ASL model and its license details are in [`web/public/models/asl-alphabet/ATTRIBUTION.md`](web/public/models/asl-alphabet/ATTRIBUTION.md). Keep that file with the model when redistributing the project.
