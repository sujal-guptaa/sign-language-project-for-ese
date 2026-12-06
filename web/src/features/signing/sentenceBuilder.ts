/**
 * Pure sentence-building rules. The camera and classifier pass stable labels
 * here; this module has no React, browser, HTTP, or AI dependency.
 */

export type SigningMode = "words" | "fingerspelling";

export interface SentenceDraft {
  mode: SigningMode;
  text: string;
}

export const DEFAULT_CONFIDENCE_THRESHOLD = 0.65;

const WORD_GLOSSES: Readonly<Record<string, string>> = {
  HELLO: "hello",
  PLEASE: "please",
  THANK_YOU: "thank you",
  YES: "yes",
  NO: "no",
  STOP: "stop",
  HELP: "help",
  I: "I",
  YOU: "you",
  MOTHER: "mother",
  FATHER: "father",
  NEED: "need",
  WANT: "want",
  FOOD: "food",
  WATER: "water",
  EAT: "eat",
  DRINK: "drink",
  HOME: "home",
  HOSPITAL: "hospital",
  GO: "go",
};

export function createSentenceDraft(mode: SigningMode = "words"): SentenceDraft {
  return { mode, text: "" };
}

/** Switching recognition mode never clears or submits the current draft. */
export function selectSigningMode(draft: SentenceDraft, mode: SigningMode): SentenceDraft {
  return { ...draft, mode };
}

/** Only commit a word gloss while word mode is active and confidence is adequate. */
export function appendWordSign(
  draft: SentenceDraft,
  gloss: string,
  confidence: number,
  threshold = DEFAULT_CONFIDENCE_THRESHOLD,
): SentenceDraft {
  if (draft.mode !== "words" || !isConfident(confidence, threshold)) return draft;
  const word = WORD_GLOSSES[gloss];
  if (!word) return draft; // Includes UNKNOWN and any label outside the approved vocabulary.
  return { ...draft, text: appendToken(draft.text, word) };
}

/** Fingerspelled letters join directly; users can still correct the editor text. */
export function appendLetter(
  draft: SentenceDraft,
  letter: string,
  confidence: number,
  threshold = DEFAULT_CONFIDENCE_THRESHOLD,
): SentenceDraft {
  if (draft.mode !== "fingerspelling" || !isConfident(confidence, threshold) || !/^[A-Z]$/.test(letter)) {
    return draft;
  }
  return { ...draft, text: `${draft.text}${letter.toLowerCase()}` };
}

/** SPACE ends a spelled word; word mode inserts spaces between its word signs automatically. */
export function appendSpaceControl(
  draft: SentenceDraft,
  confidence: number,
  threshold = DEFAULT_CONFIDENCE_THRESHOLD,
): SentenceDraft {
  if (draft.mode !== "fingerspelling" || !isConfident(confidence, threshold) || !draft.text.trim()) return draft;
  if (/\s$/.test(draft.text)) return draft;
  return { ...draft, text: `${draft.text} ` };
}

/** FULL STOP is a writing control only; it never submits the draft. */
export function appendFullStop(
  draft: SentenceDraft,
  confidence: number,
  threshold = DEFAULT_CONFIDENCE_THRESHOLD,
): SentenceDraft {
  if (!isConfident(confidence, threshold) || !draft.text.trim()) return draft;
  return { ...draft, text: `${draft.text.trimEnd()}. ` };
}

/** Preserve explicit edits from the user in the same draft buffer. */
export function editDraft(draft: SentenceDraft, text: string): SentenceDraft {
  return { ...draft, text };
}

/** Clearing is explicit and affects only the local, unsent editor text. */
export function clearDraft(draft: SentenceDraft): SentenceDraft {
  return { ...draft, text: "" };
}

function appendToken(text: string, token: string): string {
  if (!text) return token;
  return `${text}${/\s$/.test(text) ? "" : " "}${token}`;
}

function isConfident(confidence: number, threshold: number): boolean {
  return Number.isFinite(confidence) && confidence >= threshold;
}
