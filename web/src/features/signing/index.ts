// Public API of the signing feature. Other features import only from this file.
export {
  DEFAULT_CONFIDENCE_THRESHOLD,
  appendFullStop,
  appendLetter,
  appendSpaceControl,
  appendWordSign,
  clearDraft,
  createSentenceDraft,
  editDraft,
  selectSigningMode,
} from "./sentenceBuilder";
export type { SentenceDraft, SigningMode } from "./sentenceBuilder";
export { SigningPage } from "./SigningPage";
