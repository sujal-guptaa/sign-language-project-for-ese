/** The current image model cannot establish the motion needed for these letters. */
export function requiresMotion(label: string): boolean {
  return label.toUpperCase() === "J" || label.toUpperCase() === "Z";
}
