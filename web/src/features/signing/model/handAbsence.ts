export class HandAbsence {
  private since: number | null = null;

  reset(): void { this.since = null; }

  reached(timestamp: number, delayMs: number): boolean {
    if (this.since === null) {
      this.since = timestamp;
      return false;
    }
    return timestamp - this.since >= delayMs;
  }
}
