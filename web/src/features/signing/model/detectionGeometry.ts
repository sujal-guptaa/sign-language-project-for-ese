export type FrameRect = { x: number; y: number; width: number; height: number };

export function matchesTrackedHand(detections: ArrayLike<number>, offset: number, crop: FrameRect, hand: FrameRect, scale: number, left: number, top: number): boolean {
    if (!Number.isFinite(scale) || scale <= 0) return false;
    const x1 = crop.x + (detections[offset] - left) / scale;
    const y1 = crop.y + (detections[offset + 1] - top) / scale;
    const x2 = crop.x + (detections[offset + 2] - left) / scale;
    const y2 = crop.y + (detections[offset + 3] - top) / scale;
    if (![x1, y1, x2, y2, hand.x, hand.y, hand.width, hand.height].every(Number.isFinite)) return false;
    const overlapX = Math.max(0, Math.min(x2, hand.x + hand.width) - Math.max(x1, hand.x));
    const overlapY = Math.max(0, Math.min(y2, hand.y + hand.height) - Math.max(y1, hand.y));
    const overlap = overlapX * overlapY;
    const detectionArea = (x2 - x1) * (y2 - y1);
    const handArea = hand.width * hand.height;
    return x2 > x1 && y2 > y1 && hand.width > 0 && hand.height > 0 && overlap >= 0.25 * handArea && overlap >= 0.25 * detectionArea;
}