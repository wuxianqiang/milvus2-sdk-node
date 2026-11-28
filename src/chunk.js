export function chunkText(text, size = 1200, overlap = 150) {
  const normalized = String(text ?? "").replace(/\\r/g, "").replace(/[\\t\\u00a0]+/g, " ").replace(/\\n{3,}/g, "\\n\\n").trim();
  if (!normalized) return [];
  if (overlap >= size) throw new Error("CHUNK_OVERLAP must be smaller than CHUNK_SIZE");
  const chunks = [];
  let start = 0;
  while (start < normalized.length) {
    let end = Math.min(start + size, normalized.length);
    if (end < normalized.length) {
      const boundary = normalized.lastIndexOf("\\n", end);
      if (boundary > start + size * 0.6) end = boundary;
    }
    const piece = normalized.slice(start, end).trim();
    if (piece) chunks.push(piece);
    if (end >= normalized.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks;
}
