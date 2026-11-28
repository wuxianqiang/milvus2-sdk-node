const baseUrl = (process.env.EMBEDDING_URL || "http://localhost:8001").replace(/\\/$/, "");

export async function getEmbeddings(texts) {
  const response = await fetch(`${baseUrl}/embeddings`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ texts })
  });
  if (!response.ok) throw new Error(`Embedding service failed (${response.status}): ${await response.text()}`);
  const payload = await response.json();
  if (!Array.isArray(payload.vectors) || payload.vectors.length !== texts.length) {
    throw new Error("Embedding service returned an invalid vector batch");
  }
  return payload.vectors;
}
