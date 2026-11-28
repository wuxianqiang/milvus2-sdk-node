import "dotenv/config";
import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { chunkText } from "./chunk.js";
import { extractText } from "./parsers.js";
import { ensureCollection, insertChunks, searchChunks, deleteDocument } from "./milvus.js";

const app = express();
const uploadDir = path.resolve("uploads");
await fs.mkdir(uploadDir, { recursive: true });
const allowed = new Set([".pdf", ".docx", ".txt", ".md", ".markdown"]);
const upload = multer({
  dest: uploadDir,
  limits: { fileSize: Number(process.env.MAX_FILE_SIZE_MB || 30) * 1024 * 1024 },
  fileFilter(_req, file, cb) {
    const ext = path.extname(file.originalname).toLowerCase();
    cb(allowed.has(ext) ? null : new Error("Unsupported file type"), allowed.has(ext));
  }
});

app.use(cors());
app.use(express.json({ limit: "1mb" }));

app.get("/health", (_req, res) => res.json({ status: "ok" }));

app.post("/api/documents", upload.single("file"), async (req, res, next) => {
  if (!req.file) return res.status(400).json({ error: "file is required (multipart field: file)" });
  try {
    const text = await extractText(req.file);
    const chunks = chunkText(text, Number(process.env.CHUNK_SIZE || 1200), Number(process.env.CHUNK_OVERLAP || 150));
    if (!chunks.length) return res.status(422).json({ error: "No extractable text found in the uploaded file" });
    const docId = randomUUID();
    const title = String(req.body.title || req.file.originalname).slice(0, 512);
    const category = String(req.body.category || "default").slice(0, 128);
    const batchSize = Number(process.env.EMBEDDING_BATCH_SIZE || 16);
    for (let i = 0; i < chunks.length; i += batchSize) {
      await insertChunks(chunks.slice(i, i + batchSize).map((content, offset) => ({
        doc_id: docId, title, content, category, chunk_index: i + offset
      })));
    }
    res.status(201).json({ doc_id: docId, title, chunks: chunks.length });
  } catch (error) {
    next(error);
  } finally {
    await fs.unlink(req.file.path).catch(() => {});
  }
});

app.post("/api/search", async (req, res, next) => {
  try {
    const query = String(req.body.query || "").trim();
    if (!query) return res.status(400).json({ error: "query is required" });
    const topK = Math.min(Math.max(Number(req.body.topK || 5), 1), 50);
    const mode = ["hybrid", "dense", "bm25"].includes(req.body.mode) ? req.body.mode : "hybrid";
    const result = await searchChunks(query, { topK, mode, category: req.body.category });
    res.json({ mode, results: result.results || result.data || [] });
  } catch (error) {
    next(error);
  }
});

app.delete("/api/documents/:docId", async (req, res, next) => {
  try {
    await deleteDocument(req.params.docId);
    res.json({ deleted: true, doc_id: req.params.docId });
  } catch (error) {
    next(error);
  }
});

app.use((error, _req, res, _next) => {
  const status = error instanceof multer.MulterError ? 400 : 500;
  res.status(status).json({ error: error.message || "Internal server error" });
});

const port = Number(process.env.PORT || 3000);
await ensureCollection();
app.listen(port, () => console.log(`Milvus search API listening on :${port}`));
