import fs from "node:fs/promises";
import path from "node:path";
import mammoth from "mammoth";
import pdfParse from "pdf-parse";

export async function extractText(file) {
  const ext = path.extname(file.originalname).toLowerCase();
  if (ext === ".txt" || ext === ".md" || ext === ".markdown") return fs.readFile(file.path, "utf8");
  if (ext === ".docx") {
    const result = await mammoth.extractRawText({ path: file.path });
    return result.value;
  }
  if (ext === ".pdf") {
    const buffer = await fs.readFile(file.path);
    const result = await pdfParse(buffer);
    return result.text;
  }
  throw new Error("Unsupported file type. Use PDF, DOCX, TXT, or Markdown.");
}
