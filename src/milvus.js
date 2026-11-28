import {
  MilvusClient, DataType, FunctionType, IndexType, MetricType, RRFRanker
} from "@zilliz/milvus2-sdk-node";
import { getEmbeddings } from "./embeddings.js";

const collection = process.env.MILVUS_COLLECTION || "knowledge_chunks_hybrid";
const address = process.env.MILVUS_ADDRESS || "localhost:19530";
const client = new MilvusClient({
  address,
  ...(process.env.MILVUS_TOKEN ? { token: process.env.MILVUS_TOKEN } : {})
});

export async function ensureCollection() {
  const exists = await client.hasCollection({ collection_name: collection });
  if (exists.value) {
    await client.loadCollection({ collection_name: collection });
    return;
  }

  await client.createCollection({
    collection_name: collection,
    fields: [
      { name: "id", data_type: DataType.Int64, is_primary_key: true, autoID: true },
      { name: "doc_id", data_type: DataType.VarChar, max_length: 128 },
      { name: "title", data_type: DataType.VarChar, max_length: 512 },
      { name: "content", data_type: DataType.VarChar, max_length: 65535, enable_analyzer: true, analyzer_params: { type: "chinese" } },
      { name: "category", data_type: DataType.VarChar, max_length: 128 },
      { name: "chunk_index", data_type: DataType.Int32 },
      { name: "vector", data_type: DataType.FloatVector, dim: 1024 },
      { name: "sparse_vector", data_type: DataType.SparseFloatVector }
    ],
    functions: [{
      name: "content_bm25",
      description: "Generate BM25 sparse vectors from content",
      type: FunctionType.BM25,
      input_field_names: ["content"],
      output_field_names: ["sparse_vector"]
    }]
  });

  await client.createIndex({
    collection_name: collection,
    field_name: "vector",
    index_type: IndexType.HNSW,
    metric_type: MetricType.COSINE,
    params: { M: 16, efConstruction: 200 }
  });
  await client.createIndex({
    collection_name: collection,
    field_name: "sparse_vector",
    index_type: IndexType.SPARSE_INVERTED_INDEX,
    metric_type: MetricType.BM25,
    params: { inverted_index_algo: "DAAT_MAXSCORE", bm25_k1: 1.2, bm25_b: 0.75 }
  });
  await client.loadCollection({ collection_name: collection });
}

export async function insertChunks(rows) {
  const vectors = await getEmbeddings(rows.map(row => row.content));
  const data = rows.map((row, i) => ({ ...row, vector: vectors[i] }));
  return client.insert({ collection_name: collection, data });
}

export async function searchChunks(query, { topK = 5, mode = "hybrid", category } = {}) {
  const filter = category ? `category == ${JSON.stringify(category)}` : undefined;
  const output_fields = ["doc_id", "title", "content", "category", "chunk_index"];
  if (mode === "dense") {
    const [vector] = await getEmbeddings([query]);
    return client.search({
      collection_name: collection, data: [vector], anns_field: "vector",
      limit: topK, filter, output_fields,
      search_params: { metric_type: "COSINE", params: { ef: 64 } }
    });
  }
  if (mode === "bm25") {
    return client.search({
      collection_name: collection, data: [query], anns_field: "sparse_vector",
      limit: topK, filter, output_fields,
      search_params: { metric_type: "BM25", params: {} }
    });
  }
  const [vector] = await getEmbeddings([query]);
  const expr = filter;
  return client.hybridSearch({
    collection_name: collection,
    requests: [
      { data: [vector], anns_field: "vector", limit: topK * 3, expr,
        params: { metric_type: "COSINE", ef: 64 } },
      { data: [query], anns_field: "sparse_vector", limit: topK * 3, expr,
        params: { metric_type: "BM25" } }
    ],
    rerank: RRFRanker(60),
    limit: topK,
    output_fields
  });
}

export async function deleteDocument(docId) {
  return client.delete({
    collection_name: collection,
    filter: `doc_id == ${JSON.stringify(docId)}`
  });
}

export { client, collection };
