// server.js — corrected

// 1) Load dotenv immediately before any use of process.env
import 'dotenv/config';

// 2) Quick environment debug (safe - uses optional chaining)
console.log("Pinecone API Key:", process.env.PINECONE_API_KEY ? process.env.PINECONE_API_KEY.slice(0, 8) + "..." : "undefined");
console.log("GOOGLE_API_KEY:", process.env.GOOGLE_API_KEY?.slice(0,8)+"...");

console.log("Pinecone Environment:", process.env.PINECONE_ENVIRONMENT);
console.log("GEMINI_API_KEY:", !!process.env.GOOGLE_API_KEY);
console.log("OPENAI_API_KEY:", !!process.env.OPENAI_API_KEY);

import express from 'express';
import cors from 'cors';
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { Pinecone } from "@pinecone-database/pinecone";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { GoogleGenAI } from "@google/genai";

// --- Configuration ---
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const PINECONE_API_KEY = process.env.PINECONE_API_KEY;
const PINECONE_ENV = process.env.PINECONE_ENVIRONMENT; // important
const PINECONE_INDEX_NAME = process.env.PINECONE_INDEX_NAME || "rag";
const PORT = process.env.PORT || 5000;
const NODE_ENV = process.env.NODE_ENV || 'development';

// Validate required environment variables
if (!OPENAI_API_KEY || !PINECONE_API_KEY || !PINECONE_ENV) {
    console.error("❌ FATAL ERROR: OPENAI_API_KEY, PINECONE_API_KEY or PINECONE_ENVIRONMENT missing in the .env file.");
    process.exit(1);
}

// Helper: init Pinecone (with environment)
function initPinecone() {
  return new Pinecone({
    apiKey: PINECONE_API_KEY,
    environment: PINECONE_ENV,
  });
}

// RAG functions (unchanged logic except Pinecone init uses environment)
async function processDocument(documentText) {
    const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 500, chunkOverlap: 100 });
    const chunks = await splitter.splitText(documentText);
    console.log(`[RAG] ✅ Created ${chunks.length} chunks.`);
    return chunks;
}

async function generateEmbeddings(chunks) {
    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GOOGLE_API_KEY,
        model: "embedding-001",
    });
    console.log("Embedding key:", process.env.GOOGLE_API_KEY);

    const vectors = await embeddings.embedDocuments(chunks);
    console.log(`[RAG] ✅ Generated ${vectors.length} vectors. Dim=${vectors[0]?.length}`);
    return vectors;
}

async function storeInPinecone(chunks, vectors) {
    if (chunks.length !== vectors.length) throw new Error('Mismatch between chunks and vectors length');
    const pinecone = initPinecone();
    const index = pinecone.index(PINECONE_INDEX_NAME);

    const records = chunks.map((chunk, i) => ({
        id: `chunk_${i}_${Date.now()}_${Math.random().toString(36).slice(2,9)}`,
        values: vectors[i],
        metadata: { text: chunk, timestamp: new Date().toISOString() }
    }));

    // upsert in batches
    const batchSize = 100;
    for (let i = 0; i < records.length; i += batchSize) {
        const batch = records.slice(i, i + batchSize);
        await index.upsert(batch);
    }

    // confirm stats (may be eventual consistency)
    try {
      const stats = await index.describeIndexStats();
      console.log("[Pinecone] index stats:", stats);
    } catch (e) {
      console.warn("[Pinecone] describeIndexStats failed:", e.message);
    }

    console.log(`[RAG] ✅ Stored ${records.length} records in Pinecone.`);
    return records.length;
}

async function queryDocument(question) {
    const embeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GOOGLE_API_KEY,
        model: "embedding-001",
    });
    const queryVector = await embeddings.embedQuery(question);

    const pinecone = initPinecone();
    const index = pinecone.index(PINECONE_INDEX_NAME);

    const searchResults = await index.query({
        vector: queryVector,
        topK: 3,
        includeMetadata: true,
    });

    const relevantChunks = (searchResults.matches || [])
        .filter(m => m.metadata?.text)
        .map(m => m.metadata.text);

    console.log(`[RAG] ✅ Retrieved ${relevantChunks.length} relevant chunks.`);
    return relevantChunks;
}

async function generateAnswer(question, context) {
    const ai = new GoogleGenAI({ apiKey: process.env.GOOGLE_API_KEY });

    const prompt = `You are a helpful assistant. Use ONLY the context provided. Question: ${question}\n\nContext:\n${context.map((c,i)=>`[${i+1}] ${c}`).join("\n\n")}`;
    const response = await ai.models.generateContent({ model: "gemini-2.5-flash", contents: prompt });

    // response object shape may vary; use .text or .candidates[0]?.content depending on SDK version
    const text = response?.text || (response?.candidates && response.candidates[0]?.content?.[0]?.text) || JSON.stringify(response);
    return text;
}

// Express app
const app = express();
app.use(express.json({ limit: '10mb' }));
app.use(cors());

// request logging
app.use((req, res, next) => { console.log(`[${new Date().toISOString()}] ${req.method} ${req.path}`); next(); });

// health
app.get('/health', (req,res) => res.status(200).json({ status: 'healthy', environment: NODE_ENV }));

// INDEX endpoint (must be POST)
app.post('/api/index-document', async (req, res) => {
  try {
    const { documentText } = req.body;
    if (!documentText || typeof documentText !== 'string') {
      return res.status(400).json({ error: 'documentText (string) required', success: false });
    }
    const chunks = await processDocument(documentText);
    const vectors = await generateEmbeddings(chunks);
    const recordCount = await storeInPinecone(chunks, vectors);
    res.status(200).json({ message: `Indexed ${chunks.length} chunks.`, success: true, chunkCount: chunks.length, recordCount });
  } catch (err) {
    console.error("Index error:", err);
    res.status(500).json({ error: err.message || 'Indexing failed', success: false });
  }
});

// ANSWER endpoint (POST)
app.post('/api/answer-question', async (req, res) => {
  try {
    const { question } = req.body;
    if (!question || typeof question !== 'string') return res.status(400).json({ error: 'question required', success: false });
    const relevant = await queryDocument(question);
    if (relevant.length === 0) return res.status(200).json({ answer: "No context found", success: true, chunksRetrieved: 0 });
    const answer = await generateAnswer(question, relevant);
    res.status(200).json({ answer, success: true, chunksRetrieved: relevant.length });
  } catch (err) {
    console.error("Query error:", err);
    res.status(500).json({ error: err.message || 'Query failed', success: false });
  }
});

// fallback 404
app.use((req, res) => res.status(404).json({ error: 'Endpoint not found', success: false }));

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT} (index: ${PINECONE_INDEX_NAME})`);
});
