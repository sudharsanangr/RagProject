import 'dotenv/config';
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Pinecone } from "@pinecone-database/pinecone";
import { ChatOpenAI } from "@langchain/openai";

/**
 * Step 0: Validate environment variables
 */
if (!process.env.GOOGLE_API_KEY) {
  throw new Error("❌ Missing GEMINI_API_KEY in .env file");
}
if (!process.env.PINECONE_API_KEY) {
  throw new Error("❌ Missing PINECONE_API_KEY in .env file");
}
if (!process.env.OPENAI_API_KEY) {
  throw new Error("❌ Missing OPENAI_API_KEY in .env file");
}

/**
 * Step 1: Split document into chunks
 */
export async function processDocument(documentText: string): Promise<string[]> {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const chunks = await splitter.splitText(documentText);
  console.log(`✅ Created ${chunks.length} chunks`);
  return chunks;
}

/**
 * Step 2: Generate embeddings using Gemini
 */
export async function generateEmbeddings(chunks: string[]): Promise<number[][]> {
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GOOGLE_API_KEY!,
    model: "embedding-001",
  });

  const vectors = await embeddings.embedDocuments(chunks);
  console.log(`✅ Generated ${vectors.length} vectors`);
  console.log(`Each vector has ${vectors[0].length} dimensions`);
  return vectors;
}

/**
 * Step 3: Store vectors in Pinecone
 */
export async function storeInPinecone(chunks: string[], vectors: number[][]): Promise<void> {
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY!,
  });

  // ✅ Make sure the index exists in Pinecone dashboard
  const indexName = "rag"; // change if your index name differs
  const index = pinecone.index(indexName);

  console.log(`🔍 Connecting to Pinecone index: ${indexName}...`);
  try {
    const stats = await index.describeIndexStats();
    console.log("📊 Current index stats:", stats);
  } catch (err) {
    console.error(`❌ Unable to describe index '${indexName}'.`);
    console.error("👉 Make sure this index name exists in your Pinecone dashboard.");
    throw err;
  }

  console.log(`🧠 Each embedding has ${vectors[0].length} dimensions`);

  const records = chunks.map((chunk, i) => ({
    id: `chunk_${i}_${Date.now()}`,
    values: vectors[i],
    metadata: { text: chunk },
  }));

  await index.upsert(records);
  console.log(`✅ Stored ${records.length} records in Pinecone`);

  const after = await index.describeIndexStats();
  console.log("📊 Updated index stats:", after);
}

/**
 * Step 4: Retrieve similar chunks from Pinecone
 */
export async function queryDocument(question: string): Promise<string[]> {
  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GOOGLE_API_KEY!,
    model: "embedding-001",
  });

  const queryVector = await embeddings.embedQuery(question);
  const pinecone = new Pinecone({ apiKey: process.env.PINECONE_API_KEY! });
  const index = pinecone.index("rag");

  console.log("🔎 Searching Pinecone for relevant chunks...");

  const searchResults = await index.query({
    vector: queryVector,
    topK: 3,
    includeMetadata: true,
  });

  const relevantChunks = searchResults.matches
    .filter((m: any) => m.metadata?.text)
    .map((m: any) => m.metadata.text);

  console.log(`✅ Retrieved ${relevantChunks.length} relevant chunks`);
  return relevantChunks;
}

/**
 * Step 5: Generate final answer using OpenAI (RAG)
 */
export async function generateAnswer(question: string, context: string[]): Promise<string> {
  const llm = new ChatOpenAI({
    apiKey: process.env.OPENAI_API_KEY!,
    model: "gpt-4",
    temperature: 0.7,
  });

  const prompt = `You are a helpful assistant. Use ONLY the provided context to answer the question.
If the answer is not in the context, clearly say "The answer is not found in the context."

Question: ${question}

Context:
${context.map((c, i) => `[${i + 1}] ${c}`).join("\n\n")}

Answer with citations like [1], [2]:`;

  const response = await llm.invoke(prompt);
  console.log("✅ Generated AI response");
  return response.content as string;
}

/**
 * Step 6: Full pipeline to answer a question
 */
export async function answerQuestion(question: string): Promise<string> {
  const relevantChunks = await queryDocument(question);
  const answer = await generateAnswer(question, relevantChunks);
  return answer;
}
