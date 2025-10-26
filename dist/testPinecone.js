import 'dotenv/config';
import * as Pinecone from "@pinecone-database/pinecone";
async function testPinecone() {
    const pinecone = new Pinecone.PineconeClient();
    await pinecone.init({
        apiKey: process.env.PINECONE_API_KEY,
        environment: process.env.PINECONE_ENVIRONMENT,
    });
    const index = pinecone.Index("rag");
    const stats = await index.describeIndexStats();
    console.log("✅ Connected to index successfully");
    console.log(stats);
}
testPinecone().catch(err => console.error("❌ Pinecone error:", err));
