# embedder.py
import chromadb
from tqdm import tqdm # Optional, for progress logs if debugging

def build_vector_store(chunks, model):
    client = chromadb.EphemeralClient()
    
    try:
        client.delete_collection("pdf_chat")
    except:
        pass

    collection = client.create_collection("pdf_chat")
    
    # BATCHING LOGIC
    batch_size = 32  # Small batch size prevents RAM spikes
    texts = [c["text"] for c in chunks]
    metadatas = [{"page": str(c["page"]), "filename": c.get("filename", "PDF")} for c in chunks]
    ids = [str(i) for i in range(len(texts))]

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_metadatas = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        
        # Embed just this batch
        embeddings = model.encode(batch_texts).tolist()
        
        collection.add(
            documents=batch_texts,
            metadatas=batch_metadatas,
            embeddings=embeddings,
            ids=batch_ids
        )
        
    return collection
