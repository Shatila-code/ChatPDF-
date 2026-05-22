import requests
import json

# URL for your local Ollama instance
OLLAMA_URL = "http://localhost:11434/api/generate"

def ask_rag_stream(collection, question, embedding_model, model_name, history=[], temperature=0.3):
    """
    Generates a streaming response from Ollama using RAG context.
    
    Yields: (token, None) during streaming, ("", sources) at the end
    """
    
    # 1. Embed Question
    try:
        query_embedding = embedding_model.encode([question]).tolist()
    except Exception as e:
        yield f"Error: Failed to embed question - {str(e)}", []
        return

    # 2. Retrieve Documents
    try:
        results = collection.query(
            query_embeddings=query_embedding, 
            n_results=5,
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        yield f"Error: Failed to query vector store - {str(e)}", []
        return

    context = ""
    sources_data = []

    # 3. Process Results
    if results["documents"] and len(results["documents"][0]) > 0:
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            context += f"---\nPage {meta['page']} ({meta['filename']}):\n{doc}\n\n"
            
            # Deduplicate for UI
            source_key = f"{meta['filename']}_{meta['page']}"
            if not any(s['key'] == source_key for s in sources_data):
                sources_data.append({
                    "page": meta["page"],
                    "filename": meta.get("filename", "Unknown"),
                    "snippet": (doc[:200] + "...") if len(doc) > 200 else doc,
                    "key": source_key
                })
    else:
        context = "No relevant context found in the provided documents."

    # 4. Format History (Last 3 messages)
    chat_history_text = ""
    if history:
        for msg in history[-3:]: 
            role = "User" if msg["role"] == "user" else "Assistant"
            chat_history_text += f"{role}: {msg['content']}\n"

    # 5. Construct Prompt
    prompt = f"""You are an intelligent assistant analyzing PDF documents.

INSTRUCTIONS:
1. Answer the user's question based ONLY on the provided Context and Conversation History.
2. If the answer is not found in the Context, politely state that you couldn't find that information in the documents.
3. Do NOT make up information.

---
CONTEXT:
{context}

HISTORY:
{chat_history_text if chat_history_text else "No previous conversation."}
---

USER QUESTION: {question}

ASSISTANT ANSWER: """

    # 6. Call Ollama API
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_ctx": 4096,
            "num_predict": 2048,
            "repeat_penalty": 1.1
        }
    }

    try:
        # Use a longer timeout for slow hardware
        response = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=180)
        
        if response.status_code != 200:
            error_text = response.text[:200] if response.text else "No error details"
            yield f"Error: Ollama API returned status {response.status_code} - {error_text}", []
            return

        stream_complete = False
        
        # Handle each line in the stream
        for line in response.iter_lines():
            if line:
                try:
                    # Manual decoding - this is the fix
                    if isinstance(line, bytes):
                        line_str = line.decode('utf-8')
                    else:
                        line_str = str(line)
                    
                    json_data = json.loads(line_str)
                    
                    # Check for API error
                    if "error" in json_data:
                        yield f"Error: {json_data['error']}", []
                        return
                    
                    # Check for Done signal
                    if json_data.get("done", False):
                        stream_complete = True
                        continue  # Continue to finish the loop
                    
                    # Yield Token
                    token = json_data.get("response", "")
                    if token:
                        yield token, None
                        
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # Skip malformed lines
                    continue
                except Exception as e:
                    yield f"Error parsing stream: {str(e)}", []
                    return
        
        # After the loop, yield sources if stream completed
        if stream_complete:
            yield "", sources_data
        else:
            yield "\n[Stream incomplete]", []
            
    except requests.exceptions.ConnectionError:
        yield "Error: Could not connect to Ollama. Make sure Ollama is running (`ollama serve`).", []
    except requests.exceptions.Timeout:
        yield "Error: Request to Ollama timed out (180s).", []
    except Exception as e:
        yield f"Unexpected error: {str(e)}", []