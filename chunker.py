import re

def chunk_pages(pages, chunk_size=1000, overlap=200):
    """
    SMART RECURSIVE CHUNKER
    - Respects paragraph boundaries (\n\n).
    - Respects sentence boundaries (. ? !).
    - Hard limit at chunk_size characters.
    """
    chunks = []

    for page in pages:
        text = page["text"]
        page_number = page["page"]
        filename = page.get("filename", "Unknown")

        # 1. Split text into "Semantic Units" (Paragraphs)
        # We split by double newline first to keep paragraphs intact
        paragraphs = text.split("\n\n")
        
        current_chunk = ""
        
        for para in paragraphs:
            # Clean up extra whitespace in the paragraph
            para = para.strip()
            if not para:
                continue

            # Check if adding this paragraph exceeds chunk_size
            if len(current_chunk) + len(para) <= chunk_size:
                # If it fits, add it with a newline
                current_chunk += para + "\n\n"
            
            else:
                # --- PARAGRAPH IS TOO BIG OR CHUNK IS FULL ---
                
                # A. If we have data in buffer, save it first
                if current_chunk:
                    chunks.append({
                        "text": current_chunk.strip(),
                        "page": page_number,
                        "filename": filename
                    })
                    # Start new chunk with overlap (keep last 200 chars)
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else ""
                    current_chunk = overlap_text

                # B. If the paragraph ITSELF is huge (bigger than chunk_size), 
                # we must split it by sentences.
                if len(para) > chunk_size:
                    sentences = re.split(r'(?<=[.?!])\s+', para)
                    
                    for sent in sentences:
                        if len(current_chunk) + len(sent) <= chunk_size:
                            current_chunk += sent + " "
                        else:
                            # Save chunk and restart
                            chunks.append({
                                "text": current_chunk.strip(),
                                "page": page_number,
                                "filename": filename
                            })
                            current_chunk = sent + " " # Start new chunk
                
                # C. Paragraph fits into an empty chunk
                else:
                    current_chunk += para + "\n\n"

        # Save any remaining text
        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "page": page_number,
                "filename": filename
            })
                
    return chunks