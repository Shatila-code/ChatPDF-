import fitz  # PyMuPDF

def load_pdf(path):
    """
    Reads a PDF file and extracts text while preserving some structure.
    Returns a list of dictionaries with page number and text.
    """
    doc = fitz.open(path)
    pages = []

    for i, page in enumerate(doc):
        # "blocks" mode separates text into paragraphs/blocks better than raw text
        text = page.get_text("blocks")
        
        # Join blocks with newlines to preserve paragraph structure
        # block[4] contains the actual text content
        clean_text = "\n\n".join([block[4] for block in text])
        
        if clean_text.strip():
            pages.append({
                "text": clean_text,
                "page": i + 1
            })
    
    return pages