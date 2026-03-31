import os
import uvicorn
import json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict

from modeling.inference import ReceiptExtractor

app = FastAPI(title="Document Information Extraction API")
extractor = None

@app.get("/")
def read_root():
    return {
        "message": "Document Information Extraction API is running.",
        "endpoints": {
            "POST /extract": "Extract info from text (form: text, doc_id)",
            "POST /extract-image": "Extract info from receipt image using OCR (form: file, doc_id)",
            "POST /query": "Query extracted document information (json: document_id, question)",
            "docs": "/docs"
        }
    }

# Using a local JSON file as a mock DB
DB_FILE = "data/extracted_db.json"

class QueryRequest(BaseModel):
    document_id: str
    question: str

@app.on_event("startup")
def startup_event():
    global extractor
    # Initialize the model once
    extractor = ReceiptExtractor()
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DB_FILE):
        with open(DB_FILE, "w") as f:
            json.dump({}, f)

@app.post("/extract")
async def extract_info(text: str = Form(...), doc_id: str = Form(...)):
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    
    extracted_data = extractor.extract(text)
    
    # Save to mock db
    with open(DB_FILE, "r") as f:
        db = json.load(f)
        
    db[doc_id] = {
        "text": text,
        "extracted_data": extracted_data
    }
    
    with open(DB_FILE, "w") as f:
        json.dump(db, f, indent=2)
        
    return {"status": "success", "document_id": doc_id, "data": extracted_data}

@app.post("/extract-image")
async def extract_info_from_image(file: UploadFile = File(...), doc_id: str = Form(...)):
    """Extract information from receipt image using OCR + NER"""
    if not file:
        raise HTTPException(status_code=400, detail="Image file is required.")
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Extract text from image using OCR
        extracted_text = extractor.extract_text_from_image(image_bytes)
        
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the image.")
        
        # Extract structured information using NER
        extracted_data = extractor.extract(extracted_text)
        
        # Save to mock db
        with open(DB_FILE, "r") as f:
            db = json.load(f)
            
        db[doc_id] = {
            "filename": file.filename,
            "ocr_text": extracted_text,
            "extracted_data": extracted_data
        }
        
        with open(DB_FILE, "w") as f:
            json.dump(db, f, indent=2)
            
        return {
            "status": "success",
            "document_id": doc_id,
            "ocr_text": extracted_text,
            "extracted_data": extracted_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

def _data_to_natural_text(extracted_data: dict) -> str:
    """Convert structured JSON into a natural-language paragraph the model can reason over."""
    field_labels = {
        "vendor_name": "vendor name",
        "date": "date",
        "total_amount": "total amount",
        "receipt_id": "receipt ID",
    }
    parts = []
    for key, label in field_labels.items():
        val = extracted_data.get(key, "")
        if val:
            parts.append(f"the {label} is {val}")
    if not parts:
        return "No information was extracted from this document."
    return "This receipt has the following details: " + ", ".join(parts) + "."


def _ask_model(context_text: str, question: str) -> str:
    """Let the LLM answer a question given a natural-language context + few-shot example."""
    import torch

    prompt = (
        "Answer the question using the context. "
        "Include every detail the question asks for in a complete sentence.\n\n"
        "Context: This receipt has the following details: the vendor name is Pizza Hut, "
        "the date is 05-Jan-2024, the total amount is 23.50, the receipt ID is PH-9981.\n"
        "Question: What is the vendor name and total amount?\n"
        "Answer: The vendor name is Pizza Hut and the total amount is 23.50.\n\n"
        f"Context: {context_text}\n"
        f"Question: {question}\n"
        "Answer:"
    )

    inputs = extractor.tokenizer(
        prompt, return_tensors="pt", max_length=512, truncation=True
    ).to(extractor.device)

    with torch.no_grad():
        with extractor.model.disable_adapter():
            outputs = extractor.model.generate(
                **inputs,
                max_length=256,
                num_beams=4,
                length_penalty=1.2,
                no_repeat_ngram_size=3,
            )
    return extractor.tokenizer.decode(outputs[0], skip_special_tokens=True)


@app.post("/query")
async def query_info(req: QueryRequest):
    with open(DB_FILE, "r") as f:
        db = json.load(f)

    if req.document_id not in db:
        raise HTTPException(status_code=404, detail="Document not found.")

    doc_info = db[req.document_id]
    extracted_data = doc_info["extracted_data"]

    context_text = _data_to_natural_text(extracted_data)
    answer = _ask_model(context_text, req.question)

    return {"answer": answer, "grounded_context": extracted_data}

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
