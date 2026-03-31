# Receipt Image Extraction API Guide

## Overview
The API now supports extracting receipt information from images using OCR (Optical Character Recognition) and NER (Named Entity Recognition).

## New Features

### 1. Image-based Extraction Endpoint
**Endpoint:** `POST /extract-image`

Extracts receipt information directly from image files (JPG, PNG, etc.)

**Parameters:**
- `file` (UploadFile): Receipt image file
- `doc_id` (str): Document identifier for storing in the database

**Example using cURL:**
```bash
curl -X POST "http://localhost:8000/extract-image" \
  -F "file=@receipt.jpg" \
  -F "doc_id=receipt_001"
```

**Example using Python requests:**
```python
import requests

with open('receipt.jpg', 'rb') as f:
    files = {'file': f}
    data = {'doc_id': 'receipt_001'}
    response = requests.post('http://localhost:8000/extract-image', files=files, data=data)
    print(response.json())
```

**Response:**
```json
{
  "status": "success",
  "document_id": "receipt_001",
  "ocr_text": "Burger King\nTotal: $10.50\nDate: 01/15/2024",
  "extracted_data": {
    "vendor_name": "Burger King",
    "total_amount": "$10.50",
    "date": "01/15/2024",
    "receipt_id": "..."
  }
}
```

### 2. Text-based Extraction (Existing)
**Endpoint:** `POST /extract`

Still available for direct text extraction without OCR.

**Parameters:**
- `text` (str): Receipt text content
- `doc_id` (str): Document identifier

## Processing Pipeline

1. **Image Upload:** User sends receipt image to `/extract-image`
2. **OCR Processing:** EasyOCR extracts text from the image
3. **NER Extraction:** Fine-tuned T5 model identifies key receipt fields:
   - vendor_name
   - total_amount
   - date
   - receipt_id
4. **Data Storage:** Both OCR text and extracted data are stored in the database
5. **Response:** Returns OCR text and structured JSON with extracted fields

## Supported Image Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- Other common image formats supported by Pillow

## Installation
The required dependencies have been added to `requirements.txt`:
- `Pillow` - Image processing
- `easyocr` - Optical Character Recognition

To install: `pip install -r requirements.txt`

## Running the API

```bash
python api/main.py
```

The API will start at `http://localhost:8000`

Access the interactive documentation at `http://localhost:8000/docs`

## API Endpoints Summary

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/extract` | Extract from text |
| POST | `/extract-image` | Extract from image (OCR + NER) |
| POST | `/query` | Query extracted data |
| GET | `/` | API information |
