# Document Information Extraction & QA System — Complete Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Data Pipeline](#3-data-pipeline)
4. [Model & Training Approach](#4-model--training-approach)
5. [Fine-Tuning Details](#5-fine-tuning-details)
6. [Inference Pipeline](#6-inference-pipeline)
7. [API Reference](#7-api-reference)
8. [User Interface](#8-user-interface)
9. [Design Decisions & Trade-offs](#9-design-decisions--trade-offs)
10. [Limitations & Future Improvements](#10-limitations--future-improvements)
11. [Setup & Reproduction](#11-setup--reproduction)

---

## 1. Project Overview

This is an end-to-end machine learning system that extracts structured information from receipt images or OCR text and allows users to query the extracted data using natural language. The system targets four fields:

| Field | Description | Example |
|-------|-------------|---------|
| `vendor_name` | Store or merchant name | Pizza Hut |
| `date` | Transaction date | 05-Jan-2024 |
| `total_amount` | Total price on receipt | 23.50 |
| `receipt_id` | Order/receipt number | PH-9981 |

### Core Capabilities

- **Text extraction**: Accept raw OCR text, output structured JSON.
- **Image extraction**: Accept a receipt image, run OCR (EasyOCR), then extract structured JSON.
- **Question answering**: Accept a natural language question about a previously extracted document, answer grounded in the extracted data.

---

## 2. System Architecture

### High-Level Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    User (Browser)                           │
│                  http://localhost:8501                       │
└──────────────────────┬──────────────────────────────────────┘
                       │  HTTP
                       ▼
┌──────────────────────────────────────────────────────────────┐
│               Streamlit Frontend  (ui/app.py)                │
│                                                              │
│  ┌──────────────┐  ┌───────────────┐  ┌───────────────────┐ │
│  │  Text Input   │  │ Image Upload  │  │  QA Interface     │ │
│  │  Tab          │  │ Tab           │  │                   │ │
│  └──────┬───────┘  └──────┬────────┘  └──────┬────────────┘ │
│         │                 │                   │              │
└─────────┼─────────────────┼───────────────────┼──────────────┘
          │ POST /extract   │ POST /extract-image│ POST /query
          ▼                 ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│              FastAPI Backend  (api/main.py)                   │
│                    http://localhost:8000                      │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │              ReceiptExtractor (Singleton)               │  │
│  │                                                        │  │
│  │  ┌──────────────┐  ┌─────────────┐  ┌──────────────┐  │  │
│  │  │  EasyOCR      │  │ FLAN-T5     │  │ LoRA Adapter │  │  │
│  │  │  (English)    │  │ Small (base)│  │ (fine-tuned) │  │  │
│  │  └──────────────┘  └─────────────┘  └──────────────┘  │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         data/extracted_db.json  (JSON file DB)         │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Technology | Role |
|-----------|------------|------|
| **Frontend** | Streamlit | UI for text/image input, displaying extracted JSON, and asking questions |
| **Backend API** | FastAPI + Uvicorn | REST API serving extraction and QA endpoints |
| **Extraction Model** | FLAN-T5-Small + LoRA | Seq2Seq model that converts OCR text to structured JSON |
| **OCR Engine** | EasyOCR | Converts receipt images to raw text |
| **QA Engine** | FLAN-T5-Small (base, adapter disabled) | Answers natural language questions grounded in extracted data |
| **Persistence** | JSON file (`data/extracted_db.json`) | Stores extracted documents for later querying |

### Two-Process Architecture

The system runs as two separate processes that communicate over HTTP:

```
Terminal 1:  uvicorn api.main:app --host 0.0.0.0 --port 8000   (API)
Terminal 2:  streamlit run ui/app.py                             (UI on port 8501)
```

The Streamlit UI is a pure HTTP client — it makes `requests.post()` calls to the FastAPI backend. They share no memory or state.

---

## 3. Data Pipeline

### Source Dataset

**CORD v2** (`naver-clova-ix/cord-v2`) from Hugging Face — a dataset of scanned receipt images with structured ground truth annotations including menu items, subtotals, totals, and header information (store name, date, etc.).

### Data Preparation (`data_processing/prepare_cord_dataset.py`)

The preparation script transforms CORD's complex nested ground truth into simple instruction–completion pairs suitable for fine-tuning a text-to-JSON model.

**Step 1 — Extract OCR text from ground truth:**

Each CORD sample has a `valid_line` array containing word-level bounding boxes and text. The script concatenates these into a single string simulating OCR output:

```
words in line 1 → "PIZZA HUT"
words in line 2 → "123 Main Street"
...
→ "PIZZA HUT \n 123 Main Street \n ..."
```

**Step 2 — Extract target fields:**

From the same ground truth, the script extracts:

- `total_amount` — from `gt_parse.total.total_price`
- `vendor_name` — heuristic: first non-numeric, non-price line in the first 5 lines
- `date` — regex matching common date formats (MM/DD/YYYY, YYYY-MM-DD, DD Mon YYYY, etc.)
- `receipt_id` — regex matching receipt/order number patterns

**Step 3 — Format as instruction–completion pairs:**

```json
{
  "instruction": "Extract receipt information in JSON with keys total_amount, date, vendor_name, receipt_id. If a field is missing, set it to an empty string.\n\n<OCR text>",
  "completion": "{\"total_amount\": \"10.00\", \"date\": \"01/01/2021\", \"vendor_name\": \"Burger King\", \"receipt_id\": \"\"}"
}
```

**Dataset sizes:**

| Split | Samples drawn from CORD | Saved to |
|-------|------------------------|----------|
| Train | 400 (randomly sampled, seed=42) | `data/train.json` |
| Validation | 50 (randomly sampled, seed=42) | `data/val.json` |

---

## 4. Model & Training Approach

### Why FLAN-T5-Small?

FLAN-T5-Small (77M parameters) was chosen as the base model for several reasons:

1. **Instruction-tuned**: Unlike vanilla T5, FLAN-T5 has been fine-tuned on 1,800+ tasks with instruction prompts, making it naturally suited for "extract X from Y" style tasks.
2. **Seq2Seq architecture**: Encoder-decoder models excel at structured output generation (like JSON) compared to decoder-only models at this scale.
3. **Size efficiency**: At 77M parameters, it runs comfortably on CPU and laptop GPUs without quantization.
4. **Proven on similar tasks**: T5 family models are widely used for information extraction benchmarks.

### Why LoRA Instead of Full Fine-Tuning?

**PEFT (Parameter-Efficient Fine-Tuning)** with **LoRA (Low-Rank Adaptation)** was chosen over full fine-tuning:

| Aspect | Full Fine-Tuning | LoRA (this project) |
|--------|-----------------|---------------------|
| Parameters trained | 77M (100%) | ~0.6M (~0.8%) |
| Memory required | ~300MB+ optimizer states | ~5MB adapter |
| Training time | Longer | Significantly faster |
| Risk of catastrophic forgetting | High | Low — base weights frozen |
| Adapter size on disk | N/A (save full model) | ~1.4MB (`adapter_model.safetensors`) |
| Base model reuse for QA | Requires separate copy | Disable adapter at inference |

The key architectural advantage: since LoRA keeps the base model frozen, we can **disable the adapter at QA time** to use the original FLAN-T5 instruction-following capabilities for question answering, while enabling it for structured extraction. One model, two behaviors.

### Prompt-Based Architecture vs. Token Classification

A common alternative for information extraction is **token classification** (NER-style) using models like LayoutLM or BERT with a classification head. This project deliberately chose a **generative prompt-based approach**:

| Aspect | Token Classification (NER) | Generative (this project) |
|--------|---------------------------|---------------------------|
| Input format | Tokens with BIO labels | Free-form text prompt |
| Output format | Tagged spans | JSON string |
| Needs bounding boxes | Often (LayoutLM) | No |
| Handles missing fields | Awkward (predict "O" for all) | Natural (empty string in JSON) |
| Flexible output schema | Requires retraining | Change the prompt |
| Works with OCR errors | Fragile to misaligned tokens | Robust — operates on full text |

---

## 5. Fine-Tuning Details

### LoRA Configuration

```python
LoraConfig(
    r=8,                        # Rank of the low-rank matrices
    lora_alpha=16,              # Scaling factor (alpha/r = 2.0)
    target_modules=["q", "v"],  # Applied to Query and Value projections in attention
    lora_dropout=0.05,          # Dropout on LoRA layers
    bias="none",                # No bias parameters trained
    task_type=TaskType.SEQ_2_SEQ_LM
)
```

**Why `r=8`?** Rank 8 provides a good balance between expressiveness and efficiency. For a small model with a narrow task (4-field JSON extraction), higher ranks showed diminishing returns while increasing adapter size.

**Why only `q` and `v`?** Research (Hu et al., 2021) shows that adapting the Query and Value projection matrices in self-attention captures most of the task-specific behavior. Adding `k` (Key) and `o` (Output) projections would roughly double trainable parameters with marginal accuracy gains for this task.

### Training Hyperparameters

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Learning rate | 1e-3 | Higher than typical LLM fine-tuning because only LoRA weights are updated |
| LR schedule | Linear decay | Default Hugging Face scheduler |
| Batch size | 8 (CPU) / 16 (GPU) | Auto-adjusted based on CUDA availability |
| Epochs | 3 | Sufficient for convergence on this dataset size |
| Weight decay | 0.01 | Mild regularization |
| FP16 | Enabled on GPU, disabled on CPU | Avoids autocast issues on CPU |
| Max input length | 512 tokens | Covers full receipt OCR text |
| Max target length | 256 tokens | JSON output is typically 50–100 tokens |
| Eval strategy | Per epoch | Evaluated at end of each epoch |
| Logging steps | 10 | Granular loss tracking |

### Training Results (from `trainer_state.json`)

**Loss curve across 150 steps (3 epochs, 50 steps/epoch):**

| Step | Epoch | Train Loss | Eval Loss | Grad Norm |
|------|-------|------------|-----------|-----------|
| 10 | 0.2 | 2.1795 | — | 1.060 |
| 20 | 0.4 | 1.1393 | — | 0.920 |
| 30 | 0.6 | 0.5754 | — | 0.899 |
| 40 | 0.8 | 0.3248 | — | 0.697 |
| 50 | 1.0 | 0.1828 | **0.0474** | 0.794 |
| 60 | 1.2 | 0.1419 | — | 0.486 |
| 80 | 1.6 | 0.1072 | — | 0.315 |
| 100 | 2.0 | 0.0808 | **0.0279** | 0.321 |
| 120 | 2.4 | 0.0703 | — | 0.416 |
| 140 | 2.8 | 0.0471 | — | 0.166 |
| 150 | 3.0 | 0.0614 | — | 0.307 |

**Key observations:**
- Loss drops sharply in the first epoch (2.18 → 0.18), indicating the model quickly learns the JSON output format.
- Eval loss at epoch 1: 0.0474, at epoch 2: 0.0279 — a 41% improvement showing continued learning without overfitting.
- Gradient norms decrease steadily (1.06 → 0.31), indicating stable convergence.
- Total compute: ~68.8 TFLOPs.

### Saved Artifacts

```
models/flan-t5-small-lora-cord/
├── checkpoint-150/              # Mid-training checkpoint
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── trainer_state.json
│   └── README.md
└── final/                       # Production adapter
    ├── adapter_config.json      # LoRA config (r=8, alpha=16, q/v)
    ├── adapter_model.safetensors # 1.4MB LoRA weights
    ├── tokenizer.json           # T5 tokenizer vocabulary
    ├── tokenizer_config.json    # Tokenizer settings
    └── README.md
```

---

## 6. Inference Pipeline

### Text Extraction Flow

```
Raw OCR Text
    │
    ▼
Prompt Construction
    "Extract receipt information in JSON with keys
     total_amount, date, vendor_name, receipt_id.
     If a field is missing, return an empty string.
     
     <OCR text here>"
    │
    ▼
FLAN-T5-Small + LoRA (adapter ENABLED)
    │  beam search (num_beams=4, max_length=256)
    ▼
JSON String Output
    │
    ▼
json.loads() — parse model output
    │
    ├─ Success → structured dict
    │
    └─ Failure → regex fallback (_fallback_extract)
                  extracts fields via pattern matching
    │
    ▼
Field Merging: model output + fallback fill gaps
    │
    ▼
Final JSON: {"total_amount": "...", "date": "...", "vendor_name": "...", "receipt_id": "..."}
```

### Image Extraction Flow

```
Receipt Image (JPG/PNG/BMP)
    │
    ▼
Pillow: load image, convert to RGB
    │
    ▼
EasyOCR Reader (English)
    │  saves to temp JPEG, runs readtext()
    ▼
Raw OCR text (line-by-line)
    │
    ▼
[Same text extraction flow as above]
```

### QA Flow

```
User Question + Document ID
    │
    ▼
Lookup extracted_data from JSON DB
    │
    ▼
_data_to_natural_text():
    Convert JSON → "This receipt has the following details:
    the vendor name is X, the date is Y, the total amount is Z, ..."
    │
    ▼
_ask_model():
    One-shot prompt with example Q&A pair
    │
    ▼
FLAN-T5-Small (adapter DISABLED — uses base instruction-following)
    │  beam search (num_beams=4, max_length=256, length_penalty=1.2)
    ▼
Natural language answer
```

**Why disable the adapter for QA?** The LoRA adapter was fine-tuned specifically for JSON extraction. For open-ended question answering, the base FLAN-T5 instruction-following capabilities are superior. PEFT makes this switch trivial — `model.disable_adapter()` at inference time.

---

## 7. API Reference

**Base URL:** `http://127.0.0.1:8000`

### `GET /`

Health check and endpoint listing.

### `POST /extract`

Extract structured data from raw OCR text.

| Parameter | Type | Location | Description |
|-----------|------|----------|-------------|
| `text` | string | form-data | Raw OCR text of the receipt |
| `doc_id` | string | form-data | Unique identifier for this document |

**Response:**
```json
{
  "status": "success",
  "document_id": "abc123",
  "data": {
    "total_amount": "7.00",
    "date": "01-Jan-2023",
    "vendor_name": "Burger King",
    "receipt_id": "12"
  }
}
```

### `POST /extract-image`

Extract structured data from a receipt image via OCR.

| Parameter | Type | Location | Description |
|-----------|------|----------|-------------|
| `file` | file | multipart | Image file (JPG, PNG, BMP) |
| `doc_id` | string | form-data | Unique identifier for this document |

**Response:**
```json
{
  "status": "success",
  "document_id": "abc123",
  "ocr_text": "Burger King\nMain Street\n...",
  "extracted_data": {
    "total_amount": "7.00",
    "date": "01-Jan-2023",
    "vendor_name": "Burger King",
    "receipt_id": ""
  }
}
```

### `POST /query`

Ask a natural language question about a previously extracted document.

| Parameter | Type | Location | Description |
|-----------|------|----------|-------------|
| `document_id` | string | JSON body | ID of the document to query |
| `question` | string | JSON body | Natural language question |

**Response:**
```json
{
  "answer": "The vendor name is Burger King and the date is 01-Jan-2023.",
  "grounded_context": {
    "total_amount": "7.00",
    "date": "01-Jan-2023",
    "vendor_name": "Burger King",
    "receipt_id": ""
  }
}
```

---

## 8. User Interface

The Streamlit UI (`ui/app.py`) provides three interaction zones:

### Sidebar — Document Input

Two tabs for document ingestion:

1. **Text Input Tab**: Paste raw OCR text, assign a document ID, click "Extract from Text".
2. **Image Upload Tab**: Upload a receipt image (JPG/PNG/BMP), assign a document ID, click "Extract from Image". Shows a preview of the uploaded image.

### Main Area — Left Column (Extraction Results)

- Displays the extracted JSON data as formatted JSON.
- If image extraction was used, shows the raw OCR text in a read-only text area.

### Main Area — Right Column (Question Answering)

- Text input for natural language questions.
- "Query" button to submit.
- Displays the model's answer with an expandable "Grounded Context" section showing the extracted data used.

---

## 9. Design Decisions & Trade-offs

### Decision 1: Generative Extraction vs. NER Token Classification

**Chosen:** Generative (T5 outputs JSON string)

**Trade-off:**
- (+) No need for bounding box coordinates or token alignment
- (+) Flexible schema — changing fields requires only a prompt change
- (+) Handles OCR errors gracefully
- (-) Occasionally produces malformed JSON — mitigated by regex fallback
- (-) Harder to enforce strict output structure compared to classification heads

### Decision 2: FLAN-T5-Small vs. Larger Models

**Chosen:** FLAN-T5-Small (77M params)

**Trade-off:**
- (+) Runs on CPU in <1 second per inference
- (+) Fine-tunes in minutes on a laptop
- (+) Adapter is only 1.4MB
- (-) QA capabilities are limited — small model produces terse answers
- (-) Cannot handle complex multi-hop reasoning over extracted data

### Decision 3: LoRA vs. Full Fine-Tuning

**Chosen:** LoRA with r=8 on Q/V projections

**Trade-off:**
- (+) Trains <1% of parameters → fast, memory-efficient
- (+) Base model preserved → can disable adapter for QA
- (+) Adapter file is 1.4MB vs. ~300MB for full model
- (-) Slightly less expressive than full fine-tuning for edge cases
- (-) Limited to attention-layer adaptation (no FFN layers targeted)

### Decision 4: Two-Process Architecture (Separate API + UI)

**Chosen:** FastAPI backend + Streamlit frontend as separate processes

**Trade-off:**
- (+) Clean separation of concerns
- (+) API can be consumed by any client (curl, Postman, other apps)
- (+) Backend can be deployed independently and scaled
- (-) User must start two processes
- (-) Network overhead for localhost HTTP calls

### Decision 5: JSON File as Database

**Chosen:** `data/extracted_db.json` flat file

**Trade-off:**
- (+) Zero infrastructure — no database setup required
- (+) Human-readable, easy to inspect and debug
- (-) Not concurrent-safe (simultaneous writes can corrupt)
- (-) Entire file is read/written on every operation — O(n)
- (-) No indexing, querying, or transactional guarantees

### Decision 6: Regex Fallback in Extraction

**Chosen:** If model output isn't valid JSON, fall back to regex-based extraction

**Trade-off:**
- (+) Guarantees a response even when model produces garbage
- (+) Catches fields the model misses (filling empty values)
- (-) Regex patterns are brittle and locale-specific
- (-) Two extraction systems to maintain

### Decision 7: One-Shot Prompting for QA (vs. Rule-Based)

**Chosen:** LLM-driven QA with context linearization + one-shot example

**Trade-off:**
- (+) Model handles arbitrary question phrasing naturally
- (+) No hardcoded keyword-to-field mapping
- (+) Extensible — add more fields without code changes
- (-) FLAN-T5-Small sometimes still gives terse answers for complex questions
- (-) One-shot example may bias model toward specific answer patterns

---

## 10. Limitations & Future Improvements

### Current Limitations

1. **Small model capacity**: FLAN-T5-Small (77M params) struggles with complex or ambiguous questions. QA answers can be incomplete or miss nuance.

2. **English-only OCR**: EasyOCR is initialized with `['en']` only. Receipts in other languages will fail or produce garbage output.

3. **No layout awareness**: The system discards spatial information from OCR. Receipts where field position matters (e.g., distinguishing subtotal from total) rely on text patterns alone.

4. **Limited field schema**: Only 4 fields are extracted (total_amount, date, vendor_name, receipt_id). Line items, tax, tip, payment method, etc. are ignored.

5. **No authentication or multi-tenancy**: The API has no auth. The JSON file DB has no user isolation.

6. **Flat-file persistence**: `extracted_db.json` is not safe for concurrent access and grows unbounded.

7. **Small training set**: Only 400 training samples from CORD. The model may not generalize well to receipt formats not represented in CORD (e.g., handwritten receipts, different countries).

8. **OCR quality dependency**: Extraction quality is bounded by EasyOCR's accuracy. Blurry, rotated, or low-contrast images will produce poor results.

9. **No evaluation metrics in production**: There is no automated way to measure extraction accuracy on new inputs.

10. **Cold start**: The API takes 30–90 seconds to start because it loads the T5 model and EasyOCR models into memory.

### Future Improvements

1. **Upgrade to a larger model**: Replace FLAN-T5-Small with FLAN-T5-Base (250M) or FLAN-T5-Large (780M) for significantly better QA and extraction accuracy. Alternatively, integrate an external LLM API (e.g., GPT-4, Claude) for the QA component.

2. **Layout-aware extraction**: Use LayoutLMv3 or Donut (already partially cached in HF hub) to leverage spatial position of text on receipts, improving accuracy for visually-structured documents.

3. **Expand field schema**: Add support for line items (item name, quantity, unit price), tax, tip, payment method, and address fields. This requires re-preparing training data and retraining.

4. **Multi-language support**: Initialize EasyOCR with multiple languages and add language detection.

5. **Proper database**: Replace `extracted_db.json` with SQLite (minimal change), PostgreSQL, or a document store like MongoDB for concurrent access, indexing, and scalability.

6. **Evaluation pipeline**: Implement automated metrics (exact match, F1 per field, BLEU for QA) using a held-out test set. The project already has `scripts/evaluate.py` and `src/evaluation/` stubs that could be completed.

7. **Confidence scores**: Return extraction confidence per field so the UI can highlight uncertain extractions for human review.

8. **Batch processing**: Add an endpoint for processing multiple receipts in parallel.

9. **Caching and warm-up**: Pre-load models on container startup and cache EasyOCR results to reduce latency.

10. **Docker deployment**: Package both the API and UI into Docker containers with a `docker-compose.yml` for one-command startup.

---

## 11. Setup & Reproduction

### Prerequisites

- Python 3.10 or 3.11
- ~2GB disk space (for model weights and dependencies)
- No GPU required (runs on CPU; GPU accelerates training and inference)

### Step-by-Step

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Prepare training data (downloads CORD dataset from Hugging Face)
python data_processing/prepare_cord_dataset.py

# 4. Fine-tune the model (produces models/flan-t5-small-lora-cord/final/)
python modeling/train_extractor.py

# 5. Start the API backend (Terminal 1)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Start the UI (Terminal 2)
streamlit run ui/app.py
```

### Project Structure

```
MLtestVasim/
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI app with /extract, /extract-image, /query
├── ui/
│   └── app.py                   # Streamlit frontend
├── modeling/
│   ├── __init__.py
│   ├── inference.py             # ReceiptExtractor class (OCR + T5 + LoRA)
│   └── train_extractor.py       # Fine-tuning script (LoRA on FLAN-T5-Small)
├── data_processing/
│   └── prepare_cord_dataset.py  # CORD → instruction/completion pairs
├── data/
│   ├── train.json               # 400 training samples
│   ├── val.json                 # 50 validation samples
│   └── extracted_db.json        # Runtime document store
├── models/
│   └── flan-t5-small-lora-cord/
│       ├── checkpoint-150/      # Training checkpoint
│       └── final/               # Production LoRA adapter (1.4MB)
├── requirements.txt
├── README.md
├── IMAGE_EXTRACTION_GUIDE.md
├── sample_gt.json               # Example CORD ground truth structure
├── test_ds.py                   # Dataset inspection utility
├── inspect_cord.py              # CORD gt_parse viewer
└── inspect_cord_header.py       # CORD header field viewer
```
