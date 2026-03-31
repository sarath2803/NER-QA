# Document Information Extraction & QA System

This is an end-to-end Machine Learning project designed to extract structured information (Total Amount, Date, Vendor Name, Receipt ID) from receipt OCR text, and allow users to query the extracted data using natural language.

## Architecture

*   **Model:** `google/flan-t5-small` fine-tuned with PEFT LoRA for fast and efficient training. The model learns to parse the raw OCR string and directly output a JSON string of the structured fields.
*   **Data Processing:** Uses the HuggingFace `naver-clova-ix/cord-v2` dataset.
*   **Backend API:** FastAPI application providing REST endpoints (`/extract` and `/query`).
*   **User Interface:** Streamlit app for uploading receipt text, viewing structured JSON outputs, and asking analytical questions.

## Setup Instructions

### 1. Requirements

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Data Preparation

Download a subset of the CORD dataset and parse the ground truth JSON formats into structured instruction-completion pairs:

```bash
python data_processing/prepare_cord_dataset.py
```
*This will create `data/train.json` and `data/val.json`.*

### 3. Model Fine-Tuning

Run the training script to fine-tune the LLM for information extraction:

```bash
python modeling/train_extractor.py
```
*The LoRA adapters will be saved to `models/flan-t5-small-lora-cord/final/`.*

### 4. Run the API

Start the backend API using Uvicorn:

```bash
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
*The API runs on `http://127.0.0.1:8000`.*

### 5. Run the User Interface

In a new terminal, launch the Streamlit frontend:

```bash
streamlit run ui/app.py
```
*The UI will open in your browser, connecting automatically to the FastAPI backend.*

## Design Decisions

*   **FLAN-T5-small + LoRA:** Chosen for its exceptional capability to handle instruction-following tasks (like JSON extraction) safely within local compute constraints. PEFT ensures only ~1% of parameters are trained, avoiding OOM on laptops.
*   **Prompt-based Architecture:** Instead of building custom token classification heads or LayoutLM, passing text dynamically avoids strict bounding box coordinates requirements, lowering inference latency while remaining robust.
*   **Generative QA:** The query endpoint feeds the structured JSON back into the FLAN-T5 model to ground its response reliably on the extracted data.
