import json
import torch
import easyocr
from PIL import Image
import io
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel, PeftConfig

class ReceiptExtractor:
    def __init__(self, model_dir="models/flan-t5-small-lora-cord/final"):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
            self.model = PeftModel.from_pretrained(self.model, model_dir)
            print("Loaded fine-tuned model.")
        except Exception as e:
            print("Could not load fine-tuned model, falling back to base model. Error:", e)
            self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
            self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize OCR reader
        self.ocr_reader = easyocr.Reader(['en'])
        print("Loaded OCR reader.")

    def extract_text_from_image(self, image_bytes):
        """Extract text from image using OCR"""
        try:
            # Load image from bytes
            image = Image.open(io.BytesIO(image_bytes))
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save temporarily for OCR
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                image.save(tmp.name)
                # Run OCR
                results = self.ocr_reader.readtext(tmp.name)
                
            # Extract text from OCR results
            extracted_text = "\n".join([text[1] for text in results])
            return extracted_text
        except Exception as e:
            print(f"Error extracting text from image: {e}")
            raise

    def _fallback_extract(self, text):
        import re
        result = {
            "total_amount": "",
            "date": "",
            "vendor_name": "",
            "receipt_id": ""
        }

        # date
        date_patterns = [
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            r"\b\d{1,2}[/-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[/-]\d{2,4}\b",
            r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
            r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2,4}\b",
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{2,4}\b"
        ]
        for p in date_patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                result["date"] = m.group().strip()
                break

        # total_amount
        tot_m = re.search(
            r"(?:total(?:\s*amount)?|amount|total_price)\s*[:]?\s*(?:\$|USD|usd)?\s*([0-9]+(?:\.[0-9]{2})?)",
            text,
            re.IGNORECASE,
        )
        if tot_m:
            result["total_amount"] = tot_m.group(1)

        # receipt_id
        id_m = re.search(r"(?:receipt|order|invoice)\s*(?:#|no\.?|:)\s*([A-Za-z0-9\-]+)", text, re.IGNORECASE)
        if id_m:
            result["receipt_id"] = id_m.group(1)

        # vendor_name: first non-empty “header-like” line
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        for line in lines[:6]:
            if re.search(r"\d", line) or re.search(r"\$|total|amount|date|receipt|invoice", line, re.IGNORECASE):
                continue
            if len(line) >= 3:
                result["vendor_name"] = line
                break

        return result

    def extract(self, text):
        prompt = (
            "Extract receipt information in JSON with keys total_amount, date, vendor_name, receipt_id. "
            "If a field is missing, return an empty string.\n\n" + text
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=256, num_beams=4, early_stopping=True)

        output_str = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # post-process and fallback
        extracted_json = None
        try:
            extracted_json = json.loads(output_str)
        except Exception:
            extracted_json = None

        fallback = self._fallback_extract(text)

        if extracted_json is None or not isinstance(extracted_json, dict):
            return fallback

        # ensure keys exist and fill from fallback if missing/empty
        out = {
            "total_amount": extracted_json.get("total_amount", "") or fallback.get("total_amount", ""),
            "date": extracted_json.get("date", "") or fallback.get("date", ""),
            "vendor_name": extracted_json.get("vendor_name", "") or fallback.get("vendor_name", ""),
            "receipt_id": extracted_json.get("receipt_id", "") or fallback.get("receipt_id", "")
        }

        # If model output is not JSON but includes text, also include raw_output for debugging
        if not all(isinstance(out[k], str) for k in out):
            out = fallback

        return out

if __name__ == "__main__":
    extractor = ReceiptExtractor()
    sample = "Burger King \n total price: 10.00 \n 01/01/2021"
    res = extractor.extract(sample)
    print("Extracted:", res)
