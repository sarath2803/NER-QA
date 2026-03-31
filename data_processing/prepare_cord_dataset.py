import json
import os
from datasets import load_dataset
import random

def extract_text_from_gt(ground_truth_str):
    try:
        gt = json.loads(ground_truth_str)
        text_lines = []
        if 'valid_line' in gt:
            for line in gt['valid_line']:
                if 'words' in line:
                    line_text = " ".join([w.get('text', '') for w in line['words']])
                    text_lines.append(line_text)
        return " \n ".join(text_lines)
    except:
        return ""

def extract_target_json(ground_truth_str):
    try:
        gt = json.loads(ground_truth_str)
        parse = gt.get('gt_parse', {})
        
        # total amount
        total_amount = ""
        if 'total' in parse and 'total_price' in parse['total']:
            total_amount = parse['total']['total_price']
            
        # Extract text for additional fields
        text_lines = []
        if 'valid_line' in gt:
            for line in gt['valid_line']:
                if 'words' in line:
                    line_text = " ".join([w.get('text', '') for w in line['words']])
                    text_lines.append(line_text)
        full_text = " \n ".join(text_lines)
        
        # date - look for date patterns in text
        date = ""
        import re
        # Common date patterns
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # MM/DD/YYYY or DD/MM/YYYY
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',  # YYYY/MM/DD
            r'\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2,4}\b',  # DD Mon YYYY
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{2,4}\b'  # Mon DD, YYYY
        ]
        for pattern in date_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                date = match.group()
                break
        
        # vendor_name - typically the first non-menu line or store name
        vendor = ""
        for line in text_lines[:5]:  # Check first few lines
            line_lower = line.lower()
            # Skip if it looks like menu item (has numbers, prices, etc.)
            if re.search(r'\d', line) and ('x' in line_lower or '$' in line or '000' in line):
                continue
            if len(line.strip()) > 3 and not line.strip().isdigit():
                vendor = line.strip()
                break
        
        # receipt_id - look for receipt number patterns
        receipt_id = ""
        receipt_patterns = [
            r'\b(?:receipt|order|no\.?|#)\s*[:\-]?\s*([A-Za-z0-9\-]+)\b',
            r'\b(\d{4,})\b'  # Long number
        ]
        for pattern in receipt_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                receipt_id = match.group(1) if len(match.groups()) > 0 else match.group()
                break
            
        return {
            "total_amount": str(total_amount),
            "date": str(date),
            "vendor_name": str(vendor),
            "receipt_id": str(receipt_id)
        }
    except:
        return {
            "total_amount": "",
            "date": "",
            "vendor_name": "",
            "receipt_id": ""
        }

def prepare_dataset(split='train', max_samples=200):
    print(f"Loading {split} split of naver-clova-ix/cord-v2...")
    # Load dataset
    ds = load_dataset("naver-clova-ix/cord-v2", split=split)
    
    # Take a subset to save time if max_samples is given
    if max_samples and max_samples < len(ds):
        indices = list(range(len(ds)))
        random.seed(42)
        random.shuffle(indices)
        ds = ds.select(indices[:max_samples])
        
    data_list = []
    
    for item in ds:
        gt_str = item.get('ground_truth', '{}')
        
        # Extract the OCR text
        ocr_text = extract_text_from_gt(gt_str)
        if not ocr_text:
            continue
            
        # Extract target structured data
        target_dict = extract_target_json(gt_str)
        
        # Construct Instruction Prompt
        instruction = (
            "Extract receipt information in JSON with keys total_amount, date, vendor_name, receipt_id. "
            "If a field is missing, set it to an empty string.\n\n"
            f"{ocr_text}"
        )
        
        # Construct output
        completion = json.dumps(target_dict, ensure_ascii=False)
        
        data_list.append({
            "instruction": instruction,
            "completion": completion
        })
        
    return data_list


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    # Prepare train and validation sets
    train_data = prepare_dataset('train', max_samples=400)
    val_data = prepare_dataset('validation', max_samples=50)
    
    # Save to JSON
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
        
    with open("data/val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
        
    print(f"Data preparation complete! Saved {len(train_data)} train and {len(val_data)} validation samples to data/ directory.")
