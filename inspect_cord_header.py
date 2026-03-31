from datasets import load_dataset
import json

ds = load_dataset('naver-clova-ix/cord-v2', split='train')
for i in range(20):
    gt = json.loads(ds[i]['ground_truth'])
    parse = gt.get('gt_parse', {})
    header = parse.get('header', {})
    print(f"--- Sample {i} ---")
    print(f"Store: {header.get('store_nm')}")
    print(f"Date: {header.get('dt')}")
    print(f"Total: {parse.get('total', {}).get('total_price')}")
