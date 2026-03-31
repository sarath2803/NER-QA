from datasets import load_dataset
import json

ds = load_dataset('naver-clova-ix/cord-v2', split='train')
for i in range(10):
    gt = json.loads(ds[i]['ground_truth'])
    print(f"--- Sample {i} ---")
    print(json.dumps(gt.get('gt_parse', {}), indent=2))
