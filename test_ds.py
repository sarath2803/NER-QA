from datasets import load_dataset
import json

ds = load_dataset('naver-clova-ix/cord-v2', split='train')
sample_gt = json.loads(ds[0]['ground_truth'])['gt_parse']

with open("sample_gt.json", "w") as f:
    json.dump(sample_gt, f, indent=2)
