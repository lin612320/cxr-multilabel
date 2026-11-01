Round Q exploratory candidate; captain submits; no guaranteed improvement.
python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv
python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json
T4 performance is unverified unless actual latency.json device is T4.
CSV SHA256 fb74c4f086137cd40977078712a6e58c0aebb856f26b7ea4a8321c6ee88065c8
