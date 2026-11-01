Round Q exploratory candidate; captain submits; no guaranteed improvement.
python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv
python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json
T4 performance is unverified unless actual latency.json device is T4.
CSV SHA256 70148f50b9094fe9d7f99d219995028fa3d0286ff1dcdfb065703ba83e37390d
