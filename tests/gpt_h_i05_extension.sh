#!/bin/bash
set -euo pipefail
cd /home/scc/pb24010438/projects/cxr-multilabel
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/home/scc/pb24010438/projects/cxr-venv/bin/python
for test in test_gate_1124a test_label_caliber test_submit_perclass test_gpt_h_protocol; do
 "$PY" "tests/$test.py"
done
"$PY" -u tests/gpt_h_run.py --phase weighted --member i05
"$PY" -u tests/gpt_h_evaluate.py
