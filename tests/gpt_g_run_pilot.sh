#!/bin/bash
set -euo pipefail
cd /home/scc/pb24010438/projects/cxr-multilabel
P=/home/scc/pb24010438/projects/cxr-venv/bin/python
$P tests/test_gate_1124a.py
$P tests/test_label_caliber.py
$P tests/test_submit_perclass.py
$P -u tests/gpt_g_patient_pilot.py --stage oof --folds 0 --arms bce,patient --epochs 1
