#!/usr/bin/env python3
# =========================================================
# Model  107: Money Laundering Risk Classifier
# Domain : Finance & Crypto
# File   : money_laundering_risk_classifier.onnx
# Output : aml_risk_score
# =========================================================
# Flags transactions with anti-money-laundering risk signals for further review.
#
# Input features (shape [1, 5]):
#   [0] cash_intensity                 — Cash component of transaction 0–1
#   [1] jurisdiction_risk              — High-risk country involvement 0–1
#   [2] structuring                    — Structuring pattern below reporting threshold 0 or 1
#   [3] unusual_party                  — Transaction with unusual counterparty 0–1
#   [4] velocity                       — Rapid fund movement frequency 0–1
#
# Score < 0.5 → CLEAN TRANSACTION ✅
# Score ≥ 0.5 → AML FLAG 🚨
#
# Run : py run_money_laundering_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "money_laundering_risk_classifier.onnx")

print(f"\nLoading money_laundering_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "AML FLAG 🚨" if score >= 0.5 else "CLEAN TRANSACTION ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Money Laundering Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Normal domestic transfer", "values": [0.0, 0.0, 0.0, 0.0, 0.1], "expected": "CLEAN"},
    {"label": "High-risk cash structuring", "values": [0.9, 0.8, 1.0, 0.8, 0.9], "expected": "AML FLAG"},
    {"label": "Borderline foreign wire", "values": [0.0, 0.7, 0.0, 0.5, 0.3], "expected": "AML FLAG"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: cash_intensity, jurisdiction_risk, structuring, unusual_party, velocity\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
