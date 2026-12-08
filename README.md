# Smart Bin AI — Python reconstruction

Four-class waste classification: glass, metal, paper, plastic. Python desktop app, no JavaScript.

## Run (Python 3.11, Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dataset.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe main.py
```
Kaggle source: https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification
KaggleHub downloads the dataset into its cache; no dataset archive is committed. Internet is required for dataset and ImageNet weights. Review the dataset license before redistribution.

## Method
Inspect readable images and class counts, remove exact duplicates after resizing, convert to RGB 160x160. Reserve 15% stratified test data; run ten fresh MobileNetV2 models on the remaining 85% using stratified folds. ImageNet backbone frozen; train a four-class softmax head with Adam and sparse categorical cross-entropy. Training-only rotation, zoom, flip, dropout and fold-specific class weights. Scaling to [-1,1] is inside the model. Fixed epochs avoid using outer folds for early stopping. Train a final fresh model on all development data and evaluate on untouched test data. Exact duplicates are removed; near-duplicates and related photos may still exist.

Outputs: results/summary.json (ten scores, mean, std, independent test accuracy), classification reports and confusion matrices, folds.png, models/waste.keras. No performance claim until actual training completes. The remembered 87.78% is not a verified result of this reconstruction.

App: image upload or webcam (Space captures, Q quits). Confidence is maximum softmax probability, not calibrated certainty. Out-of-distribution images may be misclassified. One item per image is assumed.

## Files
dataset.py: download, inspect, deduplicate and resize. model.py: architecture. train.py: cross-validation, evaluation and final training. predict.py: inference. webcam.py: camera capture. main.py: Tkinter GUI.
