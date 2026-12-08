# Smart Bin AI — Python ML rebuild

A four-class image classifier with a Python Streamlit interface, local text-to-speech, and persistent SQLite points. This folder is separate from the original application.

## Reproduce from scratch
Use Python 3.11. Download and extract the [Kaggle Garbage Classification dataset](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) manually. Keep glass, metal, paper and plastic folders. Dataset is not bundled.

```powershell
cd python_ml
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py "C:\path\to\extracted\dataset"
.\.venv\Scripts\python.exe train.py --epochs 5 --batch 16
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. ImageNet weights are downloaded on first training. Local speech requires a supported OS speech engine.

## ML methodology
1. Validate image decoding, record image dimensions, remove exact pixel duplicates and reject conflicting labels.
2. Stratified 80/20 holdout split before augmentation.
3. Ten stratified folds on the 80% development pool. Fresh transfer-learning model and fold-specific balanced class weights each time.
4. RGB resizing to 224x224; training-only augmentation; MobileNetV2 normalization inside the model.
5. Frozen ImageNet feature extractor, global pooling, dropout, softmax and Adam optimization with sparse cross-entropy.
6. Fixed training epochs; evaluate each fold once. Retrain on all development data; evaluate held-out test data once.
7. Record split manifests, fold histories, mean/std CV accuracy, test accuracy, per-class precision/recall/F1 and confusion matrix.

## Limitations and status
No new training run or browser/voice integration test has been performed in the authoring environment. No claimed accuracy is included. Near-duplicate photographs may still cross splits. The model is closed-set and the 0.70 confidence threshold is a heuristic, not calibrated OOD detection. Points are local, shared and self-reported; only identical decoded images are deduplicated. Webcam captures still images, not continuous video. All application source in this folder is Python; Streamlit supplies its own browser runtime.
