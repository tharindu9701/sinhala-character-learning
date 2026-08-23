# Sinhala character learning

A machine learning project that recognizes handwritten Sinhala vowel characters, built as the
recognition engine for a Sinhala alphabet learning app: draw a letter, the model tells you whether
you drew the right one.

See [docs/ml-task.md](docs/ml-task.md) for the full problem definition, class mapping, and success
criteria.

## Project structure

```
dataset/      labeled training images, one folder per class (a, ae, e, u)
data/         ad-hoc samples saved from the drawing canvas - not part of the training set
notebooks/    the ML pipeline, in order
  01_build_dataset.ipynb       load images, build the k-NN feature matrix
  02_train_knn_baseline.ipynb  train + evaluate the k-NN baseline
  03_gui_demo.ipynb            Tkinter desktop demo (legacy, superseded by app/)
models/       trained model artifacts (sinhala-character-knn.sav)
ml/           CNN preprocessing / training / evaluation scripts
app/          React + TensorFlow.js web app for live in-browser prediction
docs/         ML task definition and write-ups
```

## Status

- [x] Dataset cleaned and documented (269 images, 4 balanced classes)
- [x] k-NN baseline retrained on a reproducible split
- [x] CNN trained on 32x32 images with rotation/shift/zoom augmentation
- [x] Baseline vs CNN comparison (below)
- [x] In-browser web demo (TensorFlow.js)

## Results

Both models were evaluated on the exact same held-out 54-image test set (`ml/preprocess.py` builds
one shared, stratified, seeded split so the comparison is apples-to-apples).

| Model | Test accuracy |
|---|---|
| k-NN baseline (8x8, k=5) | 87.0% |
| CNN (32x32, augmented) | 90.7% |

A small, honest improvement — appropriate for a ~270-image dataset. Per-class breakdown and
confusion matrices are in [results/comparison.json](results/comparison.json) and
`results/*_confusion.png`. Reproduce with:

```bash
source .venv/bin/activate   # or: python -m venv .venv && pip install -r ml/requirements.txt
python ml/preprocess.py
python ml/train_knn.py
python ml/train_cnn.py
python ml/evaluate.py
```

## Running the notebooks

```bash
pip install numpy opencv-python scikit-learn matplotlib joblib
jupyter notebook notebooks/01_build_dataset.ipynb
```

## Running the web app

```bash
cd app
npm install
npm run dev
```

Draw a character on the canvas and the CNN (converted to TensorFlow.js, see `app/public/model/`)
predicts it live, entirely in the browser.
