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
ml/           CNN preprocessing / training / evaluation scripts (in progress)
app/          React + TensorFlow.js web app for live in-browser prediction (in progress)
docs/         ML task definition and write-ups
```

## Status

- [x] Dataset cleaned and documented (270 images, 4 balanced classes)
- [x] k-NN baseline: 87% test accuracy (see `notebooks/02_train_knn_baseline.ipynb`)
- [ ] CNN model trained on properly-sized, augmented images
- [ ] Baseline vs CNN comparison written up
- [ ] In-browser web demo (TensorFlow.js)

## Baseline vs target

The original prototype is a k-NN classifier on images downsampled to 8x8 pixels — a floor to beat,
not a portfolio result on its own. The rebuild trains a small CNN on 32x32 images with augmentation
and compares it against the same k-NN baseline on an identical, reproducible train/test split. See
[docs/ml-task.md](docs/ml-task.md) for why the comparison is structured this way.

## Running the notebooks

```bash
pip install numpy opencv-python scikit-learn matplotlib joblib
jupyter notebook notebooks/01_build_dataset.ipynb
```
