# ML task definition

## Problem

Classify a handwritten Sinhala vowel character from a canvas drawing into one of four classes.
This is the recognition engine behind the character-learning app: a learner draws a letter,
the model tells them whether they drew the right one.

## Classes

| Folder | Glyph | Sound |
|---|---|---|
| `a`  | අ | a |
| `ae` | ඇ | æ |
| `e`  | එ | e |
| `u`  | උ | u |

This fixes a bug in the original prototype (`sinhalacharcreggui.ipynb`), whose
`label_dict = {0:'අ', 1:'එ', 2:'ඉ', 3:'උ'}` didn't match its own
`category_dict = {'a':0, 'ae':1, 'e':2, 'u':3}` — index 1 showed එ (e) instead of ඇ (ae),
and index 2 showed ඉ (i) instead of එ (e). The table above is the corrected, canonical mapping
used everywhere going forward.

## Why only 4 classes

The full Sinhala alphabet has 60+ characters. This project scopes to 4 vowels first so the
pipeline (data → preprocessing → training → evaluation → in-browser inference) is proven correct
end-to-end on a small, well-understood dataset before scaling up the class count. Expanding to
more letters later means re-running the same pipeline on a larger `dataset/`, not redesigning it.

## Dataset

270 handwritten images across 4 classes (a: 70, ae: 64, e: 71, u: 64) — reasonably balanced.
Collected as free-hand digit-style strokes, stored as `.jpg`/`.png` under `dataset/<class>/`.

## Baseline vs target model

- **Baseline (existing)**: images downsampled to 8x8 grayscale, flattened to 64 features, k-NN
  (k=5). Crude but establishes a floor to beat.
- **Target**: a small CNN trained on 32x32 grayscale, binarized, augmented images. Kept alongside
  the k-NN baseline so the README can show a concrete "classical ML vs deep learning" comparison
  on the same data split.

## Success criteria

- CNN test accuracy meaningfully above the k-NN baseline on a held-out split (same split for both,
  fixed random seed, so the comparison is fair).
- Per-class precision/recall reported, not just overall accuracy — with 4 classes and ~270 images,
  a single confused class would hide inside an aggregate number.
- Model runs in-browser (TensorFlow.js) fast enough for live prediction as the user draws.
