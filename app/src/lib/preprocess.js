import * as tf from '@tensorflow/tfjs'

const MODEL_SIZE = 32
// Below this, luminance counts as "ink" against the white canvas background.
const INK_LUMINANCE = 245
// Extra margin added around the drawn strokes' bounding box before resizing,
// as a fraction of the box's larger side. Kept at 0: ml/preprocess.py resizes
// the already-tightly-cropped training scans directly with no added margin,
// and the model turns out to be scale-sensitive enough that padding here
// measurably hurts accuracy (verified by feeding labeled dataset images
// through this exact pipeline — nonzero padding pushed 'e' and 'ae' recall
// down from 100% to as low as 60% by shrinking the glyph relative to what
// the model was trained on).
const BBOX_PADDING_RATIO = 0.0
const MIN_BBOX_SIZE = 12

function luminance(r, g, b) {
  // Matches cv2.imread(..., IMREAD_GRAYSCALE) / cv2.cvtColor(BGR2GRAY) (BT.601 weights).
  return 0.299 * r + 0.587 * g + 0.114 * b
}

function findInkBoundingBox(canvas) {
  const { width, height } = canvas
  const ctx = canvas.getContext('2d')
  const { data } = ctx.getImageData(0, 0, width, height)

  let minX = width
  let minY = height
  let maxX = -1
  let maxY = -1

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4
      if (luminance(data[i], data[i + 1], data[i + 2]) < INK_LUMINANCE) {
        if (x < minX) minX = x
        if (x > maxX) maxX = x
        if (y < minY) minY = y
        if (y > maxY) maxY = y
      }
    }
  }

  if (maxX < minX || maxY < minY) return null
  return { minX, minY, maxX, maxY }
}

// Pads the bounding box into a centered square with margin, clamped to the
// canvas bounds without distorting toward an edge.
function toPaddedSquare(bbox, canvasWidth, canvasHeight) {
  const boxW = bbox.maxX - bbox.minX + 1
  const boxH = bbox.maxY - bbox.minY + 1
  const centerX = bbox.minX + boxW / 2
  const centerY = bbox.minY + boxH / 2

  const side = Math.max(boxW, boxH) * (1 + BBOX_PADDING_RATIO)
  const half = side / 2

  return {
    x: centerX - half,
    y: centerY - half,
    size: side,
    canvasWidth,
    canvasHeight,
  }
}

// Renders the source canvas' padded-square crop onto a fresh 32x32 canvas,
// white-filling any padding that falls outside the source bounds.
function renderModelInputCanvas(sourceCanvas, square) {
  const out = document.createElement('canvas')
  out.width = MODEL_SIZE
  out.height = MODEL_SIZE
  const outCtx = out.getContext('2d')
  outCtx.fillStyle = 'white'
  outCtx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE)
  outCtx.imageSmoothingEnabled = true
  outCtx.imageSmoothingQuality = 'high'

  const srcX = Math.max(0, square.x)
  const srcY = Math.max(0, square.y)
  const srcRight = Math.min(square.canvasWidth, square.x + square.size)
  const srcBottom = Math.min(square.canvasHeight, square.y + square.size)
  const srcW = srcRight - srcX
  const srcH = srcBottom - srcY
  if (srcW <= 0 || srcH <= 0) return out

  const scale = MODEL_SIZE / square.size
  const destX = (srcX - square.x) * scale
  const destY = (srcY - square.y) * scale

  outCtx.drawImage(
    sourceCanvas,
    srcX, srcY, srcW, srcH,
    destX, destY, srcW * scale, srcH * scale,
  )
  return out
}

function otsuThreshold(gray) {
  const hist = new Array(256).fill(0)
  for (const v of gray) hist[Math.round(v)]++
  const total = gray.length

  let sumAll = 0
  for (let t = 0; t < 256; t++) sumAll += t * hist[t]

  let sumB = 0
  let wB = 0
  let varMax = -1
  let threshold = 127

  for (let t = 0; t < 256; t++) {
    wB += hist[t]
    if (wB === 0) continue
    const wF = total - wB
    if (wF === 0) break
    sumB += t * hist[t]
    const mB = sumB / wB
    const mF = (sumAll - sumB) / wF
    const varBetween = wB * wF * (mB - mF) ** 2
    if (varBetween > varMax) {
      varMax = varBetween
      threshold = t
    }
  }
  return threshold
}

/**
 * Converts a drawn canvas into a [1, 32, 32, 1] tensor matching the CNN's
 * training preprocessing: resize to 32x32, then Otsu-binarize so background
 * pixels are 1.0 and ink pixels are 0.0 (see ml/preprocess.py).
 * Returns null if nothing has been drawn or the strokes are too small.
 */
export function canvasToModelInput(sourceCanvas) {
  const bbox = findInkBoundingBox(sourceCanvas)
  if (!bbox) return null
  if (bbox.maxX - bbox.minX < MIN_BBOX_SIZE || bbox.maxY - bbox.minY < MIN_BBOX_SIZE) return null

  const square = toPaddedSquare(bbox, sourceCanvas.width, sourceCanvas.height)
  const modelCanvas = renderModelInputCanvas(sourceCanvas, square)

  const ctx = modelCanvas.getContext('2d')
  const { data } = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE)
  const gray = new Float32Array(MODEL_SIZE * MODEL_SIZE)
  for (let p = 0; p < gray.length; p++) {
    const i = p * 4
    gray[p] = luminance(data[i], data[i + 1], data[i + 2])
  }

  const threshold = otsuThreshold(gray)
  const binary = new Float32Array(gray.length)
  for (let p = 0; p < gray.length; p++) {
    binary[p] = gray[p] > threshold ? 1.0 : 0.0
  }

  return tf.tensor4d(binary, [1, MODEL_SIZE, MODEL_SIZE, 1])
}
