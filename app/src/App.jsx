import { useEffect, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import DrawingCanvas from './components/DrawingCanvas.jsx'
import { canvasToModelInput } from './lib/preprocess.js'
import { LABELS } from './lib/labels.js'
import './App.css'

function App() {
  const canvasApiRef = useRef(null)
  const modelRef = useRef(null)
  const [modelStatus, setModelStatus] = useState('loading') // loading | ready | error
  const [probs, setProbs] = useState(null)

  useEffect(() => {
    tf.loadLayersModel('/model/model.json')
      .then((model) => {
        modelRef.current = model
        setModelStatus('ready')
      })
      .catch((err) => {
        console.error('Failed to load model', err)
        setModelStatus('error')
      })
    return () => modelRef.current?.dispose()
  }, [])

  const predict = () => {
    if (!modelRef.current) return
    const canvas = canvasApiRef.current?.getCanvas()
    if (!canvas) return

    const input = canvasToModelInput(canvas)
    if (!input) {
      setProbs(null)
      return
    }

    const output = tf.tidy(() => modelRef.current.predict(input))
    input.dispose()
    output.data().then((data) => {
      setProbs(Array.from(data))
      output.dispose()
    })
  }

  const handleClear = () => {
    canvasApiRef.current?.clear()
    setProbs(null)
  }

  const topIndex = probs ? probs.indexOf(Math.max(...probs)) : null

  return (
    <div className="app">
      <header className="app-header">
        <h1>Sinhala Character Recognition</h1>
        <p className="subtitle">
          Draw one of the four vowels below — a CNN trained on handwritten samples predicts it live, entirely in your browser.
        </p>
        <div className="legend">
          {LABELS.map((l) => (
            <span key={l.name} className="legend-item">
              <span className="legend-glyph">{l.glyph}</span>
              <span className="legend-name">{l.name}</span>
            </span>
          ))}
        </div>
      </header>

      <main className="app-main">
        <div className="canvas-panel">
          <DrawingCanvas ref={canvasApiRef} onStrokeEnd={predict} size={360} />
          <div className="canvas-controls">
            <button type="button" onClick={handleClear}>Clear</button>
          </div>
        </div>

        <div className="result-panel">
          {modelStatus === 'loading' && <p className="status">Loading model…</p>}
          {modelStatus === 'error' && <p className="status status-error">Couldn't load the model.</p>}

          {modelStatus === 'ready' && !probs && (
            <p className="status">Draw a character to see the prediction.</p>
          )}

          {modelStatus === 'ready' && probs && (
            <>
              <div className="prediction">
                <span className="prediction-glyph">{LABELS[topIndex].glyph}</span>
                <span className="prediction-name">{LABELS[topIndex].name}</span>
              </div>
              <div className="prob-bars">
                {LABELS.map((l, i) => (
                  <div className="prob-row" key={l.name}>
                    <span className="prob-label">{l.glyph}</span>
                    <div className="prob-track">
                      <div
                        className={`prob-fill${i === topIndex ? ' prob-fill-top' : ''}`}
                        style={{ width: `${(probs[i] * 100).toFixed(1)}%` }}
                      />
                    </div>
                    <span className="prob-value">{(probs[i] * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </main>

      <footer className="app-footer">
        <p>
          CNN trained on ~270 handwritten samples across 4 classes · 90.7% held-out test accuracy · runs
          in-browser via TensorFlow.js — no server round trip.
        </p>
      </footer>
    </div>
  )
}

export default App
