import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react'

const BRUSH_SIZE = 14

const DrawingCanvas = forwardRef(function DrawingCanvas({ onStrokeEnd, size = 360 }, ref) {
  const canvasRef = useRef(null)
  const drawingRef = useRef(false)
  const lastPointRef = useRef(null)

  const clear = () => {
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = 'white'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }

  useImperativeHandle(ref, () => ({
    clear,
    getCanvas: () => canvasRef.current,
  }))

  useEffect(() => {
    const canvas = canvasRef.current
    const dpr = window.devicePixelRatio || 1
    canvas.width = size * dpr
    canvas.height = size * dpr
    canvas.style.width = `${size}px`
    canvas.style.height = `${size}px`
    const ctx = canvas.getContext('2d')
    ctx.scale(dpr, dpr)
    clear()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size])

  const pointFromEvent = (e) => {
    const rect = canvasRef.current.getBoundingClientRect()
    return { x: e.clientX - rect.left, y: e.clientY - rect.top }
  }

  const drawLine = (from, to) => {
    const ctx = canvasRef.current.getContext('2d')
    ctx.strokeStyle = 'black'
    ctx.lineWidth = BRUSH_SIZE
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(from.x, from.y)
    ctx.lineTo(to.x, to.y)
    ctx.stroke()
  }

  const handlePointerDown = (e) => {
    e.preventDefault()
    canvasRef.current.setPointerCapture(e.pointerId)
    drawingRef.current = true
    const point = pointFromEvent(e)
    lastPointRef.current = point
    drawLine(point, point)
  }

  const handlePointerMove = (e) => {
    if (!drawingRef.current) return
    const point = pointFromEvent(e)
    drawLine(lastPointRef.current, point)
    lastPointRef.current = point
  }

  const handlePointerUp = () => {
    if (!drawingRef.current) return
    drawingRef.current = false
    onStrokeEnd?.()
  }

  return (
    <canvas
      ref={canvasRef}
      className="drawing-canvas"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={handlePointerUp}
    />
  )
})

export default DrawingCanvas
