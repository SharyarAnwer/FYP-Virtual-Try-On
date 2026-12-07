package com.shahryar.virtualtryon.ownclothes

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

/**
 * The dressed photo over the original, split by a line the wearer drags: the original to its left, dressed to its
 * right. Both pictures are the same crop (the engine's), so they line up exactly. Rounded corners, a white line with
 * a round handle, and small "Before" / "After" labels.
 */
class BeforeAfterView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private var before: Bitmap? = null
    private var after: Bitmap? = null
    private var split = 0.5f
    private val d = resources.displayMetrics.density
    private val picturePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; strokeWidth = 2.5f * d }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF080B10.toInt() }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x99000000.toInt() }
    private val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 12 * d }
    private val box = RectF()
    private val clip = Path()
    var beforeLabel = "Before"
    var afterLabel = "After"

    fun set(before: Bitmap?, after: Bitmap?) {
        this.before = before
        this.after = after
        split = 0.5f
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        // The pictures are 3:4: as large as fits, centred.
        val scale = min(w / 3f, h / 4f)
        val bw = 3 * scale
        val bh = 4 * scale
        box.set((w - bw) / 2, (h - bh) / 2, (w + bw) / 2, (h + bh) / 2)
        clip.reset()
        clip.addRoundRect(box, 22 * d, 22 * d, Path.Direction.CW)
    }

    override fun onDraw(canvas: Canvas) {
        val a = after ?: return
        canvas.save()
        canvas.clipPath(clip)
        canvas.drawBitmap(a, null, box, picturePaint)
        val x = box.left + box.width() * split
        before?.let { b ->
            canvas.save()
            canvas.clipRect(box.left, box.top, x, box.bottom)
            canvas.drawBitmap(b, null, box, picturePaint)
            canvas.restore()
        }
        canvas.restore()
        if (before == null) return
        canvas.drawLine(x, box.top, x, box.bottom, linePaint)
        val cy = box.centerY()
        val r = 18 * d
        canvas.drawCircle(x, cy, r, handlePaint)
        val s = 5 * d                          // two small arrows: drag sideways
        canvas.drawPath(Path().apply { moveTo(x - 3 * d, cy - s); lineTo(x - 3 * d - s, cy); lineTo(x - 3 * d, cy + s); close() }, arrowPaint)
        canvas.drawPath(Path().apply { moveTo(x + 3 * d, cy - s); lineTo(x + 3 * d + s, cy); lineTo(x + 3 * d, cy + s); close() }, arrowPaint)
        label(canvas, beforeLabel, box.left + 12 * d, box.top + 12 * d)
        label(canvas, afterLabel, box.right - 12 * d - labelText.measureText(afterLabel) - 20 * d, box.top + 12 * d)
    }

    private fun label(canvas: Canvas, text: String, left: Float, top: Float) {
        val w = labelText.measureText(text) + 20 * d
        val h = 24 * d
        canvas.drawRoundRect(left, top, left + w, top + h, h / 2, h / 2, labelBg)
        canvas.drawText(text, left + 10 * d, top + h / 2 + labelText.textSize / 3, labelText)
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (before == null || box.width() <= 0) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                split = ((event.x - box.left) / box.width()).coerceIn(0f, 1f)
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
