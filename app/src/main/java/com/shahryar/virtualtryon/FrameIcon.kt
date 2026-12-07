package com.shahryar.virtualtryon

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF

/**
 * A small front-on drawing of a pair of glasses for the Glasses try-on picker: the frame's shape ("aviator",
 * "rectangular", "rounded-square", "round", "cat-eye") in its colour, with tinted lenses for sunglasses. Drawn
 * in a 48 x 24 box, the left lens then the same lens mirrored, with the bridge between.
 */
object FrameIcon {

    private val COLOURS = mapOf(
        "black" to "#222428",
        "silver" to "#7F8A96",
        "gold" to "#B8912E",
        "brown" to "#6D4C41",
        "tortoiseshell" to "#8D5A2B",
        "violet" to "#6A4C93",
    )

    /** The frame's colour by its catalogue name, darker than life where the real one would vanish on a light tile. */
    fun colour(name: String?): Int = Color.parseColor(COLOURS[name] ?: "#333333")

    fun render(shape: String?, colourName: String?, lenses: String?, widthPx: Int): Bitmap {
        val heightPx = widthPx / 2
        val bitmap = Bitmap.createBitmap(widthPx, heightPx, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val unit = widthPx / 48f
        canvas.scale(unit, unit)
        val frame = colour(colourName)
        val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 1.8f
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            color = frame
        }
        val lens = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = when (lenses) {
                "sun" -> 0x9A2E3440.toInt()
                "light-tint" -> 0x40795548
                else -> 0x18FFFFFF
            }
        }
        val left = lensPath(shape)
        for (side in 0..1) {
            canvas.save()
            if (side == 1) canvas.scale(-1f, 1f, 24f, 0f)
            canvas.drawPath(left, lens)
            canvas.drawPath(left, stroke)
            // A short temple at the outer edge.
            canvas.drawLine(3.6f, 9f, 1.2f, 8.4f, stroke)
            canvas.restore()
        }
        // The bridge (aviators have a straight brow bar above it too).
        val bridge = Path().apply {
            moveTo(20.6f, 10f)
            quadTo(24f, 7.2f, 27.4f, 10f)
        }
        canvas.drawPath(bridge, stroke)
        if (shape == "aviator") canvas.drawLine(19.5f, 6.6f, 28.5f, 6.6f, stroke)
        return bitmap
    }

    /** The left lens's outline, in the 48 x 24 box. */
    private fun lensPath(shape: String?): Path = Path().apply {
        when (shape) {
            "round" -> addCircle(12.6f, 12.6f, 7.6f, Path.Direction.CW)
            "rectangular" -> addRoundRect(RectF(4f, 7.5f, 20.6f, 18.5f), 2.2f, 2.2f, Path.Direction.CW)
            "aviator" -> {
                moveTo(5f, 6.6f)
                lineTo(20f, 6.6f)
                quadTo(21.4f, 7.4f, 20.8f, 11.5f)
                quadTo(19.4f, 19.6f, 13.2f, 19.8f)
                quadTo(6.2f, 19.9f, 4.4f, 12.4f)
                quadTo(3.8f, 7.6f, 5f, 6.6f)
                close()
            }
            "cat-eye" -> {
                moveTo(4f, 7.2f)
                quadTo(6f, 7.7f, 9.5f, 8f)
                lineTo(18.8f, 8.6f)
                quadTo(21f, 9f, 20.6f, 12.6f)
                quadTo(19.6f, 18.4f, 13.4f, 18.6f)
                quadTo(7f, 18.6f, 5f, 13.4f)
                quadTo(4f, 10.2f, 4f, 7.2f)
                close()
            }
            else -> addRoundRect(RectF(4f, 6.5f, 20.6f, 19f), 5.2f, 5.2f, Path.Direction.CW)   // rounded-square
        }
    }
}
