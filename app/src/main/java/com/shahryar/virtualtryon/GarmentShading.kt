package com.shahryar.virtualtryon

import android.graphics.Bitmap
import android.graphics.Color
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** The room's light on the clothes, from one camera frame: brightness, colour per channel, and side (-1 left .. 1 right). */
class ClothesLight(val gain: Float, val r: Float, val g: Float, val b: Float, val side: Float)

/**
 * Makes the catalogue clothes in Live try-on look worn rather than stuck on (part C of the live plan).
 *
 * ## The room's light ([light]) - in use
 *
 * Each camera frame gives the room's brightness (a dim room darkens the clothes), a little of its colour, and the
 * side the wearer is lit from: the brightness of the left and right halves of the wearer's own top, the same fabric
 * on both sides, so its colour cannot fool it. OverlayView turns these into rounded shading: brightest a little
 * toward the lit side, darkening as the cloth turns away toward each side of the body, as cloth round a body does.
 *
 * ## Light and wrinkles from the camera ([build]) - tried and NOT used
 *
 * Tried first (26 Nov 2026) and switched off: on a woman in a black T-shirt against a light wall the map was mostly
 * the outline of her dark T-shirt (dark fabric and shadow look the same to it), and multiplied over a pink polo it
 * turned it maroon with a pale blob in the middle. Kept for the report, unused. What it did:
 *
 * A garment photo carries the light of the studio it was shot in, so laid flat over the camera picture it looks
 * like a sticker: no folds where the wearer's body bends the cloth, no shadow at the sides, as bright in a dim room
 * as in daylight. The wearer's own clothes, underneath, show all of that. So each camera frame gives a small
 * shading picture, which is multiplied over the drawn garment (OverlayView):
 *
 * - Folds and shadows: the picture's brightness, lightly blurred, against the same blurred widely
 *   ([BASE_RADIUS]). Where a place is darker than its surroundings - a fold, the side of the body turning away, the
 *   shadow under an arm - the garment is darkened as much (up to [FOLD_STRENGTH], never below [DARKEST]); where it
 *   is as bright or brighter, the garment is left as it is (a multiply can only darken).
 * - The room: a dim picture darkens the garment ([gain]), and a little of the room's colour ([TINT]) is taken on.
 *
 * The shading picture is small ([WIDTH] px across): a few milliseconds a frame, on the analysis thread, and the
 * small size blurs away the fine print of the wearer's own clothes, keeping their folds.
 *
 * ## Soft edges ([feather])
 *
 * A garment photo's cut-out edge is a hard line, sharper than anything in the camera picture. Feathering ramps the
 * edge's transparency over a few pixels, inward (nothing is added outside the garment's own outline).
 */
object GarmentShading {

    /** The shading picture's width, px; its height keeps the camera picture's shape. */
    private const val WIDTH = 96
    /** How wide "surroundings" are for a fold, px of the shading picture: about a twelfth of the picture. */
    private const val BASE_RADIUS = 7
    private const val DETAIL_RADIUS = 1
    /** How much of a place's darkness against its surroundings the garment takes on, and the darkest it may go. */
    private const val FOLD_STRENGTH = 0.75f
    private const val DARKEST = 0.62f
    /** A room this bright (mean luma, 0-255) or brighter leaves the garment's own brightness; a dimmer one darkens it. */
    private const val BRIGHT_ROOM = 120f
    private const val DIMMEST_GAIN = 0.72f
    /** How much of the room's colour cast the garment takes on. */
    private const val TINT = 0.2f

    /**
     * The room's light for one camera [frame] (upright, as the pose model saw it), with the wearer's pose
     * [landmarks] for the side the light comes from (0 without them).
     */
    fun light(frame: Bitmap, landmarks: List<NormalizedLandmark>?): ClothesLight {
        val w = WIDTH
        val h = max(1, (frame.height * WIDTH / frame.width.toFloat()).roundToInt())
        val small = Bitmap.createScaledBitmap(frame, w, h, true)
        val px = IntArray(w * h)
        small.getPixels(px, 0, w, 0, 0, w, h)
        if (small !== frame) small.recycle()
        var sr = 0.0
        var sg = 0.0
        var sb = 0.0
        for (c in px) {
            sr += (c shr 16) and 0xFF; sg += (c shr 8) and 0xFF; sb += c and 0xFF
        }
        val n = px.size.toDouble()
        val meanLuma = (0.299 * sr + 0.587 * sg + 0.114 * sb) / n
        val gain = (meanLuma / BRIGHT_ROOM).toFloat().coerceIn(DIMMEST_GAIN, 1f)
        val mean = max(1.0, (sr + sg + sb) / (3 * n))
        var tr = 1f + TINT * ((sr / n / mean).toFloat() - 1f)
        var tg = 1f + TINT * ((sg / n / mean).toFloat() - 1f)
        var tb = 1f + TINT * ((sb / n / mean).toFloat() - 1f)
        val top = max(tr, max(tg, tb))
        tr /= top; tg /= top; tb /= top

        // The side: the top's left and right halves, a quarter of the way in from each shoulder-hip line.
        var side = 0f
        if (landmarks != null && landmarks.size > 24 &&
            intArrayOf(11, 12, 23, 24).all { landmarks[it].visibility().orElse(0f) >= 0.5f }) {
            fun patch(a: Float): Float {
                // A point a of the way across, half way down from the shoulders to the hips.
                val sx = landmarks[11].x() + a * (landmarks[12].x() - landmarks[11].x())
                val hx = landmarks[23].x() + a * (landmarks[24].x() - landmarks[23].x())
                val sy = landmarks[11].y() + a * (landmarks[12].y() - landmarks[11].y())
                val hy = landmarks[23].y() + a * (landmarks[24].y() - landmarks[23].y())
                val cx = ((sx + hx) / 2f * w).roundToInt()
                val cy = ((sy + hy) / 2f * h).roundToInt()
                var sum = 0f
                var count = 0
                for (y in cy - 2..cy + 2) for (x in cx - 2..cx + 2) {
                    if (x !in 0 until w || y !in 0 until h) continue
                    val c = px[y * w + x]
                    sum += 0.299f * ((c shr 16) and 0xFF) + 0.587f * ((c shr 8) and 0xFF) + 0.114f * (c and 0xFF)
                    count++
                }
                return if (count > 0) sum / count else Float.NaN
            }
            val a = patch(0.25f)
            val b = patch(0.75f)
            val aLeft = landmarks[11].x() < landmarks[12].x()           // which is on the picture's left
            val left = if (aLeft) a else b
            val right = if (aLeft) b else a
            if (!left.isNaN() && !right.isNaN()) side = ((right - left) / max(8f, (left + right) / 2f) * 2.5f).coerceIn(-1f, 1f)
        }
        return ClothesLight(gain, tr, tg, tb, side)
    }

    /** The shading for one camera [frame] (upright, as the pose model saw it): opaque, to multiply over the clothes. */
    @Suppress("unused")
    fun build(frame: Bitmap): Bitmap {
        val w = WIDTH
        val h = max(1, (frame.height * WIDTH / frame.width.toFloat()).roundToInt())
        val small = Bitmap.createScaledBitmap(frame, w, h, true)
        val px = IntArray(w * h)
        small.getPixels(px, 0, w, 0, 0, w, h)
        if (small !== frame) small.recycle()

        val lum = FloatArray(w * h)
        var sr = 0.0
        var sg = 0.0
        var sb = 0.0
        for (i in px.indices) {
            val c = px[i]
            val r = (c shr 16) and 0xFF
            val g = (c shr 8) and 0xFF
            val b = c and 0xFF
            lum[i] = 0.299f * r + 0.587f * g + 0.114f * b
            sr += r; sg += g; sb += b
        }
        val n = px.size.toDouble()
        val meanLuma = (0.299 * sr + 0.587 * sg + 0.114 * sb) / n
        val gain = (meanLuma / BRIGHT_ROOM).toFloat().coerceIn(DIMMEST_GAIN, 1f)
        val mean = max(1.0, (sr + sg + sb) / (3 * n))
        var tr = 1f + TINT * ((sr / n / mean).toFloat() - 1f)
        var tg = 1f + TINT * ((sg / n / mean).toFloat() - 1f)
        var tb = 1f + TINT * ((sb / n / mean).toFloat() - 1f)
        val top = max(tr, max(tg, tb))
        tr /= top; tg /= top; tb /= top

        val base = blur(blur(lum, w, h, BASE_RADIUS), w, h, BASE_RADIUS)
        val detail = blur(lum, w, h, DETAIL_RADIUS)
        val out = IntArray(w * h)
        for (i in out.indices) {
            val ratio = min(1f, detail[i] / max(base[i], 4f))
            val shade = max(DARKEST, 1f - FOLD_STRENGTH * (1f - ratio)) * gain
            out[i] = Color.rgb((255 * shade * tr).toInt().coerceIn(0, 255), (255 * shade * tg).toInt().coerceIn(0, 255),
                (255 * shade * tb).toInt().coerceIn(0, 255))
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    /**
     * [src] with its outline's transparency ramped over about [radius] px, inward: a pixel keeps its own alpha or
     * less, never more. Returns a new picture (or [src] itself when it is mutable). Run off the UI thread, once.
     */
    fun feather(src: Bitmap, radius: Int): Bitmap {
        val bitmap = if (src.isMutable && src.config == Bitmap.Config.ARGB_8888) src else src.copy(Bitmap.Config.ARGB_8888, true)
        val w = bitmap.width
        val h = bitmap.height
        val px = IntArray(w * h)
        bitmap.getPixels(px, 0, w, 0, 0, w, h)
        val alpha = FloatArray(w * h) { (px[it] ushr 24).toFloat() }
        val soft = blur(alpha, w, h, radius)
        for (i in px.indices) {
            val a = px[i] ushr 24
            if (a == 0) continue
            // Half way into the blur is the old edge: from there the alpha rises to full over the radius.
            val ramp = ((soft[i] - 127.5f) * 2f).coerceIn(0f, 255f).toInt()
            if (ramp < a) px[i] = (ramp shl 24) or (px[i] and 0xFFFFFF)
        }
        bitmap.setPixels(px, 0, w, 0, 0, w, h)
        return bitmap
    }

    /** A box blur of [src] ([w] x [h]) with [r] px either side, across then down, the edges repeated. */
    private fun blur(src: FloatArray, w: Int, h: Int, r: Int): FloatArray {
        val tmp = FloatArray(src.size)
        val out = FloatArray(src.size)
        val span = 2f * r + 1f
        for (y in 0 until h) {
            val row = y * w
            var sum = 0f
            for (k in -r..r) sum += src[row + k.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[row + x] = sum / span
                sum += src[row + (x + r + 1).coerceAtMost(w - 1)] - src[row + (x - r).coerceAtLeast(0)]
            }
        }
        for (x in 0 until w) {
            var sum = 0f
            for (k in -r..r) sum += tmp[k.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                out[y * w + x] = sum / span
                sum += tmp[(y + r + 1).coerceAtMost(h - 1) * w + x] - tmp[(y - r).coerceAtLeast(0) * w + x]
            }
        }
        return out
    }
}
