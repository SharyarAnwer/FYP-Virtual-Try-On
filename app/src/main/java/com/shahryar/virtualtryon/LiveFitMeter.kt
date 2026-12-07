package com.shahryar.virtualtryon

import android.os.SystemClock
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.shahryar.virtualtryon.phototryon.BodyMeasure
import kotlin.math.hypot

/**
 * Measures the wearer live, for the fit check in Live try-on: shoulders, chest, waist and hips in
 * centimetres, from the pose model's points and [BodyWidthMeter]'s widths of the torso.
 *
 * ## Scale
 *
 * The camera picture has no scale of its own, so it is set by the wearer's height (typed in the profile, or
 * as Photo try-on measured it): with the whole body in view, eyes to heels is [EYE_HEIGHT] of a standing
 * adult's height, which gives centimetres per pixel at the wearer's distance.
 *
 * ## Girths
 *
 * The camera sees the body's width only; the distance round is taken as round an ellipse that wide and a
 * usual share of that deep, as Photo try-on does without a side photo ([BodyMeasure]). So live figures are
 * approximate, and the fit check treats them so.
 *
 * ## Steady
 *
 * Each figure is the middle one (the median) of the last [WINDOW] frames, and is given only once there are
 * [MIN_SAMPLES] of them agreeing to within [STEADY_SPREAD]: a warning should not flicker while the wearer
 * walks into place. With the body out of view for [LOST_MS], it starts again: someone else may step in.
 *
 * [measure] runs on the analysis thread; [body] may be read from any.
 */
class LiveFitMeter {

    companion object {
        /** Eye height over standing height, an adult's usual figure. */
        const val EYE_HEIGHT = 0.936f
        const val WINDOW = 40
        const val MIN_SAMPLES = 15
        /** How far apart the middle half of the samples may be, as a share of their median. */
        const val STEADY_SPREAD = 0.06f
        const val LOST_MS = 1500L
        private const val MIN_VISIBILITY = 0.5f

        private const val LEFT_EYE = 2
        private const val RIGHT_EYE = 5
        private const val LEFT_SHOULDER = 11
        private const val RIGHT_SHOULDER = 12
        private const val LEFT_HEEL = 29
        private const val RIGHT_HEEL = 30

        // BodyWidthMeter's measuring lines nearest Photo try-on's chest, waist and hip levels.
        private const val CHEST_LINE = 0                  // 0.3 of the way from shoulders to hips
        private const val WAIST_LINE = 4                  // 0.7
        private val HIP_LINES = intArrayOf(7, 8)          // 1.0 and 1.1
    }

    /** The last [WINDOW] values of one figure. */
    private class Series {
        private val values = FloatArray(WINDOW)
        private var count = 0
        private var next = 0

        fun add(v: Float) {
            values[next] = v
            next = (next + 1) % WINDOW
            if (count < WINDOW) count++
        }

        fun clear() {
            count = 0
            next = 0
        }

        /** The median, once there are enough values close enough together; else null. */
        fun steady(): Float? {
            if (count < MIN_SAMPLES) return null
            val sorted = values.copyOf(count).also { it.sort() }
            val median = sorted[count / 2]
            val spread = sorted[count * 3 / 4] - sorted[count / 4]
            return if (median > 0f && spread / median <= STEADY_SPREAD) median else null
        }
    }

    private val shoulder = Series()
    private val chest = Series()
    private val waist = Series()
    private val hip = Series()
    private var lastSeenMs = 0L

    /** The wearer as last measured steadily, or null: not yet, or not in view. */
    @Volatile var body: FitBody? = null
        private set

    /** Whether the whole body was in view in the last frame, for the guidance. */
    @Volatile var inView = false
        private set

    fun reset() {
        for (s in arrayOf(shoulder, chest, waist, hip)) s.clear()
        body = null
        inView = false
    }

    /**
     * Takes one frame: the pose [landmarks], [BodyWidthMeter]'s [widths] snapshot (or null), the picture's
     * size, and the wearer's [heightCm] (null when not known: nothing can be measured).
     */
    fun measure(landmarks: List<NormalizedLandmark>?, widths: FloatArray?, frameWidth: Int, frameHeight: Int,
                heightCm: Float?) {
        val now = SystemClock.uptimeMillis()
        val seen = heightCm != null && landmarks != null && landmarks.size > RIGHT_HEEL &&
            intArrayOf(LEFT_EYE, RIGHT_EYE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HEEL, RIGHT_HEEL)
                .all { landmarks[it].visibility().orElse(0f) >= MIN_VISIBILITY }
        inView = seen
        if (!seen) {
            if (now - lastSeenMs > LOST_MS) reset()
            return
        }
        lastSeenMs = now
        val lm = landmarks!!
        fun x(i: Int) = lm[i].x() * frameWidth
        fun y(i: Int) = lm[i].y() * frameHeight
        val eyeToHeel = hypot((x(LEFT_EYE) + x(RIGHT_EYE)) / 2f - (x(LEFT_HEEL) + x(RIGHT_HEEL)) / 2f,
            (y(LEFT_EYE) + y(RIGHT_EYE)) / 2f - (y(LEFT_HEEL) + y(RIGHT_HEEL)) / 2f)
        if (eyeToHeel < 50f) return
        val cmPerPx = heightCm!! / (eyeToHeel / EYE_HEIGHT)

        shoulder.add(hypot(x(LEFT_SHOULDER) - x(RIGHT_SHOULDER), y(LEFT_SHOULDER) - y(RIGHT_SHOULDER)) *
            BodyMeasure.SHOULDER_EDGE * cmPerPx)
        if (widths != null) {
            fun across(line: Int): Float? {
                val b = line * BodyWidthMeter.STRIDE
                if (b + 6 >= widths.size) return null
                val q = widths[b + 6].toInt()
                val left = q / 3
                val right = q % 3
                if (left == BodyWidthMeter.NONE || right == BodyWidthMeter.NONE) return null
                if (left != BodyWidthMeter.MEASURED && right != BodyWidthMeter.MEASURED) return null
                val w = hypot((widths[b + 4] - widths[b + 2]) * frameWidth, (widths[b + 5] - widths[b + 3]) * frameHeight)
                return if (w > 0f) w * cmPerPx else null
            }
            across(CHEST_LINE)?.let { chest.add(BodyMeasure.around(it, it * BodyMeasure.CHEST_DEPTH)) }
            across(WAIST_LINE)?.let { waist.add(BodyMeasure.around(it, it * BodyMeasure.WAIST_DEPTH)) }
            val hips = HIP_LINES.toList().mapNotNull { across(it) }
            if (hips.isNotEmpty()) {
                val w = hips.average().toFloat()
                hip.add(BodyMeasure.around(w, w * BodyMeasure.HIP_DEPTH))
            }
        }
        val c = chest.steady()
        val wa = waist.steady()
        val h = hip.steady()
        body = if (c == null && wa == null && h == null) null
            else FitBody(heightCm, shoulder.steady(), c, wa, h, rough = true, source = FitBody.Source.LIVE)
    }
}
