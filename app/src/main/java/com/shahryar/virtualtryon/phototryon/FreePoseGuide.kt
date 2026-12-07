package com.shahryar.virtualtryon.phototryon

import kotlin.math.hypot

/**
 * One frame's verdict in free-pose mode. [verdict] is the rule broken, or null. [count] is 3, 2 or 1 during
 * the countdown; [capture] is true on exactly one frame: take the photo now.
 */
class FreeGuidance(
    val verdict: PoseVerdict?,
    val level: Level,
    val count: Int,
    val capture: Boolean,
)

/**
 * Free-pose capture (Photo Try-On), one photo at a time: the wearer poses as they like, and the photo is
 * taken by itself once the pose keeps [PoseRules] and is held still. Then guiding stops: the wearer comes
 * back to the phone to look at it - keep it, retake it or delete it - and asks for the next one, up to
 * [MAX_PHOTOS] (GuidedCaptureActivity keeps the photos).
 *
 * - A rule broken: red, and what to fix.
 * - All rules kept: amber, "hold still in this pose for three seconds", held for [HOLD_MS] - long enough
 *   for that sentence - then green and a three-second countdown. Moving or breaking a rule cancels it.
 *
 * Not thread-safe: call from one thread.
 */
class FreePoseGuide {

    companion object {
        const val MAX_PHOTOS = 5

        /** Amber lasts this long before the countdown: the time to say "hold still in this pose for three seconds". */
        const val HOLD_MS = 2600L
        const val COUNT_MS = 1000L
        const val COUNTS = 3

        /** Moving further than this share of the body's height counts as moving. */
        const val STILL_MOVE = 0.025f

        private val TRACKED = intArrayOf(CaptureGuide.NOSE, CaptureGuide.LEFT_SHOULDER, CaptureGuide.RIGHT_SHOULDER,
            CaptureGuide.LEFT_WRIST, CaptureGuide.RIGHT_WRIST, CaptureGuide.LEFT_HIP, CaptureGuide.RIGHT_HIP,
            CaptureGuide.LEFT_ANKLE, CaptureGuide.RIGHT_ANKLE, 13, 14, 25, 26)
    }

    private val anchor = FloatArray(TRACKED.size * 2)
    private var anchoredAtMs = -1L
    private var countStartMs = -1L
    private var awaitingPhoto = false

    /** Ready for a new photo (the first, the next, or one retaken). */
    fun restart() {
        anchoredAtMs = -1L
        countStartMs = -1L
        awaitingPhoto = false
    }

    /** The photo asked for by [FreeGuidance.capture] has been saved. */
    fun onCaptured() = restart()

    /** The photo could not be taken: guide for it again. */
    fun onCaptureFailed() = restart()

    fun update(image: FloatArray?, world: FloatArray?, people: Int, aspect: Float, objects: List<Spotted>, tooDark: Boolean, timeMs: Long): FreeGuidance {
        if (awaitingPhoto) return FreeGuidance(null, Level.READY, 0, false)
        val verdict = PoseRules.check(image, world, people, aspect, objects, tooDark)
        if (verdict != null || image == null) {
            anchoredAtMs = -1L
            countStartMs = -1L
            return FreeGuidance(verdict, Level.ADJUST, 0, false)
        }

        val body = relative(image, aspect)
        val counting = countStartMs >= 0
        if (anchoredAtMs < 0 || maxMove(body, anchor) > STILL_MOVE * (if (counting) 1.6f else 1f)) {
            body.copyInto(anchor)
            anchoredAtMs = timeMs
            countStartMs = -1L
            return FreeGuidance(null, Level.NEARLY, 0, false)
        }
        if (!counting) {
            if (timeMs - anchoredAtMs < HOLD_MS) return FreeGuidance(null, Level.NEARLY, 0, false)
            countStartMs = timeMs
        }
        val elapsed = timeMs - countStartMs
        if (elapsed >= COUNT_MS * COUNTS) {
            awaitingPhoto = true
            return FreeGuidance(null, Level.READY, 0, true)
        }
        return FreeGuidance(null, Level.READY, COUNTS - (elapsed / COUNT_MS).toInt(), false)
    }

    /** The tracked points about the hips' middle, scaled by the body's height: stepping aside is not moving. */
    private fun relative(image: FloatArray, aspect: Float): FloatArray {
        val cx = (image[CaptureGuide.LEFT_HIP * 3] + image[CaptureGuide.RIGHT_HIP * 3]) / 2 * aspect
        val cy = (image[CaptureGuide.LEFT_HIP * 3 + 1] + image[CaptureGuide.RIGHT_HIP * 3 + 1]) / 2
        val top = image[CaptureGuide.NOSE * 3 + 1]
        val bottom = maxOf(image[CaptureGuide.LEFT_ANKLE * 3 + 1], image[CaptureGuide.RIGHT_ANKLE * 3 + 1])
        val height = (bottom - top).coerceAtLeast(0.05f)
        val out = FloatArray(TRACKED.size * 2)
        for ((k, p) in TRACKED.withIndex()) {
            out[k * 2] = (image[p * 3] * aspect - cx) / height
            out[k * 2 + 1] = (image[p * 3 + 1] - cy) / height
        }
        return out
    }

    private fun maxMove(a: FloatArray, b: FloatArray): Float {
        var most = 0f
        for (k in TRACKED.indices) most = maxOf(most, hypot(a[k * 2] - b[k * 2], a[k * 2 + 1] - b[k * 2 + 1]))
        return most
    }
}
