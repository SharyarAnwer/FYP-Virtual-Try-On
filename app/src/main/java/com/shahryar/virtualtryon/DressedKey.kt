package com.shahryar.virtualtryon

import android.graphics.Bitmap
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Live try-on's Real look: one camera frame the engine dressed, cut into the parts that move with the body - the
 * shirt's body, each upper sleeve and forearm, the trousers' seat, each thigh and shin - with where each joint was
 * in it. The live picture moves each part with its own joints (OverlayView), as the catalogue clothes are moved.
 *
 * Which part a clothes pixel belongs to is the nearest bone at the moment of the photo: inside the shoulders-to-hips
 * outline it is the shirt's body; outside, whichever of the body and the arm bones is closest (the body slightly
 * favoured, so the shirt's sides stay with it). Each part's edge is grown by a few pixels in its own colours,
 * fading out, so small gaps at the joints do not show the wearer's own clothes as a hard line.
 */
class DressedKey(
    /** Where each joint was in the dressed picture's pixels, x then y, by MediaPipe landmark index; NaN if unseen. */
    val joints: FloatArray,
    /** In drawing order: the trousers' parts, then the shirt's body, then its sleeves. */
    val parts: List<Part>,
    /** The wearer had their back to the phone: the garments' back pictures were used. */
    val back: Boolean
) {
    /** One part's picture, cut to its own box, which sits at [left], [top] in the dressed picture. */
    class Part(val bone: Bone, val bitmap: Bitmap, val left: Float, val top: Float)

    /** The bones the parts follow; each one's parent comes before it (a part whose joints are unseen follows it). */
    enum class Bone(val kind: Kind, val from: Int, val to: Int, val parent: Int, val isTop: Boolean) {
        TORSO(Kind.TORSO, 11, 12, -1, true),
        PELVIS(Kind.PELVIS, 23, 24, 0, false),
        LEFT_THIGH(Kind.SEGMENT, 23, 25, 1, false),
        LEFT_SHIN(Kind.SEGMENT, 25, 27, 2, false),
        RIGHT_THIGH(Kind.SEGMENT, 24, 26, 1, false),
        RIGHT_SHIN(Kind.SEGMENT, 26, 28, 4, false),
        LEFT_UPPER_ARM(Kind.SEGMENT, 11, 13, 0, true),
        LEFT_FOREARM(Kind.SEGMENT, 13, 15, 6, true),
        RIGHT_UPPER_ARM(Kind.SEGMENT, 12, 14, 0, true),
        RIGHT_FOREARM(Kind.SEGMENT, 14, 16, 8, true);

        /** TORSO: both shoulders and the hips' middle. PELVIS: both hips and the knees' middle. SEGMENT: two joints. */
        enum class Kind { TORSO, PELVIS, SEGMENT }
    }

    fun joint(index: Int): Pair<Float, Float>? {
        val x = joints[index * 2]
        val y = joints[index * 2 + 1]
        return if (x.isNaN() || y.isNaN()) null else x to y
    }

    companion object {
        const val JOINTS = 33

        /** The clothes picture's values: 128 the top, 255 the bottom (far apart, so no rounding mixes them). */
        private const val TOP_FROM = 64
        private const val BOTTOM_FROM = 192

        /** How far each part's edge is grown, and how see-through each ring is (the outermost the most). */
        private val RING_ALPHA = intArrayOf(235, 170, 95)

        /** The body's distance counts for this much against the arms': its sides stay with it. */
        private const val TORSO_BIAS = 0.7f

        private val DRAW_ORDER = listOf(Bone.PELVIS, Bone.LEFT_THIGH, Bone.LEFT_SHIN, Bone.RIGHT_THIGH, Bone.RIGHT_SHIN,
            Bone.TORSO, Bone.LEFT_UPPER_ARM, Bone.LEFT_FOREARM, Bone.RIGHT_UPPER_ARM, Bone.RIGHT_FOREARM)

        /**
         * Cuts [dressed] into parts by [clothes] (the engine's map of where the new clothes are, any size) and the
         * [joints] at the moment of the photo. Null when no clothes were found, or the shoulders and hips are unseen.
         * Slow (a few hundred ms): off the UI thread.
         */
        fun build(dressed: Bitmap, clothes: Bitmap, joints: FloatArray, back: Boolean): DressedKey? {
            val w = dressed.width
            val h = dressed.height
            fun has(i: Int) = !joints[i * 2].isNaN() && !joints[i * 2 + 1].isNaN()
            if (!has(11) || !has(12) || !has(23) || !has(24)) return null
            val map = if (clothes.width == w && clothes.height == h) clothes else Bitmap.createScaledBitmap(clothes, w, h, false)
            val colours = IntArray(w * h).also { dressed.getPixels(it, 0, w, 0, 0, w, h) }
            val labels = IntArray(w * h).also { map.getPixels(it, 0, w, 0, 0, w, h) }

            fun jx(i: Int) = joints[i * 2]
            fun jy(i: Int) = joints[i * 2 + 1]
            val quad = floatArrayOf(jx(11), jy(11), jx(12), jy(12), jx(24), jy(24), jx(23), jy(23))
            val bones = Bone.values()
            val usable = BooleanArray(bones.size) { b ->
                val bone = bones[b]
                bone.kind != Bone.Kind.SEGMENT || (has(bone.from) && has(bone.to))
            }

            // Which bone each clothes pixel belongs to; -1 for none.
            val owner = IntArray(w * h) { -1 }
            val count = IntArray(bones.size)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val i = y * w + x
                    val v = (labels[i] shr 16) and 0xFF
                    if (v < TOP_FROM) continue
                    val isTop = v < BOTTOM_FROM
                    val px = x + 0.5f
                    val py = y + 0.5f
                    var best = -1
                    var bestD = Float.MAX_VALUE
                    if (isTop) {
                        if (inside(quad, px, py)) {
                            best = Bone.TORSO.ordinal
                            bestD = 0f
                        } else {
                            bestD = quadDistance(quad, px, py) * TORSO_BIAS
                            best = Bone.TORSO.ordinal
                        }
                    }
                    if (best != Bone.TORSO.ordinal || bestD > 0f) {
                        for (b in bones.indices) {
                            val bone = bones[b]
                            if (bone.isTop != isTop || !usable[b] || bone.kind == Bone.Kind.TORSO) continue
                            val d = segmentDistance(px, py, jx(bone.from), jy(bone.from), jx(bone.to), jy(bone.to))
                            if (d < bestD) {
                                bestD = d
                                best = b
                            }
                        }
                    }
                    if (best < 0) best = if (isTop) Bone.TORSO.ordinal else Bone.PELVIS.ordinal
                    owner[i] = best
                    count[best]++
                }
            }

            val parts = ArrayList<Part>()
            for (bone in DRAW_ORDER) {
                if (count[bone.ordinal] < 40) continue
                cut(bone, owner, colours, w, h)?.let { parts += it }
            }
            if (parts.isEmpty()) return null
            return DressedKey(joints.copyOf(), parts, back)
        }

        /** One bone's pixels, cut to their box, with the edge grown in rings of their own colours. */
        private fun cut(bone: Bone, owner: IntArray, colours: IntArray, w: Int, h: Int): Part? {
            val id = bone.ordinal
            var x0 = w
            var y0 = h
            var x1 = -1
            var y1 = -1
            for (y in 0 until h) for (x in 0 until w) {
                if (owner[y * w + x] == id) {
                    if (x < x0) x0 = x
                    if (x > x1) x1 = x
                    if (y < y0) y0 = y
                    if (y > y1) y1 = y
                }
            }
            if (x1 < 0) return null
            val r = RING_ALPHA.size
            val left = max(0, x0 - r)
            val top = max(0, y0 - r)
            val bw = min(w - 1, x1 + r) - left + 1
            val bh = min(h - 1, y1 + r) - top + 1
            val out = IntArray(bw * bh)
            val filled = BooleanArray(bw * bh)
            for (y in 0 until bh) for (x in 0 until bw) {
                val i = (top + y) * w + left + x
                if (owner[i] == id) {
                    out[y * bw + x] = colours[i] or (0xFF shl 24)
                    filled[y * bw + x] = true
                }
            }
            // The rings: each empty pixel touching the part takes the mean colour of the part pixels around it.
            val grown = ArrayList<Int>()
            for (ring in 0 until r) {
                grown.clear()
                for (y in 0 until bh) for (x in 0 until bw) {
                    val i = y * bw + x
                    if (filled[i]) continue
                    var n = 0
                    var rs = 0
                    var gs = 0
                    var bs = 0
                    for (dy in -1..1) for (dx in -1..1) {
                        val nx = x + dx
                        val ny = y + dy
                        if (nx < 0 || ny < 0 || nx >= bw || ny >= bh) continue
                        val j = ny * bw + nx
                        if (!filled[j]) continue
                        val c = out[j]
                        rs += (c shr 16) and 0xFF
                        gs += (c shr 8) and 0xFF
                        bs += c and 0xFF
                        n++
                    }
                    if (n == 0) continue
                    out[i] = (RING_ALPHA[ring] shl 24) or ((rs / n) shl 16) or ((gs / n) shl 8) or (bs / n)
                    grown += i
                }
                for (i in grown) filled[i] = true
            }
            val bitmap = Bitmap.createBitmap(out, bw, bh, Bitmap.Config.ARGB_8888)
            return Part(bone, bitmap, left.toFloat(), top.toFloat())
        }

        /** Whether ([x], [y]) is inside the four-cornered outline [q] (x, y pairs). */
        private fun inside(q: FloatArray, x: Float, y: Float): Boolean {
            var inside = false
            var j = 3
            for (i in 0 until 4) {
                val xi = q[i * 2]
                val yi = q[i * 2 + 1]
                val xj = q[j * 2]
                val yj = q[j * 2 + 1]
                if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside
                j = i
            }
            return inside
        }

        private fun quadDistance(q: FloatArray, x: Float, y: Float): Float {
            var d = Float.MAX_VALUE
            for (i in 0 until 4) {
                val j = (i + 1) % 4
                d = min(d, segmentDistance(x, y, q[i * 2], q[i * 2 + 1], q[j * 2], q[j * 2 + 1]))
            }
            return d
        }

        private fun segmentDistance(px: Float, py: Float, ax: Float, ay: Float, bx: Float, by: Float): Float {
            val vx = bx - ax
            val vy = by - ay
            val len2 = vx * vx + vy * vy
            val t = if (len2 < 1e-6f) 0f else (((px - ax) * vx + (py - ay) * vy) / len2).coerceIn(0f, 1f)
            return hypot(px - (ax + t * vx), py - (ay + t * vy))
        }
    }
}
