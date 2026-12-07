package com.shahryar.virtualtryon

import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Live AI's smooth mode: the clothes the AI put on the wearer in one still moment, kept on their body at the camera's
 * full speed until the next AI picture replaces them (about a second later).
 *
 * [texture] is the AI picture with only its clothes left (the engine's human parser says which pixels: top, dress,
 * skirt, trousers, belt, scarf), feathered at the edge. [crop] is where that picture was cut from the camera view, and
 * [pose0] the wearer's pose at that moment, both in the view's pixels. Face, hands and arms are not in it: they stay
 * the live camera's own.
 *
 * Moving it with the body: a grid laid over the picture, each grid point tied to the bones near it at that moment -
 * the torso (both shoulders and both hips), each upper arm and forearm, thigh and shin - more strongly the nearer
 * ([weights]: a Gaussian of the distance, [ARM_SPREAD] / [LEG_SPREAD] / [TORSO_SPREAD] shoulder widths). Each frame
 * ([place]) every bone's move since that moment is found - the torso's as the affine map that best carries its four
 * joints to where they are now, each limb's as a turn, stretch and shift of its two joints - and every grid point
 * moves by its bones' moves, blended by its ties. A limb not seen now moves as the bone it hangs from.
 *
 * Small moves look right; a big turn is caught by the next AI picture, which is dressed anew.
 */
class LiveGarment(val texture: Bitmap, private val crop: RectF, private val pose0: FloatArray) {

    companion object {
        const val COLS = 16
        const val ROWS = 28
        const val BONES = 9
        const val ARM_SPREAD = 0.16f
        const val LEG_SPREAD = 0.22f
        const val TORSO_SPREAD = 0.28f
        /** A limb may look this much shorter or longer than it was (seen turned), no more. */
        const val MIN_STRETCH = 0.75f
        const val MAX_STRETCH = 1.33f
        private const val SEEN = 0.5f

        // The limbs: their two joints (Pose landmarks) and the bone each hangs from (0 = the torso).
        private val FROM = intArrayOf(-1, 11, 13, 12, 14, 23, 25, 24, 26)
        private val TO = intArrayOf(-1, 13, 15, 14, 16, 25, 27, 26, 28)
        private val PARENT = intArrayOf(-1, 0, 1, 0, 3, 0, 5, 0, 7)
        private val TORSO = intArrayOf(11, 12, 24, 23)        // round the torso, in order

        private fun seen(p: FloatArray, i: Int) = i * 3 + 2 < p.size && p[i * 3 + 2] >= SEEN
    }

    private val count = (COLS + 1) * (ROWS + 1)
    private val v0 = FloatArray(count * 2)
    private val weights = FloatArray(count * BONES)

    /** Where the grid's points are now ([place]), for Canvas.drawBitmapMesh. */
    val verts = FloatArray(count * 2)

    /** Whether it can be placed at all: its torso was seen. */
    val usable: Boolean = TORSO.all { seen(pose0, it) }

    // Each bone's move this frame: an affine map, a b c / d e f (x' = a x + b y + c).
    private val moves = Array(BONES) { FloatArray(6) }
    private val placed = BooleanArray(BONES)

    init {
        for (r in 0..ROWS) for (c in 0..COLS) {
            val k = r * (COLS + 1) + c
            v0[k * 2] = crop.left + crop.width() * c / COLS
            v0[k * 2 + 1] = crop.top + crop.height() * r / ROWS
        }
        if (usable) tie()
    }

    private fun x(p: FloatArray, i: Int) = p[i * 3]
    private fun y(p: FloatArray, i: Int) = p[i * 3 + 1]

    /** Each grid point's ties to the bones, from the pose at the AI picture's moment. */
    private fun tie() {
        val shoulders = max(1f, hypot(x(pose0, 11) - x(pose0, 12), y(pose0, 11) - y(pose0, 12)))
        for (k in 0 until count) {
            val px = v0[k * 2]
            val py = v0[k * 2 + 1]
            var sum = 0f
            for (b in 0 until BONES) {
                val w = if (b == 0) {
                    val d = if (insideTorso(px, py)) 0f else torsoDistance(px, py)
                    gauss(d, TORSO_SPREAD * shoulders)
                } else if (seen(pose0, FROM[b]) && seen(pose0, TO[b])) {
                    val d = segmentDistance(px, py, x(pose0, FROM[b]), y(pose0, FROM[b]), x(pose0, TO[b]), y(pose0, TO[b]))
                    gauss(d, (if (b <= 4) ARM_SPREAD else LEG_SPREAD) * shoulders)
                } else 0f
                weights[k * BONES + b] = w
                sum += w
            }
            if (sum < 1e-4f) {
                for (b in 0 until BONES) weights[k * BONES + b] = 0f
                weights[k * BONES] = 1f
            } else {
                for (b in 0 until BONES) weights[k * BONES + b] /= sum
            }
        }
    }

    private fun gauss(d: Float, spread: Float): Float {
        val t = d / spread
        return exp(-t * t)
    }

    private fun insideTorso(px: Float, py: Float): Boolean {
        var inside = false
        var j = TORSO.size - 1
        for (i in TORSO.indices) {
            val xi = x(pose0, TORSO[i]); val yi = y(pose0, TORSO[i])
            val xj = x(pose0, TORSO[j]); val yj = y(pose0, TORSO[j])
            if ((yi > py) != (yj > py) && px < (xj - xi) * (py - yi) / (yj - yi) + xi) inside = !inside
            j = i
        }
        return inside
    }

    private fun torsoDistance(px: Float, py: Float): Float {
        var best = Float.MAX_VALUE
        for (i in TORSO.indices) {
            val a = TORSO[i]
            val b = TORSO[(i + 1) % TORSO.size]
            best = min(best, segmentDistance(px, py, x(pose0, a), y(pose0, a), x(pose0, b), y(pose0, b)))
        }
        return best
    }

    private fun segmentDistance(px: Float, py: Float, ax: Float, ay: Float, bx: Float, by: Float): Float {
        val dx = bx - ax
        val dy = by - ay
        val len2 = dx * dx + dy * dy
        val t = if (len2 < 1e-6f) 0f else (((px - ax) * dx + (py - ay) * dy) / len2).coerceIn(0f, 1f)
        return hypot(px - (ax + t * dx), py - (ay + t * dy))
    }

    /**
     * Moves the grid onto the pose [p1] (view px: x, y, visibility per point) into [verts]. False when the torso is
     * not seen now: then it is not drawn.
     */
    fun place(p1: FloatArray): Boolean {
        if (!usable || !TORSO.all { seen(p1, it) }) return false
        torsoMove(p1, moves[0])
        placed[0] = true
        for (b in 1 until BONES) {
            placed[b] = seen(pose0, FROM[b]) && seen(pose0, TO[b]) && seen(p1, FROM[b]) && seen(p1, TO[b]) &&
                limbMove(p1, FROM[b], TO[b], moves[b])
            if (!placed[b]) System.arraycopy(moves[PARENT[b]], 0, moves[b], 0, 6)   // parents come first
        }
        for (k in 0 until count) {
            val px = v0[k * 2]
            val py = v0[k * 2 + 1]
            var nx = 0f
            var ny = 0f
            for (b in 0 until BONES) {
                val w = weights[k * BONES + b]
                if (w == 0f) continue
                val m = moves[b]
                nx += w * (m[0] * px + m[1] * py + m[2])
                ny += w * (m[3] * px + m[4] * py + m[5])
            }
            verts[k * 2] = nx
            verts[k * 2 + 1] = ny
        }
        return true
    }

    /** The affine map carrying the torso's four joints at the picture's moment best (least squares) to [p1]'s. */
    private fun torsoMove(p1: FloatArray, out: FloatArray) {
        // Normal equations: M = sum [x y 1]^T [x y 1], then M a = sum [x y 1]^T x' (and the same for y').
        val m = DoubleArray(9)
        val bx = DoubleArray(3)
        val by = DoubleArray(3)
        for (i in TORSO) {
            val v = doubleArrayOf(x(pose0, i).toDouble(), y(pose0, i).toDouble(), 1.0)
            for (r in 0..2) {
                for (c in 0..2) m[r * 3 + c] += v[r] * v[c]
                bx[r] += v[r] * x(p1, i)
                by[r] += v[r] * y(p1, i)
            }
        }
        val ax = solve3(m, bx)
        val ay = solve3(m, by)
        if (ax == null || ay == null) {
            // Degenerate (the four points in a line): just the shift of their middle.
            var dx = 0f
            var dy = 0f
            for (i in TORSO) {
                dx += (x(p1, i) - x(pose0, i)) / 4f
                dy += (y(p1, i) - y(pose0, i)) / 4f
            }
            out[0] = 1f; out[1] = 0f; out[2] = dx; out[3] = 0f; out[4] = 1f; out[5] = dy
            return
        }
        out[0] = ax[0].toFloat(); out[1] = ax[1].toFloat(); out[2] = ax[2].toFloat()
        out[3] = ay[0].toFloat(); out[4] = ay[1].toFloat(); out[5] = ay[2].toFloat()
    }

    /** A limb's move: its joint [a] carried to where it is now, turned and stretched (within limits) along it. */
    private fun limbMove(p1: FloatArray, a: Int, b: Int, out: FloatArray): Boolean {
        val ax0 = x(pose0, a); val ay0 = y(pose0, a)
        val dx0 = x(pose0, b) - ax0; val dy0 = y(pose0, b) - ay0
        val ax1 = x(p1, a); val ay1 = y(p1, a)
        val dx1 = x(p1, b) - ax1; val dy1 = y(p1, b) - ay1
        val l0 = hypot(dx0, dy0)
        val l1 = hypot(dx1, dy1)
        if (l0 < 1f || l1 < 1f) return false
        val s = (l1 / l0).coerceIn(MIN_STRETCH, MAX_STRETCH)
        val turn = atan2(dy1, dx1) - atan2(dy0, dx0)
        val c = cos(turn) * s
        val sn = sin(turn) * s
        // x' = ax1 + c (x - ax0) - sn (y - ay0);  y' = ay1 + sn (x - ax0) + c (y - ay0)
        out[0] = c; out[1] = -sn; out[2] = ax1 - c * ax0 + sn * ay0
        out[3] = sn; out[4] = c; out[5] = ay1 - sn * ax0 - c * ay0
        return true
    }

    /** Solves the 3 x 3 system [m] x = [b] (Cramer's rule); null if it has no single answer. */
    private fun solve3(m: DoubleArray, b: DoubleArray): DoubleArray? {
        fun det(a: DoubleArray) = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
            a[2] * (a[3] * a[7] - a[4] * a[6])
        val d = det(m)
        if (kotlin.math.abs(d) < 1e-6) return null
        return DoubleArray(3) { col ->
            val t = m.copyOf()
            for (r in 0..2) t[r * 3 + col] = b[r]
            det(t) / d
        }
    }
}
