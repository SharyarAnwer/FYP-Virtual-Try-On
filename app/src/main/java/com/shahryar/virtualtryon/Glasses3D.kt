package com.shahryar.virtualtryon

import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * A pair of glasses as a 3D shape, worn on the face Face Mesh finds and drawn with the view's own
 * Canvas (M5).
 *
 * The shape is a [GlassesShape]: a real 3D model read from a file, or the plain black pair built
 * in code if it cannot be read. Each frame the head's position and turn come from four Face Mesh
 * points: the outer eye corners give the left-right axis and the scale, forehead to chin the
 * up-down axis, and the two together which way the face points. The glasses are turned and
 * scaled into that frame and drawn as triangles, farthest first, so nearer parts cover farther
 * ones. Each corner is shaded as the model's material describes it: a matt part by how squarely
 * it faces the camera, its own colour where it faces it; a metal part by what it reflects, a
 * plain room bright above and dark below; a polished one with a highlight from a light above
 * and to the left. The colour is blended across each triangle, so a curved model looks smooth.
 * Seen straight on, the camera is far enough away that perspective is left out: depth decides
 * only what is drawn over what.
 *
 * Parts behind the head are hidden, as on a person. The rims and bridge are always in front of
 * the face. The arms run back along the sides of the head and are hidden behind it, taken as an
 * ellipsoid behind the eyes: a point with that ellipsoid between it and the camera is not drawn.
 * The ellipsoid alone was not enough: pointed at the front where a face is broad and flat, it let
 * the far arm show through the far lens of a slightly turned head. So the far arm, and the ends
 * curling behind both ears, are also hidden wherever they fall inside the outline of the face
 * Face Mesh finds. The near arm is not: on a turned head it lies over the temple turned to the
 * camera, inside that outline but in plain view.
 *
 * No 3D engine is involved: drawing the triangles back to front with Canvas.drawVertices keeps
 * the glasses in the same view, and the same order, as the garments.
 *
 * Blending into the camera picture, so they look worn rather than stuck on (the "filter" look):
 * - Smooth edges: drawVertices does not smooth its edges, so the glasses are drawn twice as big on
 *   their own small picture and shrunk onto the view, every pixel the mean of four.
 * - A shadow: the glasses' outline, drawn small and enlarged (which blurs it), falls a few mm below
 *   and away from the light onto the face, and only the face - the nose and cheeks under the rims.
 *   The lenses cast a lighter one.
 * - Glass: a soft diagonal band of light across the lenses, as a window reflects in them.
 * - The room's light ([draw]'s light, from the camera picture): darker in a dim room or against a
 *   bright window, a little of the room's colour, the highlights on the side the face is lit from.
 * - Grain: a camera picture is grainy, more so in a dim room; a little moving grain on the glasses
 *   keeps them from looking cleaner than the face they sit on.
 *
 * With the 3D engine ([GlassesScene], Filament) the glasses themselves are drawn there, with real metal,
 * plastic and glass materials; this class still places them on the face, decides which parts are hidden
 * (see [shown] and [pose]), follows the room's light, and draws the shadow and the lenses' sheen on the
 * Canvas, under the engine's picture ([draw] with onCanvas false).
 */
class Glasses3D(val shape: GlassesShape) {

    companion object {
        // Face Mesh points.
        private const val RIGHT_EYE_OUTER = 33
        private const val LEFT_EYE_OUTER = 263
        private const val FOREHEAD = 10
        private const val CHIN = 152

        /** Distance between an adult's outer eye corners, mm: sets the glasses' scale. */
        const val EYE_CORNERS_MM = 92f

        /** How far in front of the outer eye corners the front of the lenses sits, mm. */
        const val LENS_FORWARD_MM = 16f

        /**
         * The head ellipsoid: its centre behind and below the eye corners, and its half-axes, mm.
         * Narrower than the arms are apart, so an arm lies just outside it: visible on the side
         * turned to the camera, hidden on the far side.
         */
        const val HEAD_BACK_MM = 82f
        const val HEAD_DOWN_MM = 18f
        const val HEAD_HALF_WIDTH_MM = 62f
        const val HEAD_HALF_HEIGHT_MM = 110f
        const val HEAD_HALF_DEPTH_MM = 96f

        /** Exponential smoothing of the four face points per frame: lower is steadier but lags. */
        const val SMOOTHING = 0.5f

        /**
         * How far the head must be turned - the sine of about 3 degrees - before the arm on the
         * side turned to the camera counts as the near arm and stops hiding inside the face's
         * outline. Facing the camera both arms hide there, so jitter in a straight-on face cannot
         * flick an arm in and out.
         */
        const val NEAR_TURN = 0.05f

        // Matt surfaces are lit from the camera: edge-on AMBIENT, facing it AMBIENT + DIFFUSE = 1,
        // its own colour exactly.
        private const val AMBIENT = 0.45f
        private const val DIFFUSE = 0.55f

        // Metal shows what it reflects: a plain room around the head, bright above, dimmer at eye
        // level, dark below.
        private const val SKY = 1f
        private const val HORIZON = 0.7f
        private const val FLOOR = 0.2f

        // One light, up and to the left in front of the face, as unit vector towards it (view
        // axes: x right, y down, z away from the camera). Its highlight is HIGHLIGHT strong on
        // polished metal, NON_METAL_SHINE of that on plastic and glass, none on matt surfaces;
        // its sharpness runs from HIGHLIGHT_ROUGH to HIGHLIGHT_SMOOTH with polish.
        private const val LIGHT_X = -0.398f
        private const val LIGHT_Y = -0.6965f
        private const val LIGHT_Z = -0.597f
        private const val HIGHLIGHT = 0.6f
        private const val NON_METAL_SHINE = 0.04f
        private const val HIGHLIGHT_ROUGH = 4f
        private const val HIGHLIGHT_SMOOTH = 24f

        // Blending in (see the class comment).
        /** How much bigger the glasses are drawn before being shrunk onto the view; less for a face very near. */
        private const val SUPERSAMPLE = 2f
        private const val LAYER_MAX_PX = 1500f
        /** The shadow is drawn this much smaller, then enlarged: the enlarging is its blur. */
        private const val SHADOW_SCALE = 1f / 6f
        private const val SHADOW_ALPHA = 0.34f
        /** Where the shadow falls: below the frame, and away from the light, mm. */
        private const val SHADOW_DROP_MM = 5.5f
        private const val SHADOW_SIDE_MM = 3.5f
        /** The lenses' band of light at its brightest, and the light on the rest of the lens. */
        private const val SHEEN = 0.20f
        private const val SHEEN_BASE = 0.05f
        /** Grain on the glasses: in good light, and at most in a dim room (alpha, of 255). */
        private const val GRAIN_MIN = 10
        private const val GRAIN_MAX = 26
        /** How quickly the glasses follow a change in the room's light, per frame. */
        private const val LIGHT_SMOOTHING = 0.12f

        /** Face Mesh's outline of the face, in order round it. */
        private val FACE_OVAL = intArrayOf(10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
            162, 21, 54, 103, 67, 109)
    }

    private val triangles = shape.triangles

    // Per frame scratch, allocated once.
    private val placed = FloatArray(triangles * 9)
    private val hidden = BooleanArray(triangles * 3)
    private val keys = LongArray(triangles)
    private val verts = FloatArray(triangles * 6)
    private val vertColours = IntArray(triangles * 3)

    /**
     * White: drawVertices multiplies each corner's colour by the paint's, so the default black
     * paint would turn every part black and leave only its alpha.
     */
    private val paint = Paint().apply { color = Color.WHITE }

    // Blending in: scratch, allocated once (the pictures grow when needed).
    private val lens = shape.lens
    private val drawnLens = BooleanArray(triangles)
    private val shadowColours = IntArray(triangles * 3)
    private val lensVerts = FloatArray(triangles * 6)
    private val sheenColours = IntArray(triangles * 3)
    private var layer: Bitmap? = null
    private var layerCanvas: Canvas? = null
    private var shadow: Bitmap? = null
    private var shadowCanvas: Canvas? = null
    private val facePath = Path()
    private val srcRect = Rect()
    private val dstRect = RectF()
    private val composite = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val grainMatrix = Matrix()
    private val random = java.util.Random()
    private val grain: Paint by lazy {
        val size = 96
        val noise = IntArray(size * size) { val v = random.nextInt(256); Color.rgb(v, v, v) }
        Paint().apply {
            shader = BitmapShader(Bitmap.createBitmap(noise, size, size, Bitmap.Config.ARGB_8888),
                Shader.TileMode.REPEAT, Shader.TileMode.REPEAT)
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_ATOP)        // only where the glasses are
        }
    }

    // The room's light, smoothed: brightness, colour per channel, the side it comes from (-1 left .. 1 right)
    // and how dim it is (0 .. 1).
    private var gain = 1f
    private var tintR = 1f
    private var tintG = 1f
    private var tintB = 1f
    private var side = 0f
    private var dim = 0f
    private var lightX = LIGHT_X
    private var lightY = LIGHT_Y
    private var lightZ = LIGHT_Z

    // For the 3D engine, after each [draw].
    /** Per triangle: drawn this frame, not hidden behind the head or inside the face's outline. */
    val shown = BooleanArray(triangles)

    /**
     * Where the glasses are this frame, as a 4 x 4 matrix, column by column: from the model's mm to the 3D
     * engine's world, which is the view's px with y up and z towards the camera. Valid while [fitted].
     */
    val pose = FloatArray(16)

    /** Whether the last [draw] found the face and placed the glasses ([shown] and [pose] are this frame's). */
    var fitted = false
        private set

    /** The room's light as followed: brightness, and colour per channel. */
    val roomGain: Float get() = gain
    val roomTintR: Float get() = tintR
    val roomTintG: Float get() = tintG
    val roomTintB: Float get() = tintB

    /** Towards the light the highlights come from, in the 3D engine's world (x right, y up, z towards the camera). */
    fun towardsLight(out: FloatArray) {
        out[0] = lightX; out[1] = -lightY; out[2] = -lightZ
    }

    private val oval = FloatArray(FACE_OVAL.size * 2)
    private var ovalLeft = 0f
    private var ovalTop = 0f
    private var ovalRight = 0f
    private var ovalBottom = 0f
    private val smooth = FloatArray(12)
    private var smoothed = false

    /** Whether the view point ([x], [y]) is inside the face's outline, by ray casting. */
    private fun inFace(x: Float, y: Float): Boolean {
        if (x < ovalLeft || x > ovalRight || y < ovalTop || y > ovalBottom) return false
        var inside = false
        val n = FACE_OVAL.size
        var j = n - 1
        for (i in 0 until n) {
            val xi = oval[i * 2]; val yi = oval[i * 2 + 1]
            val xj = oval[j * 2]; val yj = oval[j * 2 + 1]
            if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside
            j = i
        }
        return inside
    }

    /** Forgets the smoothed face; call when the face is lost, so a new one starts fresh. */
    fun reset() {
        smoothed = false
    }

    /**
     * Draws the glasses on the face whose Face Mesh points are [face] (x, y, z per point,
     * normalised as FaceTracker returns them), mapped to view px by [scale], [dx] and [dy] with
     * the image [imageWidth] x [imageHeight] - the overlay's FILL_CENTER mapping.
     *
     * [onCanvas] false when the 3D engine draws the glasses: only the shadow and the lenses' sheen are
     * drawn here, and [shown] and [pose] say what the engine is to draw.
     */
    fun draw(canvas: Canvas, face: FloatArray, imageWidth: Int, imageHeight: Int, scale: Float, dx: Float, dy: Float,
             light: FloatArray? = null, onCanvas: Boolean = true) {
        fitted = false
        followLight(light)
        val sx = imageWidth * scale
        val sy = imageHeight * scale
        // x, y, z in view px for the four points; z on x's scale, as Face Mesh gives it.
        val ids = intArrayOf(RIGHT_EYE_OUTER, LEFT_EYE_OUTER, FOREHEAD, CHIN)
        for ((k, id) in ids.withIndex()) {
            val x = face[id * 3] * sx + dx
            val y = face[id * 3 + 1] * sy + dy
            val z = face[id * 3 + 2] * sx
            if (!smoothed) {
                smooth[k * 3] = x; smooth[k * 3 + 1] = y; smooth[k * 3 + 2] = z
            } else {
                smooth[k * 3] += SMOOTHING * (x - smooth[k * 3])
                smooth[k * 3 + 1] += SMOOTHING * (y - smooth[k * 3 + 1])
                smooth[k * 3 + 2] += SMOOTHING * (z - smooth[k * 3 + 2])
            }
        }
        smoothed = true

        // The head's frame: X along the eye corners, Y down the face square to X, Z away from
        // the camera. Mirroring may make it a reflection, which swaps the glasses' left and
        // right; a pair is near enough symmetric for that not to show.
        var xx = smooth[3] - smooth[0]
        var xy = smooth[4] - smooth[1]
        var xz = smooth[5] - smooth[2]
        val eyes = sqrt(xx * xx + xy * xy + xz * xz)
        if (eyes < 4f) return
        xx /= eyes; xy /= eyes; xz /= eyes
        var yx = smooth[9] - smooth[6]
        var yy = smooth[10] - smooth[7]
        var yz = smooth[11] - smooth[8]
        val along = yx * xx + yy * xy + yz * xz
        yx -= along * xx; yy -= along * xy; yz -= along * xz
        val yl = sqrt(yx * yx + yy * yy + yz * yz)
        if (yl < 1f) return
        yx /= yl; yy /= yl; yz /= yl
        var zx = xy * yz - xz * yy
        var zy = xz * yx - xx * yz
        var zz = xx * yy - xy * yx
        if (zz < 0f) {
            zx = -zx; zy = -zy; zz = -zz
        }
        val s = eyes / EYE_CORNERS_MM
        val mx = (smooth[0] + smooth[3]) / 2f
        val my = (smooth[1] + smooth[4]) / 2f
        val mz = (smooth[2] + smooth[5]) / 2f
        val ox = mx - zx * LENS_FORWARD_MM * s
        val oy = my - zy * LENS_FORWARD_MM * s
        val oz = mz - zz * LENS_FORWARD_MM * s
        val cx = mx + (zx * HEAD_BACK_MM + yx * HEAD_DOWN_MM) * s
        val cy = my + (zy * HEAD_BACK_MM + yy * HEAD_DOWN_MM) * s
        val cz = mz + (zz * HEAD_BACK_MM + yz * HEAD_DOWN_MM) * s
        // The same placing for the 3D engine: its world is the view's px with y up and z towards the camera.
        pose[0] = s * xx; pose[1] = -s * xy; pose[2] = -s * xz; pose[3] = 0f
        pose[4] = s * yx; pose[5] = -s * yy; pose[6] = -s * yz; pose[7] = 0f
        pose[8] = s * zx; pose[9] = -s * zy; pose[10] = -s * zz; pose[11] = 0f
        pose[12] = ox; pose[13] = -oy; pose[14] = -oz; pose[15] = 1f
        // Towards the camera, (0, 0, -1), in the head's frame and scaled to the unit ellipsoid.
        val ux = -xz / HEAD_HALF_WIDTH_MM
        val uy = -yz / HEAD_HALF_HEIGHT_MM
        val uz = -zz / HEAD_HALF_DEPTH_MM
        val a = ux * ux + uy * uy + uz * uz

        ovalLeft = Float.MAX_VALUE; ovalTop = Float.MAX_VALUE
        ovalRight = -Float.MAX_VALUE; ovalBottom = -Float.MAX_VALUE
        for ((k, id) in FACE_OVAL.withIndex()) {
            val x = face[id * 3] * sx + dx
            val y = face[id * 3 + 1] * sy + dy
            oval[k * 2] = x
            oval[k * 2 + 1] = y
            ovalLeft = minOf(ovalLeft, x); ovalRight = maxOf(ovalRight, x)
            ovalTop = minOf(ovalTop, y); ovalBottom = maxOf(ovalBottom, y)
        }
        // The side of the model, +x or -x, turned towards the camera; 0 facing it. X's depth
        // grows away from the camera, so the side it points to is the far one.
        val nearSide = if (xz < -NEAR_TURN) 1f else if (xz > NEAR_TURN) -1f else 0f

        val model = shape.positions
        for (v in 0 until triangles * 3) {
            val px = model[v * 3]
            val py = model[v * 3 + 1]
            val pz = model[v * 3 + 2]
            val vx = ox + s * (px * xx + py * yx + pz * zx)
            val vy = oy + s * (px * xy + py * yy + pz * zy)
            val vz = oz + s * (px * xz + py * yz + pz * zz)
            placed[v * 3] = vx
            placed[v * 3 + 1] = vy
            placed[v * 3 + 2] = vz
            // Hidden if the ray from the point towards the camera passes through the head.
            val rx = vx - cx
            val ry = vy - cy
            val rz = vz - cz
            val qx = (rx * xx + ry * xy + rz * xz) / s / HEAD_HALF_WIDTH_MM
            val qy = (rx * yx + ry * yy + rz * yz) / s / HEAD_HALF_HEIGHT_MM
            val qz = (rx * zx + ry * zy + rz * zz) / s / HEAD_HALF_DEPTH_MM
            val c = qx * qx + qy * qy + qz * qz - 1f
            val b = 2f * (qx * ux + qy * uy + qz * uz)
            hidden[v] = c < 0f || (b < 0f && b * b - 4f * a * c >= 0f)
        }

        val parts = shape.parts
        var n = 0
        shown.fill(false)
        for (t in 0 until triangles) {
            val v = t * 3
            if (hidden[v] || hidden[v + 1] || hidden[v + 2]) continue
            val part = parts[t]
            if (part != GlassesShape.PART_FRAME) {
                // The near arm lies over the temple turned to the camera: inside the face's
                // outline, but in view. The far arm and both ear ends hide there.
                val nearArm = part == GlassesShape.PART_ARM && model[t * 9] * nearSide > 0f
                if (!nearArm && (inFace(placed[v * 3], placed[v * 3 + 1]) || inFace(placed[v * 3 + 3], placed[v * 3 + 4]) ||
                        inFace(placed[v * 3 + 6], placed[v * 3 + 7]))) continue
            }
            shown[t] = true
            val depth = placed[v * 3 + 2] + placed[v * 3 + 5] + placed[v * 3 + 8]
            var bits = java.lang.Float.floatToIntBits(-depth)
            if (bits < 0) bits = bits xor 0x7fffffff
            keys[n++] = (bits.toLong() shl 32) or t.toLong()
        }
        fitted = true
        java.util.Arrays.sort(keys, 0, n)

        // Shading, for the triangles drawn only: each corner by its material, as the model gives it,
        // in the room's light.
        val colours = shape.colours
        val normals = shape.normals
        for (i in 0 until n) {
            val t = (keys[i] and 0xffffffffL).toInt()
            drawnLens[i] = lens[t]
            val metal = shape.metallic[t]
            val rough = shape.roughness[t]
            val shine = (NON_METAL_SHINE + (1f - NON_METAL_SHINE) * metal) * (1f - rough) * HIGHLIGHT
            val sharpness = (HIGHLIGHT_ROUGH + (HIGHLIGHT_SMOOTH - HIGHLIGHT_ROUGH) * (1f - rough)).toDouble()
            for (c in 0 until 3) {
                val v = t * 3 + c
                verts[i * 6 + c * 2] = placed[v * 3]
                verts[i * 6 + c * 2 + 1] = placed[v * 3 + 1]
                // The shadow: black, lighter under a lens.
                shadowColours[i * 3 + c] = if (lens[t]) Color.argb(70, 0, 0, 0) else Color.argb(255, 0, 0, 0)
                if (!onCanvas) continue          // the 3D engine shades the glasses
                // The corner's normal in view, turned to face the camera: an inside face showing
                // through is lit like an outside one.
                val nx = normals[v * 3]
                val ny = normals[v * 3 + 1]
                val nz = normals[v * 3 + 2]
                var wx = nx * xx + ny * yx + nz * zx
                var wy = nx * xy + ny * yy + nz * zy
                var wz = nx * xz + ny * yz + nz * zz
                if (wz > 0f) {
                    wx = -wx; wy = -wy; wz = -wz
                }
                // Matt: by how squarely the surface faces the camera.
                val diffuse = AMBIENT - DIFFUSE * wz
                // Metal: the room in the direction the line of sight bounces off the surface.
                val rx = -2f * wz * wx
                val ry = -2f * wz * wy
                val rz = 1f - 2f * wz * wz
                val up = -ry
                val room = if (up >= 0f) HORIZON + (SKY - HORIZON) * up else HORIZON + (HORIZON - FLOOR) * up
                val k = ((1f - metal) * diffuse + metal * room) * shape.brighten * gain
                var add = 0f
                if (shine > 0f) {
                    val towards = rx * lightX + ry * lightY + rz * lightZ
                    if (towards > 0f) add = shine * towards.toDouble().pow(sharpness).toFloat() * 255f * gain
                }
                val base = colours[v]
                val alpha = Color.alpha(base)
                vertColours[i * 3 + c] = Color.argb(alpha,
                    min(255, (Color.red(base) * k * tintR + add).toInt()),
                    min(255, (Color.green(base) * k * tintG + add).toInt()),
                    min(255, (Color.blue(base) * k * tintB + add).toInt()))
            }
        }
        if (n == 0) return
        blend(canvas, n, eyes, s, xx, xy, yx, yy, onCanvas)
    }

    /**
     * Draws the [n] shaded triangles in [verts] onto [canvas] blended into the camera picture: the shadow on
     * the face first, then the glasses with smooth edges, the lenses' sheen and grain. [eyes] is the outer eye
     * corners' distance in view px, [s] view px per mm, ([xx], [xy]) and ([yx], [yy]) the head's across and
     * down directions on the view.
     */
    private fun blend(canvas: Canvas, n: Int, eyes: Float, s: Float, xx: Float, xy: Float, yx: Float, yy: Float,
                      onCanvas: Boolean) {
        // The box round what is drawn, with room for the shadow and its blur.
        var x0 = Float.MAX_VALUE
        var y0 = Float.MAX_VALUE
        var x1 = -Float.MAX_VALUE
        var y1 = -Float.MAX_VALUE
        for (i in 0 until n * 3) {
            val x = verts[i * 2]
            val y = verts[i * 2 + 1]
            if (x < x0) x0 = x
            if (x > x1) x1 = x
            if (y < y0) y0 = y
            if (y > y1) y1 = y
        }
        val pad = 0.12f * eyes
        x0 -= pad; y0 -= pad; x1 += pad; y1 += pad
        val bw = x1 - x0
        val bh = y1 - y0
        if (bw < 2f || bh < 2f) return

        // 1. The shadow, on the face only.
        val sw = max(1, ceil(bw * SHADOW_SCALE).toInt())
        val sh = max(1, ceil(bh * SHADOW_SCALE).toInt())
        val sb = picture(shadow, sw, sh).also { if (it !== shadow) { shadow = it; shadowCanvas = Canvas(it) } }
        sb.eraseColor(Color.TRANSPARENT)
        shadowCanvas!!.let { c ->
            c.save()
            c.scale(SHADOW_SCALE, SHADOW_SCALE)
            c.translate(-x0, -y0)
            c.drawVertices(Canvas.VertexMode.TRIANGLES, n * 6, verts, 0, null, 0, shadowColours, 0, null, 0, 0, paint)
            c.restore()
        }
        // Down the face, and away from the side the light comes from.
        val offX = (yx * SHADOW_DROP_MM - xx * side * SHADOW_SIDE_MM) * s
        val offY = (yy * SHADOW_DROP_MM - xy * side * SHADOW_SIDE_MM) * s
        facePath.rewind()
        for (k in FACE_OVAL.indices) {
            if (k == 0) facePath.moveTo(oval[0], oval[1]) else facePath.lineTo(oval[k * 2], oval[k * 2 + 1])
        }
        facePath.close()
        canvas.save()
        canvas.clipPath(facePath)
        shadowPaint.alpha = (255 * SHADOW_ALPHA * (0.7f + 0.3f * gain)).toInt().coerceIn(0, 255)
        srcRect.set(0, 0, sw, sh)
        dstRect.set(x0 + offX, y0 + offY, x0 + offX + sw / SHADOW_SCALE, y0 + offY + sh / SHADOW_SCALE)
        canvas.drawBitmap(sb, srcRect, dstRect, shadowPaint)
        canvas.restore()
        if (!onCanvas) {
            // The 3D engine draws the glasses over this: only the lenses' sheen here, under its glass.
            val m = sheen(n, x0, y0, bw, bh)
            if (m > 0) {
                canvas.drawVertices(Canvas.VertexMode.TRIANGLES, m * 6, lensVerts, 0, null, 0, sheenColours, 0, null, 0, 0, paint)
            }
            return
        }

        // 2. The glasses, drawn bigger on their own picture.
        val ss = min(SUPERSAMPLE, LAYER_MAX_PX / max(bw, bh))
        val lw = max(1, ceil(bw * ss).toInt())
        val lh = max(1, ceil(bh * ss).toInt())
        val lb = picture(layer, lw, lh).also { if (it !== layer) { layer = it; layerCanvas = Canvas(it) } }
        lb.eraseColor(Color.TRANSPARENT)
        val lc = layerCanvas!!
        lc.save()
        lc.scale(ss, ss)
        lc.translate(-x0, -y0)
        lc.drawVertices(Canvas.VertexMode.TRIANGLES, n * 6, verts, 0, null, 0, vertColours, 0, null, 0, 0, paint)
        // 3. The lenses' sheen.
        val m = sheen(n, x0, y0, bw, bh)
        if (m > 0) {
            lc.drawVertices(Canvas.VertexMode.TRIANGLES, m * 6, lensVerts, 0, null, 0, sheenColours, 0, null, 0, 0, paint)
        }
        lc.restore()
        // 4. Grain, moving each frame, stronger in a dim room.
        grainMatrix.setTranslate(random.nextInt(96).toFloat(), random.nextInt(96).toFloat())
        grain.shader.setLocalMatrix(grainMatrix)
        grain.alpha = (GRAIN_MIN + (GRAIN_MAX - GRAIN_MIN) * dim).toInt()
        lc.drawRect(0f, 0f, lw.toFloat(), lh.toFloat(), grain)
        // Shrunk onto the view: every pixel the mean of those under it, so the edges are smooth.
        srcRect.set(0, 0, lw, lh)
        dstRect.set(x0, y0, x0 + lw / ss, y0 + lh / ss)
        canvas.drawBitmap(lb, srcRect, dstRect, composite)
    }

    /**
     * Puts the lenses' sheen in [lensVerts] and [sheenColours]: a soft band of light running down from upper
     * left, a little light on the rest. ([x0], [y0], [bw], [bh]) is the box round the [n] triangles drawn.
     * Returns the number of lens triangles.
     */
    private fun sheen(n: Int, x0: Float, y0: Float, bw: Float, bh: Float): Int {
        var m = 0
        for (i in 0 until n) {
            if (!drawnLens[i]) continue
            for (c in 0 until 3) {
                val x = verts[i * 6 + c * 2]
                val y = verts[i * 6 + c * 2 + 1]
                lensVerts[m * 6 + c * 2] = x
                lensVerts[m * 6 + c * 2 + 1] = y
                val d = ((x - x0) / bw) * 0.62f + ((y - y0) / bh) * 0.38f
                val band = max(0f, 1f - abs(d - 0.34f) / 0.16f)
                val a = ((SHEEN_BASE + SHEEN * band) * gain * 255f).toInt().coerceIn(0, 255)
                sheenColours[m * 3 + c] = Color.argb(a, min(255, (255 * tintR).toInt()), min(255, (255 * tintG).toInt()),
                    min(255, (255 * tintB).toInt()))
            }
            m++
        }
        return m
    }

    /** [old] if it is at least [w] x [h], or a new picture a little bigger, so a growing face does not reallocate each frame. */
    private fun picture(old: Bitmap?, w: Int, h: Int): Bitmap =
        if (old != null && old.width >= w && old.height >= h) old
        else Bitmap.createBitmap(max(w, (old?.width ?: 0)) + 32, max(h, (old?.height ?: 0)) + 32, Bitmap.Config.ARGB_8888)

    /**
     * Follows the room's light from the camera picture ([light]: the face's brightness, the whole picture's,
     * its mean red, green and blue, and which side the face is lit from, -1 .. 1), smoothed so it does not
     * flicker. Gentle on purpose: the camera evens out the light itself, and a face's own colour is not the light's.
     */
    private fun followLight(light: FloatArray?) {
        var g = 1f
        var r = 1f
        var gr = 1f
        var b = 1f
        var sd = 0f
        var dm = 0f
        if (light != null && light.size >= 6) {
            val faceLuma = max(1f, light[0])
            val frameLuma = max(1f, light[1])
            g = ((frameLuma / 125f).toDouble().pow(0.5).toFloat().coerceIn(0.7f, 1.08f) *
                (faceLuma / frameLuma).toDouble().pow(0.25).toFloat().coerceIn(0.85f, 1.05f))
            val mean = max(1f, (light[2] + light[3] + light[4]) / 3f)
            r = 1f + 0.25f * (light[2] / mean - 1f)
            gr = 1f + 0.25f * (light[3] / mean - 1f)
            b = 1f + 0.25f * (light[4] / mean - 1f)
            sd = light[5].coerceIn(-1f, 1f)
            dm = (1f - frameLuma / 120f).coerceIn(0f, 1f)
        }
        gain += LIGHT_SMOOTHING * (g - gain)
        tintR += LIGHT_SMOOTHING * (r - tintR)
        tintG += LIGHT_SMOOTHING * (gr - tintG)
        tintB += LIGHT_SMOOTHING * (b - tintB)
        side += LIGHT_SMOOTHING * (sd - side)
        dim += LIGHT_SMOOTHING * (dm - dim)
        // The highlights come from the lit side: up and in front, and to that side by how lit it is.
        val lx = if (abs(side) < 0.15f) LIGHT_X else 0.6f * side
        val len = sqrt(lx * lx + LIGHT_Y * LIGHT_Y + LIGHT_Z * LIGHT_Z)
        lightX = lx / len
        lightY = LIGHT_Y / len
        lightZ = LIGHT_Z / len
    }
}
