package com.shahryar.virtualtryon

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import com.shahryar.virtualtryon.phototryon.EngineException
import com.shahryar.virtualtryon.phototryon.EngineSettings
import com.shahryar.virtualtryon.phototryon.TryOnClient
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Live AI: Live try-on with the clothes properly worn, dressed by the same AI as Photo try-on (FASHN) on the engine's
 * H100 at 8 steps, about 1.5 s a frame.
 *
 * Two ways to show it ([smooth]):
 * - Smooth (option 2, in use): the live camera at full speed, and the clothes from the newest AI picture kept on the
 *   wearer's body by their joints ([LiveGarment]) until the next one replaces them. [onGarment] gets each.
 * - Slideshow (the first version): each AI picture shown whole, full screen. [onPicture] gets each.
 *
 * [WORKERS] requests are kept in flight, each with the newest frame the moment it is sent, so the GPU is not left idle
 * waiting for the phone. A result is used only if it is newer than the one in use.
 *
 * Frames come from the camera preview at screen resolution with the pose in the same pixels ([grab], on the UI
 * thread), cut to the person in the shape the body needs and inside the picture (no repeated edge pixels, which made
 * streaks down the sides). One is only sent with the body in view from the head to at least the hips (on a close-up
 * of the face the AI put the shirt over the head), and while the wearer is fairly still ([still]): a frame taken
 * mid-move is blurred, and the AI dressed blur badly.
 *
 * It runs only while asked ([start] .. [stop]): Live try-on stops it on leaving the mode, the screen, or the app,
 * and it pauses itself after [MAX_RUN_MS] so a phone left on a table cannot run the H100 up. The engine lets the
 * H100 go a minute and a half after the last frame.
 */
class LiveAi(
    context: Context,
    /** Called on the UI thread: the camera preview's picture and the pose in its pixels (x, y, visibility), or null. */
    private val grab: () -> Pair<Bitmap, FloatArray>?,
    /** Whether the wearer is still enough for a sharp frame. Any thread. */
    private val still: () -> Boolean,
    /** Called on the UI thread with each new AI picture, whole (slideshow). */
    private val onPicture: (Bitmap) -> Unit,
    /** Called on the UI thread with each new AI garment, to keep on the body (smooth). */
    private val onGarment: (LiveGarment) -> Unit,
    /** Called on the UI thread whenever [state] or [failure] changes. */
    private val onChange: () -> Unit,
    /** Smooth (true) or slideshow. */
    private val smooth: Boolean = true,
) {
    companion object {
        private const val TAG = "VTO-LiveAI"
        const val WORKERS = 2
        const val MAX_RUN_MS = 10 * 60_000L
        /** The frame sent is at most this tall, px: the AI's own working size is about this. */
        const val OUT_LONG = 864
        const val JPEG_QUALITY = 88
        /** Three failures in a row and it stops, saying why. */
        const val MAX_ERRORS = 3
        /** The garment's edge is softened over this many px of the AI picture. */
        const val FEATHER_PX = 2
        private const val SEEN = 0.5f
    }

    enum class State { OFF, STARTING, PICK, STEP_BACK, LIVE, PAUSED, FAILED }

    @Volatile var state = State.OFF
        private set
    @Volatile var failure: String? = null
        private set
    /** How long the last result took, from the frame leaving the phone to the result arriving, seconds. */
    @Volatile var lastSeconds = 0f
        private set

    @Volatile var top: Garment? = null
    @Volatile var bottom: Garment? = null

    private val app = context.applicationContext
    private val ui = Handler(Looper.getMainLooper())
    private val sent = AtomicLong(0)
    @Volatile private var shown = 0L
    @Volatile private var running = false
    @Volatile private var generation = 0
    @Volatile private var garmentsSent: String? = null
    @Volatile private var startedAt = 0L
    private val garmentLock = Any()

    /** Whether it is dressing frames (or waiting to): between [start] and [stop], and not paused or failed. */
    val active: Boolean get() = running

    fun start() {
        if (running) return
        running = true
        val gen = ++generation
        startedAt = SystemClock.uptimeMillis()
        failure = null
        garmentsSent = null
        set(State.STARTING)
        val client = TryOnClient(EngineSettings(app).address)
        Thread({ runCatching { client.liveAiWarm() }.onFailure { Log.w(TAG, "warm-up not started", it) } }, "LiveAI-warm").start()
        repeat(WORKERS) { i -> Thread({ work(client, gen) }, "LiveAI-$i").start() }
    }

    fun stop() {
        if (!running && state == State.OFF) return
        running = false
        generation++
        set(State.OFF)
    }

    /** The clothes changed: sent to the engine again before the next frame if it lacks them. */
    fun clothesChanged() {
        garmentsSent = null
    }

    private fun set(s: State) {
        if (state == s) return
        state = s
        ui.post(onChange)
    }

    /** One cut frame: the JPEG sent, where it was cut from (view px), and the pose then. */
    private class Cut(val jpeg: ByteArray, val rect: RectF, val pose: FloatArray)

    private fun work(client: TryOnClient, gen: Int) {
        var errors = 0
        var lastGood = SystemClock.uptimeMillis()
        while (running && gen == generation) {
            try {
                if (SystemClock.uptimeMillis() - startedAt > MAX_RUN_MS) {
                    running = false
                    set(State.PAUSED)
                    return
                }
                val t = top
                val b = bottom
                if (t == null && b == null) {
                    set(State.PICK)
                    Thread.sleep(300)
                    continue
                }
                val key = "${t?.id}|${b?.id}"
                if (garmentsSent != key) synchronized(garmentLock) {
                    if (garmentsSent != key) {
                        client.ensureGarments(app, listOfNotNull(t, b))
                        garmentsSent = key
                    }
                }
                if (!still()) {                          // mid-move: wait for a sharp moment
                    Thread.sleep(80)
                    continue
                }
                val frame = grabOnUi()
                val cut = frame?.let { cut(it.first, it.second) }
                frame?.first?.recycle()                 // a full-screen picture, about 10 MB: let go at once
                if (cut == null) {
                    // Not in view: say so once it has lasted a moment (not for a single missed frame).
                    if (SystemClock.uptimeMillis() - lastGood > 1200) set(State.STEP_BACK)
                    Thread.sleep(150)
                    continue
                }
                lastGood = SystemClock.uptimeMillis()
                val seq = sent.incrementAndGet()
                val t0 = SystemClock.uptimeMillis()
                val reply = client.liveAi(cut.jpeg, t?.id, b?.id)
                if (!running || gen != generation) return
                val picture = BitmapFactory.decodeByteArray(reply.first, 0, reply.first.size,
                    BitmapFactory.Options().apply { inMutable = true }) ?: throw EngineException("no picture came back")
                errors = 0
                if (seq <= shown) continue
                val garment = if (smooth) garmentOf(picture, reply.second, cut) else null
                if (smooth && garment == null) continue
                shown = seq
                lastSeconds = (SystemClock.uptimeMillis() - t0) / 1000f
                ui.post {
                    if (running && gen == generation) {
                        if (garment != null) onGarment(garment) else onPicture(picture)
                        set(State.LIVE)
                    }
                }
            } catch (e: InterruptedException) {
                return
            } catch (e: Exception) {
                if (!running || gen != generation) return
                Log.w(TAG, "Live AI frame failed", e)
                if (e is EngineException && e.code == 400) garmentsSent = null      // the engine restarted: clothes again
                errors++
                if (errors >= MAX_ERRORS) {
                    running = false
                    failure = (e.message ?: e.toString()).lines().lastOrNull { it.isNotBlank() }?.take(160)
                    set(State.FAILED)
                    return
                }
                try {
                    Thread.sleep(1500)
                } catch (_: InterruptedException) {
                    return
                }
            }
        }
    }

    /**
     * The AI picture's clothes as a garment to keep on the body: [mask] (the engine's PNG, 255 on clothing) as its
     * alpha, the edge feathered. Null without a mask or with no clothes in it.
     */
    private fun garmentOf(picture: Bitmap, mask: ByteArray?, cut: Cut): LiveGarment? {
        if (mask == null) return null
        var m = BitmapFactory.decodeByteArray(mask, 0, mask.size) ?: return null
        if (m.width != picture.width || m.height != picture.height) m = Bitmap.createScaledBitmap(m, picture.width, picture.height, false)
        val w = picture.width
        val h = picture.height
        val px = IntArray(w * h)
        val mp = IntArray(w * h)
        picture.getPixels(px, 0, w, 0, 0, w, h)
        m.getPixels(mp, 0, w, 0, 0, w, h)
        var any = false
        for (i in px.indices) {
            val on = (mp[i] and 0xFF) > 127
            any = any || on
            px[i] = if (on) px[i] or (0xFF shl 24) else px[i] and 0x00FFFFFF
        }
        if (!any) return null
        val texture = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        texture.setPixels(px, 0, w, 0, 0, w, h)
        val garment = LiveGarment(GarmentShading.feather(texture, FEATHER_PX), cut.rect, cut.pose)
        return if (garment.usable) garment else null
    }

    /** A frame and its pose from the UI thread (where the preview's picture is read), or null. */
    private fun grabOnUi(): Pair<Bitmap, FloatArray>? {
        var result: Pair<Bitmap, FloatArray>? = null
        val done = CountDownLatch(1)
        ui.post {
            try {
                result = grab()
            } catch (e: Exception) {
                Log.w(TAG, "No frame", e)
            } finally {
                done.countDown()
            }
        }
        return if (done.await(1, TimeUnit.SECONDS)) result else null
    }

    /**
     * The frame cut to the person, as JPEG at most [OUT_LONG] tall; null unless the head, both shoulders and both
     * hips are in view. From the top of the head to the feet if they are in view, else the knees, else a little below
     * the hips; as wide as the body reaches (arms included) with some room, at least 2.4 shoulders. Kept inside the
     * picture: a box bigger than the picture is cut to it, so no edge pixels are repeated.
     */
    private fun cut(frame: Bitmap, p: FloatArray): Cut? {
        fun ok(i: Int) = i * 3 + 2 < p.size && p[i * 3 + 2] >= SEEN
        fun x(i: Int) = p[i * 3]
        fun y(i: Int) = p[i * 3 + 1]
        if (!(ok(0) && ok(11) && ok(12) && ok(23) && ok(24))) return null
        val fw = frame.width.toFloat()
        val fh = frame.height.toFloat()
        val shoulderY = (y(11) + y(12)) / 2f
        val hipY = (y(23) + y(24)) / 2f
        val torso = hipY - shoulderY
        if (torso < 0.08f * fh) return null                         // too far away, or not upright
        val shoulders = abs(x(11) - x(12))
        val top = y(0) - 1.1f * max(0f, shoulderY - y(0))
        val bottom = when {
            ok(27) && ok(28) -> max(y(27), y(28)) + 0.12f * torso
            ok(25) && ok(26) -> max(y(25), y(26)) + 0.45f * torso
            else -> hipY + 0.6f * torso
        }
        var left = Float.MAX_VALUE
        var right = -Float.MAX_VALUE
        for (i in intArrayOf(11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)) {
            if (!ok(i)) continue
            left = min(left, x(i)); right = max(right, x(i))
        }
        val room = 0.35f * shoulders
        var width = max(right - left + 2 * room, 2.4f * shoulders)
        var height = (bottom - top) * 1.06f
        width = min(width, fw)
        height = min(height, fh)
        val cx = (left + right) / 2f
        val cy = (top + bottom) / 2f
        val l = (cx - width / 2f).coerceIn(0f, fw - width)
        val t = (cy - height / 2f).coerceIn(0f, fh - height)
        val scale = min(1f, OUT_LONG / max(width, height))
        val ow = max(2, (width * scale).roundToInt() / 2 * 2)
        val oh = max(2, (height * scale).roundToInt() / 2 * 2)
        val out = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888)
        val m = Matrix()
        m.setTranslate(-l, -t)
        m.postScale(ow / width, oh / height)
        val shader = BitmapShader(frame, Shader.TileMode.MIRROR, Shader.TileMode.MIRROR)
        shader.setLocalMatrix(m)
        Canvas(out).drawRect(0f, 0f, ow.toFloat(), oh.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG).apply { this.shader = shader })
        val jpeg = ByteArrayOutputStream().also { out.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it) }.toByteArray()
        out.recycle()
        return Cut(jpeg, RectF(l, t, l + width, t + height), p.copyOf())
    }
}
