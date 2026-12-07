package com.shahryar.virtualtryon

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Shader
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import com.shahryar.virtualtryon.phototryon.EngineSettings
import com.shahryar.virtualtryon.phototryon.FullVolume
import com.shahryar.virtualtryon.phototryon.TryOnClient
import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max

/**
 * Live try-on's Real look: the photo engine dresses one frame of the wearer, and the live picture moves its clothes
 * with them (see [DressedKey], OverlayView.drawKey).
 *
 * - While it is on, one dressing GPU is kept awake (if none was), and let go when it is turned off or the app leaves
 *   the screen. The engine also puts it to sleep by itself after two hours.
 * - Dress me: the voice and a pill over the picture guide the wearer (all of them in view, facing the phone, arms a
 *   little away from the body); once they hold still the frame on screen is taken by itself, cut to them (3:4) and
 *   sent. Usually 20 to 40 seconds later its dressed clothes are on them, moving as they move.
 * - Re-dressing: when they hold a clearly new pose (turned, arms moved) for a moment, that frame is quietly dressed
 *   too and fades in over the last - so turning round works, a few seconds late. Not more than one every
 *   [REDRESS_GAP_MS], and one at a time.
 *
 * UI thread, except the engine calls (on [net] and [warm]).
 */
class RealLook(
    private val activity: AppCompatActivity,
    private val overlay: OverlayView,
    private val preview: PreviewView,
    /** Called whenever what the screen should show has changed. */
    private val onChanged: () -> Unit
) : TextToSpeech.OnInitListener {

    companion object {
        private const val TAG = "VTO-RealLook"
        private const val TICK_MS = 200L
        /** How long the wearer must hold still before the frame is taken; longer for a re-dressing. */
        private const val STILL_MS = 1000L
        private const val REDRESS_STILL_MS = 1600L
        private const val REDRESS_GAP_MS = 8000L
        /** Held still: the body's main points moved less than this share of the screen's height. */
        private const val STILL_SHARE = 0.022f
        private const val GIVE_UP_MS = 4 * 60_000L
        private const val CROP_W = 768
        private const val CROP_H = 1024
        private const val SEEN = 0.5f
        /** Arms "away from the body": each wrist at least this many shoulder widths out from its hip. */
        private const val ARMS_AWAY = 0.42f
        private const val SAY_AGAIN_MS = 7000L
        private val BODY_POINTS = intArrayOf(11, 12, 15, 16, 23, 24, 25, 26)
    }

    enum class Phase { IDLE, POSING, DRESSING, LIVE, FAILED }

    var phase = Phase.IDLE
        private set
    /** A newer pose is being dressed while the last one is shown. */
    var redressing = false
        private set
    /** What to say over the picture now (guidance, or that it is being dressed), or null. */
    var hint: String? = null
        private set
    /** Why the last dressing failed. */
    var failure: String? = null
        private set
    /** When the current dressing was asked for, for its clock. */
    var dressingSince = 0L
        private set

    var top: Garment? = null
    var bottom: Garment? = null

    private val handler = Handler(Looper.getMainLooper())
    private val net = Executors.newSingleThreadExecutor()
    private val warm = Executors.newSingleThreadExecutor()
    private val client get() = TryOnClient(EngineSettings(activity).address)
    private val volume = FullVolume(activity)
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var lastSaid: String? = null
    private var lastSaidAt = 0L

    @Volatile private var on = false
    /** The app is away from the screen (the GPU is let go meanwhile). */
    @Volatile private var away = false
    /** This screen woke the dressing GPU, so it puts it back to sleep. */
    @Volatile private var woke = false
    /** Bumped by every new dressing and by Stop, so a late answer for an old one is dropped. */
    @Volatile private var generation = 0

    /** Recent body points (x, y per [BODY_POINTS]) and when, to tell when the wearer holds still. */
    private val history = ArrayDeque<Pair<Long, FloatArray>>()
    private var keyPose: FloatArray? = null
    private var lastRequestAt = 0L

    private val tick = object : Runnable {
        override fun run() {
            if (!on) return
            step()
            handler.postDelayed(this, TICK_MS)
        }
    }

    // --- Turning it on and off ------------------------------------------------------------------------------

    fun open() {
        if (on) return
        on = true
        away = false
        if (tts == null) tts = TextToSpeech(activity, this)
        wakeEngine()
        handler.post(tick)
        onChanged()
    }

    /** Off: stops guiding and dressing, takes the clothes off, and lets the GPU sleep if this woke it. */
    fun close() {
        if (!on) return
        on = false
        generation++
        handler.removeCallbacks(tick)
        tts?.stop()
        volume.restore()
        overlay.setDressedKey(null)
        phase = Phase.IDLE
        redressing = false
        hint = null
        keyPose = null
        history.clear()
        sleepEngine()
        onChanged()
    }

    /** The app left the screen: the GPU is let go; it is woken again on [resume]. */
    fun pause() {
        if (!on) return
        away = true
        handler.removeCallbacks(tick)
        tts?.stop()
        volume.restore()
        sleepEngine()
    }

    fun resume() {
        if (!on) return
        away = false
        wakeEngine()
        handler.removeCallbacks(tick)
        handler.post(tick)
    }

    fun destroy() {
        close()
        tts?.shutdown()
        tts = null
        net.shutdown()
        warm.shutdown()
    }

    private fun wakeEngine() {
        warm.execute {
            try {
                val c = client
                if (!on || away) return@execute
                if (!c.awake().optBoolean("awake")) {
                    c.wake(1)
                    woke = true
                    // Turned off (or the app left) while it was waking: let it sleep again straight away.
                    if (!on || away) {
                        woke = false
                        c.sleep()
                        return@execute
                    }
                }
                c.ready()                      // the model loads while the wearer picks and poses
            } catch (e: Exception) {
                Log.w(TAG, "Could not wake the engine (it wakes on the first dressing instead)", e)
            }
        }
    }

    private fun sleepEngine() {
        if (!woke) return
        woke = false
        Thread {
            try {
                client.sleep()
            } catch (e: Exception) {
                Log.w(TAG, "Could not let the engine sleep (it sleeps by itself after two hours)", e)
            }
        }.start()
    }

    // --- Dressing ----------------------------------------------------------------------------------------------

    /** Dress me: guide the wearer into the pose, then take the frame by itself. */
    fun start() {
        if (!on || (top == null && bottom == null)) return
        generation++
        phase = Phase.POSING
        failure = null
        redressing = false
        history.clear()
        volume.raise()
        say(activity.getString(R.string.lv_say_start), force = true)
        onChanged()
    }

    /** Stop: no more guiding or waiting; the clothes already on stay on. */
    fun stop() {
        generation++
        volume.restore()
        tts?.stop()
        redressing = false
        phase = if (keyPose != null) Phase.LIVE else Phase.IDLE
        hint = null
        onChanged()
    }

    /** The clothes chosen changed: dress again (from the current pose, as soon as it is right). */
    fun clothesChanged() {
        if (!on) return
        if (top == null && bottom == null) {
            generation++
            overlay.setDressedKey(null)
            keyPose = null
            phase = Phase.IDLE
            hint = null
            onChanged()
        } else if (phase == Phase.LIVE || phase == Phase.DRESSING || phase == Phase.FAILED) {
            start()
        } else {
            onChanged()
        }
    }

    private fun step() {
        val p = overlay.poseInView()
        val now = SystemClock.uptimeMillis()
        remember(p, now)
        when (phase) {
            Phase.POSING -> {
                val fix = if (p == null) R.string.lv_fix_find else fix(p)
                if (fix != null) {
                    setHint(activity.getString(fix))
                    say(activity.getString(fix))
                    return
                }
                if (!stillFor(STILL_MS, now)) {
                    setHint(activity.getString(R.string.lv_fix_still))
                    return
                }
                capture(p!!, redress = false)
            }
            Phase.DRESSING -> onChanged()             // the clock
            Phase.LIVE -> {
                if (p == null || redressing || now - lastRequestAt < REDRESS_GAP_MS) return
                val key = keyPose ?: return
                if (fix(p, forRedress = true) != null) return
                if (!changed(key, p) || !stillFor(REDRESS_STILL_MS, now)) return
                capture(p, redress = true)
            }
            else -> {}
        }
    }

    /** Takes the frame on screen, cuts it to the wearer and sends it to be dressed. */
    private fun capture(p: FloatArray, redress: Boolean) {
        val frame = preview.bitmap ?: return
        val top = top
        val bottom = bottom
        if (top == null && bottom == null) return
        val back = facingAway(p)
        val crop = cropBox(p, frame.width, frame.height)
        val joints = FloatArray(DressedKey.JOINTS * 2) { Float.NaN }
        val scale = CROP_W / crop[2]
        for (i in 0 until DressedKey.JOINTS) {
            if (i * 3 + 2 >= p.size || p[i * 3 + 2] < SEEN) continue
            joints[i * 2] = (p[i * 3] - crop[0]) * scale
            joints[i * 2 + 1] = (p[i * 3 + 1] - crop[1]) * scale
        }
        val pose = p.copyOf()
        val ticket = ++generation
        lastRequestAt = SystemClock.uptimeMillis()
        if (redress) {
            redressing = true
        } else {
            phase = Phase.DRESSING
            dressingSince = SystemClock.uptimeMillis()
            hint = activity.getString(R.string.lv_hint_dressing)
            say(activity.getString(R.string.lv_say_taken), force = true)
        }
        onChanged()
        net.execute {
            try {
                val jpeg = cut(frame, crop)
                val c = client
                c.ensureGarments(activity, listOfNotNull(top, bottom))
                val job = c.startLive(jpeg, top?.id, bottom?.id, back)
                val until = SystemClock.uptimeMillis() + GIVE_UP_MS
                var status = c.status(job)
                while (!status.finished) {
                    if (ticket != generation) return@execute
                    if (SystemClock.uptimeMillis() > until) throw IllegalStateException(activity.getString(R.string.lv_error_slow))
                    Thread.sleep(900)
                    status = c.status(job)
                }
                status.error?.let { throw IllegalStateException(it.lines().lastOrNull { l -> l.isNotBlank() } ?: it) }
                val plain = BitmapFactory.Options().apply {
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                    inScaled = false
                }
                val dressedBytes = c.file(job, "dressed.jpg")
                val dressed = BitmapFactory.decodeByteArray(dressedBytes, 0, dressedBytes.size, plain)
                    ?: throw IllegalStateException("the dressed photo could not be read")
                val clothesBytes = c.file(job, "clothes.png")
                val clothes = BitmapFactory.decodeByteArray(clothesBytes, 0, clothesBytes.size, plain)
                    ?: throw IllegalStateException("the clothes outline could not be read")
                val key = DressedKey.build(dressed, clothes, joints, back)
                    ?: throw IllegalStateException(activity.getString(R.string.lv_error_no_clothes))
                handler.post {
                    if (ticket != generation || !on) return@post
                    overlay.setDressedKey(key)
                    keyPose = pose
                    val first = phase != Phase.LIVE
                    phase = Phase.LIVE
                    redressing = false
                    hint = null
                    if (first) {
                        say(activity.getString(R.string.lv_say_ready), force = true)
                        handler.postDelayed({ volume.restore() }, 6000)
                    }
                    onChanged()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Live dressing failed", e)
                handler.post {
                    if (ticket != generation || !on) return@post
                    if (redress) {
                        redressing = false             // the last clothes stay on; it tries again on the next pose
                    } else {
                        phase = Phase.FAILED
                        failure = e.message ?: e.javaClass.simpleName
                        hint = null
                        volume.restore()
                    }
                    onChanged()
                }
            }
        }
    }

    // --- The pose -----------------------------------------------------------------------------------------------

    private fun seen(p: FloatArray, i: Int) = i * 3 + 2 < p.size && p[i * 3 + 2] >= SEEN
    private fun x(p: FloatArray, i: Int) = p[i * 3]
    private fun y(p: FloatArray, i: Int) = p[i * 3 + 1]

    /** What the wearer must change for a good photo, as a string id, or null when the pose is right. */
    private fun fix(p: FloatArray, forRedress: Boolean = false): Int? {
        val h = overlay.height.toFloat()
        if (!seen(p, 11) || !seen(p, 12) || !seen(p, 23) || !seen(p, 24)) return R.string.lv_fix_find
        if (!seen(p, 25) || !seen(p, 26) || !seen(p, 27) || !seen(p, 28) ||
            max(y(p, 27), y(p, 28)) > h * 0.97f || (seen(p, 0) && y(p, 0) < h * 0.05f)) return R.string.lv_fix_feet
        if (forRedress) return null
        if (!facingPhone(p)) return R.string.lv_fix_face
        val shoulders = abs(x(p, 11) - x(p, 12))
        for ((wrist, hip) in listOf(15 to 23, 16 to 24)) {
            if (seen(p, wrist) && abs(x(p, wrist) - x(p, hip)) < ARMS_AWAY * shoulders) return R.string.lv_fix_arms
        }
        return null
    }

    /**
     * Facing the phone. The pose model names a person's left shoulder by how they look, so facing the camera it is
     * on the picture's right whether the picture is mirrored or not; a clearly seen face counts too.
     */
    private fun facingPhone(p: FloatArray) = x(p, 11) > x(p, 12) ||
        (p.size > 17 && p[2] > 0.9f && p[2 * 3 + 2] > 0.8f && p[5 * 3 + 2] > 0.8f)

    private fun facingAway(p: FloatArray) = x(p, 11) < x(p, 12) && p[2] < 0.5f

    /** A pose clearly unlike the dressed one: turned round, turned sideways, or an arm moved a good way. */
    private fun changed(a: FloatArray, b: FloatArray): Boolean {
        if (facingAway(a) != facingAway(b)) return true
        fun shoulderShare(p: FloatArray): Float {
            val torso = hypot((x(p, 11) + x(p, 12)) / 2 - (x(p, 23) + x(p, 24)) / 2,
                (y(p, 11) + y(p, 12)) / 2 - (y(p, 23) + y(p, 24)) / 2)
            return if (torso < 1f) 0f else abs(x(p, 11) - x(p, 12)) / torso
        }
        val sa = shoulderShare(a)
        val sb = shoulderShare(b)
        if (sa > 0f && abs(sb - sa) > 0.25f * sa) return true
        for ((from, to) in listOf(11 to 13, 12 to 14, 13 to 15, 14 to 16)) {
            if (!seen(a, from) || !seen(a, to) || !seen(b, from) || !seen(b, to)) continue
            val da = atan2(y(a, to) - y(a, from), x(a, to) - x(a, from))
            val db = atan2(y(b, to) - y(b, from), x(b, to) - x(b, from))
            var d = Math.toDegrees((db - da).toDouble())
            while (d > 180) d -= 360
            while (d < -180) d += 360
            if (abs(d) > 35) return true
        }
        return false
    }

    private fun remember(p: FloatArray?, now: Long) {
        if (p == null) {
            history.clear()
            return
        }
        history.addLast(now to FloatArray(BODY_POINTS.size * 2) { k ->
            val i = BODY_POINTS[k / 2]
            if (k % 2 == 0) x(p, i) else y(p, i)
        })
        while (history.isNotEmpty() && now - history.first().first > 3000) history.removeFirst()
    }

    /** Whether the body's main points have stayed put for [ms]. */
    private fun stillFor(ms: Long, now: Long): Boolean {
        if (history.isEmpty() || now - history.first().first < ms) return false
        val recent = history.filter { now - it.first <= ms }
        if (recent.size < 3) return false
        val limit = overlay.height * STILL_SHARE
        val first = recent.first().second
        return recent.all { (_, pts) -> pts.indices.all { abs(pts[it] - first[it]) < limit } }
    }

    /** The wearer's box in the frame: head to feet with a margin, widened to 3:4. Left, top, width, height. */
    private fun cropBox(p: FloatArray, w: Int, h: Int): FloatArray {
        var x0 = Float.MAX_VALUE
        var x1 = -Float.MAX_VALUE
        var y1 = -Float.MAX_VALUE
        for (i in 0 until p.size / 3) {
            if (!seen(p, i)) continue
            x0 = minOf(x0, x(p, i))
            x1 = max(x1, x(p, i))
            y1 = max(y1, y(p, i))
        }
        val shoulderY = (y(p, 11) + y(p, 12)) / 2
        val noseY = if (seen(p, 0)) y(p, 0) else shoulderY - abs(x(p, 11) - x(p, 12)) * 0.7f
        val headTop = noseY - (shoulderY - noseY) * 0.9f
        val bodyH = max(1f, y1 - headTop)
        val margin = bodyH * 0.06f
        var top = headTop - margin
        var height = (y1 + margin) - top
        var width = max(height * 0.75f, (x1 - x0) * 1.2f)
        height = width / 0.75f
        val cx = (x0 + x1) / 2
        val cy = top + ((y1 + margin) - top) / 2
        top = cy - height / 2
        val left = cx - width / 2
        return floatArrayOf(left, top, width, height)
    }

    /** The frame cut to [box] at 768 x 1024, past its edges the edge pixels repeated (as the photo engine does). */
    private fun cut(frame: Bitmap, box: FloatArray): ByteArray {
        val out = Bitmap.createBitmap(CROP_W, CROP_H, Bitmap.Config.ARGB_8888)
        val s = CROP_W / box[2]
        val paint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
            shader = BitmapShader(frame, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP).apply {
                setLocalMatrix(Matrix().apply {
                    setTranslate(-box[0], -box[1])
                    postScale(s, s)
                })
            }
        }
        Canvas(out).drawRect(0f, 0f, CROP_W.toFloat(), CROP_H.toFloat(), paint)
        return ByteArrayOutputStream().use { stream ->
            out.compress(Bitmap.CompressFormat.JPEG, 92, stream)
            stream.toByteArray()
        }
    }

    // --- Voice ----------------------------------------------------------------------------------------------------

    private fun setHint(text: String) {
        if (hint != text) {
            hint = text
            onChanged()
        }
    }

    override fun onInit(status: Int) {
        val voice = tts ?: return
        if (status != TextToSpeech.SUCCESS) return
        if (voice.setLanguage(Locale.US) < TextToSpeech.LANG_AVAILABLE) voice.setLanguage(Locale.getDefault())
        ttsReady = true
    }

    /** Says [text] if it is new, or again after a while; [force] says it now whatever was said last. */
    private fun say(text: String, force: Boolean = false) {
        val now = SystemClock.uptimeMillis()
        if (!force && text == lastSaid && now - lastSaidAt < SAY_AGAIN_MS) return
        if (!force && text != lastSaid && now - lastSaidAt < 2500) return
        lastSaid = text
        lastSaidAt = now
        if (ttsReady) tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "live")
    }
}
