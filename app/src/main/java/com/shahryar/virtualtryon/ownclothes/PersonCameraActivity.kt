package com.shahryar.virtualtryon.ownclothes

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.media.MediaActionSound
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Size
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.shahryar.virtualtryon.FaceTracker
import com.shahryar.virtualtryon.PoseDetector
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.databinding.ActivityPersonCameraBinding
import com.shahryar.virtualtryon.phototryon.Beeper
import com.shahryar.virtualtryon.phototryon.CaptureGuide
import com.shahryar.virtualtryon.phototryon.FullVolume
import com.shahryar.virtualtryon.phototryon.PoseFigure
import com.shahryar.virtualtryon.phototryon.Guidance
import com.shahryar.virtualtryon.phototryon.Level
import com.shahryar.virtualtryon.phototryon.Prompt
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * "Your own clothes": the wearer's photo, front or back ([EXTRA_SIDE]), with the front camera and the same
 * guidance as Photo try-on's front photo ([CaptureGuide]): one spoken instruction at a time, the whole screen red
 * to adjust, amber when nearly there and green when right, then a 3-2-1 count and the photo, taken by itself. It
 * only goes green with the whole body in the frame, head to feet. For the back, the wearer must face straight away
 * from the phone, which a face finder settles (from behind the pose model may swap left and right).
 * Hands back the photo's file path.
 */
class PersonCameraActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        const val EXTRA_FILE = "own_person_file"
        const val EXTRA_SIDE = "own_person_side"            // "front" (default) or "back"
        private const val TAG = "VTO-Own"

        /** Analysis frames, as the sensor lies (sideways): plenty for the pose model and the head crop. */
        private val FRAME_SIZE = Size(1280, 960)

        /** Speaking: a new instruction once it has stood this long; "hold still" longer; no repeats sooner. */
        private const val SETTLE_MS = 500L
        private const val HOLD_STILL_SETTLE_MS = 1500L
        private const val REPEAT_MS = 5000L             // an instruction not yet followed is said again this often
        private const val MIN_GAP_MS = 1800L
        private const val START_QUIET_MS = 3500L
        private const val HELP_AFTER_MS = 45_000L

        /** The face is too dark below this brightness (front only), checked every few frames. */
        private const val MIN_FACE_LUMA = 55f
        private const val LIGHT_EVERY_FRAMES = 8

        /** The back: the head, cropped round where the nose would be, looked at for a face every few frames. */
        private const val FACE_EVERY_FRAMES = 3
        private const val HEAD_REACH = 0.6f
        private const val FACE_SIDE = 400
        private const val FACE_READINGS = 3
    }

    private lateinit var binding: ActivityPersonCameraBinding
    private lateinit var analysisExecutor: ExecutorService
    private val back by lazy { intent.getStringExtra(EXTRA_SIDE) == "back" }
    private val guide by lazy { CaptureGuide(back) }
    private var poseDetector: PoseDetector? = null
    private var faceTracker: FaceTracker? = null
    private var imageCapture: ImageCapture? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val shutter = MediaActionSound()
    private val beeper = Beeper()
    private val volume by lazy { FullVolume(this) }
    private val handler = Handler(Looper.getMainLooper())
    @Volatile private var guiding = false

    // Speaking (main thread).
    private var pendingKey: String? = null
    private var pendingSinceMs = 0L
    private var spokenKey: String? = null
    private var spokenAtMs = 0L
    private var quietUntilMs = 0L
    private var lastCount = 0
    private var helpSaidAtMs = 0L

    // Analysis thread only.
    private var sourceBitmap: Bitmap? = null
    private var uprightBitmap: Bitmap? = null
    private var uprightCanvas: Canvas? = null
    private val transform = Matrix()
    private val bounds = RectF()
    private val blitPaint = Paint()
    private val imagePoints = FloatArray(CaptureGuide.POINTS * CaptureGuide.STRIDE)
    private val worldPoints = FloatArray(CaptureGuide.POINTS * CaptureGuide.STRIDE)
    private var frameCount = 0
    private var tooDark = false
    private val faceReadings = ArrayDeque<Boolean>()

    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else {
            Toast.makeText(this, R.string.own_cam_permission, Toast.LENGTH_LONG).show()
            finish()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityPersonCameraBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.panel.clearSystemBars(top = false, asMargin = true)
        binding.stopButton.clearSystemBars(bottom = false, asMargin = true)
        // As bright as the screen goes: its colour has to be seen from across the room.
        window.attributes = window.attributes.apply { screenBrightness = 1f }
        binding.panelTitle.setText(if (back) R.string.own_cam_person_back_title else R.string.own_cam_person_front_title)
        binding.panelHint.setText(if (back) R.string.own_cam_person_back_hint else R.string.own_cam_person_hint)
        binding.poseGuide.poseFigure.back = back
        binding.poseGuide.poseTipFacing.setText(if (back) R.string.pose_tip_back else R.string.pose_tip_face)
        binding.overlay.show(null, "", 0, 0, 0, outline = true, back = back)

        analysisExecutor = Executors.newSingleThreadExecutor()
        analysisExecutor.execute {
            poseDetector = PoseDetector.create(applicationContext)
            if (back) faceTracker = runCatching { FaceTracker.create(applicationContext) }.getOrNull()
        }
        tts = TextToSpeech(this, this)
        shutter.load(MediaActionSound.SHUTTER_CLICK)

        binding.cancelButton.setOnClickListener { finish() }
        binding.startButton.setOnClickListener { startGuiding() }
        binding.stopButton.setOnClickListener { stopGuiding() }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onInit(status: Int) {
        val voice = tts ?: return
        if (status != TextToSpeech.SUCCESS) return
        if (voice.setLanguage(Locale.US) < TextToSpeech.LANG_AVAILABLE) voice.setLanguage(Locale.getDefault())
        voice.setSpeechRate(0.85f)                       // slower: it has to carry across a room
        ttsReady = true
    }

    override fun onPause() {
        super.onPause()
        if (guiding) stopGuiding()              // leaving the screen: no voice talking to nobody
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacksAndMessages(null)
        volume.restore()
        tts?.shutdown()
        shutter.release()
        beeper.release()
        analysisExecutor.execute {
            poseDetector?.close()
            faceTracker?.close()
        }
        analysisExecutor.shutdown()
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                val preview = Preview.Builder().build().also { it.surfaceProvider = binding.previewView.surfaceProvider }
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(ResolutionSelector.Builder()
                        .setResolutionStrategy(ResolutionStrategy(FRAME_SIZE, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor, ::analyze)
                val still = ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).build()
                // Not unbindAll(): the main screen's own camera use is left bound, so it comes back when this closes.
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis, still)
                imageCapture = still
            } catch (e: Exception) {
                Log.e(TAG, "Camera could not start", e)
                Toast.makeText(this, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
                finish()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    // --- Guiding -----------------------------------------------------------------------------------------------

    private fun startGuiding() {
        if (imageCapture == null) return
        synchronized(guide) { guide.restart() }
        analysisExecutor.execute { faceReadings.clear() }
        binding.panel.visibility = View.GONE
        binding.stopButton.visibility = View.VISIBLE
        val now = SystemClock.uptimeMillis()
        pendingKey = null
        spokenKey = null
        lastCount = 0
        helpSaidAtMs = now
        volume.raise()
        say(getString(if (back) R.string.own_say_start_back else R.string.capture_voice_start), "start")
        quietUntilMs = now + START_QUIET_MS
        guiding = true
    }

    private fun stopGuiding() {
        guiding = false
        tts?.stop()
        volume.restore()
        binding.overlay.show(null, "", 0, 0, 0, outline = true, back = back)
        binding.stopButton.visibility = View.GONE
        binding.panel.visibility = View.VISIBLE
    }

    /** Runs on [analysisExecutor]: one frame through the pose model (and, for the back, the face finder) and the guide. */
    private fun analyze(imageProxy: ImageProxy) {
        try {
            if (!guiding) return
            val upright = toUpright(imageProxy)
            val now = SystemClock.uptimeMillis()
            val result = poseDetector?.detect(upright, now)
            val points = result?.landmarks()?.firstOrNull()
            val world = result?.worldLandmarks()?.firstOrNull()
            val found = points != null && world != null && points.size >= CaptureGuide.POINTS && world.size >= CaptureGuide.POINTS
            if (found) {
                for (i in 0 until CaptureGuide.POINTS) {
                    val o = i * CaptureGuide.STRIDE
                    imagePoints[o] = points!![i].x()
                    imagePoints[o + 1] = points[i].y()
                    imagePoints[o + 2] = points[i].visibility().orElse(0f)
                    worldPoints[o] = world!![i].x()
                    worldPoints[o + 1] = world[i].y()
                    worldPoints[o + 2] = world[i].z()
                }
                if (frameCount % LIGHT_EVERY_FRAMES == 0 && !back) tooDark = faceLuma(upright) < MIN_FACE_LUMA
                if (frameCount % FACE_EVERY_FRAMES == 0 && back) lookForFace(upright, now)
                frameCount++
            }
            // A face in two of the last three looks counts as seen.
            val faceSeen = if (faceReadings.size < FACE_READINGS) null else faceReadings.count { it } >= 2
            val guidance = synchronized(guide) {
                guide.update(if (found) imagePoints else null, if (found) worldPoints else null,
                    upright.width.toFloat() / upright.height, now, tooDark, faceSeen)
            }
            runOnUiThread { render(guidance) }
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis failed", e)
        } finally {
            imageProxy.close()
        }
    }

    /** The head, cropped round the nose point and enlarged, through the face finder (as Photo try-on's uploads). */
    private fun lookForFace(frame: Bitmap, now: Long) {
        val faces = faceTracker ?: return
        val s = CaptureGuide.STRIDE
        val shoulders = abs(imagePoints[CaptureGuide.LEFT_SHOULDER * s] - imagePoints[CaptureGuide.RIGHT_SHOULDER * s]) * frame.width
        val half = (maxOf(shoulders, 0.12f * frame.width) * HEAD_REACH).roundToInt().coerceAtLeast(24)
        val left = (imagePoints[CaptureGuide.NOSE * s] * frame.width - half).roundToInt().coerceIn(0, frame.width - 2)
        val top = (imagePoints[CaptureGuide.NOSE * s + 1] * frame.height - half).roundToInt().coerceIn(0, frame.height - 2)
        val side = minOf(2 * half, frame.width - left, frame.height - top)
        if (side < 16) return
        val head = Bitmap.createScaledBitmap(Bitmap.createBitmap(frame, left, top, side, side), FACE_SIDE, FACE_SIDE, true)
        faceReadings.addLast(faces.detect(head, now) != null)
        while (faceReadings.size > FACE_READINGS) faceReadings.removeFirst()
    }

    /** The camera's frame turned upright (not mirrored), into bitmaps kept and reused. */
    private fun toUpright(imageProxy: ImageProxy): Bitmap {
        val plane = imageProxy.planes[0]
        val rowPixels = plane.rowStride / plane.pixelStride
        val source = sourceBitmap?.takeIf { it.width == rowPixels && it.height == imageProxy.height }
            ?: Bitmap.createBitmap(rowPixels, imageProxy.height, Bitmap.Config.ARGB_8888).also { sourceBitmap = it }
        plane.buffer.rewind()
        source.copyPixelsFromBuffer(plane.buffer)
        transform.reset()
        transform.postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
        bounds.set(0f, 0f, imageProxy.width.toFloat(), imageProxy.height.toFloat())
        transform.mapRect(bounds)
        transform.postTranslate(-bounds.left, -bounds.top)
        val outWidth = bounds.width().roundToInt()
        val outHeight = bounds.height().roundToInt()
        val upright = uprightBitmap?.takeIf { it.width == outWidth && it.height == outHeight }
            ?: Bitmap.createBitmap(outWidth, outHeight, Bitmap.Config.ARGB_8888).also {
                uprightBitmap = it
                uprightCanvas = Canvas(it)
            }
        uprightCanvas?.drawBitmap(source, transform, blitPaint)
        return upright
    }

    /** The mean brightness of the face, 0..255, from a few dozen pixels round the nose. */
    private fun faceLuma(frame: Bitmap): Float {
        val s = CaptureGuide.STRIDE
        val cx = imagePoints[CaptureGuide.NOSE * s] * frame.width
        val cy = imagePoints[CaptureGuide.NOSE * s + 1] * frame.height
        val shoulders = abs(imagePoints[CaptureGuide.LEFT_SHOULDER * s] - imagePoints[CaptureGuide.RIGHT_SHOULDER * s]) * frame.width
        val reach = (shoulders * 0.22f).coerceAtLeast(4f)
        var sum = 0f
        var n = 0
        for (j in -3..3) for (i in -3..3) {
            val px = (cx + i * reach / 3).roundToInt()
            val py = (cy + j * reach / 3).roundToInt()
            if (px < 0 || py < 0 || px >= frame.width || py >= frame.height) continue
            val c = frame.getPixel(px, py)
            sum += 0.299f * ((c shr 16) and 0xFF) + 0.587f * ((c shr 8) and 0xFF) + 0.114f * (c and 0xFF)
            n++
        }
        return if (n == 0) 255f else sum / n
    }

    // --- Showing and saying a verdict --------------------------------------------------------------------------

    private fun render(g: Guidance) {
        if (!guiding) return
        val now = SystemClock.uptimeMillis()
        val text = if (g.prompt == Prompt.COUNTING && g.count == 0) getString(R.string.capture_taking) else words(g.prompt)
        binding.overlay.show(g.level, text, g.count, 0, 0, outline = g.level != Level.READY,
            lit = PoseFigure.partFor(g.prompt), back = back)
        if (g.count > 0) {
            if (g.count != lastCount) {
                lastCount = g.count
                say(getString(when (g.count) { 3 -> R.string.capture_count_3; 2 -> R.string.capture_count_2; else -> R.string.capture_count_1 }), null)
            }
            return
        }
        lastCount = 0
        if (g.capture) {
            takePhoto()
            return
        }
        if (g.prompt == Prompt.COUNTING) return

        // Where the room or the phone's aim can be wrong: say what else to try.
        if (now - helpSaidAtMs > HELP_AFTER_MS && now >= quietUntilMs && (g.prompt == Prompt.NO_PERSON || g.prompt == Prompt.MOVE_AWAY)) {
            helpSaidAtMs = now
            say(getString(R.string.capture_voice_help), "help")
            quietUntilMs = now + 5000
            return
        }
        val key = g.prompt.name
        if (key != pendingKey) {
            pendingKey = key
            pendingSinceMs = now
        }
        val settle = if (g.prompt == Prompt.HOLD_STILL) HOLD_STILL_SETTLE_MS else SETTLE_MS
        if (now < quietUntilMs || now - pendingSinceMs < settle || now - spokenAtMs < MIN_GAP_MS) return
        if (key == spokenKey && now - spokenAtMs < REPEAT_MS) return
        say(text, key)
    }

    private fun say(text: String, key: String?) {
        spokenKey = key
        spokenAtMs = SystemClock.uptimeMillis()
        if (ttsReady) tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, key ?: "line")
    }

    private fun words(prompt: Prompt): String = getString(when (prompt) {
        Prompt.NO_PERSON -> R.string.capture_no_person
        Prompt.MOVE_AWAY -> R.string.capture_move_away
        Prompt.COME_CLOSER -> R.string.capture_come_closer
        Prompt.MOVE_LEFT -> R.string.capture_move_left
        Prompt.MOVE_RIGHT -> R.string.capture_move_right
        Prompt.STEP_FORWARD -> R.string.capture_step_forward
        Prompt.STEP_BACKWARD -> R.string.capture_step_backward
        Prompt.FACE_PHONE -> R.string.capture_face_phone
        Prompt.LOOK_AHEAD -> R.string.capture_look_at_phone
        Prompt.STAND_STRAIGHT -> R.string.capture_stand_straight
        Prompt.TURN_AROUND -> R.string.capture_turn_around
        Prompt.ARMS_OUT -> R.string.capture_arms_out
        Prompt.ARMS_DOWN -> R.string.capture_arms_down
        Prompt.FEET_APART -> R.string.capture_feet_apart
        Prompt.FEET_CLOSER -> R.string.capture_feet_closer
        Prompt.TOO_DARK -> R.string.capture_too_dark
        Prompt.HOLD_STILL, Prompt.COUNTING -> R.string.capture_hold_still
        Prompt.TURN_SLOWLY -> R.string.capture_turning
        Prompt.SLOWER -> R.string.capture_slower
        Prompt.KEEP_TURNING -> R.string.capture_keep_turning
        Prompt.DONE -> R.string.own_say_done
    })

    // --- The photo ---------------------------------------------------------------------------------------------

    private fun takePhoto() {
        val still = imageCapture
        if (still == null) {
            synchronized(guide) { guide.onCaptureFailed() }
            return
        }
        val file = File(cacheDir, "own_person_${if (back) "back" else "front"}_${OwnStore.stamp()}.jpg")
        still.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    if (isDestroyed || !guiding) return
                    guiding = false
                    shutter.play(MediaActionSound.SHUTTER_CLICK)
                    binding.overlay.flash()
                    beeper.done()
                    say(getString(R.string.own_say_done), null)
                    setResult(Activity.RESULT_OK, Intent().putExtra(EXTRA_FILE, file.absolutePath)
                        .putExtra(EXTRA_SIDE, if (back) "back" else "front"))
                    handler.postDelayed({ finish() }, 2200)     // the voice finishes first
                }

                override fun onError(e: ImageCaptureException) {
                    Log.e(TAG, "Photo failed", e)
                    synchronized(guide) { guide.onCaptureFailed() }
                    if (guiding) say(getString(R.string.capture_failed), "failed")
                }
            })
    }
}
