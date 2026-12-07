package com.shahryar.virtualtryon.phototryon

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.MediaActionSound
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.Size
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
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
import com.shahryar.virtualtryon.databinding.ActivityGuidedCaptureBinding
import com.shahryar.virtualtryon.ownclothes.clearSystemBars
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Photo Try-On, stage 1: takes eight views of the wearer, one every 45 degrees round them, with
 * nobody touching the phone. Dressed and shown one after another, they are a turntable made of
 * real photos.
 *
 * The phone is stood up and the wearer walks back until all of them is in view, too far away to
 * read a screen or reach a button. So the phone talks and colours the whole screen; see
 * [CaptureGuide] for what it checks and [CaptureOverlayView] for what is shown.
 *
 * ## Three parts
 *
 * - **Setting up**, at the phone: stand it upright (the tilt sensor says how far off it is), turn
 *   the volume up, look at it for a moment - it measures the eyes' spacing, which is the photos'
 *   scale - and tap Start.
 * - **Guiding**, across the room. First the front photo: posed, counted down, taken at full size.
 *   Then one slow turn, all the way round: each time the body passes one of the other seven angles,
 *   the frame in hand is kept as that view, with a tick. Eight held poses were too much to ask.
 * - **Looking over** the eight views, back at the phone: use them or retake them.
 *
 * ## Free poses
 *
 * The other way: poses of the wearer's own, one photo at a time, up to [FreePoseGuide.MAX_PHOTOS]. Each is
 * guided and taken by itself as the turn's front photo is; then guiding stops and the wearer, back at the
 * phone, looks it over - keep it, retake it or delete it - and asks for the next pose, or is done. The
 * photos are then sorted into views as uploaded ones are ([UploadSortActivity]).
 *
 * ## Not mirrored
 *
 * The preview is mirrored, as a front camera's always is, so the wearer sees themselves as in a
 * mirror. The frames given to the pose model and the pictures saved are not: the model's left
 * shoulder is then the wearer's own left, which is what "turn to your left" is checked against,
 * and the pictures show the wearer as others see them.
 *
 * The back camera can be used instead (Free poses screen's switch, remembered), for someone else
 * taking the photos. Its frames and photos are the camera's picture as it is too, so nothing else
 * changes; its preview is simply not mirrored.
 *
 * The live try-on's [PoseDetector] and [FaceTracker] are used as they are.
 */
class GuidedCaptureActivity : AppCompatActivity(), SensorEventListener, TextToSpeech.OnInitListener {

    private enum class Phase { SETUP, FREE_READY, GUIDING, REVIEW, FREE_REVIEW }

    /** The guided turn (a front photo, then views picked out of one turn), or poses of the wearer's own. */
    private enum class Mode { TURN, FREE }

    companion object {
        private const val TAG = "VTO-Photo"

        /**
         * Ways of taking the photos shown on the first screen. The guided turn and "use my last photos" are
         * hidden (2026-11-25, the user's call) - Free poses and Upload remain. Their code is kept: set these
         * to true to bring them back.
         */
        private const val SHOW_GUIDED_TURN = false
        private const val SHOW_USE_LAST = false

        /** Photos chosen from the phone: at most this many, as Free poses. */
        private const val MAX_UPLOAD = FreePoseGuide.MAX_PHOTOS

        /** The folder under the app's own files that holds each capture's pictures. */
        const val PHOTOS_DIR = "photo_tryon"

        /** An intent's extra: the folder a capture's pictures are in. */
        const val EXTRA_PHOTOS_DIR = "photos_dir"

        /**
         * The size frames are analysed at, as the camera's sensor lies (sideways). Far more than the
         * pose model needs: the turn's seven views are these frames, and they must be big enough to dress.
         */
        private val FRAME_SIZE = Size(1440, 1080)
        private const val FRAME_JPEG_QUALITY = 92

        /** Leaning further than this from upright, degrees, the phone cuts off feet or heads. */
        private const val MAX_TILT_DEG = 12f

        /** A new instruction is spoken once it has stood this long, ms; "hold still" waits longer. */
        private const val SETTLE_MS = 500L
        private const val HOLD_STILL_SETTLE_MS = 1500L

        /** The same instruction is not repeated sooner than this, ms; "turn slowly", less often still. */
        private const val REPEAT_MS = 5000L
        private const val TURN_REPEAT_MS = 14_000L

        /** One instruction is not cut off by the next sooner than this, ms. */
        private const val MIN_GAP_MS = 1800L

        /** After "Good. Now turn slowly...", nothing more is said for this long, ms. */
        private const val AFTER_PHOTO_QUIET_MS = 6500L

        /** After a view is counted out loud, no other instruction for this long, ms: the count is the guidance. */
        private const val COUNT_QUIET_MS = 2500L

        /** With no front photo after this long, the wearer is told what else to try, ms. */
        private const val HELP_AFTER_MS = 45_000L

        /** The face is too dark to use below this mean brightness, 0..255; checked every few frames. */
        private const val MIN_FACE_LUMA = 55f
        private const val LIGHT_EVERY_FRAMES = 8

        /**
         * Measuring the eye spacing while the wearer is at the phone: an iris must be at least this
         * many pixels across to be measured, and this many readings are taken, their middle used.
         */
        private const val MIN_IRIS_PX = 12f
        private const val FACE_READINGS = 15
        private const val IRIS_A = 468
        private const val IRIS_B = 473

        /** Where the camera chosen last (front or back) is kept, so the next capture opens with it. */
        private const val PREFS = "photo_capture"
        private const val PREF_BACK_CAMERA = "back_camera"
    }

    private lateinit var binding: ActivityGuidedCaptureBinding
    private lateinit var analysisExecutor: ExecutorService
    private lateinit var sensorManager: SensorManager

    private val guide = CaptureGuide()
    private val freeGuide = FreePoseGuide()
    @Volatile private var mode = Mode.TURN

    // Free poses only, analysis thread: a pose model that tells two people apart, and the object detector,
    // run every few frames as it is the slower of the two.
    private var freePose: com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker? = null
    private var spotter: ObjectSpotter? = null
    private var spotted: List<Spotted> = emptyList()
    private var freeFrames = 0
    private var wasAmber = false

    // Free poses (main thread): the photos kept so far, in order; which one is being taken (one past the end for a
    // new one); which one is shown between photos; small pictures for the strip.
    private val freePhotos = ArrayList<File>()
    private var freeTarget = 0
    private var freeSelected = 0
    private val freeThumbs = HashMap<String, Bitmap>()
    private var poseDetector: PoseDetector? = null
    private var faceTracker: FaceTracker? = null
    private val faceReadings = ArrayList<Float>()
    @Volatile private var faceIpdMm = Float.NaN
    private var imageCapture: ImageCapture? = null

    // The camera: the back one when someone else takes the photos (the user's wish, 2026-12-05), else the front.
    private var cameraProvider: ProcessCameraProvider? = null
    private var boundUseCases: Array<androidx.camera.core.UseCase> = emptyArray()
    private var useBackCamera = false
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val shutter = MediaActionSound()
    private val beeper = Beeper()
    private val volume by lazy { FullVolume(this) }

    @Volatile private var phase = Phase.SETUP
    @Volatile private var sessionDir: File? = null
    private var helpSaidAtMs = 0L

    // Speaking: which instruction is waiting to be said, and which was said last.
    private var pendingKey: String? = null
    private var pendingSinceMs = 0L
    private var spokenKey: String? = null
    private var spokenAtMs = 0L
    private var quietUntilMs = 0L
    private var lastCount = 0

    // The phone's tilt, from its accelerometer, smoothed.
    private val gravity = FloatArray(3)
    private var gravityPrimed = false
    private var statusShownAtMs = 0L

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

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else Toast.makeText(this, R.string.capture_permission_needed, Toast.LENGTH_LONG).show()
    }

    /** The phone's own photo picker: no permission is needed, and only the chosen photos are shared with the app. */
    private val photoPicker = registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(MAX_UPLOAD)) { chosen ->
        if (chosen.isNotEmpty()) useUploaded(chosen)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityGuidedCaptureBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // As bright as the screen goes: the colour has to be seen from across a room.
        window.attributes = window.attributes.apply { screenBrightness = 1f }

        analysisExecutor = Executors.newSingleThreadExecutor()
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        tts = TextToSpeech(this, this)
        shutter.load(MediaActionSound.SHUTTER_CLICK)
        analysisExecutor.execute {
            poseDetector = PoseDetector.create(applicationContext)
            faceTracker = runCatching { FaceTracker.create(applicationContext) }.getOrNull()
        }

        binding.overlay.show(null, "", 0, 0, 0, outline = true)
        binding.startButton.setOnClickListener { startGuiding(Mode.TURN) }
        binding.startButton.visibility = if (SHOW_GUIDED_TURN) View.VISIBLE else View.GONE
        binding.freeButton.setOnClickListener { showFreeReady() }
        binding.freeReadyStart.setOnClickListener { startGuiding(Mode.FREE) }
        binding.freeReadyClose.setOnClickListener { showSetup() }
        useBackCamera = getSharedPreferences(PREFS, MODE_PRIVATE).getBoolean(PREF_BACK_CAMERA, false)
        binding.cameraSwitchButton.setOnClickListener { switchCamera() }
        binding.freeReadyPanel.clearSystemBars(top = false)
        binding.doneButton.setOnClickListener { stopFree() }
        binding.freeRetakeButton.setOnClickListener { startFreePhoto(freeSelected) }
        binding.freeDeleteButton.setOnClickListener { deleteFree(freeSelected) }
        binding.freeNextButton.setOnClickListener { startFreePhoto(freePhotos.size) }
        binding.freeUseButton.setOnClickListener { finishFree() }
        binding.freeReviewPanel.clearSystemBars()
        binding.freePreviewFrame.clipToOutline = true
        // Back: from the free poses' photos to the start; while being guided for one, back to the photos.
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    phase == Phase.FREE_REVIEW || phase == Phase.FREE_READY -> showSetup()
                    phase == Phase.GUIDING && mode == Mode.FREE -> stopFree()
                    else -> {
                        isEnabled = false
                        onBackPressedDispatcher.onBackPressed()
                        isEnabled = true
                    }
                }
            }
        })
        binding.retakeButton.setOnClickListener { startGuiding() }
        binding.useButton.setOnClickListener { usePhotos() }
        binding.useLastButton.setOnClickListener { lastCapture()?.let { openProfile(it) } }
        binding.uploadButton.setOnClickListener { askForPhotos() }
        binding.backButton.setOnClickListener { finish() }

        if (hasCameraPermission()) startCamera() else cameraPermission.launch(Manifest.permission.CAMERA)
    }

    override fun onResume() {
        super.onResume()
        sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_UI)
        }
        binding.useLastButton.visibility = if (SHOW_USE_LAST && lastCapture() != null) View.VISIBLE else View.GONE
        showSetupStatus()
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
        tts?.stop()
        // Leaving in the middle of a capture: come back to the start (or to the free poses taken), not to a voice
        // talking to nobody.
        if (phase == Phase.GUIDING) {
            if (mode == Mode.FREE && freePhotos.isNotEmpty()) showFreeReview(freeSelected) else showSetup()
        }
        volume.restore()
    }

    override fun onDestroy() {
        super.onDestroy()
        volume.restore()
        tts?.shutdown()
        shutter.release()
        beeper.release()
        analysisExecutor.execute {
            poseDetector?.close()
            faceTracker?.close()
            runCatching { freePose?.close() }
            spotter?.close()
        }
        analysisExecutor.shutdown()
    }

    override fun onInit(status: Int) {
        if (status != TextToSpeech.SUCCESS) {
            Log.w(TAG, "Text to speech unavailable: $status")
            return
        }
        val voice = tts ?: return
        if (voice.setLanguage(Locale.US) < TextToSpeech.LANG_AVAILABLE) voice.setLanguage(Locale.getDefault())
        voice.setSpeechRate(0.85f)                       // slower: it has to carry across a room
        ttsReady = true
    }

    // ------------------------------------------------------------------------------ the phases

    private fun showSetup() {
        phase = Phase.SETUP
        volume.restore()
        binding.setupPanel.visibility = View.VISIBLE
        binding.reviewPanel.visibility = View.GONE
        binding.freeReviewPanel.visibility = View.GONE
        binding.freeReadyPanel.visibility = View.GONE
        binding.doneButton.visibility = View.GONE
        binding.overlay.show(null, "", 0, 0, 0, outline = true)
    }

    /**
     * Free poses chosen, at the phone: the camera in view, and at the bottom the checks (phone upright, volume,
     * face measured), the pose rules and Start. The checks guide; Start always works.
     */
    private fun showFreeReady() {
        if (!hasCameraPermission()) {
            cameraPermission.launch(Manifest.permission.CAMERA)
            return
        }
        phase = Phase.FREE_READY
        binding.setupPanel.visibility = View.GONE
        binding.reviewPanel.visibility = View.GONE
        binding.freeReviewPanel.visibility = View.GONE
        binding.doneButton.visibility = View.GONE
        binding.freeReadyPanel.visibility = View.VISIBLE
        binding.overlay.show(null, "", 0, 0, 0, outline = false)
        showSetupStatus()
    }

    private fun startGuiding(chosen: Mode = Mode.TURN) {
        if (!hasCameraPermission()) {
            cameraPermission.launch(Manifest.permission.CAMERA)
            return
        }
        mode = chosen
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val prefix = if (chosen == Mode.FREE) "free" else "session"
        val dir = File(getExternalFilesDir(null), "$PHOTOS_DIR/${prefix}_$stamp").apply { mkdirs() }
        // The eye spacing measured at the phone goes with the pictures: it is their scale.
        if (!faceIpdMm.isNaN()) {
            File(dir, PhotoAnalyzer.SCALE_FILE).writeText(JSONObject().put(PhotoAnalyzer.SCALE_IPD_MM, faceIpdMm.toDouble()).toString())
        }
        sessionDir = dir
        synchronized(guide) { guide.restart() }
        if (chosen == Mode.FREE) {
            freePhotos.clear()
            freeThumbs.clear()
            freeSelected = 0
            startFreePhoto(0)
            return
        }
        wasAmber = false
        pendingKey = null
        spokenKey = null
        lastCount = 0
        val now = SystemClock.uptimeMillis()
        helpSaidAtMs = now
        binding.setupPanel.visibility = View.GONE
        binding.reviewPanel.visibility = View.GONE
        binding.freeReadyPanel.visibility = View.GONE
        binding.doneButton.visibility = View.GONE
        phase = Phase.GUIDING
        volume.raise()                                   // full volume while the wearer is across the room
        say(getString(R.string.capture_voice_start), key = null)
        quietUntilMs = now + 3500
    }

    // ------------------------------------------------------------------------------ free poses

    /** One frame of free poses, on the analysis thread: the two-person pose model, the object detector, the rules. */
    private fun analyzeFree(upright: Bitmap) {
        val pose = freePose ?: twoPersonPose(applicationContext,
            com.google.mediapipe.tasks.vision.core.RunningMode.VIDEO).also { freePose = it }
        val reading = pose.detectForVideo(com.google.mediapipe.framework.image.BitmapImageBuilder(upright).build(),
            SystemClock.uptimeMillis()).reading()
        if (freeFrames++ % 6 == 0) spotted = (spotter ?: ObjectSpotter.create(applicationContext).also { spotter = it }).spot(upright)
        if (reading.image != null && freeFrames % LIGHT_EVERY_FRAMES == 0) {
            reading.image.copyInto(imagePoints)
            tooDark = faceLuma(upright) < MIN_FACE_LUMA
        }
        val g = synchronized(freeGuide) {
            freeGuide.update(reading.image, reading.world, reading.people, upright.width.toFloat() / upright.height,
                spotted, tooDark, SystemClock.uptimeMillis())
        }
        runOnUiThread { renderFree(g) }
    }

    private fun renderFree(g: FreeGuidance) {
        if (phase != Phase.GUIDING || mode != Mode.FREE) return
        val now = SystemClock.uptimeMillis()
        val takenBits = (1 shl freePhotos.size) - 1
        val text = when {
            g.verdict != null -> problemWords(g.verdict)
            g.level == Level.NEARLY -> getString(R.string.free_hold)
            g.level == Level.READY && g.count == 0 -> getString(R.string.capture_taking)
            else -> ""
        }
        binding.overlay.show(g.level, text, g.count, takenBits, FreePoseGuide.MAX_PHOTOS, outline = false)

        // Amber: said at once, as it is the instruction to hold - the countdown follows when it is finished.
        val amber = g.level == Level.NEARLY
        if (amber && !wasAmber) say(text, key = "hold")
        wasAmber = amber
        if (g.count > 0) {
            if (g.count != lastCount) {
                lastCount = g.count
                say(getString(when (g.count) { 3 -> R.string.capture_count_3; 2 -> R.string.capture_count_2; else -> R.string.capture_count_1 }), key = null)
            }
            return
        }
        lastCount = 0
        if (g.capture) {
            takeFreePhoto()
            return
        }
        if (amber) return

        val key = g.verdict?.problem?.name ?: return
        if (key != pendingKey) {
            pendingKey = key
            pendingSinceMs = now
        }
        if (now < quietUntilMs || now - pendingSinceMs < SETTLE_MS || now - spokenAtMs < MIN_GAP_MS) return
        if (key == spokenKey && now - spokenAtMs < REPEAT_MS) return
        say(text, key)
    }

    /** The words for a broken rule, as said and shown. */
    private fun problemWords(v: PoseVerdict): String = when (v.problem) {
        PoseProblem.NO_PERSON -> getString(R.string.free_no_person)
        PoseProblem.TWO_PEOPLE -> getString(R.string.free_two_people)
        PoseProblem.MOVE_AWAY -> getString(R.string.capture_move_away)
        PoseProblem.COME_CLOSER -> getString(R.string.capture_come_closer)
        PoseProblem.NOT_STANDING -> getString(R.string.free_not_standing)
        PoseProblem.ARMS_ON_BODY -> getString(R.string.free_arms_on_body)
        PoseProblem.HANDS_HIDDEN -> getString(R.string.free_hands_hidden)
        PoseProblem.HOLDING -> getString(R.string.free_holding, heldName(v.detail))
        PoseProblem.TOO_DARK -> getString(R.string.capture_too_dark)
    }

    private fun heldName(label: String?): String = resources.getStringArray(R.array.holdable_names)
        .map { it.split('|') }.firstOrNull { it[0] == label }?.get(1) ?: (label ?: "")

    /** Guides the wearer for one free pose: photo [target] - a new one at the end, or one being retaken. */
    private fun startFreePhoto(target: Int) {
        if (target >= FreePoseGuide.MAX_PHOTOS) return
        freeTarget = target
        synchronized(freeGuide) { freeGuide.restart() }
        wasAmber = false
        pendingKey = null
        spokenKey = null
        lastCount = 0
        val now = SystemClock.uptimeMillis()
        helpSaidAtMs = now
        binding.setupPanel.visibility = View.GONE
        binding.reviewPanel.visibility = View.GONE
        binding.freeReviewPanel.visibility = View.GONE
        binding.freeReadyPanel.visibility = View.GONE
        binding.doneButton.visibility = View.VISIBLE
        phase = Phase.GUIDING
        volume.raise()                                   // full volume while the wearer is across the room
        val words = when {
            target < freePhotos.size -> R.string.free_start_retake
            target == 0 -> R.string.free_start
            else -> R.string.free_start_next
        }
        say(getString(words), key = null)
        quietUntilMs = now + 3500
    }

    /** Stop pressed while being guided: back to the photos taken, or to the start if there are none. */
    private fun stopFree() {
        tts?.stop()
        synchronized(freeGuide) { freeGuide.restart() }
        if (freePhotos.isEmpty()) showSetup() else showFreeReview(freeSelected)
    }

    /** A free pose's photo, full size; it goes in the list (or replaces the one retaken) once saved. */
    private fun takeFreePhoto() {
        val capture = imageCapture
        val dir = sessionDir
        if (capture == null || dir == null) {
            synchronized(freeGuide) { freeGuide.onCaptureFailed() }
            return
        }
        val file = File(dir, "free_${System.currentTimeMillis()}.jpg")
        capture.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(),
            ContextCompat.getMainExecutor(this), object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    if (isDestroyed || phase != Phase.GUIDING || mode != Mode.FREE) {
                        file.delete()
                        return
                    }
                    shutter.play(MediaActionSound.SHUTTER_CLICK)
                    binding.overlay.flash()
                    synchronized(freeGuide) { freeGuide.onCaptured() }
                    if (freeTarget < freePhotos.size) {
                        val old = freePhotos[freeTarget]
                        freeThumbs.remove(old.path)
                        old.delete()
                        freePhotos[freeTarget] = file
                    } else {
                        freePhotos += file
                    }
                    beeper.done()
                    say(getString(R.string.free_taken), key = null)
                    showFreeReview(freeTarget)
                }

                override fun onError(e: ImageCaptureException) {
                    Log.e(TAG, "Free pose photo failed", e)
                    synchronized(freeGuide) { freeGuide.onCaptureFailed() }
                    if (phase == Phase.GUIDING) say(getString(R.string.capture_failed), key = "failed")
                }
            })
    }

    /** Between free poses, back at the phone: photo [select] shown large, the strip of all five slots, what next. */
    private fun showFreeReview(select: Int) {
        phase = Phase.FREE_REVIEW
        binding.overlay.show(null, "", 0, 0, 0, outline = false)
        binding.doneButton.visibility = View.GONE
        binding.setupPanel.visibility = View.GONE
        binding.reviewPanel.visibility = View.GONE
        binding.freeReviewPanel.visibility = View.VISIBLE
        freeSelected = select.coerceIn(0, (freePhotos.size - 1).coerceAtLeast(0))
        renderFreeReview()
    }

    private fun renderFreeReview() {
        val max = FreePoseGuide.MAX_PHOTOS
        val n = freePhotos.size
        val has = n > 0
        binding.freeTitle.text = if (has) getString(R.string.free_title, freeSelected + 1, max) else getString(R.string.free_title_empty)
        binding.freeRoom.text = if (n < max) getString(R.string.free_room, max - n) else getString(R.string.free_room_full)
        binding.freePreview.visibility = if (has) View.VISIBLE else View.GONE
        binding.freeEmpty.visibility = if (has) View.GONE else View.VISIBLE
        binding.freeEditRow.visibility = if (has) View.VISIBLE else View.INVISIBLE
        binding.freeNextButton.visibility = if (n < max) View.VISIBLE else View.GONE
        binding.freeNextButton.setText(if (has) R.string.free_next else R.string.free_first)
        binding.freeLimit.visibility = if (n < max) View.GONE else View.VISIBLE
        binding.freeUseButton.visibility = if (has) View.VISIBLE else View.GONE
        binding.freeUseButton.text = resources.getQuantityString(R.plurals.free_use, n, n)
        buildFreeStrip()
        binding.freePreview.setImageDrawable(null)
        if (has) {
            val file = freePhotos[freeSelected]
            analysisExecutor.execute {
                val big = Photos.loadUpright(file, 1400)
                runOnUiThread {
                    if (!isDestroyed && phase == Phase.FREE_REVIEW && freePhotos.getOrNull(freeSelected) == file) {
                        binding.freePreview.setImageBitmap(big)
                    }
                }
            }
        }
    }

    /** The five slots: each photo taken (tap to look at it), the one shown outlined; then dashed empty slots. */
    private fun buildFreeStrip() {
        val strip = binding.freeStrip
        strip.removeAllViews()
        val d = resources.displayMetrics.density
        for (i in 0 until FreePoseGuide.MAX_PHOTOS) {
            val slot = FrameLayout(this)
            val params = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f)
            if (i > 0) params.marginStart = (8 * d).roundToInt()
            val file = freePhotos.getOrNull(i)
            if (file != null) {
                slot.setBackgroundResource(R.drawable.bg_free_thumb)
                slot.clipToOutline = true
                val picture = ImageView(this).apply {
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    contentDescription = getString(R.string.free_title, i + 1, FreePoseGuide.MAX_PHOTOS)
                }
                slot.addView(picture, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
                if (i == freeSelected) slot.foreground = ContextCompat.getDrawable(this, R.drawable.bg_free_thumb_on)
                slot.setOnClickListener {
                    freeSelected = i
                    renderFreeReview()
                }
                val cached = freeThumbs[file.path]
                if (cached != null) picture.setImageBitmap(cached) else analysisExecutor.execute {
                    val small = Photos.loadUpright(file, 240) ?: return@execute
                    runOnUiThread {
                        freeThumbs[file.path] = small
                        if (!isDestroyed) picture.setImageBitmap(small)
                    }
                }
            } else {
                slot.setBackgroundResource(R.drawable.bg_free_thumb_empty)
                if (i == freePhotos.size) {                  // the next free slot: a "+" that takes the next pose
                    slot.addView(TextView(this).apply {
                        text = "+"
                        textSize = 22f
                        setTextColor(ContextCompat.getColor(this@GuidedCaptureActivity, R.color.home_text_secondary))
                        gravity = android.view.Gravity.CENTER
                    }, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
                    slot.contentDescription = getString(R.string.free_next)
                    slot.setOnClickListener { startFreePhoto(freePhotos.size) }
                }
            }
            strip.addView(slot, params)
        }
    }

    /** Removes photo [index]; the ones after it move up. */
    private fun deleteFree(index: Int) {
        val file = freePhotos.getOrNull(index) ?: return
        freePhotos.removeAt(index)
        freeThumbs.remove(file.path)
        file.delete()
        showFreeReview(minOf(index, freePhotos.size - 1))
    }

    /** Done: the free poses, in order, go on to be sorted into views and checked, as uploaded photos are. */
    private fun finishFree() {
        val dir = sessionDir
        val photos = ArrayList(freePhotos)
        freePhotos.clear()
        freeThumbs.clear()
        showSetup()
        if (dir == null || photos.isEmpty()) return
        for ((i, file) in photos.withIndex()) {
            val pick = UploadSortActivity.pickFile(dir, i)
            if (!file.renameTo(pick)) file.copyTo(pick, overwrite = true)
        }
        // Already guided and looked over: the check screen only shows itself if none faces the camera.
        startActivity(Intent(this, UploadCheckActivity::class.java).putExtra(UploadCheckActivity.EXTRA_DIR, dir.absolutePath)
            .putExtra(UploadCheckActivity.EXTRA_AUTO, true))
    }

    private fun showReview() {
        phase = Phase.REVIEW
        binding.overlay.show(null, "", 0, CaptureGuide.ALL_TAKEN, CaptureGuide.VIEWS, outline = false)
        binding.reviewPanel.visibility = View.VISIBLE
        val dir = sessionDir ?: return
        val pictures = ArrayList<ImageView>()
        for (row in listOf(binding.reviewRowTop, binding.reviewRowBottom)) {
            row.removeAllViews()
            repeat(CaptureGuide.VIEWS / 2) {
                val picture = ImageView(this).apply { scaleType = ImageView.ScaleType.CENTER_CROP }
                val margin = (3 * resources.displayMetrics.density).roundToInt()
                row.addView(picture, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply { setMargins(margin, margin, margin, margin) })
                pictures += picture
            }
        }
        analysisExecutor.execute {
            for ((i, view) in Photos.VIEWS.withIndex()) {
                val small = Photos.loadUpright(Photos.file(dir, view), 700)
                runOnUiThread { if (!isDestroyed) pictures[i].setImageBitmap(small) }
            }
        }
    }

    private fun usePhotos() {
        val dir = sessionDir ?: return
        openProfile(dir)
        showSetup()
    }

    private fun openProfile(dir: File) {
        startActivity(Intent(this, PhotoProfileActivity::class.java).putExtra(EXTRA_PHOTOS_DIR, dir.absolutePath))
    }

    // ------------------------------------------------------------------------- photos from the gallery

    /** Says how to choose the photos, then opens the picker. */
    private fun askForPhotos() {
        com.google.android.material.dialog.MaterialAlertDialogBuilder(this, R.style.OwnDialog)
            .setTitle(R.string.capture_upload_title).setMessage(R.string.capture_upload_steps)
            .setPositiveButton(R.string.capture_upload_choose) { _, _ ->
                photoPicker.launch(androidx.activity.result.PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            }
            .setNegativeButton(R.string.engine_cancel, null).show()
    }

    /**
     * Makes a capture from photos chosen in the gallery, in any order: each is turned upright, made no
     * bigger than a captured view and kept under the order it was picked in; [UploadSortActivity] then
     * sorts them into views by which way the person faces, to be checked. There is no eye spacing measured
     * at the phone, so measurements use an average one, and the profile screen says so.
     */
    private fun useUploaded(chosen: List<android.net.Uri>) {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = File(getExternalFilesDir(null), "$PHOTOS_DIR/upload_$stamp").apply { mkdirs() }
        Toast.makeText(this, R.string.capture_upload_working, Toast.LENGTH_SHORT).show()
        analysisExecutor.execute {
            val saved = try {
                var kept = 0
                for (uri in chosen.take(MAX_UPLOAD)) {
                    val raw = File(dir, "incoming.raw")
                    contentResolver.openInputStream(uri)?.use { input -> raw.outputStream().use { input.copyTo(it) } }
                    val upright = Photos.loadUpright(raw, 1600)
                    raw.delete()
                    if (upright != null) {
                        FileOutputStream(UploadSortActivity.pickFile(dir, kept++)).use { upright.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                    }
                }
                kept > 0
            } catch (e: Exception) {
                Log.e(TAG, "Could not read the chosen photos", e)
                false
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                if (saved) startActivity(Intent(this, UploadCheckActivity::class.java).putExtra(UploadCheckActivity.EXTRA_DIR, dir.absolutePath)) else {
                    dir.deleteRecursively()
                    Toast.makeText(this, R.string.capture_upload_failed, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    /** The newest earlier capture that has all its pictures, or null. */
    private fun lastCapture(): File? = File(getExternalFilesDir(null), PHOTOS_DIR).listFiles()
        ?.filter { it.isDirectory && Photos.usable(it) }?.maxByOrNull { it.name }

    // ------------------------------------------------------------------------------ the camera

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                cameraProvider = future.get()
                bindCamera()
            } catch (e: Exception) {
                Log.e(TAG, "Camera could not be started", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /**
     * Binds the preview, the frames for the pose model and the photo taker to the chosen camera, front or back.
     * Either way the frames and the photos are the camera's picture as it is, not mirrored, so the pose model and
     * the turns work the same; only the front camera's preview is mirrored (PreviewView does that itself).
     */
    private fun bindCamera() {
        val provider = cameraProvider ?: return
        val hasBack = runCatching { provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) }.getOrDefault(false)
        val hasFront = runCatching { provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) }.getOrDefault(false)
        val back = (useBackCamera && hasBack) || !hasFront
        try {
            val preview = Preview.Builder().build().also { it.surfaceProvider = binding.previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(ResolutionSelector.Builder()
                    .setResolutionStrategy(ResolutionStrategy(FRAME_SIZE, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExecutor, ::analyze)
            val capture = ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).build()
            // Not unbindAll(): the live try-on's own camera use is left bound, so it comes back when this screen
            // closes. Only this screen's own uses are let go before binding to the other camera.
            if (boundUseCases.isNotEmpty()) provider.unbind(*boundUseCases)
            provider.bindToLifecycle(this,
                if (back) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA,
                preview, analysis, capture)
            boundUseCases = arrayOf(preview, analysis, capture)
            imageCapture = capture
        } catch (e: Exception) {
            Log.e(TAG, "Camera could not be started", e)
        }
        useBackCamera = back
        binding.cameraSwitchButton.visibility = if (hasBack && hasFront) View.VISIBLE else View.GONE
        binding.cameraSwitchButton.setText(if (back) R.string.camera_use_front else R.string.camera_use_back)
        binding.cameraSwitchButton.contentDescription =
            getString(if (back) R.string.camera_switch_to_front else R.string.camera_switch_to_back)
        showSetupStatus()
    }

    /** Front to back camera or back to front, kept for next time. */
    private fun switchCamera() {
        useBackCamera = !useBackCamera
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putBoolean(PREF_BACK_CAMERA, useBackCamera).apply()
        bindCamera()
    }

    /** Runs on [analysisExecutor]: one frame through the pose model and the guide. */
    private fun analyze(imageProxy: ImageProxy) {
        try {
            if ((phase == Phase.SETUP || phase == Phase.FREE_READY) && faceIpdMm.isNaN()) measureFace(toUpright(imageProxy))
            if (phase != Phase.GUIDING) return
            if (mode == Mode.FREE) {
                analyzeFree(toUpright(imageProxy))
                return
            }
            val upright = toUpright(imageProxy)
            val result = poseDetector?.detect(upright, SystemClock.uptimeMillis())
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
                if (frameCount++ % LIGHT_EVERY_FRAMES == 0) tooDark = faceLuma(upright) < MIN_FACE_LUMA
            }
            val aspect = upright.width.toFloat() / upright.height
            val guidance = synchronized(guide) {
                guide.update(if (found) imagePoints else null, if (found) worldPoints else null, aspect,
                    SystemClock.uptimeMillis(), tooDark)
            }
            // A view of the turn is this very frame: keep it before the next one overwrites it.
            if (guidance.grab >= 0) saveFrame(upright, guidance.grab)
            runOnUiThread { render(guidance) }
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis failed", e)
        } finally {
            imageProxy.close()
        }
    }

    private fun saveFrame(frame: Bitmap, view: Int) {
        val dir = sessionDir ?: return
        FileOutputStream(Photos.file(dir, Photos.VIEWS[view])).use { frame.compress(Bitmap.CompressFormat.JPEG, FRAME_JPEG_QUALITY, it) }
    }

    /**
     * The camera's frame turned upright - and not mirrored: see the class comment. Both bitmaps are
     * kept and reused, as the live try-on does, so no memory is handed out per frame.
     */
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

    /**
     * While the wearer is at the phone, reads how far apart their eyes are from the width of an iris
     * (see [BodyMeasure]); across the room an iris is too small to measure. Analysis thread.
     */
    private fun measureFace(frame: Bitmap) {
        val points = faceTracker?.detect(frame, SystemClock.uptimeMillis()) ?: return
        fun px(a: Int, b: Int) = hypot((points[a * 3] - points[b * 3]) * frame.width, (points[a * 3 + 1] - points[b * 3 + 1]) * frame.height)
        // Each iris has four points round it; its width is the larger of the two distances across.
        val iris = (maxOf(px(469, 471), px(470, 472)) + maxOf(px(474, 476), px(475, 477))) / 2
        if (iris < MIN_IRIS_PX) return
        val spacing = BodyMeasure.ipdMm(iris, px(IRIS_A, IRIS_B))
        if (spacing !in 50f..78f) return
        faceReadings += spacing
        if (faceReadings.size >= FACE_READINGS) faceIpdMm = faceReadings.sorted()[faceReadings.size / 2]
    }

    /** The mean brightness of the face, 0..255, from a few dozen pixels round the nose. */
    private fun faceLuma(frame: Bitmap): Float {
        val cx = imagePoints[CaptureGuide.NOSE * CaptureGuide.STRIDE] * frame.width
        val cy = imagePoints[CaptureGuide.NOSE * CaptureGuide.STRIDE + 1] * frame.height
        val shoulders = abs(imagePoints[CaptureGuide.LEFT_SHOULDER * CaptureGuide.STRIDE] -
            imagePoints[CaptureGuide.RIGHT_SHOULDER * CaptureGuide.STRIDE]) * frame.width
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

    // --------------------------------------------------------------- showing and saying a verdict

    private fun render(g: Guidance) {
        if (phase != Phase.GUIDING) return
        val now = SystemClock.uptimeMillis()
        val text = if (g.prompt == Prompt.COUNTING && g.count == 0) getString(R.string.capture_taking) else words(g.prompt)
        val turning = g.taken != 0
        binding.overlay.show(g.level, text, g.count, g.taken, CaptureGuide.VIEWS, outline = g.taken == 0 && g.level != Level.READY,
            turning = turning, lit = if (g.taken == 0) PoseFigure.partFor(g.prompt) else FigurePart.NONE)
        binding.debugText.text = if (g.turnDeg.isNaN()) "no body" else
            String.format(Locale.US, "turn %.0f°  fill %.2f  %s", g.turnDeg, g.fill, g.prompt.name.lowercase(Locale.US))

        // Each view of the turn is counted out loud, with a beep a little higher each time and a green flash:
        // a wearer facing away from the phone hears how far round they are, and "stop" at the end.
        if (g.grab >= 0) {
            val had = Integer.bitCount(g.taken)
            binding.overlay.pulse()
            if (g.prompt != Prompt.DONE) {
                beeper.progress(had)
                say(resources.getStringArray(R.array.capture_counts)[had - 1], key = null)
                // The count is the instruction for now: no reminder to keep turning just after it.
                pendingKey = null
                quietUntilMs = now + COUNT_QUIET_MS
            }
        }
        if (g.prompt == Prompt.DONE) {
            beeper.done()
            say(getString(R.string.capture_all_done), key = null)
            showReview()
            return
        }
        if (g.count > 0) {
            if (g.count != lastCount) {
                lastCount = g.count
                say(getString(when (g.count) { 3 -> R.string.capture_count_3; 2 -> R.string.capture_count_2; else -> R.string.capture_count_1 }), key = null)
            }
            return
        }
        lastCount = 0
        if (g.capture) {
            takeFrontPhoto()
            return
        }
        if (g.prompt == Prompt.COUNTING) return

        // The front photo is where the room or the phone's aim can be wrong: say what else to try.
        if (g.taken == 0 && now - helpSaidAtMs > HELP_AFTER_MS && now >= quietUntilMs &&
            (g.prompt == Prompt.NO_PERSON || g.prompt == Prompt.MOVE_AWAY)
        ) {
            helpSaidAtMs = now
            say(getString(R.string.capture_voice_help), key = "help")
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
        val repeat = if (g.prompt == Prompt.TURN_SLOWLY) TURN_REPEAT_MS else REPEAT_MS
        if (key == spokenKey && now - spokenAtMs < repeat) return
        say(if (g.prompt == Prompt.TURN_SLOWLY) getString(R.string.capture_turning) else text, key)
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
        Prompt.DONE -> R.string.capture_all_done
    })

    // ------------------------------------------------------------------------------ the front photo

    private fun takeFrontPhoto() {
        val capture = imageCapture
        val dir = sessionDir
        if (capture == null || dir == null) {
            synchronized(guide) { guide.onCaptureFailed() }
            return
        }
        val file = Photos.file(dir, Photos.FRONT)
        capture.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    if (isDestroyed || phase != Phase.GUIDING) return
                    shutter.play(MediaActionSound.SHUTTER_CLICK)
                    binding.overlay.flash()
                    val now = SystemClock.uptimeMillis()
                    synchronized(guide) { guide.onCaptured(now) }
                    // "Good" and the turn in one breath; then quiet while they start it.
                    say(getString(R.string.capture_good) + " " + getString(R.string.capture_turn_slowly), key = Prompt.TURN_SLOWLY.name)
                    pendingKey = spokenKey
                    pendingSinceMs = now
                    quietUntilMs = now + AFTER_PHOTO_QUIET_MS
                }

                override fun onError(e: ImageCaptureException) {
                    Log.e(TAG, "Front photo failed", e)
                    synchronized(guide) { guide.onCaptureFailed() }
                    if (phase == Phase.GUIDING) say(getString(R.string.capture_failed), key = "failed")
                }
            })
    }

    // ------------------------------------------------------------------ the phone's tilt and volume

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_ACCELEROMETER) return
        if (gravityPrimed) {
            for (i in 0..2) gravity[i] += 0.15f * (event.values[i] - gravity[i])
        } else {
            event.values.copyInto(gravity, 0, 0, 3)
            gravityPrimed = true
        }
        val now = SystemClock.uptimeMillis()
        if (phase == Phase.FREE_READY && now - statusShownAtMs > 300) {
            statusShownAtMs = now
            showSetupStatus()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /**
     * The "Before you start" card: each check a row with a tick (done) or a "!" (still to do), what it is in
     * words and what to do, and a summary at the top ("2 of 3 ready", then "All set" with the card edged green).
     * Colour is only a help: the icon and the words say it on their own.
     */
    private fun showSetupStatus() {
        if (!::binding.isInitialized || phase != Phase.FREE_READY) return
        var upright = false
        if (gravityPrimed) {
            // Upright in the hand or on a stand, the pull of gravity runs down the phone's long side.
            val length = hypot(hypot(gravity[0], gravity[1]), gravity[2]).coerceAtLeast(1e-3f)
            val offUpright = Math.toDegrees(acos((gravity[1] / length).coerceIn(-1f, 1f)).toDouble()).toFloat()
            upright = offUpright <= MAX_TILT_DEG
            setCheck(binding.tiltRow, upright,
                getString(if (upright) R.string.check_tilt_done else R.string.check_tilt_todo),
                when {
                    upright -> getString(R.string.check_tilt_done_detail)
                    abs(gravity[0]) > abs(gravity[2]) -> getString(R.string.check_tilt_sideways)
                    gravity[2] > 0 -> getString(R.string.check_tilt_back, offUpright.roundToInt())
                    else -> getString(R.string.check_tilt_forward, offUpright.roundToInt())
                })
        } else {
            setCheck(binding.tiltRow, false, getString(R.string.check_tilt_todo), getString(R.string.check_tilt_waiting))
        }
        // The volume is turned to full when guiding starts (FullVolume): nothing to do, so it is always ticked.
        setCheck(binding.volumeRow, true, getString(R.string.check_volume_title), getString(R.string.check_volume_detail))
        val measured = !faceIpdMm.isNaN()
        // With the back camera the wearer cannot look at the screen: the phone is brought up to their face.
        setCheck(binding.faceRow, measured,
            getString(when {
                measured -> R.string.check_face_done
                useBackCamera -> R.string.check_face_todo_back
                else -> R.string.check_face_todo
            }),
            getString(when {
                measured -> R.string.check_face_done_detail
                useBackCamera -> R.string.check_face_todo_back_detail
                else -> R.string.check_face_todo_detail
            }))

        val done = listOf(upright, true, measured).count { it }
        val all = done == 3
        binding.checksSummary.text = if (all) getString(R.string.checks_all_set) else getString(R.string.checks_count, done, 3)
        binding.checksSummary.setBackgroundResource(if (all) R.drawable.bg_own_badge_ok else R.drawable.bg_own_badge_warn)
        binding.checksSummary.setTextColor(ContextCompat.getColor(this, if (all) R.color.own_ok else R.color.own_warn))
        binding.checksCard.strokeColor = ContextCompat.getColor(this, if (all) R.color.own_ok else R.color.home_card_stroke)
    }

    private fun setCheck(row: com.shahryar.virtualtryon.databinding.ItemCheckRowBinding, done: Boolean, title: String, detail: String) {
        row.checkIcon.setImageResource(if (done) R.drawable.ic_check_done else R.drawable.ic_check_todo)
        row.checkTitle.text = title
        row.checkDetail.text = detail
        row.root.contentDescription = (if (done) "Done: " else "To do: ") + title + ". " + detail
    }
}
