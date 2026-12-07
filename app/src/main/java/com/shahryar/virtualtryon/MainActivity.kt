package com.shahryar.virtualtryon

import android.Manifest
import android.content.ContentValues
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import java.text.SimpleDateFormat
import java.util.Date
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.enableEdgeToEdge
import android.content.Intent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import com.shahryar.virtualtryon.databinding.ActivityMainBinding
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * M1 — pose detection over the live camera stream.
 *
 * The M0 harness is unchanged underneath: FPS and latency are still measured around the whole
 * analyzer callback, so the numbers on screen now include the real cost of inference.
 */
class MainActivity : AppCompatActivity() {

    private companion object {
        const val TAG = "VTO"
        /** Where the Glasses try-on look (3D or the simple drawing) is remembered. */
        const val GLASSES_PREFS = "glasses"
        const val GLASSES_3D = "look3d"
        /** How often Live try-on's fit check is brought up to date, ms. */
        const val LIVE_FIT_MS = 700L

        /**
         * Live try-on's second mode is Live AI (every picture dressed by the AI, LiveAi) in place of Real look (a
         * dressed photo cut into parts moved with the body, RealLook - kept, but off: the supervisor found it broken).
         */
        const val LIVE_AI = true

        /**
         * Live AI shows the camera live with the AI-worn clothes kept on the body (smooth, option 2) - or, false,
         * each AI picture whole, full screen (the first version: it looked like a slideshow).
         */
        const val LIVE_AI_SMOOTH = true

        /** Live AI sends a frame only when the body moves slower than this, shoulder widths a second (no blur). */
        const val LIVE_AI_STILL = 0.6f

        /** Live AI: the camera meters its exposure on the body this often, and brightens by this much (EV). */
        const val LIVE_AI_METER_MS = 1400L
        const val LIVE_AI_EV = 0.5
        const val STATS_INTERVAL_MS = 250L
        const val PERF_LOG_INTERVAL_MS = 2000L

        /**
         * Frame rate floor requested from the camera's auto-exposure controller.
         *
         * This device advertises [10,10] [15,15] [5,20] [15,20] [20,20] [5,30] [30,30] — nothing
         * between 20 and 30, so anything in 21..30 selects [30,30] and 20 selects [20,20].
         * [30,30] caps exposure at ~33 ms, which fixed a lighting-dependent 18-24.5 FPS swing on
         * the front camera at the cost of a darker image. If detection struggles in dim rooms,
         * dropping to 20 buys a 50 ms exposure but leaves no frame-rate margin at all.
         */
        const val TARGET_MIN_FPS = 24

        /** How long a face-shape result, or a stop, stays on screen, ms. */
        const val PROMPT_RESULT_MS = 8000L

        /** How long a face-shape result shows before the profile screen that asked for it reopens, ms. */
        const val PROFILE_RETURN_MS = 2500L
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var analysisExecutor: ExecutorService

    private val perf = PerfMonitor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var lensFacing = CameraSelector.LENS_FACING_FRONT
    private var appliedFpsRange: Range<Int>? = null

    /** Touched only on [analysisExecutor], which is single-threaded, so access is serialised. */
    private var poseDetector: PoseDetector? = null

    /** Face Mesh, created the first time glasses are worn. Analysis thread only. */
    private var faceTracker: FaceTracker? = null

    /** Whether glasses are worn (M5): Face Mesh runs only then. */
    @Volatile private var glassesOn = false

    /** The pairs the Glasses button steps through after "off", from the glasses catalog. */
    private var glassesPairs: List<GlassesPair> = emptyList()

    /** Which of [glassesPairs] is worn, -1 for none. With no catalog, 0 is the built-in pair. UI thread only. */
    private var glassesIndex = -1

    /** Whether the face shape is being measured (M7): Face Mesh runs then too. */
    @Volatile private var measuringFace = false

    /** Gathers the face-shape frames. Analysis thread only. */
    private val faceMeter = FaceShapeMeter()

    private lateinit var profileStore: ProfileStore

    /** Hides the face-shape result a while after it is shown. */
    private val hidePrompt = Runnable { binding.promptText.visibility = View.GONE }

    /** Whether the profile screen asked for this measurement, and so opens again after it. UI thread only. */
    private var profileAwaitsFace = false

    private val profileScreen = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == ProfileActivity.RESULT_MEASURE_FACE) startMeasuringFace(forProfile = true)
    }

    private val openProfile = Runnable { profileScreen.launch(Intent(this, ProfileActivity::class.java)) }

    /** The suggestions screen (M7): comes back with what to try on, or asking for a face measurement. */
    private val suggestionsScreen = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        when (result.resultCode) {
            RESULT_OK -> result.data?.let(::tryOn)
            ProfileActivity.RESULT_MEASURE_FACE -> startMeasuringFace(forProfile = true)
        }
    }
    private var sourceBitmap: Bitmap? = null
    private var uprightBitmap: Bitmap? = null
    private var uprightCanvas: Canvas? = null
    private val transform = Matrix()
    private val transformedBounds = RectF()
    private val blitPaint = Paint().apply {
        isFilterBitmap = false
        isAntiAlias = false
    }
    /**
     * Measured on this device rather than assumed. On the Infinix Hot 40 Pro (Helio G99,
     * Mali-G57 MC2) the CPU delegate runs inference in 39.9 ms against the GPU's 46.5 ms —
     * the GPU is 14% slower, not faster. The MediaPipe log explains why: OpenCL fails to load
     * and the delegate falls back to an ICD loader path that evidently accelerates nothing.
     *
     * The on-screen toggle still switches at runtime, so the comparison stays reproducible.
     */
    private var requestedDelegate = Delegate.CPU

    /**
     * Whether to ask the model for the person mask, which real garments are fitted to. On by
     * default: measured on device it adds about 2.4 ms to inference, and unpacking and measuring
     * it about 0.4 ms. The on-screen toggle stays so the cost can be re-measured A/B; with it off,
     * garments keep the photo's own proportions.
     */
    private var requestedMasks = true

    /** The catalog's upper-body garments, which the Top button steps through. */
    private var tops: List<Garment> = emptyList()

    /** The catalog's lower-body garments, which the Bottom button steps through (M4). */
    private var bottoms: List<Garment> = emptyList()
    private val garmentLayers = mutableMapOf<String, GarmentLayers>()

    /** Index into [tops]; -1 wears no top. */
    private var selectedTop = -1

    /** Index into [bottoms]; -1 wears no bottom. */
    private var selectedBottom = -1

    @Volatile private var garmentCount = 0

    // --- Live try-on (Quick preview): the clothes drawn on the wearer live, picked from a row at the bottom.
    private enum class LiveTab { TOPS, BOTTOMS, GLASSES }

    /** Live try-on is open: the home cards hidden, the live top bar and picker shown. UI thread only. */
    private var liveMode = false
    private var liveTab = LiveTab.TOPS

    // The fit check in Live try-on: the wearer measured live (to their height), Photo try-on's measurements
    // while that is not ready, and what is shown, so the line is only rebuilt when it changes.
    private val liveFit = LiveFitMeter()
    @Volatile private var liveFitHeight: Float? = null
    private var liveSavedBody: FitBody? = null
    private var liveFitShown: String? = null
    private val liveFitTick = object : Runnable {
        override fun run() {
            if (!liveMode) return
            renderLiveFit()
            if (realMode && LIVE_AI && liveAi.active && SystemClock.uptimeMillis() - meteredAt > LIVE_AI_METER_MS) meterOnBody()
            binding.liveFit.postDelayed(this, LIVE_FIT_MS)
        }
    }
    /** The live buttons hidden by a tap on the picture, for a clear look. */
    private var liveChromeHidden = false
    /** Small pictures for the picker, by garment id (decoded once, off the UI and camera threads). */
    private val liveThumbs = mutableMapOf<String, Bitmap?>()
    private val thumbExecutor = Executors.newSingleThreadExecutor()
    private val leaveLive = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = closeLive()
    }

    // --- Glasses try-on: frames on the face live, ranked by the face shape (measured here) with "Suits you".

    /** Glasses try-on is open: the home cards hidden, its face card and frames shown. UI thread only. */
    private var glassesMode = false
    private var glassesChromeHidden = false
    /** The pairs in the order shown (best for the face first), as indexes into [glassesPairs]; [0] alone is the
     *  built-in pair when there is no catalogue. */
    private var glassesOrder: List<Int> = emptyList()
    /** The pairs whose frame shape suits the profile's face shape. */
    private var glassesSuit: Set<Int> = emptySet()
    private val frameIcons = HashMap<Int, Bitmap>()
    /** While measuring: what to tell the wearer, and how far it has got (percent). */
    private var glassesMeasurePrompt: String? = null
    private var glassesMeasureProgress = 0
    private val leaveGlasses = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = closeGlasses()
    }

    /** Real look (a dressed photo of the wearer, moving with them) rather than Quick preview. UI thread only. */
    private var realMode = false
    private lateinit var realLook: RealLook

    // Live AI: the controller, which of the two picture views holds the newest, the newest, and whether it is shown
    // (the analysis thread then feeds the small live camera).
    private lateinit var liveAi: LiveAi
    /** The camera as bound, for Live AI's exposure on the body. */
    private var camera: androidx.camera.core.Camera? = null
    private var meteredAt = 0L
    private var aiNewestOnFront = false
    private var aiPicture: Bitmap? = null
    @Volatile private var liveAiShowing = false
    private var thumbCount = 0
    @Volatile private var activeDelegate = "loading"
    @Volatile private var masksActive = false

    /** Analysis thread only. */
    private val bodyWidth = BodyWidthMeter()
    private var lastPerfLogAtMs = 0L
    @Volatile private var poseTracked = false
    @Volatile private var frameWidth = 0
    @Volatile private var frameHeight = 0
    private var lastStatsAtMs = 0L

    private val cameraPermissionRequest = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            binding.permissionPanel.visibility = View.GONE
            startCamera()
        } else {
            binding.permissionPanel.visibility = View.VISIBLE
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        // The glasses with real materials, by the 3D engine; it starts the first time glasses are worn.
        if (GlassesScene.ENABLED) binding.overlayView.glassesScene = GlassesScene(binding.glassesView)
        binding.overlayView.glassesIn3D = getSharedPreferences(GLASSES_PREFS, MODE_PRIVATE).getBoolean(GLASSES_3D, true)

        // OverlayView reproduces this scale type when mapping landmarks. Set explicitly rather
        // than relying on the default, because the two have to agree.
        binding.previewView.scaleType = PreviewView.ScaleType.FILL_CENTER

        ViewCompat.setOnApplyWindowInsetsListener(binding.topBar) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.updatePadding(top = bars.top, left = bars.left, right = bars.right)
            insets
        }
        // The home cards sit above the navigation bar: its height is added to the panel's own bottom padding.
        val homeBottom = binding.homePanel.paddingBottom
        val homeSide = binding.homePanel.paddingLeft
        ViewCompat.setOnApplyWindowInsetsListener(binding.homePanel) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.updatePadding(left = homeSide + bars.left, right = homeSide + bars.right, bottom = homeBottom + bars.bottom)
            insets
        }

        // Live try-on's bars: the status bar's height above the top one, the navigation bar's below the picker.
        val liveTop = binding.liveTopBar.paddingTop
        ViewCompat.setOnApplyWindowInsetsListener(binding.liveTopBar) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.updatePadding(top = liveTop + bars.top)
            insets
        }
        val liveBottom = binding.livePanel.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(binding.livePanel) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.updatePadding(left = bars.left, right = bars.right, bottom = liveBottom + bars.bottom)
            insets
        }

        analysisExecutor = Executors.newSingleThreadExecutor()

        binding.switchButton.setOnClickListener { toggleLens() }
        binding.delegateButton.setOnClickListener { toggleDelegate() }
        binding.maskButton.setOnClickListener { toggleMasks() }
        val modes = OverlayView.FitMode.values()
        binding.topFitButton.setOnClickListener {
            binding.overlayView.topFitMode = modes[(binding.overlayView.topFitMode.ordinal + 1) % modes.size]
            updateFitButtons()
        }
        binding.bottomFitButton.setOnClickListener {
            binding.overlayView.bottomFitMode = modes[(binding.overlayView.bottomFitMode.ordinal + 1) % modes.size]
            updateFitButtons()
        }
        binding.topButton.setOnClickListener {
            if (tops.isEmpty()) return@setOnClickListener
            selectedTop = if (selectedTop + 1 >= tops.size) -1 else selectedTop + 1
            updateGarmentButtons()
            wear(OverlayView.Slot.TOP)
        }
        binding.bottomButton.setOnClickListener {
            if (bottoms.isEmpty()) return@setOnClickListener
            selectedBottom = if (selectedBottom + 1 >= bottoms.size) -1 else selectedBottom + 1
            updateGarmentButtons()
            wear(OverlayView.Slot.BOTTOM)
        }
        binding.skeletonButton.setOnClickListener {
            binding.overlayView.showSkeleton = !binding.overlayView.showSkeleton
            updateSkeletonButton()
        }
        // A tap on the picture hides the stats and every button, for a clear look at the garments,
        // and the next tap brings them back. The buttons sit above the overlay, so a tap on one
        // still reaches it; hidden ones take no taps.
        glassesPairs = GlassesShape.catalog(this)
        binding.glassesButton.setOnClickListener {
            val count = maxOf(glassesPairs.size, 1)
            glassesIndex = if (glassesIndex + 1 >= count) -1 else glassesIndex + 1
            binding.overlayView.glassesPair = glassesPairs.getOrNull(glassesIndex)
            glassesOn = glassesIndex >= 0
            updateGlassesButton()
        }
        profileStore = ProfileStore(this)
        binding.profileButton.setOnClickListener { openProfile.run() }
        binding.suggestionsButton.setOnClickListener {
            suggestionsScreen.launch(Intent(this, SuggestionsActivity::class.java))
        }
        // The Photo Try-On module is a screen of its own; Back returns here.
        binding.photoTryOnButton.setOnClickListener {
            startActivity(Intent(this, com.shahryar.virtualtryon.phototryon.GuidedCaptureActivity::class.java))
        }
        // The Video Try-On module is a screen of its own too; Back returns here.
        binding.videoTryOnButton.setOnClickListener {
            startActivity(Intent(this, com.shahryar.virtualtryon.videotryon.VideoCaptureActivity::class.java))
        }
        // "Your own clothes": a garment the wearer photographs, dressed on them; a screen of its own as well.
        binding.ownClothesButton.setOnClickListener {
            startActivity(Intent(this, com.shahryar.virtualtryon.ownclothes.OwnSetupActivity::class.java))
        }
        // Live try-on: the camera picture with the clothes drawn on, in this screen (the camera already runs here).
        binding.liveTryOnButton.setOnClickListener { openLive() }
        binding.liveBack.setOnClickListener { if (glassesMode) closeGlasses() else closeLive() }
        // Glasses try-on: the same camera and face tracking, its own picker; the top bar is Live try-on's.
        binding.glassesTryOnButton.setOnClickListener { openGlasses() }
        binding.glassesFaceButton.setOnClickListener { toggleGlassesMeasure() }
        onBackPressedDispatcher.addCallback(this, leaveGlasses)
        val glassesBottom = binding.glassesPanel.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(binding.glassesPanel) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.updatePadding(left = bars.left, right = bars.right, bottom = glassesBottom + bars.bottom)
            insets
        }
        binding.liveSwitch.setOnClickListener { toggleLens() }
        binding.liveSnapshot.setOnClickListener { saveSnapshot() }
        binding.glassesLook.setOnClickListener { toggleGlassesLook() }
        binding.liveTabTops.setOnClickListener { showLiveTab(LiveTab.TOPS) }
        binding.liveTabBottoms.setOnClickListener { showLiveTab(LiveTab.BOTTOMS) }
        binding.liveTabGlasses.setOnClickListener { showLiveTab(LiveTab.GLASSES) }
        realLook = RealLook(this, binding.overlayView, binding.previewView) { renderReal() }
        liveAi = LiveAi(this,
            grab = {
                val frame = binding.previewView.bitmap
                val pose = binding.overlayView.poseInView()
                if (frame != null && pose != null) frame to pose else null
            },
            still = { binding.overlayView.bodySpeed < LIVE_AI_STILL },
            onPicture = { showAiPicture(it) },
            onGarment = { garment ->
                if (liveMode && realMode) binding.overlayView.setLiveGarment(garment)
                renderReal()
            },
            onChange = {
                exposeForLiveAi(liveAi.active)
                renderReal()
            },
            smooth = LIVE_AI_SMOOTH)
        if (LIVE_AI) binding.liveModeReal.setText(R.string.live_mode_ai)
        binding.liveAiCamera.clipToOutline = true
        binding.liveAiLayer.setOnClickListener {
            liveChromeHidden = !liveChromeHidden
            showLiveChrome()
        }
        binding.liveModeQuick.setOnClickListener { setRealMode(false) }
        binding.liveModeReal.setOnClickListener { setRealMode(true) }
        binding.liveDressButton.setOnClickListener {
            if (LIVE_AI) {
                if (liveAi.active) liveAi.stop() else liveAi.start()
                renderReal()
                return@setOnClickListener
            }
            when (realLook.phase) {
                RealLook.Phase.POSING, RealLook.Phase.DRESSING -> realLook.stop()
                else -> realLook.start()
            }
        }
        onBackPressedDispatcher.addCallback(this, leaveLive)
        binding.faceShapeButton.setOnClickListener {
            if (measuringFace) {
                profileAwaitsFace = false
                stopMeasuringFace(getString(R.string.face_prompt_stopped))
            } else {
                startMeasuringFace()
            }
        }
        binding.overlayView.setOnClickListener {
            if (glassesMode) {
                glassesChromeHidden = !glassesChromeHidden
                showGlassesChrome()
                return@setOnClickListener
            }
            if (liveMode) {
                liveChromeHidden = !liveChromeHidden
                showLiveChrome()
                return@setOnClickListener
            }
            binding.topBar.visibility =
                if (binding.topBar.visibility == View.VISIBLE) View.INVISIBLE else View.VISIBLE
        }
        binding.grantButton.setOnClickListener {
            cameraPermissionRequest.launch(Manifest.permission.CAMERA)
        }

        updateDelegateButton()
        updateMaskButton()
        updateFitButtons()
        updateGarmentButtons()
        updateGlassesButton()
        updateSkeletonButton()
        renderStats(0.0, 0.0, 0, 0)
        loadGarments()
        loadDetector()

        if (hasCameraPermission()) {
            startCamera()
        } else {
            binding.permissionPanel.visibility = View.VISIBLE
            cameraPermissionRequest.launch(Manifest.permission.CAMERA)
        }
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    /**
     * Reads the garment catalog off the analysis thread, since it touches asset files.
     *
     * Rejected garments are logged rather than thrown, so one bad entry cannot stop the app
     * from starting — but the count on screen makes a silent rejection visible immediately.
     */
    private fun loadGarments() {
        analysisExecutor.execute {
            // Photo-only garments are dressed by the AI engines; the Live overlay cannot draw them.
            val loaded = GarmentCatalog.load(this).filter { it.render != RenderKind.PHOTO }
            tops = loaded.filter { it.category == "upper_body" }
            bottoms = loaded.filter { it.category == "lower_body" }
            garmentCount = loaded.size
            Log.i(TAG, "Garment catalog: ${loaded.size} loaded, ${tops.size} tops, ${bottoms.size} bottoms")
            runOnUiThread {
                updateGarmentButtons()
                if (liveMode) {
                    loadLiveThumbs()
                    buildLiveRow()
                }
            }
            loaded.forEach { g ->
                val flag = if (g.isPlaceholder) " [placeholder]" else ""
                Log.i(TAG, "  ${g.id}: ${g.category}, ${g.colourName}, ${g.gender}, " +
                    "${g.parts.size} layers, ${g.anchors.size} anchors, ${g.sizes.size} sizes$flag")
            }
        }
    }

    /**
     * Builds the detector on the analysis thread.
     *
     * Model loading takes long enough to stutter the UI, and running it on the same
     * single-threaded executor as inference means it can never overlap a detect() call.
     */
    private fun loadDetector() {
        analysisExecutor.execute {
            poseDetector?.close()
            val detector = PoseDetector.create(this, requestedDelegate, requestedMasks)
            poseDetector = detector
            activeDelegate = detector.delegateName
            masksActive = detector.masksEnabled
            bodyWidth.reset()
            perf.reset()
            Log.i(TAG, "Pose detector ready on ${detector.delegateName}, masks ${detector.masksEnabled}")
            runOnUiThread {
                updateDelegateButton()
                updateMaskButton()
            }
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                cameraProvider = future.get()
                bindUseCases()
            } catch (e: Exception) {
                Log.e(TAG, "Camera provider unavailable", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun bindUseCases() {
        val provider = cameraProvider ?: return

        val previewBuilder = Preview.Builder()

        appliedFpsRange = chooseAeFpsRange(supportedAeFpsRanges())
        appliedFpsRange?.let { range ->
            Camera2Interop.Extender(previewBuilder).setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,
                range
            )
            Log.i(TAG, "Requested AE target FPS range: $range")
        }

        val preview = previewBuilder.build().also {
            it.surfaceProvider = binding.previewView.surfaceProvider
        }

        // RGBA_8888 so frames can be copied straight into a Bitmap. The default YUV_420_888
        // would need a colour-space conversion on every frame before MediaPipe could use it.
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        analysis.setAnalyzer(analysisExecutor, ::analyze)

        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

        try {
            provider.unbindAll()
            perf.reset()
            camera = provider.bindToLifecycle(this, selector, preview, analysis)
        } catch (e: Exception) {
            Log.e(TAG, "Use case binding failed", e)
        }
    }

    /** Runs on [analysisExecutor]. */
    private fun analyze(imageProxy: ImageProxy) {
        perf.frameStarted()
        try {
            // Staged timing: preparing the bitmap and running the model have entirely
            // different fixes, so one combined number would say a frame is slow without
            // saying which half to attack.
            val startNs = System.nanoTime()
            val upright = toUprightBitmap(imageProxy)
            val preparedNs = System.nanoTime()

            frameWidth = upright.width
            frameHeight = upright.height

            val result = poseDetector?.detect(upright, SystemClock.uptimeMillis())
            val landmarks = result?.landmarks()?.firstOrNull()
            val inferredNs = System.nanoTime()

            perf.recordPrep((preparedNs - startNs) / 1_000_000.0)
            perf.recordInference((inferredNs - preparedNs) / 1_000_000.0)
            val widths = if (masksActive && result != null && !landmarks.isNullOrEmpty()) {
                measureBody(result, landmarks, inferredNs)
            } else {
                bodyWidth.reset()
                null
            }

            poseTracked = !landmarks.isNullOrEmpty()
            if (liveMode) liveFit.measure(landmarks, widths, upright.width, upright.height, liveFitHeight)
            if (liveAiShowing && thumbCount++ % 3 == 0) {
                val thumb = Bitmap.createScaledBitmap(upright, 120, maxOf(1, 120 * upright.height / upright.width), true)
                runOnUiThread { if (liveAiShowing) binding.liveAiCamera.setImageBitmap(thumb) }
            }
            // The room's light, for the clothes to take on (part C): under a millisecond, only while clothes are worn.
            binding.overlayView.setClothesLight(if (binding.overlayView.wantsShading && !landmarks.isNullOrEmpty())
                runCatching { GarmentShading.light(upright, landmarks) }.getOrNull() else null)
            binding.overlayView.setBodyWidths(widths)
            binding.overlayView.setArmWidths(if (widths != null) bodyWidth.lastArms else null)
            binding.overlayView.setLegWidths(bodyWidth.lastLegs)
            val face = if (glassesOn || measuringFace) trackFace(upright) else null
            binding.overlayView.setFace(if (glassesOn) face else null)
            binding.overlayView.setSceneLight(if (glassesOn && face != null) sceneLight(upright, face) else null)
            if (measuringFace) measureFaceShape(face, upright.width, upright.height)
            binding.overlayView.setPose(landmarks, upright.width, upright.height)
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis failed", e)
        } finally {
            perf.frameFinished()
            imageProxy.close()
        }
        publishStatsThrottled()
        logPerfThrottled()
    }

    /**
     * Unpacks the person mask and measures the torso on it; see [BodyWidthMeter].
     *
     * Timed in two parts. Unpacking happens once per frame however little of the mask is read,
     * so if it dominates, the fix is to measure less often rather than to read less.
     */
    private fun measureBody(
        result: PoseLandmarkerResult,
        landmarks: List<NormalizedLandmark>,
        startNs: Long
    ): FloatArray? {
        val mask = result.segmentationMasks().orElse(null)?.firstOrNull() ?: return null
        val values = ByteBufferExtractor.extract(mask).duplicate()
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val unpackedNs = System.nanoTime()
        val widths = if (values.remaining() >= mask.width * mask.height) {
            bodyWidth.measure(values, mask.width, mask.height, landmarks)
        } else null
        perf.recordUnpack((unpackedNs - startNs) / 1_000_000.0)
        perf.recordMeasure((System.nanoTime() - unpackedNs) / 1_000_000.0)
        return widths
    }

    /** One line to logcat every couple of seconds, so A/B runs can be read off without screenshots. */
    private fun logPerfThrottled() {
        val now = SystemClock.elapsedRealtime()
        if (now - lastPerfLogAtMs < PERF_LOG_INTERVAL_MS) return
        lastPerfLogAtMs = now
        Log.i(TAG, String.format(Locale.US,
            "perf fps=%.1f latency=%.1f prep=%.1f infer=%.1f unpack=%.2f measure=%.2f masks=%s width=%d/%d fit=%s/%s ease=%.2f trousers=%.2f face=%.1f glassesDraw=%.1f pose=%s",
            perf.fps, perf.latencyMs, perf.prepMs, perf.inferenceMs, perf.unpackMs, perf.measureMs,
            if (masksActive) "on" else "off", bodyWidth.measuredLevels, BodyWidthMeter.LEVELS.size,
            binding.overlayView.topFitMode.name.lowercase(Locale.US),
            binding.overlayView.bottomFitMode.name.lowercase(Locale.US), binding.overlayView.fittedEase,
            binding.overlayView.trouserEase, if (glassesOn) perf.faceMs else Double.NaN,
            if (glassesOn) binding.overlayView.glassesMs else Double.NaN, poseTracked))
    }

    /**
     * Converts a camera frame into the orientation the user actually sees.
     *
     * Rotation and front-camera mirroring are applied here rather than corrected later, so the
     * landmarks MediaPipe returns are already in on-screen orientation and OverlayView only has
     * to undo the preview's scaling.
     *
     * Both bitmaps are allocated once and reused. The obvious version of this — letting
     * Bitmap.createBitmap produce the rotated copy — allocates about 1.2 MB per frame, roughly
     * 36 MB/s of garbage at 30 FPS, and the resulting collection pauses land directly on the
     * frame rate this module is judged by.
     *
     * The destination rectangle is derived by mapping the source bounds through the transform
     * and translating the result back to the origin, which is what createBitmap does internally.
     * Deriving it beats hand-writing offsets for four rotations times two mirror states.
     */
    private fun toUprightBitmap(imageProxy: ImageProxy): Bitmap {
        val source = sourceBitmap?.takeIf {
            it.width == imageProxy.width && it.height == imageProxy.height
        } ?: Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            .also { sourceBitmap = it }

        imageProxy.planes[0].buffer.rewind()
        source.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

        transform.reset()
        transform.postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
        if (lensFacing == CameraSelector.LENS_FACING_FRONT) transform.postScale(-1f, 1f)

        transformedBounds.set(0f, 0f, source.width.toFloat(), source.height.toFloat())
        transform.mapRect(transformedBounds)
        transform.postTranslate(-transformedBounds.left, -transformedBounds.top)

        val outWidth = Math.round(transformedBounds.width())
        val outHeight = Math.round(transformedBounds.height())

        val destination = uprightBitmap?.takeIf {
            it.width == outWidth && it.height == outHeight
        } ?: Bitmap.createBitmap(outWidth, outHeight, Bitmap.Config.ARGB_8888).also {
            uprightBitmap = it
            uprightCanvas = Canvas(it)
        }

        // The drawn image covers the destination exactly, so there is nothing to clear first.
        // Every rotation is a multiple of 90 degrees, so sampling is pixel-aligned and filtering
        // would cost time without changing a single pixel.
        uprightCanvas?.drawBitmap(source, transform, blitPaint)
        return destination
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun supportedAeFpsRanges(): List<Range<Int>> {
        val provider = cameraProvider ?: return emptyList()
        return try {
            val info: CameraInfo? = provider.availableCameraInfos.firstOrNull { candidate ->
                Camera2CameraInfo.from(candidate)
                    .getCameraCharacteristic(CameraCharacteristics.LENS_FACING) == lensFacing
            }
            val ranges = info?.let {
                Camera2CameraInfo.from(it)
                    .getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            }
            ranges?.toList().orEmpty().also { Log.i(TAG, "Camera advertises AE FPS ranges: $it") }
        } catch (e: Exception) {
            Log.w(TAG, "Could not read AE FPS ranges", e)
            emptyList()
        }
    }

    private fun chooseAeFpsRange(ranges: List<Range<Int>>): Range<Int>? {
        if (ranges.isEmpty()) return null
        ranges.filter { it.lower >= TARGET_MIN_FPS }
            .minByOrNull { it.upper }
            ?.let { return it }
        return ranges.maxByOrNull { it.lower * 1000 + it.upper }
    }

    private fun toggleLens() {
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
            CameraSelector.LENS_FACING_BACK
        } else {
            CameraSelector.LENS_FACING_FRONT
        }
        bindUseCases()
    }

    /** The garment selected for [slot], or null for none. */
    /**
     * Puts on what the suggestions screen chose (M7): a shirt, trousers, both, or glasses, by
     * catalog id. Whatever it does not name stays as it was.
     */
    private fun tryOn(choice: Intent) {
        choice.getStringExtra(SuggestionsActivity.EXTRA_TOP)?.let { id ->
            val i = tops.indexOfFirst { it.id == id }
            if (i >= 0) {
                selectedTop = i
                wear(OverlayView.Slot.TOP)
            }
        }
        choice.getStringExtra(SuggestionsActivity.EXTRA_BOTTOM)?.let { id ->
            val i = bottoms.indexOfFirst { it.id == id }
            if (i >= 0) {
                selectedBottom = i
                wear(OverlayView.Slot.BOTTOM)
            }
        }
        choice.getStringExtra(SuggestionsActivity.EXTRA_GLASSES)?.let { id ->
            val i = glassesPairs.indexOfFirst { it.id == id }
            if (i >= 0) {
                glassesIndex = i
                binding.overlayView.glassesPair = glassesPairs[i]
                glassesOn = true
                updateGlassesButton()
            }
        }
        updateGarmentButtons()
    }

    private fun selected(slot: OverlayView.Slot): Garment? = when (slot) {
        OverlayView.Slot.TOP -> tops.getOrNull(selectedTop)
        OverlayView.Slot.BOTTOM -> bottoms.getOrNull(selectedBottom)
    }

    /**
     * Puts the garment selected for [slot] on the overlay, or takes it off. The two buttons each
     * step through their own list - none, then each garment, then back to none - and neither
     * touches the other's garment.
     *
     * Every layer is decoded on the analysis thread and cached by garment id. Decoding several
     * 512x640 PNGs takes long enough to drop frames if done on the UI thread, and the cache means
     * switching back to a garment costs nothing the second time. A garment still decoding when the
     * button is pressed again is dropped rather than shown late over the newer choice.
     */
    private fun wear(slot: OverlayView.Slot) {
        val chosen = selected(slot)
        if (chosen == null) {
            binding.overlayView.setGarment(slot, null, null)
            return
        }

        analysisExecutor.execute {
            val layers = garmentLayers.getOrPut(chosen.id) {
                GarmentCatalog.loadLayers(this, chosen) ?: return@execute
            }
            runOnUiThread {
                if (selected(slot) == chosen) binding.overlayView.setGarment(slot, layers, chosen)
            }
        }
    }

    /**
     * Finds the face for the glasses, creating Face Mesh the first time they are worn. Timed apart
     * from the pose model: it is a second model on every frame, and its cost against the pose
     * model's eye points is a result for the evaluation chapter (M5). Analysis thread only.
     */
    private fun trackFace(upright: Bitmap): FloatArray? {
        val tracker = faceTracker ?: try {
            FaceTracker.create(this).also { faceTracker = it }
        } catch (e: Exception) {
            Log.e(TAG, "Face Mesh failed to load; glasses and face measuring switched off", e)
            glassesOn = false
            runOnUiThread {
                glassesIndex = -1
                updateGlassesButton()
                if (measuringFace) stopMeasuringFace(getString(R.string.face_prompt_failed))
            }
            return null
        }
        val startNs = System.nanoTime()
        val points = tracker.detect(upright, SystemClock.uptimeMillis())
        perf.recordFace((System.nanoTime() - startNs) / 1_000_000.0)
        return points
    }

    /**
     * The room's light as the camera saw it, for the glasses to blend in: the face's brightness (forehead, both
     * cheeks, nose), the whole picture's, its mean red, green and blue, and which side the face is lit from
     * (-1 the picture's left .. 1 its right, by the two cheeks). A few hundred pixels read: cheap. Analysis thread.
     */
    private fun sceneLight(img: Bitmap, face: FloatArray): FloatArray {
        val w = img.width
        val h = img.height
        fun luma(c: Int) = 0.299f * ((c shr 16) and 0xFF) + 0.587f * ((c shr 8) and 0xFF) + 0.114f * (c and 0xFF)
        fun patch(id: Int): Float {
            if (id * 3 + 1 >= face.size) return 0f
            val cx = (face[id * 3] * w).toInt()
            val cy = (face[id * 3 + 1] * h).toInt()
            var sum = 0f
            var count = 0
            for (oy in -4..4 step 2) for (ox in -4..4 step 2) {
                val x = (cx + ox).coerceIn(0, w - 1)
                val y = (cy + oy).coerceIn(0, h - 1)
                sum += luma(img.getPixel(x, y))
                count++
            }
            return sum / count
        }
        val forehead = patch(151)
        val cheekA = patch(50)
        val cheekB = patch(280)
        val nose = patch(4)
        // Which cheek is on the picture's left.
        val aLeft = face[50 * 3] < face[280 * 3]
        val left = if (aLeft) cheekA else cheekB
        val right = if (aLeft) cheekB else cheekA
        val side = ((right - left) / maxOf(1f, (right + left) / 2f) * 2.5f).coerceIn(-1f, 1f)
        var r = 0f
        var g = 0f
        var b = 0f
        var lum = 0f
        var count = 0
        for (gy in 0 until 16) for (gx in 0 until 12) {
            val c = img.getPixel(((gx + 0.5f) * w / 12).toInt(), ((gy + 0.5f) * h / 16).toInt())
            r += (c shr 16) and 0xFF
            g += (c shr 8) and 0xFF
            b += c and 0xFF
            lum += luma(c)
            count++
        }
        return floatArrayOf((forehead + cheekA + cheekB + nose) / 4f, lum / count, r / count, g / count, b / count, side)
    }

    /**
     * Starts measuring the face shape (M7): Face Mesh runs and [measureFaceShape] takes each frame.
     * [forProfile] when the profile screen asked: it opens again once the shape is saved.
     */
    private fun startMeasuringFace(forProfile: Boolean = false) {
        analysisExecutor.execute { faceMeter.reset() }
        profileAwaitsFace = forProfile
        measuringFace = true
        binding.faceShapeButton.setText(R.string.face_measure_stop)
        binding.promptText.removeCallbacks(hidePrompt)
        if (!glassesMode) showPrompt(getString(R.string.face_prompt_find))
    }

    /** Stops measuring, showing [message] for a while. UI thread. */
    private fun stopMeasuringFace(message: String) {
        measuringFace = false
        binding.faceShapeButton.setText(R.string.face_measure)
        showPrompt(message)
        binding.promptText.removeCallbacks(hidePrompt)
        binding.promptText.postDelayed(hidePrompt, PROMPT_RESULT_MS)
    }

    private fun showPrompt(text: String) {
        binding.promptText.text = text
        binding.promptText.visibility = View.VISIBLE
    }

    /**
     * Adds one frame's [face] to the face-shape measurement and guides the user; when enough
     * frames are in, saves the shape to the profile and shows it. Analysis thread only.
     */
    private fun measureFaceShape(face: FloatArray?, imageWidth: Int, imageHeight: Int) {
        val used = face != null && faceMeter.add(face, imageWidth, imageHeight)
        if (faceMeter.done) {
            val reading = faceMeter.result() ?: return
            measuringFace = false
            profileStore.saveFaceReading(reading)
            val p = reading.proportions
            Log.i(TAG, String.format(Locale.US, "face shape %s: length %.3f forehead %.3f jaw %.3f jaw angle %.1f",
                reading.shape.id, p.lengthToWidth, p.foreheadToWidth, p.jawToWidth, p.jawAngleDeg))
            runOnUiThread {
                if (glassesMode) {
                    onGlassesMeasured()
                    return@runOnUiThread
                }
                stopMeasuringFace(getString(R.string.face_result, getString(faceShapeName(reading.shape)),
                    p.lengthToWidth, p.foreheadToWidth, p.jawToWidth, p.jawAngleDeg))
                // Asked for by the profile screen: back to it, once the result has been seen.
                if (profileAwaitsFace) {
                    profileAwaitsFace = false
                    binding.root.postDelayed(openProfile, PROFILE_RETURN_MS)
                }
            }
            return
        }
        val prompt = when {
            face == null -> getString(R.string.face_prompt_find)
            !used -> getString(R.string.face_prompt_turn)
            else -> getString(R.string.face_prompt_progress, faceMeter.count, faceMeter.framesNeeded)
        }
        val progress = faceMeter.count * 100 / faceMeter.framesNeeded
        val glassesPrompt = when {
            face == null -> getString(R.string.gl_face_look)
            !used -> getString(R.string.gl_face_turn)
            else -> getString(R.string.gl_face_hold, progress)
        }
        runOnUiThread {
            if (!measuringFace) return@runOnUiThread
            if (glassesMode) {
                glassesMeasurePrompt = glassesPrompt
                glassesMeasureProgress = progress
                renderGlassesFace()
            } else {
                showPrompt(prompt)
            }
        }
    }

    private fun faceShapeName(shape: FaceShape) = when (shape) {
        FaceShape.OVAL -> R.string.face_shape_oval
        FaceShape.ROUND -> R.string.face_shape_round
        FaceShape.SQUARE -> R.string.face_shape_square
        FaceShape.HEART -> R.string.face_shape_heart
        FaceShape.OBLONG -> R.string.face_shape_oblong
    }

    private fun updateGlassesButton() {
        // The pair's name, as the garment buttons show the garment's.
        binding.glassesButton.text = if (glassesIndex < 0) {
            getString(R.string.glasses_off)
        } else {
            glassesPairs.getOrNull(glassesIndex)?.name ?: getString(R.string.glasses_built_in)
        }
    }

    private fun updateSkeletonButton() {
        binding.skeletonButton.setText(
            if (binding.overlayView.showSkeleton) R.string.skeleton_on else R.string.skeleton_off
        )
    }

    private fun updateGarmentButtons() {
        // The garment's name, not its colour: real garments often share a colour.
        binding.topButton.text = selected(OverlayView.Slot.TOP)?.name ?: getString(R.string.top_none)
        binding.topButton.isEnabled = tops.isNotEmpty()
        binding.bottomButton.text = selected(OverlayView.Slot.BOTTOM)?.name ?: getString(R.string.bottom_none)
        binding.bottomButton.isEnabled = bottoms.isNotEmpty()
    }

    /**
     * Swaps the accelerator at runtime so GPU and CPU cost can be compared on the spot — that
     * comparison is a result for the evaluation chapter, not just a tuning knob.
     */
    private fun toggleDelegate() {
        requestedDelegate =
            if (requestedDelegate == Delegate.GPU) Delegate.CPU else Delegate.GPU
        activeDelegate = "loading"
        updateDelegateButton()
        loadDetector()
    }

    private fun updateDelegateButton() {
        binding.delegateButton.text = requestedDelegate.name
    }

    private fun toggleMasks() {
        requestedMasks = !requestedMasks
        updateMaskButton()
        loadDetector()
    }

    private fun updateFitButtons() {
        binding.topFitButton.setText(when (binding.overlayView.topFitMode) {
            OverlayView.FitMode.CHEST -> R.string.top_fit_chest
            OverlayView.FitMode.ROWS -> R.string.top_fit_rows
            OverlayView.FitMode.OFF -> R.string.top_fit_off
        })
        // Trousers fit "by the chest" means by the hips; see OverlayView.FitMode.CHEST.
        binding.bottomFitButton.setText(when (binding.overlayView.bottomFitMode) {
            OverlayView.FitMode.CHEST -> R.string.bottom_fit_hips
            OverlayView.FitMode.ROWS -> R.string.bottom_fit_rows
            OverlayView.FitMode.OFF -> R.string.bottom_fit_off
        })
    }

    private fun updateMaskButton() {
        binding.maskButton.setText(if (requestedMasks) R.string.mask_on else R.string.mask_off)
    }

    private fun publishStatsThrottled() {
        val now = SystemClock.elapsedRealtime()
        if (now - lastStatsAtMs < STATS_INTERVAL_MS) return
        lastStatsAtMs = now

        val fps = perf.fps
        val latency = perf.latencyMs
        val w = frameWidth
        val h = frameHeight
        runOnUiThread {
            renderStats(fps, latency, w, h)
            if (liveMode) updateLiveHint()
            if (glassesMode) updateGlassesHint()
        }
    }

    private fun renderStats(fps: Double, latencyMs: Double, w: Int, h: Int) {
        val lens = if (lensFacing == CameraSelector.LENS_FACING_FRONT) "FRONT" else "BACK"
        val resolution = if (w > 0 && h > 0) "${w}x$h" else "--"
        val aeRange = appliedFpsRange?.let { "${it.lower}-${it.upper}" } ?: "default"
        val tracking = if (poseTracked) "TRACKED" else "none"
        val unpack = if (masksActive) String.format(Locale.US, "%8.1f ms", perf.unpackMs) else "     off"
        val measure = if (masksActive) String.format(Locale.US, "%8.1f ms", perf.measureMs) else "     off"
        val width = if (masksActive) "${bodyWidth.measuredLevels}/${BodyWidthMeter.LEVELS.size}" else "off"
        val face = if (glassesOn) String.format(Locale.US, "%8.1f ms", perf.faceMs) else "     off"
        binding.statsText.text = String.format(
            Locale.US,
            "FPS      %8.1f\nLATENCY  %8.1f ms\n  prep   %8.1f ms\n  infer  %8.1f ms\n" +
                "  unpack%s\n  measure%s\n  face  %s\n" +
                "FRAME    %8s\nCAMERA   %8s\nAE LOCK  %8s\nMODEL    %8s\n" +
                "DELEGATE %8s\nPOSE     %8s\nWIDTH    %8s\nGARMENTS %8d",
            fps, latencyMs, perf.prepMs, perf.inferenceMs, unpack, measure, face,
            resolution, lens, aeRange, "lite", activeDelegate, tracking, width, garmentCount
        )
    }

    // --- Live try-on --------------------------------------------------------------------------------------------

    private fun openLive() {
        liveMode = true
        leaveLive.isEnabled = true
        liveChromeHidden = false
        binding.homePanel.visibility = View.GONE
        binding.liveTitle.setText(R.string.live_title)
        binding.liveSubtitle.setTextColor(ContextCompat.getColor(this, R.color.home_accent_live))
        binding.glassesLook.visibility = View.GONE
        realMode = false
        // The fit check: measured live to the wearer's height, Photo try-on's measurements meanwhile.
        val store = ProfileStore(this)
        liveFitHeight = store.heightForMeasuring()
        liveSavedBody = store.fitBody()
        liveFit.reset()
        liveFitShown = null
        binding.liveFit.compact = true
        binding.liveFit.removeCallbacks(liveFitTick)
        binding.liveFit.post(liveFitTick)
        showLiveChrome()
        showLiveTab(LiveTab.TOPS)
        loadLiveThumbs()
        renderReal()
    }

    /** Quick preview (the catalogue pictures drawn on) or Real look (a dressed photo, moving with the wearer). */
    private fun setRealMode(on: Boolean) {
        if (realMode == on) return
        realMode = on
        if (LIVE_AI) {
            if (on) {
                // No 2D clothes in Live AI: every picture shown is worn by the AI.
                binding.overlayView.setGarment(OverlayView.Slot.TOP, null, null)
                binding.overlayView.setGarment(OverlayView.Slot.BOTTOM, null, null)
                liveAi.top = selected(OverlayView.Slot.TOP)
                liveAi.bottom = selected(OverlayView.Slot.BOTTOM)
                liveAi.start()
            } else {
                liveAi.stop()
                hideAiPictures()
                binding.overlayView.setLiveGarment(null)
                wear(OverlayView.Slot.TOP)
                wear(OverlayView.Slot.BOTTOM)
            }
            renderReal()
            return
        }
        if (on) {
            // The catalogue pictures come off: Real look draws the dressed photo's own clothes instead.
            binding.overlayView.setGarment(OverlayView.Slot.TOP, null, null)
            binding.overlayView.setGarment(OverlayView.Slot.BOTTOM, null, null)
            realLook.top = selected(OverlayView.Slot.TOP)
            realLook.bottom = selected(OverlayView.Slot.BOTTOM)
            realLook.open()
        } else {
            realLook.close()
            wear(OverlayView.Slot.TOP)
            wear(OverlayView.Slot.BOTTOM)
        }
        renderReal()
    }

    /** The picker as Real look stands: where it has got to, its button, and the picker out of the way while posing. */
    private fun renderReal() {
        if (!liveMode) return
        binding.liveModeQuick.isSelected = !realMode
        binding.liveModeReal.isSelected = realMode
        if (LIVE_AI) {
            renderLiveAi()
            return
        }
        binding.liveSubtitle.setText(if (realMode) R.string.live_subtitle_real else R.string.live_subtitle_quick)
        binding.liveNote.setText(if (realMode) R.string.live_note_real else R.string.live_note)
        val phase = realLook.phase
        val busy = realMode && (phase == RealLook.Phase.POSING || phase == RealLook.Phase.DRESSING)
        val picker = if (busy) View.GONE else View.VISIBLE
        binding.liveModes.visibility = picker
        binding.liveTabs.visibility = picker
        binding.liveRowScroll.visibility = picker
        binding.liveNote.visibility = picker
        binding.liveRealBar.visibility = if (realMode) View.VISIBLE else View.GONE
        if (realMode) {
            val chosen = selectedTop >= 0 || selectedBottom >= 0
            binding.liveStatus.text = when (phase) {
                RealLook.Phase.IDLE -> getString(if (chosen) R.string.lv_status_ready else R.string.lv_status_pick)
                RealLook.Phase.POSING -> getString(R.string.lv_status_posing)
                RealLook.Phase.DRESSING -> getString(R.string.lv_status_dressing,
                    ((SystemClock.uptimeMillis() - realLook.dressingSince) / 1000).toInt())
                RealLook.Phase.LIVE -> getString(if (realLook.redressing) R.string.lv_status_redress else R.string.lv_status_live)
                RealLook.Phase.FAILED -> getString(R.string.lv_status_failed, realLook.failure.orEmpty())
            }
            binding.liveDressButton.setText(when (phase) {
                RealLook.Phase.POSING, RealLook.Phase.DRESSING -> R.string.lv_stop
                RealLook.Phase.LIVE -> R.string.lv_again
                RealLook.Phase.FAILED -> R.string.lv_retry
                RealLook.Phase.IDLE -> R.string.lv_dress
            })
            val enabled = busy || chosen
            binding.liveDressButton.isEnabled = enabled
            binding.liveDressButton.alpha = if (enabled) 1f else 0.45f
        }
        updateLiveHint()
    }

    /** Live AI's part of the picker: its subtitle and note, where it has got to, and Pause or Resume. */
    private fun renderLiveAi() {
        binding.liveSubtitle.setText(if (realMode) R.string.live_subtitle_ai else R.string.live_subtitle_quick)
        binding.liveNote.setText(if (realMode) R.string.live_note_ai else R.string.live_note)
        binding.liveModes.visibility = View.VISIBLE
        binding.liveTabs.visibility = View.VISIBLE
        binding.liveRowScroll.visibility = View.VISIBLE
        binding.liveNote.visibility = View.VISIBLE
        binding.liveRealBar.visibility = if (realMode) View.VISIBLE else View.GONE
        if (realMode) {
            binding.liveStatus.text = when (liveAi.state) {
                LiveAi.State.OFF -> getString(R.string.lai_off)
                LiveAi.State.STARTING -> getString(R.string.lai_starting)
                LiveAi.State.PICK -> getString(R.string.lai_pick)
                LiveAi.State.STEP_BACK -> getString(R.string.lai_step_back)
                LiveAi.State.LIVE -> getString(R.string.lai_live, liveAi.lastSeconds)
                LiveAi.State.PAUSED -> getString(R.string.lai_paused)
                LiveAi.State.FAILED -> getString(R.string.lai_failed, liveAi.failure.orEmpty())
            }
            binding.liveDressButton.setText(if (liveAi.active) R.string.lai_pause else R.string.lai_resume)
            binding.liveDressButton.isEnabled = true
            binding.liveDressButton.alpha = 1f
        }
        updateLiveHint()
    }

    /** A new AI-dressed picture: faded in over the last, full screen, with the small live camera in the corner. */
    private fun showAiPicture(picture: Bitmap) {
        if (!liveMode || !realMode) return
        if (binding.liveAiLayer.visibility != View.VISIBLE) {
            binding.liveAiLayer.visibility = View.VISIBLE
            binding.liveAiCamera.visibility = View.VISIBLE
            liveAiShowing = true
        }
        val incoming = if (aiNewestOnFront) binding.liveAiBack else binding.liveAiFront
        incoming.setImageBitmap(picture)
        incoming.alpha = 0f
        incoming.bringToFront()
        incoming.animate().alpha(1f).setDuration(350).start()
        aiNewestOnFront = !aiNewestOnFront
        aiPicture = picture
        renderReal()
    }

    /**
     * Live AI's exposure: while it runs, the camera meters on the wearer's body (not a bright light behind them, which
     * left them dark and the AI's results with them) and brightens a little ([LIVE_AI_EV]); when it stops, back to the
     * camera's own. Called on each change of Live AI's state, and every [LIVE_AI_METER_MS] while it runs.
     */
    private fun exposeForLiveAi(on: Boolean) {
        val cam = camera ?: return
        try {
            val state = cam.cameraInfo.exposureState
            if (on) {
                if (state.isExposureCompensationSupported) {
                    val step = state.exposureCompensationStep.toDouble()
                    val index = if (step > 0) Math.round(LIVE_AI_EV / step).toInt() else 0
                    val range = state.exposureCompensationRange
                    cam.cameraControl.setExposureCompensationIndex(index.coerceIn(range.lower, range.upper))
                }
                meterOnBody()
            } else {
                if (state.isExposureCompensationSupported) cam.cameraControl.setExposureCompensationIndex(0)
                cam.cameraControl.cancelFocusAndMetering()
            }
        } catch (e: Exception) {
            Log.w(TAG, "Live AI exposure not set", e)
        }
    }

    /** Meters the camera's exposure on the middle of the wearer's torso, if it is seen. */
    private fun meterOnBody() {
        val cam = camera ?: return
        val p = binding.overlayView.poseInView() ?: return
        if (p.size <= 24 * 3 + 2 || intArrayOf(11, 12, 23, 24).any { p[it * 3 + 2] < 0.5f }) return
        val x = (p[11 * 3] + p[12 * 3] + p[23 * 3] + p[24 * 3]) / 4f
        val y = (p[11 * 3 + 1] + p[12 * 3 + 1] + p[23 * 3 + 1] + p[24 * 3 + 1]) / 4f
        try {
            val point = binding.previewView.meteringPointFactory.createPoint(x, y)
            cam.cameraControl.startFocusAndMetering(
                androidx.camera.core.FocusMeteringAction.Builder(point, androidx.camera.core.FocusMeteringAction.FLAG_AE)
                    .disableAutoCancel().build())
            meteredAt = SystemClock.uptimeMillis()
        } catch (e: Exception) {
            Log.w(TAG, "Metering on the body failed", e)
        }
    }

    /** Back to the camera picture: the AI pictures and the small camera put away. */
    private fun hideAiPictures() {
        liveAiShowing = false
        binding.liveAiLayer.visibility = View.GONE
        binding.liveAiCamera.visibility = View.GONE
        binding.liveAiFront.setImageDrawable(null)
        binding.liveAiBack.setImageDrawable(null)
        aiPicture = null
    }

    /** Back to the home cards, with everything taken off so the home picture is plain again. */
    private fun closeLive() {
        if (realMode && LIVE_AI) {
            realMode = false
            liveAi.stop()
            hideAiPictures()
            binding.overlayView.setLiveGarment(null)
        }
        if (realMode) {
            realMode = false
            realLook.close()
        }
        liveMode = false
        binding.liveFit.removeCallbacks(liveFitTick)
        binding.liveFit.visibility = View.GONE
        leaveLive.isEnabled = false
        selectedTop = -1
        selectedBottom = -1
        wear(OverlayView.Slot.TOP)
        wear(OverlayView.Slot.BOTTOM)
        glassesIndex = -1
        glassesOn = false
        binding.overlayView.glassesPair = null
        updateGarmentButtons()
        updateGlassesButton()
        binding.liveTopBar.visibility = View.GONE
        binding.livePanel.visibility = View.GONE
        binding.liveHint.visibility = View.GONE
        binding.homePanel.visibility = View.VISIBLE
    }

    private fun showLiveChrome() {
        val shown = if (liveChromeHidden) View.GONE else View.VISIBLE
        binding.liveTopBar.visibility = shown
        binding.livePanel.visibility = shown
        updateLiveHint()
    }

    /** Guidance over the picture: to be seen first, then to pick something; nothing once both are done. */
    private fun updateLiveHint() {
        val text = when {
            realMode && LIVE_AI -> if (liveAi.state == LiveAi.State.STEP_BACK) getString(R.string.lai_step_back) else null
            realMode -> realLook.hint                   // guidance while posing, even with the buttons hidden
            liveChromeHidden -> null
            !poseTracked -> getString(R.string.live_hint_find)
            selectedTop < 0 && selectedBottom < 0 && glassesIndex < 0 -> getString(R.string.live_hint_pick)
            else -> null
        }
        binding.liveHint.visibility = if (text != null) View.VISIBLE else View.GONE
        if (text != null && binding.liveHint.text != text) binding.liveHint.text = text
    }

    private fun showLiveTab(tab: LiveTab) {
        liveTab = tab
        binding.liveTabTops.isSelected = tab == LiveTab.TOPS
        binding.liveTabBottoms.isSelected = tab == LiveTab.BOTTOMS
        binding.liveTabGlasses.isSelected = tab == LiveTab.GLASSES
        buildLiveRow()
        renderLiveFit()
    }

    /**
     * Live try-on's fit check, for the garment of the tab shown: measured live once steady, else from Photo
     * try-on's measurements or the height, else a word on what is needed. Hidden with nothing worn there.
     */
    private fun renderLiveFit() {
        val garment = when (liveTab) {
            LiveTab.TOPS -> selected(OverlayView.Slot.TOP)
            LiveTab.BOTTOMS -> selected(OverlayView.Slot.BOTTOM)
            LiveTab.GLASSES -> null
        }
        if (!liveMode || garment == null) {
            binding.liveFit.visibility = View.GONE
            liveFitShown = null
            return
        }
        val live = liveFit.body
        val body = live ?: liveSavedBody
        val note = when {
            liveFitHeight == null && liveSavedBody == null -> getString(R.string.fit_unknown)
            else -> getString(R.string.fit_measuring)
        }
        // Rebuilt only when what it says changes: to the centimetre, so it does not twitch.
        val key = garment.id + "|" + (body?.let {
            "${it.source}:${it.chestCm?.roundToInt()}:${it.waistCm?.roundToInt()}:${it.hipCm?.roundToInt()}:" +
                "${it.shoulderCm?.roundToInt()}:${it.heightCm?.roundToInt()}"
        } ?: note) + "|" + binding.liveFit.sizeOf(garment)
        if (key == liveFitShown && binding.liveFit.visibility == View.VISIBLE) return
        liveFitShown = key
        binding.liveFit.show(listOf(garment), body, note)
    }

    /** The garments the picker offers: the real ones (with product photos), or every one if there are none. */
    private fun liveGarments(slot: OverlayView.Slot): List<Garment> {
        val all = if (slot == OverlayView.Slot.TOP) tops else bottoms
        return all.filter { !it.isPlaceholder }.ifEmpty { all }
    }

    /** Decodes the picker's small pictures once, then shows them. */
    private fun loadLiveThumbs() {
        val wanted = (liveGarments(OverlayView.Slot.TOP) + liveGarments(OverlayView.Slot.BOTTOM))
            .filter { it.id !in liveThumbs }
        if (wanted.isEmpty()) return
        thumbExecutor.execute {
            val decoded = wanted.associate { g ->
                val path = g.frontPath ?: g.parts.firstOrNull()?.assetPath
                g.id to path?.let { thumbnail(it) }
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                liveThumbs.putAll(decoded)
                if (liveMode) buildLiveRow()
            }
        }
    }

    private fun thumbnail(asset: String): Bitmap? = try {
        assets.open(asset).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = 4 }) }
    } catch (e: Exception) {
        Log.w(TAG, "No picture for $asset", e)
        null
    }

    /** The row for the chosen tab: "None" first, then each garment (or pair of glasses); the worn one outlined. */
    private fun buildLiveRow() {
        val row = binding.liveRow
        row.removeAllViews()
        when (liveTab) {
            LiveTab.TOPS, LiveTab.BOTTOMS -> {
                val slot = if (liveTab == LiveTab.TOPS) OverlayView.Slot.TOP else OverlayView.Slot.BOTTOM
                val worn = selected(slot)
                addLiveTile(getString(R.string.live_none), null, null, worn == null) { liveWear(slot, null) }
                for (g in liveGarments(slot)) {
                    addLiveTile(g.name, liveThumbs[g.id], null, worn?.id == g.id) { liveWear(slot, g) }
                }
            }
            LiveTab.GLASSES -> {
                addLiveTile(getString(R.string.live_none), null, null, glassesIndex < 0) { liveGlasses(-1) }
                val names = glassesPairs.map { it.name }.ifEmpty { listOf(getString(R.string.glasses_built_in)) }
                for ((i, name) in names.withIndex()) {
                    addLiveTile(name, null, R.drawable.ic_live_glasses, glassesIndex == i) { liveGlasses(i) }
                }
            }
        }
    }

    private fun addLiveTile(name: String, picture: Bitmap?, icon: Int?, worn: Boolean, onTap: () -> Unit) {
        val d = resources.displayMetrics.density
        val size = (72 * d).roundToInt()
        val accent = ContextCompat.getColor(this, R.color.home_accent_live)
        val faint = ContextCompat.getColor(this, R.color.home_card_stroke)
        val cell = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            val pad = (4 * d).roundToInt()
            setPadding(pad, 0, pad, 0)
            isClickable = true
            isFocusable = true
            contentDescription = name
            setOnClickListener { onTap() }
        }
        val frame = FrameLayout(this).apply {
            // Garment photos are made on white, so they sit on a light tile; "None" and glasses on a dark one.
            background = GradientDrawable().apply {
                setColor(if (picture != null) 0xFFF4F5F7.toInt() else 0x66000000)
                cornerRadius = 16 * d
                if (worn) setStroke((3 * d).roundToInt(), accent) else setStroke((1 * d).roundToInt(), faint)
            }
            clipToOutline = true
        }
        when {
            picture != null -> frame.addView(ImageView(this).apply {
                scaleType = ImageView.ScaleType.FIT_CENTER
                val p = (7 * d).roundToInt()
                setPadding(p, p, p, p)
                setImageBitmap(picture)
            }, FrameLayout.LayoutParams(size, size))
            icon != null -> frame.addView(ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER
                setImageResource(icon)
                setColorFilter(if (worn) accent else Color.WHITE)
            }, FrameLayout.LayoutParams(size, size))
            else -> frame.addView(TextView(this).apply {
                text = name
                gravity = Gravity.CENTER
                textSize = 14f
                setTextColor(ContextCompat.getColor(context, R.color.home_text_secondary))
            }, FrameLayout.LayoutParams(size, size))
        }
        cell.addView(frame, LinearLayout.LayoutParams(size, size))
        if (picture != null || icon != null) {
            cell.addView(TextView(this).apply {
                text = name
                gravity = Gravity.CENTER
                textSize = 12f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setTextColor(Color.WHITE)
                if (worn) setTypeface(typeface, android.graphics.Typeface.BOLD)
            }, LinearLayout.LayoutParams(size + (8 * d).roundToInt(), LinearLayout.LayoutParams.WRAP_CONTENT)
                .apply { topMargin = (6 * d).roundToInt() })
        }
        binding.liveRow.addView(cell)
    }

    private fun liveWear(slot: OverlayView.Slot, garment: Garment?) {
        val index = garment?.let { g -> (if (slot == OverlayView.Slot.TOP) tops else bottoms).indexOfFirst { it.id == g.id } } ?: -1
        if (slot == OverlayView.Slot.TOP) selectedTop = index else selectedBottom = index
        updateGarmentButtons()
        buildLiveRow()
        renderLiveFit()
        if (realMode && LIVE_AI) {
            liveAi.top = selected(OverlayView.Slot.TOP)
            liveAi.bottom = selected(OverlayView.Slot.BOTTOM)
            liveAi.clothesChanged()
            renderReal()
        } else if (realMode) {
            realLook.top = selected(OverlayView.Slot.TOP)
            realLook.bottom = selected(OverlayView.Slot.BOTTOM)
            realLook.clothesChanged()
            renderReal()
        } else {
            wear(slot)
        }
        updateLiveHint()
    }

    /** The live picture as seen - camera and clothes, without the buttons - into the gallery (Pictures/Virtual Try-On). */
    private fun saveSnapshot() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Toast.makeText(this, R.string.live_snapshot_failed, Toast.LENGTH_SHORT).show()
            return
        }
        // In Live AI the picture saved is the AI's, as shown.
        val shownAi = aiPicture?.takeIf { liveAiShowing }
        val frame = shownAi ?: binding.previewView.bitmap ?: return
        val picture = frame.copy(Bitmap.Config.ARGB_8888, true)
        if (shownAi == null) {
            binding.overlayView.draw(Canvas(picture))
            binding.overlayView.glassesScene?.picture()?.let { Canvas(picture).drawBitmap(it, 0f, 0f, null) }
        }
        val name = "tryon_live_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".jpg"
        thumbExecutor.execute {
            val ok = try {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Virtual Try-On")
                }
                val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("no gallery entry")
                contentResolver.openOutputStream(uri)!!.use { picture.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                true
            } catch (e: Exception) {
                Log.w(TAG, "Could not save the live picture", e)
                false
            }
            runOnUiThread {
                Toast.makeText(this, if (ok) R.string.live_snapshot_saved else R.string.live_snapshot_failed, Toast.LENGTH_SHORT).show()
            }
        }
    }

    // --- Glasses try-on -------------------------------------------------------------------------------------------

    private fun openGlasses() {
        glassesMode = true
        leaveGlasses.isEnabled = true
        glassesChromeHidden = false
        binding.homePanel.visibility = View.GONE
        binding.liveTitle.setText(R.string.gl_title)
        binding.liveSubtitle.text = getString(R.string.gl_subtitle, maxOf(1, glassesPairs.size))
        binding.liveSubtitle.setTextColor(ContextCompat.getColor(this, R.color.home_accent_glasses))
        renderGlassesLook()
        rankGlasses()
        // A pair on straight away - the best for the face, if it is known - so there is something to see.
        if (glassesIndex < 0) wearGlasses(glassesOrder.firstOrNull() ?: 0) else buildGlassesRow()
        showGlassesChrome()
        renderGlassesFace()
        binding.glassesRowScroll.scrollTo(0, 0)
    }

    private fun closeGlasses() {
        if (measuringFace) {
            measuringFace = false
            binding.faceShapeButton.setText(R.string.face_measure)
        }
        glassesMode = false
        leaveGlasses.isEnabled = false
        glassesIndex = -1
        glassesOn = false
        binding.overlayView.glassesPair = null
        updateGlassesButton()
        binding.liveTopBar.visibility = View.GONE
        binding.glassesLook.visibility = View.GONE
        binding.glassesPanel.visibility = View.GONE
        binding.glassesHint.visibility = View.GONE
        binding.homePanel.visibility = View.VISIBLE
    }

    /** The 3D / 2D switch: shown while the 3D engine can be used, its label the look now worn. */
    private fun renderGlassesLook() {
        val scene = binding.overlayView.glassesScene
        if (scene == null || !scene.usable) {
            binding.glassesLook.visibility = View.GONE
            return
        }
        val in3D = binding.overlayView.glassesIn3D
        binding.glassesLook.visibility = View.VISIBLE
        binding.glassesLook.setText(if (in3D) R.string.gl_look_3d else R.string.gl_look_flat)
        binding.glassesLook.setTextColor(ContextCompat.getColor(this, if (in3D) R.color.home_accent_glasses else R.color.white))
    }

    /** Switches between the 3D engine's glasses and the simple drawing, and remembers the choice. */
    private fun toggleGlassesLook() {
        val scene = binding.overlayView.glassesScene
        if (scene == null || !scene.usable) {
            Toast.makeText(this, R.string.gl_look_unavailable, Toast.LENGTH_LONG).show()
            renderGlassesLook()
            return
        }
        val in3D = !binding.overlayView.glassesIn3D
        binding.overlayView.glassesIn3D = in3D
        getSharedPreferences(GLASSES_PREFS, MODE_PRIVATE).edit().putBoolean(GLASSES_3D, in3D).apply()
        renderGlassesLook()
        Toast.makeText(this, if (in3D) R.string.gl_look_now_3d else R.string.gl_look_now_flat, Toast.LENGTH_SHORT).show()
    }

    private fun showGlassesChrome() {
        val shown = if (glassesChromeHidden) View.GONE else View.VISIBLE
        binding.liveTopBar.visibility = shown
        binding.glassesPanel.visibility = shown
        updateGlassesHint()
    }

    /** "Look at the phone" while the face is lost - only when it is being looked for (glasses on, or measuring). */
    private fun updateGlassesHint() {
        val show = glassesMode && !glassesChromeHidden && (glassesOn || measuringFace) && !binding.overlayView.faceSeen
        binding.glassesHint.visibility = if (show) View.VISIBLE else View.GONE
    }

    /** Ranks the pairs for the profile (face shape first, then favourite colours): best first, and which suit. */
    private fun rankGlasses() {
        val pairs = glassesPairs
        if (pairs.isEmpty()) {
            glassesOrder = listOf(0)
            glassesSuit = emptySet()
            return
        }
        val ranked = Recommender().rankGlasses(profileStore.load(), pairs)
        val order = ranked.map { pairs.indexOf(it.item) }.filter { it >= 0 }.toMutableList()
        pairs.indices.filter { it !in order }.forEach { order += it }
        glassesOrder = order
        glassesSuit = ranked.filter { s -> s.reasons.any { it.points == Recommender.FACE_SUITS } }
            .map { pairs.indexOf(it.item) }.toSet()
    }

    private fun toggleGlassesMeasure() {
        if (measuringFace) {
            measuringFace = false
            binding.faceShapeButton.setText(R.string.face_measure)
        } else {
            glassesMeasurePrompt = null
            glassesMeasureProgress = 0
            startMeasuringFace()
        }
        renderGlassesFace()
        updateGlassesHint()
    }

    /** The face was measured (and saved to the profile): rank again, and put on the best pair if the worn one does not suit. */
    private fun onGlassesMeasured() {
        binding.faceShapeButton.setText(R.string.face_measure)
        rankGlasses()
        if (glassesSuit.isNotEmpty() && glassesIndex !in glassesSuit) {
            wearGlasses(glassesOrder.first { it in glassesSuit })
        } else {
            buildGlassesRow()
        }
        renderGlassesFace()
        binding.glassesRowScroll.smoothScrollTo(0, 0)
    }

    /** The face card: measuring (with its progress), the face shape and why, or the invitation to measure. */
    private fun renderGlassesFace() {
        val face = profileStore.load().faceShape
        val progress = binding.glassesFaceProgress
        when {
            measuringFace -> {
                binding.glassesFaceTitle.setText(R.string.gl_face_measuring)
                binding.glassesFaceDetail.text = glassesMeasurePrompt ?: getString(R.string.gl_face_look)
                progress.visibility = View.VISIBLE
                progress.setProgressCompat(glassesMeasureProgress, true)
                binding.glassesFaceButton.setText(R.string.gl_face_stop)
            }
            face != null -> {
                binding.glassesFaceTitle.text = getString(R.string.gl_face_title, getString(faceShapeName(face)))
                binding.glassesFaceDetail.setText(when (face) {
                    FaceShape.OVAL -> R.string.gl_face_why_oval
                    FaceShape.ROUND -> R.string.gl_face_why_round
                    FaceShape.SQUARE -> R.string.gl_face_why_square
                    FaceShape.HEART -> R.string.gl_face_why_heart
                    FaceShape.OBLONG -> R.string.gl_face_why_oblong
                })
                progress.visibility = View.GONE
                binding.glassesFaceButton.setText(R.string.gl_face_again)
            }
            else -> {
                binding.glassesFaceTitle.setText(R.string.gl_face_unknown_title)
                binding.glassesFaceDetail.setText(R.string.gl_face_unknown_detail)
                progress.visibility = View.GONE
                binding.glassesFaceButton.setText(R.string.gl_face_measure)
            }
        }
    }

    private fun wearGlasses(index: Int) {
        glassesIndex = index
        binding.overlayView.glassesPair = glassesPairs.getOrNull(index)
        glassesOn = index >= 0
        updateGlassesButton()
        buildGlassesRow()
        updateGlassesHint()
    }

    /** The frames: "None", then each pair as a small drawing in its colour, "Suits you" on those that suit the face. */
    private fun buildGlassesRow() {
        val row = binding.glassesRow
        row.removeAllViews()
        addGlassesTile(-1)
        for (i in glassesOrder) addGlassesTile(i)
        renderGlassesDetail()
    }

    private fun addGlassesTile(index: Int) {
        val d = resources.displayMetrics.density
        val w = (96 * d).roundToInt()
        val h = (68 * d).roundToInt()
        val worn = glassesIndex == index
        val accent = ContextCompat.getColor(this, R.color.home_accent_glasses)
        val faint = ContextCompat.getColor(this, R.color.home_card_stroke)
        val pair = glassesPairs.getOrNull(index)
        val name = when {
            index < 0 -> getString(R.string.gl_none)
            pair != null -> pair.name
            else -> getString(R.string.glasses_built_in)
        }
        val cell = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            val pad = (4 * d).roundToInt()
            setPadding(pad, 0, pad, 0)
            isClickable = true
            isFocusable = true
            contentDescription = name
            setOnClickListener { wearGlasses(index) }
        }
        val tile = FrameLayout(this).apply {
            background = GradientDrawable().apply {
                setColor(if (index >= 0) 0xFFF4F5F7.toInt() else 0x66000000)
                cornerRadius = 16 * d
                if (worn) setStroke((3 * d).roundToInt(), accent) else setStroke((1 * d).roundToInt(), faint)
            }
            clipToOutline = true
        }
        if (index >= 0) {
            val icon = frameIcons.getOrPut(index) {
                FrameIcon.render(pair?.frameShape ?: "rectangular", pair?.frameColour ?: "black", pair?.lenses, (80 * d).roundToInt())
            }
            tile.addView(ImageView(this).apply {
                scaleType = ImageView.ScaleType.CENTER_INSIDE
                setImageBitmap(icon)
            }, FrameLayout.LayoutParams(w, h).apply { topMargin = (6 * d).roundToInt() })
            if (index in glassesSuit) {
                tile.addView(TextView(this).apply {
                    setText(R.string.gl_suits)
                    textSize = 10f
                    setTypeface(typeface, android.graphics.Typeface.BOLD)
                    setTextColor(0xFF06210F.toInt())
                    val px = (7 * d).roundToInt()
                    setPadding(px, (2 * d).roundToInt(), px, (2 * d).roundToInt())
                    background = GradientDrawable().apply {
                        setColor(ContextCompat.getColor(context, R.color.glasses_suits))
                        cornerRadius = 10 * d
                    }
                }, FrameLayout.LayoutParams(FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                    Gravity.TOP or Gravity.START).apply {
                    leftMargin = (6 * d).roundToInt()
                    topMargin = (5 * d).roundToInt()
                })
            }
        } else {
            tile.addView(TextView(this).apply {
                text = name
                gravity = Gravity.CENTER
                textSize = 14f
                setTextColor(ContextCompat.getColor(context, R.color.home_text_secondary))
            }, FrameLayout.LayoutParams(w, h))
        }
        cell.addView(tile, LinearLayout.LayoutParams(w, h))
        if (index >= 0) {
            cell.addView(TextView(this).apply {
                text = name
                gravity = Gravity.CENTER
                textSize = 12f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setTextColor(Color.WHITE)
                if (worn) setTypeface(typeface, android.graphics.Typeface.BOLD)
            }, LinearLayout.LayoutParams(w, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = (6 * d).roundToInt() })
        }
        binding.glassesRow.addView(cell)
    }

    /** Under the frames: what the worn pair is, and whether it suits the face. */
    private fun renderGlassesDetail() {
        val index = glassesIndex
        val pair = glassesPairs.getOrNull(index)
        val face = profileStore.load().faceShape
        binding.glassesDetail.text = when {
            index < 0 -> getString(R.string.gl_detail_pick)
            pair == null -> getString(R.string.glasses_built_in)
            face != null && index in glassesSuit ->
                getString(R.string.gl_detail_suits, pair.name, getString(faceShapeName(face)).lowercase(Locale.getDefault()))
            else -> {
                val shape = (pair.frameShape ?: "").replace('-', ' ').replaceFirstChar { it.uppercase() }
                getString(if (pair.lenses == "sun") R.string.gl_detail_sun else R.string.gl_detail_plain,
                    shape, pair.frameColour ?: "")
            }
        }
    }

    private fun liveGlasses(index: Int) {
        glassesIndex = index
        binding.overlayView.glassesPair = glassesPairs.getOrNull(index)
        glassesOn = index >= 0
        updateGlassesButton()
        buildLiveRow()
        updateLiveHint()
    }

    override fun onStart() {
        super.onStart()
        if (::realLook.isInitialized) realLook.resume()
    }

    override fun onStop() {
        super.onStop()
        realLook.pause()                       // the dressing GPU is let go while the app is away
        if (::liveAi.isInitialized && liveAi.active) {
            liveAi.stop()                      // Live AI too: Resume when back
            runOnUiThread { renderReal() }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        binding.overlayView.glassesScene?.destroy()
        realLook.destroy()
        liveAi.stop()
        thumbExecutor.shutdownNow()
        analysisExecutor.execute {
            poseDetector?.close()
            faceTracker?.close()
        }
        analysisExecutor.shutdown()
    }
}
