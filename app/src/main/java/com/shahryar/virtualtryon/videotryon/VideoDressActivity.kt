package com.shahryar.virtualtryon.videotryon

import android.app.AlertDialog
import android.animation.ValueAnimator
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.text.TextUtils
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.shahryar.virtualtryon.BuildConfig
import com.shahryar.virtualtryon.Garment
import com.shahryar.virtualtryon.GarmentCatalog
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.TryOnCache
import com.shahryar.virtualtryon.databinding.ActivityVideoDressBinding
import com.shahryar.virtualtryon.databinding.ItemProgressStepBinding
import com.shahryar.virtualtryon.databinding.ItemVideoToolBinding
import com.shahryar.virtualtryon.ownclothes.clearSystemBars
import com.shahryar.virtualtryon.phototryon.Shoe
import com.shahryar.virtualtryon.phototryon.ShoeCatalog
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/**
 * Video Try-On, step 2: choose a top, a bottom or both; the video (uncropped) and the garments go to the video
 * engine; its progress is shown; then the dressed video plays on a loop, with the wearer's own beside it a tap
 * away. Each outfit's result is kept in the video's folder, so it is fetched once.
 *
 * Two engines (2026-12-06): the full-outfit engine (outfit_video_engine.py: FLUX.2 dresses a key frame, Wan2.1-VACE
 * the whole video; a top, a bottom and shoes) when the build has its address (local.properties "outfitVideoEngine"),
 * else MagicTryOn (video_engine.py: a top and a bottom), as before. Their results are kept apart (TryOnCache).
 *
 * The wait is 4 to 5 minutes, so it is not a spinner: the wearer's own clip plays (muted, dimmed, a light sweeping
 * down it) with the garments being put on, and below it the real steps from the engine's own progress - sent,
 * getting the video ready, waking the model, dressing the top / bottom, making the video - a bar that fills by
 * step, a clock and a tip that changes. A failure is shown on its step, with Try again.
 *
 * The dressed video: what was tried at the top (names and pictures); the video, which a tap pauses, with the
 * wearer's own playing in step beside it behind a line they drag (Compare); slow motion; Save to the gallery (side
 * by side with the wearer's own, when the engine sent that, or the dressed video only); then Try other clothes (the
 * same video, back to choosing - as Back does) or New video.
 */
class VideoDressActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "VTO-Video"
        private const val POLL_MS = 3000L

        /** The five steps' shares of the bar, and how long each usually takes (the bar creeps within a step). */
        private val WEIGHTS = floatArrayOf(0.04f, 0.14f, 0.20f, 0.52f, 0.10f)
        private val EXPECT_MS = longArrayOf(15_000, 45_000, 70_000, 150_000, 25_000)
        /** The same for the full-outfit engine, whose steps are: sent, video read (~75 s), key frames dressed by
         *  FLUX.2 (~110 s), the whole video by VACE (~115 s), the room and face put back and fetched (~70 s): tests
         *  12 and 13, 2026-12-06. */
        private val WEIGHTS_OUTFIT = floatArrayOf(0.03f, 0.20f, 0.28f, 0.30f, 0.19f)
        private val EXPECT_MS_OUTFIT = longArrayOf(15_000, 80_000, 110_000, 115_000, 70_000)
        private const val SCAN_MS = 2600L
        private const val TIP_MS = 7000L
        private const val SEND = 0
        private const val PREPARE = 1
        private const val LOAD = 2
        private const val DRESS = 3
        private const val MAKE = 4

        /** What Save can put in the gallery, by file name: the engine's side by side (the wearer's own on the left,
         *  dressed on the right; outfit engine, results since 2026-12-06), and the dressed video. */
        private const val SAVE_SIDE = "side_by_side.mp4"
        private const val SAVE_DRESSED = "dressed.mp4"
    }

    private enum class Step { PENDING, ACTIVE, DONE, FAILED }

    private lateinit var binding: ActivityVideoDressBinding
    private lateinit var dir: File
    private val worker = Executors.newSingleThreadExecutor()
    @Volatile private var closed = false
    /** The video is with the engine and being prepared (sent when this screen opened). */
    @Volatile private var uploaded = false

    /** Dress again: the engine is asked afresh, whatever is saved on the phone. */
    private var force = false

    /** Full screen: the video fills the phone, edge to edge; the rest of the result and the bars are hidden. */
    private val fullscreen by lazy {
        com.shahryar.virtualtryon.FullscreenMode(this, {
            listOf(binding.resultHeader, binding.fitCard, binding.resultHint, binding.resultTools, binding.resultButtons,
                binding.redoButton)
        }) { on -> showFullscreen(on) }
    }
    private var panelPadding: IntArray? = null

    /** The full-outfit engine (FLUX.2 + VACE, shoes too) when this build has its address; else MagicTryOn. */
    private val outfitEngine = BuildConfig.OUTFIT_VIDEO_ENGINE.startsWith("http")
    private val engineAddress = if (outfitEngine) BuildConfig.OUTFIT_VIDEO_ENGINE else BuildConfig.VIDEO_TRYON_ENGINE
    /** In front of a result's name, so one engine's video is never shown as the other's. */
    private val engineTag = if (outfitEngine) TryOnCache.OUTFIT_ENGINE else ""
    private val weights get() = if (outfitEngine) WEIGHTS_OUTFIT else WEIGHTS
    private val expectMs get() = if (outfitEngine) EXPECT_MS_OUTFIT else EXPECT_MS

    private var tops: List<Garment> = emptyList()
    private var bottoms: List<Garment> = emptyList()
    private var shoes: List<Shoe> = emptyList()
    private var top: Garment? = null
    private var bottom: Garment? = null
    /** Only with the full-outfit engine: MagicTryOn cannot dress shoes. */
    private var shoe: Shoe? = null
    private var resultDir: File? = null
    /** What of this result is in the gallery already (SAVE_SIDE, SAVE_DRESSED). */
    private val savedKinds = mutableSetOf<String>()
    private var saving = false

    /** Back from the dressed video goes to the clothes, not out of the screen. */
    private val backToChoose = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = showChoose()
    }

    // While waiting.
    private val handler = Handler(Looper.getMainLooper())
    private var waitStart = 0L
    private var stepIndex = SEND
    private var stepSince = 0L
    private var dressTitle: String? = null
    private var fetching = false
    private var failed = false
    private var scan: ValueAnimator? = null
    private var tipIndex = 0
    private val tips by lazy { resources.getStringArray(if (outfitEngine) R.array.vw_tips_outfit else R.array.vw_tips) }

    private val tick = object : Runnable {
        override fun run() {
            val s = ((SystemClock.elapsedRealtime() - waitStart) / 1000).toInt()
            binding.elapsedText.text = getString(if (outfitEngine) R.string.vw_elapsed_outfit else R.string.vw_elapsed,
                s / 60, s % 60)
            val within = ((SystemClock.elapsedRealtime() - stepSince).toFloat() / expectMs[stepIndex]).coerceIn(0f, 0.95f)
            val done = (0 until stepIndex).sumOf { weights[it].toDouble() }.toFloat() + weights[stepIndex] * within
            binding.waitBar.setProgressCompat((done * 1000).toInt(), true)
            handler.postDelayed(this, 1000)
        }
    }

    private val nextTip = object : Runnable {
        override fun run() {
            binding.waitTip.animate().alpha(0f).setDuration(250).withEndAction {
                tipIndex = (tipIndex + 1) % tips.size
                binding.waitTip.text = tips[tipIndex]
                binding.waitTip.animate().alpha(1f).setDuration(250).start()
            }.start()
            handler.postDelayed(this, TIP_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityVideoDressBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()                     // clear of the status bar and the gesture bar
        dir = File(intent.getStringExtra(VideoCaptureActivity.EXTRA_DIR) ?: run { finish(); return })
        binding.dressButton.setOnClickListener { dress() }
        binding.retryButton.setOnClickListener { dress() }
        binding.otherClothesButton.setOnClickListener { showChoose() }
        binding.newVideoButton.setOnClickListener { finish() }
        binding.resultBack.setOnClickListener { showChoose() }
        binding.redoButton.setOnClickListener { askDressAgain() }
        binding.videoFullscreen.setOnClickListener { fullscreen.toggle() }
        onBackPressedDispatcher.addCallback(this, backToChoose)
        onBackPressedDispatcher.addCallback(this, fullscreen.back)      // added last: Back leaves full screen first
        val compare = binding.resultCompare
        compare.mineLabel = getString(R.string.vr_yours)
        compare.dressedLabel = getString(R.string.vr_dressed)
        compare.onStateChanged = { renderTools() }
        binding.toolPlay.root.setOnClickListener {
            compare.setPlaying(!compare.playing)
            renderTools()
        }
        binding.toolSlow.root.setOnClickListener {
            if (!compare.setSlow(!compare.slow)) Toast.makeText(this, R.string.vr_slow_unavailable, Toast.LENGTH_LONG).show()
            renderTools()
        }
        binding.toolCompare.root.setOnClickListener {
            compare.comparing = !compare.comparing
            renderTools()
        }
        binding.toolSave.root.setOnClickListener { askSave() }
        worker.execute {
            // Only the real garments, the ones with product photos: the engine dresses from the photo.
            val all = GarmentCatalog.load(this).filter { GarmentCatalog.offeredForAiTryOn(it) && it.frontPath != null }
            val pairs = if (outfitEngine) ShoeCatalog.load(this) else emptyList()
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                tops = all.filter { it.category == "upper_body" }
                bottoms = all.filter { it.category == "lower_body" }
                shoes = pairs
                buildRow(binding.topsRow, tops.map { Pick(it, it.name, it.shownPath) }) { top = it as Garment? }
                buildRow(binding.bottomsRow, bottoms.map { Pick(it, it.name, it.shownPath) }) { bottom = it as Garment? }
                if (outfitEngine && shoes.isNotEmpty()) {
                    binding.shoesLabel.visibility = View.VISIBLE
                    binding.shoesScroll.visibility = View.VISIBLE
                    binding.chooseNote.setText(R.string.video_choose_note_outfit)
                    buildRow(binding.shoesRow, shoes.map { Pick(it, it.name, it.picturePath) }) { shoe = it as Shoe? }
                }
            }
        }
        worker.execute { sendEarly() }
    }

    /**
     * Sends the video as soon as this screen opens and asks the engine to start preparing it (and to wake its
     * GPU), so that both are done by the time the clothes are chosen. If it fails, dress() sends it again.
     */
    private fun sendEarly() {
        if (!engineAddress.startsWith("http")) return
        // A video dressed before (in any clothes) is not sent early: its outfits may well be on the phone already,
        // and preparing it would wake the engine's GPUs for nothing. dress() sends it if it is needed.
        if (TryOnCache.videoSeen(applicationContext, VideoCaptureActivity.videoFile(dir))) return
        try {
            val client = VideoTryOnClient(engineAddress)
            client.putVideo(dir.name, VideoCaptureActivity.videoFile(dir))
            client.prepare(dir.name)
            uploaded = true
        } catch (e: Exception) {
            Log.w(TAG, "Sending the video early failed; it is sent again when dressing", e)
        }
    }

    override fun onPause() {
        super.onPause()
        binding.resultCompare.hold()
        renderTools()
    }

    override fun onResume() {
        super.onResume()
        binding.resultCompare.unhold()
        renderTools()
    }

    override fun onDestroy() {
        super.onDestroy()
        closed = true
        handler.removeCallbacksAndMessages(null)
        scan?.cancel()
        binding.resultCompare.stop()
        worker.shutdownNow()
    }

    // --- Choosing -----------------------------------------------------------------------------------------

    /** One tile: a garment or a pair of shoes, its name and its picture (an asset). */
    private class Pick(val item: Any, val name: String, val picture: String?)

    private fun buildRow(row: LinearLayout, picks: List<Pick>, onPick: (Any?) -> Unit) {
        row.removeAllViews()
        val d = resources.displayMetrics.density
        val width = (118 * d).roundToInt()
        for (garment in listOf<Pick?>(null) + picks) {
            val cell = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                val pad = (8 * d).roundToInt()
                setPadding(pad, pad, pad, pad)
            }
            // The garment's photo on a rounded white tile, or a quiet "None" tile.
            val picture: View = if (garment != null) {
                ImageView(this).apply {
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    background = GradientDrawable().apply { setColor(Color.WHITE); cornerRadius = 12 * d }
                    clipToOutline = true
                    val p = (6 * d).roundToInt()
                    setPadding(p, p, p, p)
                    garment.picture?.let { setImageBitmap(thumbnail(it)) }
                }
            } else {
                TextView(this).apply {
                    text = getString(R.string.video_none)
                    gravity = Gravity.CENTER
                    textSize = 15f
                    setTextColor(ContextCompat.getColor(context, R.color.home_text_hint))
                    background = GradientDrawable().apply {
                        setColor(0x0FFFFFFF)
                        cornerRadius = 12 * d
                        setStroke((1 * d).roundToInt(), ContextCompat.getColor(context, R.color.home_card_stroke),
                            6 * d, 4 * d)
                    }
                }
            }
            cell.addView(picture, LinearLayout.LayoutParams(width, 0, 1f))
            cell.addView(TextView(this).apply {
                text = garment?.name ?: getString(R.string.video_none)
                setTextColor(Color.WHITE)
                textSize = 13f
                gravity = Gravity.CENTER
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
            }, LinearLayout.LayoutParams(width, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = (6 * d).roundToInt() })
            cell.tag = garment?.item
            cell.setOnClickListener {
                onPick(garment?.item)
                markChosen()
            }
            row.addView(cell, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.MATCH_PARENT)
                .apply { marginEnd = (10 * d).roundToInt() })
        }
        markChosen()
    }

    private fun thumbnail(asset: String): Bitmap? = try {
        assets.open(asset).use { input ->
            BitmapFactory.decodeStream(input, null, BitmapFactory.Options().apply { inSampleSize = 4 })
        }
    } catch (e: Exception) {
        null
    }

    /** The chosen tile in each row: an accent outline and its name in bold; the others a faint outline. */
    private fun markChosen() {
        val d = resources.displayMetrics.density
        val card = ContextCompat.getColor(this, R.color.home_card)
        val faint = ContextCompat.getColor(this, R.color.home_card_stroke)
        val accent = ContextCompat.getColor(this, R.color.home_accent_video)
        for ((row, chosen) in listOf<Pair<LinearLayout, Any?>>(binding.topsRow to top, binding.bottomsRow to bottom,
                binding.shoesRow to shoe)) {
            for (i in 0 until row.childCount) {
                val cell = row.getChildAt(i) as LinearLayout
                val isChosen = cell.tag == chosen
                cell.background = GradientDrawable().apply {
                    setColor(card)
                    cornerRadius = 18 * d
                    if (isChosen) setStroke((3 * d).roundToInt(), accent) else setStroke((1 * d).roundToInt(), faint)
                }
                (cell.getChildAt(1) as TextView).setTypeface(null, if (isChosen) Typeface.BOLD else Typeface.NORMAL)
            }
        }
        binding.dressButton.isEnabled = top != null || bottom != null || (outfitEngine && shoe != null)
        binding.dressButton.alpha = if (binding.dressButton.isEnabled) 1f else 0.45f
    }

    private fun showChoose() {
        fullscreen.set(false)
        stopWaiting()
        binding.resultCompare.stop()
        backToChoose.isEnabled = false
        binding.choosePanel.visibility = View.VISIBLE
        binding.waitPanel.visibility = View.GONE
        binding.resultPanel.visibility = View.GONE
    }

    // --- Dressing -----------------------------------------------------------------------------------------

    /** Where an outfit's result is kept: the engine's tag, then top, bottom (and shoes); MagicTryOn's as always. */
    private fun outfitDir(top: Garment?, bottom: Garment?, shoe: Shoe? = null) =
        File(dir, "results/$engineTag${top?.id ?: "none"}__${bottom?.id ?: "none"}" + (shoe?.let { "__${it.id}" } ?: ""))
            .apply { mkdirs() }

    private fun dress() {
        val top = top
        val bottom = bottom
        val shoe = if (outfitEngine) shoe else null
        if (top == null && bottom == null && shoe == null) return
        val out = outfitDir(top, bottom, shoe)
        val video = VideoCaptureActivity.videoFile(dir)
        val tag = engineTag
        if (!force) {
            if (File(out, "dressed.mp4").exists() && File(out, "original.mp4").exists()) {   // made before: no engine
                val app = applicationContext
                worker.execute { TryOnCache.storeVideo(app, video, top, bottom, out, shoe, tag) }   // kept for later uploads too
                showResult(out)
                return
            }
            // This very video in these clothes, dressed before - in another upload, or before the app was closed.
            if (TryOnCache.restoreVideo(this, video, top, bottom, out, shoe, tag)) {
                showResult(out)
                return
            }
        }
        force = false
        showWaiting(top, bottom, shoe)
        worker.execute {
            try {
                val client = VideoTryOnClient(engineAddress)
                if (!engineAddress.startsWith("http")) throw VideoEngineException(getString(R.string.video_no_engine))
                val session = dir.name
                val video = VideoCaptureActivity.videoFile(dir)
                if (!uploaded) {                           // not sent when the screen opened: send it now
                    client.putVideo(session, video)
                    uploaded = true
                }
                fun sendClothes() {
                    for (g in listOfNotNull(top, bottom)) {
                        client.putGarment(g.id, assets.open(g.frontPath!!).use { it.readBytes() })
                        // The outfit engine dresses the back too (when the wearer turns): the back picture helps.
                        if (outfitEngine) g.backPath?.let { back -> client.putGarment(g.id, assets.open(back).use { it.readBytes() }, "back") }
                    }
                    shoe?.let { s -> client.putGarment(s.id, assets.open(s.picturePath).use { it.readBytes() }) }
                }
                fun start(): String = if (outfitEngine) {
                    client.startOutfitJob(session, top?.let { VideoTryOnClient.Piece(it.id, it.name, it.describe) },
                        bottom?.let { VideoTryOnClient.Piece(it.id, it.name, it.describe) },
                        shoe?.let { VideoTryOnClient.Piece(it.id, it.name, it.describe) })
                } else {
                    client.startJob(session, top?.id, top?.name, bottom?.id, bottom?.name)
                }
                sendClothes()
                val job = try {
                    start()
                } catch (e: VideoEngineException) {
                    // The engine restarted since the video was sent, and no longer has it: send it again (and the
                    // clothes: a restart loses them too).
                    if (e.code != 400) throw e
                    client.putVideo(session, video)
                    sendClothes()
                    start()
                }
                runOnUiThread { if (!isDestroyed) setStep(PREPARE) }
                var status = client.status(job)
                while (!status.finished && !closed) {
                    val s = status
                    runOnUiThread { showStage(s) }
                    Thread.sleep(POLL_MS)
                    status = client.status(job)
                }
                if (closed) return@execute
                if (status.state == "error") throw VideoEngineException(status.error ?: "the engine stopped")
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    fetching = true
                    setStep(MAKE)
                }
                client.download(job, "dressed.mp4", File(out, "dressed.mp4"))
                client.download(job, "original.mp4", File(out, "original.mp4"))
                // The side by side, for Save only: the result shows without it, so an engine that makes none (or a
                // failed fetch) just leaves Save with the dressed video.
                try {
                    client.download(job, SAVE_SIDE, File(out, SAVE_SIDE))
                } catch (e: InterruptedException) {
                    throw e
                } catch (e: Exception) {
                    Log.i(TAG, "No side-by-side video from the engine: Save offers the dressed video only", e)
                }
                TryOnCache.storeVideo(applicationContext, video, top, bottom, out, shoe, tag)
                runOnUiThread { if (!isDestroyed) showResult(out) }
            } catch (e: InterruptedException) {
                return@execute
            } catch (e: Exception) {
                Log.e(TAG, "Video try-on failed", e)
                val message = (e.message ?: e.toString()).lines().last { it.isNotBlank() }.take(300)
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    failed = true
                    stopWaiting()
                    renderSteps(getString(R.string.video_failed, message))
                    binding.waitTip.visibility = View.GONE
                    binding.retryButton.visibility = View.VISIBLE
                }
            }
        }
    }

    /** The engine's stage as a step: never backwards ("dressing the top (1 of 2)" names the dressing step). */
    private fun showStage(s: VideoJobStatus) {
        if (isDestroyed) return
        val stage = s.stage.lowercase()
        val index = if (outfitEngine) when {      // its own steps: the key frames, then the whole video
            stage.startsWith("preparing") || stage == "starting" -> PREPARE
            stage.startsWith("dressing the key") -> LOAD
            stage.startsWith("dressing the video") -> DRESS
            stage.startsWith("making") -> MAKE
            else -> stepIndex
        } else when {
            stage.startsWith("preparing") || stage == "starting" -> PREPARE
            stage.startsWith("loading") -> LOAD
            stage.startsWith("dressing the") -> DRESS
            stage.startsWith("making") -> MAKE
            else -> stepIndex
        }
        if (!outfitEngine && stage.startsWith("dressing the")) {
            val title = s.stage.replaceFirstChar { it.uppercase() }
            if (title != dressTitle) {
                dressTitle = title
                renderSteps()
            }
        }
        if (index > stepIndex) setStep(index)
    }

    // --- Waiting ------------------------------------------------------------------------------------------

    /** The waiting panel: the wearer's own clip playing (muted, dimmed, a light sweeping down it), the garments
     *  being put on, the steps, a bar, a clock and a tip. */
    private fun showWaiting(top: Garment?, bottom: Garment?, shoe: Shoe? = null) {
        backToChoose.isEnabled = false
        binding.choosePanel.visibility = View.GONE
        binding.resultPanel.visibility = View.GONE
        binding.waitPanel.visibility = View.VISIBLE
        binding.retryButton.visibility = View.GONE
        binding.waitOutfit.text = listOfNotNull(top?.name, bottom?.name, shoe?.name).joinToString(" + ")
        binding.waitTop.visibility = if (top != null) View.VISIBLE else View.GONE
        binding.waitBottom.visibility = if (bottom != null) View.VISIBLE else View.GONE
        binding.waitShoe.visibility = if (shoe != null) View.VISIBLE else View.GONE
        top?.shownPath?.let { binding.waitTop.setImageBitmap(thumbnail(it)) }
        bottom?.shownPath?.let { binding.waitBottom.setImageBitmap(thumbnail(it)) }
        shoe?.picturePath?.let { binding.waitShoe.setImageBitmap(thumbnail(it)) }
        binding.waitVideo.setOnPreparedListener { player ->
            player.isLooping = true
            player.setVolume(0f, 0f)
            player.start()
        }
        binding.waitVideo.setOnErrorListener { _, _, _ -> true }      // the clip is a nicety: never an error dialog
        binding.waitVideo.setVideoPath(VideoCaptureActivity.videoFile(dir).absolutePath)
        failed = false
        fetching = false
        dressTitle = null
        waitStart = SystemClock.elapsedRealtime()
        binding.waitBar.setProgressCompat(0, false)
        setStep(SEND)
        handler.removeCallbacks(tick)
        handler.post(tick)
        binding.waitTip.visibility = View.VISIBLE
        binding.waitTip.text = tips[tipIndex]
        handler.removeCallbacks(nextTip)
        handler.postDelayed(nextTip, TIP_MS)
        startScan()
    }

    private fun stopWaiting() {
        handler.removeCallbacks(tick)
        handler.removeCallbacks(nextTip)
        scan?.cancel()
        scan = null
        binding.waitVideo.stopPlayback()
    }

    private fun startScan() {
        if (scan != null) return
        binding.waitStage.post {
            val bar = binding.waitScan.height.toFloat().coerceAtLeast(1f)
            scan = ValueAnimator.ofFloat(-bar, binding.waitStage.height.toFloat()).apply {
                duration = SCAN_MS
                repeatCount = ValueAnimator.INFINITE
                interpolator = LinearInterpolator()
                addUpdateListener { binding.waitScan.translationY = it.animatedValue as Float }
                start()
            }
        }
    }

    private fun setStep(index: Int) {
        stepIndex = index
        stepSince = SystemClock.elapsedRealtime()
        renderSteps()
    }

    /** Each step: done before the current one, the current one active (or failed, with [error]), the rest to come. */
    private fun renderSteps(error: String? = null) {
        val rows = listOf(binding.vStepSend, binding.vStepPrepare, binding.vStepLoad, binding.vStepDress, binding.vStepMake)
        for ((i, row) in rows.withIndex()) {
            val state = when {
                i < stepIndex -> Step.DONE
                i == stepIndex -> if (failed) Step.FAILED else Step.ACTIVE
                else -> Step.PENDING
            }
            val title = when (i) {
                SEND -> getString(if (state == Step.DONE) R.string.vw_send_done else R.string.vw_send)
                PREPARE -> getString(R.string.vw_prepare)
                LOAD -> getString(if (outfitEngine) R.string.vw_keys else R.string.vw_load)
                DRESS -> if (outfitEngine) getString(R.string.vw_video) else dressTitle ?: getString(R.string.vw_dress)
                else -> getString(R.string.vw_make)
            }
            val detail = when {
                state == Step.FAILED -> error
                state != Step.ACTIVE -> null
                i == PREPARE -> getString(R.string.vw_prepare_detail)
                i == LOAD -> getString(if (outfitEngine) R.string.vw_keys_detail else R.string.vw_load_detail)
                i == DRESS -> getString(if (outfitEngine) R.string.vw_video_detail else R.string.vw_dress_detail)
                i == MAKE && fetching -> getString(R.string.vw_fetch_detail)
                else -> null
            }
            step(row, state, title, detail)
        }
    }

    private fun step(row: ItemProgressStepBinding, state: Step, title: String, detail: String?) {
        row.stepSpinner.visibility = if (state == Step.ACTIVE) View.VISIBLE else View.GONE
        row.stepIcon.visibility = if (state == Step.ACTIVE) View.INVISIBLE else View.VISIBLE
        row.stepIcon.setImageResource(when (state) {
            Step.DONE -> R.drawable.ic_check_done
            Step.FAILED -> R.drawable.ic_check_todo
            else -> R.drawable.ic_check_off
        })
        row.stepTitle.text = title
        row.stepTitle.alpha = if (state == Step.PENDING) 0.5f else 1f
        row.stepDetail.visibility = if (detail != null) View.VISIBLE else View.GONE
        row.stepDetail.text = detail
    }

    // --- Watching -----------------------------------------------------------------------------------------

    // --- The dressed video ------------------------------------------------------------------------------------

    private fun showResult(out: File) {
        stopWaiting()
        resultDir = out
        savedKinds.clear()
        saving = false
        binding.choosePanel.visibility = View.GONE
        binding.waitPanel.visibility = View.GONE
        binding.resultPanel.visibility = View.VISIBLE
        backToChoose.isEnabled = true
        val top = top
        val bottom = bottom
        val shoe = if (outfitEngine) shoe else null
        binding.resultOutfit.text = listOfNotNull(top?.name, bottom?.name, shoe?.name).joinToString(" + ")
        binding.resultTop.visibility = if (top != null) View.VISIBLE else View.GONE
        binding.resultBottom.visibility = if (bottom != null) View.VISIBLE else View.GONE
        binding.resultShoe.visibility = if (shoe != null) View.VISIBLE else View.GONE
        top?.shownPath?.let { binding.resultTop.setImageBitmap(thumbnail(it)) }
        bottom?.shownPath?.let { binding.resultBottom.setImageBitmap(thumbnail(it)) }
        shoe?.picturePath?.let { binding.resultShoe.setImageBitmap(thumbnail(it)) }
        // Will it fit? From Photo try-on's measurements if there are any, else the profile's height.
        binding.fitCard.show(listOfNotNull(top, bottom), com.shahryar.virtualtryon.ProfileStore(this).fitBody(),
            getString(R.string.fit_unknown))
        binding.resultCompare.comparing = false          // the dressed video first, whole
        binding.resultCompare.play(File(out, "original.mp4"), File(out, "dressed.mp4"))
        renderTools()
    }

    /**
     * Dress again: only when asked, as it uses engine credit. This outfit is forgotten, here and in the store, and
     * the video is sent again (a new copy for the engine, so it does not hand back its last job).
     */
    private fun askDressAgain() {
        val top = top
        val bottom = bottom
        val shoe = if (outfitEngine) shoe else null
        AlertDialog.Builder(this)
            .setTitle(R.string.cache_redo_title)
            .setMessage(R.string.cache_redo_video)
            .setPositiveButton(R.string.cache_redo_go) { _, _ ->
                binding.resultCompare.stop()
                TryOnCache.forgetVideo(this, VideoCaptureActivity.videoFile(dir), top, bottom, shoe, engineTag)
                val out = outfitDir(top, bottom, shoe)
                File(out, "dressed.mp4").delete()
                File(out, "original.mp4").delete()
                File(out, SAVE_SIDE).delete()
                uploaded = false
                force = true
                dress()
            }
            .setNegativeButton(R.string.cache_redo_keep, null)
            .show()
    }

    /** The video edge to edge in full screen (no margins, square corners), or back in its card. */
    private fun showFullscreen(on: Boolean) {
        val panel = binding.resultPanel
        val pad = panelPadding ?: intArrayOf(panel.paddingLeft, panel.paddingTop, panel.paddingRight, panel.paddingBottom)
            .also { panelPadding = it }
        if (on) panel.setPadding(0, 0, 0, 0) else panel.setPadding(pad[0], pad[1], pad[2], pad[3])
        val d = resources.displayMetrics.density
        binding.resultCard.radius = if (on) 0f else 22 * d
        binding.resultCard.strokeWidth = if (on) 0 else Math.round(d)
        (binding.resultCard.layoutParams as android.view.ViewGroup.MarginLayoutParams).topMargin = if (on) 0 else Math.round(12 * d)
        binding.resultCard.requestLayout()
        binding.videoFullscreen.setImageResource(if (on) R.drawable.ic_fullscreen_exit else R.drawable.ic_fullscreen)
        binding.videoFullscreen.contentDescription = getString(if (on) R.string.fs_exit else R.string.fs_enter)
    }

    /** The four tools as things are: Play or Pause; Slow motion and Compare lit when on; Save, or Saved. */
    private fun renderTools() {
        if (!::binding.isInitialized) return
        val c = binding.resultCompare
        tool(binding.toolPlay, if (c.playing) R.drawable.ic_vt_pause else R.drawable.ic_vt_play,
            if (c.playing) R.string.vr_pause else R.string.vr_play, false)
        tool(binding.toolSlow, R.drawable.ic_vt_slow, R.string.vr_slow, c.slow)
        tool(binding.toolCompare, R.drawable.ic_compare, R.string.vr_compare, c.comparing)
        val saved = allSaved()
        tool(binding.toolSave, if (saved) R.drawable.ic_vt_saved else R.drawable.ic_vt_save,
            if (saved) R.string.vr_saved else R.string.vr_save, false)
        binding.toolSave.root.isEnabled = !saved && !saving
        binding.toolSave.root.alpha = if (saving) 0.5f else 1f
        binding.resultHint.setText(if (c.comparing) R.string.vr_hint_compare else R.string.vr_hint_single)
    }

    private fun tool(t: ItemVideoToolBinding, icon: Int, label: Int, on: Boolean) {
        t.toolIcon.setImageResource(icon)
        t.toolLabel.setText(label)
        t.root.isSelected = on
        t.root.contentDescription = getString(label)
    }

    /** What this result can be saved as: side by side (when the engine sent it), and the dressed video. */
    private fun saveKinds(): List<String> {
        val dir = resultDir ?: return emptyList()
        return listOf(SAVE_SIDE, SAVE_DRESSED).filter { File(dir, it).isFile }
    }

    /** Everything this result can be saved as is in the gallery: Save shows Saved. */
    private fun allSaved(): Boolean = saveKinds().let { it.isNotEmpty() && savedKinds.containsAll(it) }

    /**
     * Save: asks which - side by side, or the dressed video only - when the side by side is here; a result without
     * one (dressed before 2026-12-06, or by MagicTryOn) saves the dressed video at once, as Save always did.
     */
    private fun askSave() {
        if (saving) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Toast.makeText(this, R.string.vr_save_old, Toast.LENGTH_LONG).show()
            return
        }
        val kinds = saveKinds()
        val left = kinds.filter { it !in savedKinds }
        if (left.isEmpty()) return
        if (kinds.size == 1) {
            saveVideo(left[0])
            return
        }
        val names = left.map { getString(if (it == SAVE_SIDE) R.string.vr_save_side else R.string.vr_save_dressed) }
        AlertDialog.Builder(this)
            .setTitle(R.string.vr_save_title)
            .setItems(names.toTypedArray()) { _, which -> saveVideo(left[which]) }
            .setNegativeButton(R.string.engine_cancel, null)
            .show()
    }

    /** [kind] (SAVE_SIDE or SAVE_DRESSED) of this result into the phone's gallery (Movies/Virtual Try-On). */
    private fun saveVideo(kind: String) {
        val dir = resultDir ?: return
        val file = File(dir, kind)
        if (!file.exists() || kind in savedKinds || saving) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Toast.makeText(this, R.string.vr_save_old, Toast.LENGTH_LONG).show()
            return
        }
        saving = true
        renderTools()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val name = if (kind == SAVE_SIDE) "tryon_video_side_by_side_$stamp.mp4" else "tryon_video_$stamp.mp4"
        worker.execute {
            val ok = try {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, name)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Virtual Try-On")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("no gallery entry")
                contentResolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
                contentResolver.update(uri, ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }, null, null)
                true
            } catch (e: Exception) {
                Log.w(TAG, "Could not save the video to the gallery", e)
                false
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                saving = false
                if (ok && resultDir == dir) savedKinds += kind      // still this result (not another outfit's)
                Toast.makeText(this, if (ok) R.string.vr_saved_toast else R.string.vr_save_failed, Toast.LENGTH_LONG).show()
                renderTools()
            }
        }
    }
}
