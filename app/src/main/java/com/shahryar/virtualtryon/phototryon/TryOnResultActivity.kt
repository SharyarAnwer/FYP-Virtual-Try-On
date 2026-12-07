package com.shahryar.virtualtryon.phototryon

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.animation.LinearInterpolator
import android.widget.LinearLayout
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.shahryar.virtualtryon.Garment
import com.shahryar.virtualtryon.GarmentCatalog
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.TryOnCache
import com.shahryar.virtualtryon.databinding.ActivityTryonResultBinding
import com.shahryar.virtualtryon.databinding.ItemProgressStepBinding
import com.shahryar.virtualtryon.ownclothes.clearSystemBars
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Photo Try-On, stage 5: one outfit on the wearer, as a turntable of real photos. The engine
 * dresses the capture's views and they are shown one at a time: drag a finger across the picture
 * and it steps to the next view, each fading into the next. It is how shops show a product from all
 * sides, and the reason it is used here is that every view is a photograph of the wearer: nothing
 * about them is made up except the clothes.
 *
 * The views arrive one by one, front first, and the turntable works from the first of them: a view
 * that has not arrived yet is stepped over. There is a dot for each view that has arrived (tap one to
 * show it), and "Compare with original" puts the photo as it was against the dressed one, split by a
 * line the wearer drags (the engine sends the photo framed exactly as it dressed it, so they line up). Every view is saved with the capture as it arrives, so
 * an outfit seen once is shown again from the phone, with no engine and no wait. Save puts the view showing in the
 * gallery: side by side with the photo as it was (original left, dressed right), or dressed only.
 *
 * While the engine works (a minute or three), the screen is not left blank: the wearer's own front
 * photo is shown dimmed with a light sweeping down it and the garments being put on, and below it
 * the real steps - photos sent, dressing ("2 of 4 ready", from the engine's own count), ready - a
 * running clock with the usual time, and a tip that changes every few seconds. A failure says so on
 * its step, with Try again.
 */
class TryOnResultActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "VTO-Photo"
        const val EXTRA_TOP = "top"
        const val EXTRA_BOTTOM = "bottom"
        /** The shoes' id in the shoe catalogue ([ShoeCatalog]); absent: the feet are left as in the photos. */
        const val EXTRA_SHOE = "shoe"
        /** Dress again: skip what is saved on the phone and have the engine dress the photos afresh. */
        const val EXTRA_FORCE = "force"
        private const val POLL_MS = 1000L

        /** How far a finger moves, in dp, for the turntable to step one view. */
        private const val STEP_DP = 44f
        private const val FADE_MS = 140L

        /** The light down the photo takes this long per sweep; a tip stays this long. */
        private const val SCAN_MS = 2400L
        private const val TIP_MS = 6000L
        private const val GARMENT_PX = 160
    }

    private enum class Step { PENDING, ACTIVE, DONE, FAILED }

    private lateinit var binding: ActivityTryonResultBinding
    private lateinit var photosDir: File
    private lateinit var resultDir: File
    private var top: Garment? = null
    private var bottom: Garment? = null
    private var shoe: Shoe? = null
    private val frames = arrayOfNulls<Bitmap>(Photos.VIEWS.size)
    private val befores = arrayOfNulls<Bitmap>(Photos.VIEWS.size)
    private val dots = ArrayList<Pair<Int, View>>()      // (view, its dot), for the views that have arrived
    private var comparing = false
    private var showing = -1
    private var chosen = false
    @Volatile private var stopped = false
    /** Dress again: the engine is asked afresh, whatever is saved. */
    private var force = false
    /** A view is being put in the gallery (Save). */
    private var saving = false

    /** Full screen: the turntable fills the phone; the rest of the screen and the bars are hidden. */
    private val fullscreen by lazy {
        com.shahryar.virtualtryon.FullscreenMode(this,
            { listOf(binding.resultTitle, binding.statusRow, binding.fitCard, binding.progressCard, binding.actionsRow, binding.dots) }) { on ->
            binding.fullscreenButton.setImageResource(if (on) R.drawable.ic_fullscreen_exit else R.drawable.ic_fullscreen)
            binding.fullscreenButton.contentDescription = getString(if (on) R.string.fs_exit else R.string.fs_enter)
        }
    }

    // While waiting.
    private val handler = Handler(Looper.getMainLooper())
    private var startedAt = 0L
    private var scan: ValueAnimator? = null
    private var tipIndex = 0
    private val tips by lazy { resources.getStringArray(R.array.rw_tips) }
    private var sent = false

    private val tick = object : Runnable {
        override fun run() {
            val s = ((SystemClock.elapsedRealtime() - startedAt) / 1000).toInt()
            binding.elapsedText.text = getString(R.string.rw_elapsed, s / 60, s % 60)
            handler.postDelayed(this, 1000)
        }
    }

    private val nextTip = object : Runnable {
        override fun run() {
            binding.tipText.animate().alpha(0f).setDuration(250).withEndAction {
                tipIndex = (tipIndex + 1) % tips.size
                binding.tipText.text = tips[tipIndex]
                binding.tipText.animate().alpha(1f).setDuration(250).start()
            }.start()
            handler.postDelayed(this, TIP_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityTryonResultBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()
        val path = intent.getStringExtra(PhotoProfileActivity.EXTRA_PHOTOS_DIR)
        if (path == null) {
            finish()
            return
        }
        photosDir = File(path)
        val garments = GarmentCatalog.load(this)
        top = garments.firstOrNull { it.id == intent.getStringExtra(EXTRA_TOP) }
        bottom = garments.firstOrNull { it.id == intent.getStringExtra(EXTRA_BOTTOM) }
        shoe = ShoeCatalog.byId(this, intent.getStringExtra(EXTRA_SHOE))
        resultDir = Results.dir(photosDir, top, bottom, shoe)
        binding.resultTitle.text = listOfNotNull(top?.name, bottom?.name, shoe?.name).joinToString(" + ")
        // Will it fit? From the measurements of these photos, saved when the profile screen read them.
        binding.fitCard.show(listOfNotNull(top, bottom), com.shahryar.virtualtryon.ProfileStore(this).fitBody(),
            getString(R.string.fit_unknown))
        binding.retryButton.setOnClickListener { fetch() }
        binding.compare.beforeLabel = getString(R.string.rc_before)
        binding.compare.afterLabel = getString(R.string.rc_after)
        binding.compareButton.setOnClickListener { setComparing(!comparing) }
        binding.redoButton.setOnClickListener { askDressAgain() }
        binding.fullscreenButton.setOnClickListener { fullscreen.toggle() }
        binding.saveButton.setOnClickListener { askSave() }
        onBackPressedDispatcher.addCallback(this, fullscreen.back)
        force = intent.getBooleanExtra(EXTRA_FORCE, false)
        // Dressed before - these very photos, these clothes, in any upload, even before the app was closed:
        // taken from the phone, not the engine.
        if (!force) {
            TryOnCache.restorePhotos(this, photosDir, Photos.present(photosDir), top, bottom, { Photos.file(photosDir, it) },
                { Results.file(resultDir, it) }, { Results.beforeFile(resultDir, it) }, shoe = shoe)
        }
        setUpDrag()

        // Whatever is already on the phone is shown at once.
        for ((i, view) in Photos.VIEWS.withIndex()) if (Results.file(resultDir, view).exists()) arrived(i)
        if (Results.complete(photosDir, resultDir)) {
            binding.resultStatus.setText(R.string.result_saved)
            binding.redoButton.visibility = View.VISIBLE
            binding.fullscreenButton.visibility = View.VISIBLE
            binding.saveButton.visibility = View.VISIBLE
            keepAll()                                    // results from before the store: kept in it too
        } else {
            prepareWaiting()
            askThenFetch()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopped = true
        handler.removeCallbacksAndMessages(null)
        scan?.cancel()
    }

    // ------------------------------------------------------------------------------ waiting

    /** The wearer's own front photo (dimmed, under the sweeping light) and the garments being put on. */
    private fun prepareWaiting() {
        binding.putOnTop.visibility = if (top != null) View.VISIBLE else View.GONE
        binding.putOnBottom.visibility = if (bottom != null) View.VISIBLE else View.GONE
        binding.putOnShoes.visibility = if (shoe != null) View.VISIBLE else View.GONE
        Thread {
            val front = Photos.loadUpright(Photos.file(photosDir, Photos.FRONT), 1000)
            val topPicture = top?.shownPath?.let { assetPicture(it) }
            val bottomPicture = bottom?.shownPath?.let { assetPicture(it) }
            val shoePicture = shoe?.picturePath?.let { assetPicture(it) }
            ui {
                binding.waitingPhoto.setImageBitmap(front)
                binding.putOnTop.setImageBitmap(topPicture)
                binding.putOnBottom.setImageBitmap(bottomPicture)
                binding.putOnShoes.setImageBitmap(shoePicture)
            }
        }.start()
    }

    private fun assetPicture(path: String): Bitmap? = try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        assets.open(path).use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outHeight / (sample * 2) >= GARMENT_PX) sample *= 2
        assets.open(path).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample }) }
    } catch (e: Exception) {
        null
    }

    /** The light sweeping down the photo, over and over, until the first dressed view arrives. */
    private fun startScan() {
        if (scan != null) return
        binding.turntable.post {
            val bar = binding.scanBar.height.toFloat().coerceAtLeast(1f)
            val height = binding.turntable.height.toFloat()
            scan = ValueAnimator.ofFloat(-bar, height).apply {
                duration = SCAN_MS
                repeatCount = ValueAnimator.INFINITE
                interpolator = LinearInterpolator()
                addUpdateListener { binding.scanBar.translationY = it.animatedValue as Float }
                start()
            }
        }
    }

    private fun stopScan() {
        scan?.cancel()
        scan = null
    }

    private fun showWaiting() {
        binding.progressCard.visibility = View.VISIBLE
        binding.retryButton.visibility = View.GONE
        binding.resultStatus.visibility = View.GONE
        if (frames.none { it != null }) {
            binding.waitingLayer.visibility = View.VISIBLE
            startScan()
        }
        startedAt = SystemClock.elapsedRealtime()
        handler.removeCallbacks(tick)
        handler.post(tick)
        binding.tipText.visibility = View.VISIBLE
        binding.tipText.text = tips[tipIndex]
        handler.removeCallbacks(nextTip)
        handler.postDelayed(nextTip, TIP_MS)
    }

    private fun stopWaiting() {
        handler.removeCallbacks(tick)
        handler.removeCallbacks(nextTip)
    }

    /** One step's look: an empty ring (to come), a spinner (now), a tick (done) or "!" (failed), and its words. */
    private fun step(row: ItemProgressStepBinding, state: Step, title: Int, detail: String? = null) {
        row.stepSpinner.visibility = if (state == Step.ACTIVE) View.VISIBLE else View.GONE
        row.stepIcon.visibility = if (state == Step.ACTIVE) View.INVISIBLE else View.VISIBLE
        row.stepIcon.setImageResource(when (state) {
            Step.DONE -> R.drawable.ic_check_done
            Step.FAILED -> R.drawable.ic_check_todo
            else -> R.drawable.ic_check_off
        })
        row.stepTitle.setText(title)
        row.stepTitle.alpha = if (state == Step.PENDING) 0.5f else 1f
        row.stepDetail.visibility = if (detail != null) View.VISIBLE else View.GONE
        row.stepDetail.text = detail
    }

    // ------------------------------------------------------------------------------ fetching

    private fun askThenFetch() {
        val flag = File(photosDir, PhotoProfileActivity.CONSENT_FILE)
        if (flag.exists()) {
            fetch()
            return
        }
        AlertDialog.Builder(this).setMessage(R.string.result_consent)
            .setPositiveButton(R.string.result_send) { _, _ ->
                flag.writeText("yes")
                fetch()
            }
            .setNegativeButton(R.string.engine_cancel) { _, _ -> finish() }.setCancelable(false).show()
    }

    /** Asks the engine for the outfit and brings each view over as it is finished. */
    private fun fetch() {
        val total = Photos.present(photosDir).size.coerceAtLeast(1)
        sent = false
        showWaiting()
        step(binding.stepSend, Step.ACTIVE, R.string.rw_step_send)
        step(binding.stepDress, Step.PENDING, R.string.rw_step_dress)
        step(binding.stepReady, Step.PENDING, R.string.rw_step_ready)
        val address = EngineSettings(this).address
        Thread {
            try {
                val client = TryOnClient(address)
                val job = TryOnRunner(applicationContext, client, photosDir, fresh = force).request(top, bottom, shoe)
                sent = true
                ui {
                    step(binding.stepSend, Step.DONE, R.string.rw_step_send_done)
                    step(binding.stepDress, Step.ACTIVE, R.string.rw_step_dress, getString(R.string.rw_step_dress_first))
                }
                while (!stopped) {
                    val status = client.status(job)
                    for (part in status.parts) {
                        val index = Photos.VIEWS.indexOf(part)
                        val file = if (index >= 0) Results.file(resultDir, part) else continue
                        if (!file.exists()) {
                            // The framed photo first (for the compare slider; an older engine has none), then the
                            // dressed one, whose arrival shows it.
                            try {
                                client.download(job, "${part}_before.jpg", Results.beforeFile(resultDir, part))
                            } catch (e: Exception) {
                                Log.i(TAG, "No framed photo for $part: no compare slider for it")
                            }
                            client.download(job, TryOnClient.FILES.getValue(part), file)
                            TryOnCache.storePhoto(applicationContext, Photos.file(photosDir, part), part, top, bottom,
                                file, Results.beforeFile(resultDir, part), shoe)
                            ui { arrived(index) }
                        }
                    }
                    val ready = status.parts.count { it in Photos.VIEWS }
                    ui {
                        when {
                            status.error != null -> failed(status.error)
                            status.finished -> finished(total)
                            ready > 0 -> step(binding.stepDress, Step.ACTIVE, R.string.rw_step_dress,
                                getString(R.string.rw_step_dress_count, ready, total))
                        }
                    }
                    if (status.finished) break
                    Thread.sleep(POLL_MS)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Fetching the outfit failed", e)
                ui { failed(e.message ?: "unknown") }
            }
        }.start()
    }

    private fun ui(block: () -> Unit) = runOnUiThread { if (!isDestroyed && !stopped) block() }

    /** Keeps every view of this outfit that is on the phone in the store ([TryOnCache]). */
    private fun keepAll() {
        val app = applicationContext
        val views = Photos.present(photosDir)
        Thread {
            for (view in views) TryOnCache.storePhoto(app, Photos.file(photosDir, view), view, top, bottom,
                Results.file(resultDir, view), Results.beforeFile(resultDir, view), shoe)
        }.start()
    }

    /**
     * Dress again: only when asked, as it uses engine credit. This outfit's pictures are forgotten, here and in the
     * store, and the screen opens again with the engine asked afresh.
     */
    private fun askDressAgain() {
        AlertDialog.Builder(this)
            .setTitle(R.string.cache_redo_title)
            .setMessage(R.string.cache_redo_photo)
            .setPositiveButton(R.string.cache_redo_go) { _, _ ->
                val views = Photos.present(photosDir)
                TryOnCache.forgetPhotos(this, views, top, bottom, shoe) { Photos.file(photosDir, it) }
                for (view in views) {
                    Results.file(resultDir, view).delete()
                    Results.beforeFile(resultDir, view).delete()
                }
                startActivity(Intent(intent).putExtra(EXTRA_FORCE, true))
                finish()
            }
            .setNegativeButton(R.string.cache_redo_keep, null)
            .show()
    }

    /** All views are here: every step ticked, then the card makes way for the turntable. */
    private fun finished(total: Int) {
        stopWaiting()
        stopScan()
        step(binding.stepSend, Step.DONE, R.string.rw_step_send_done)
        step(binding.stepDress, Step.DONE, R.string.rw_step_dress, getString(R.string.rw_step_dress_count, total, total))
        step(binding.stepReady, Step.DONE, R.string.rw_step_ready, getString(R.string.rw_step_ready_detail))
        binding.tipText.visibility = View.GONE
        binding.waitingLayer.visibility = View.GONE
        handler.postDelayed({
            binding.progressCard.animate().alpha(0f).setDuration(300).withEndAction {
                binding.progressCard.visibility = View.GONE
                binding.progressCard.alpha = 1f
                binding.resultStatus.visibility = View.VISIBLE
                binding.resultStatus.setText(R.string.result_done)
                binding.redoButton.visibility = View.VISIBLE
                binding.fullscreenButton.visibility = View.VISIBLE
                binding.saveButton.visibility = View.VISIBLE
            }.start()
        }, 1500)
    }

    /** What went wrong, on the step it went wrong at, with Try again. */
    private fun failed(why: String) {
        stopWaiting()
        stopScan()
        val words = why.lines().lastOrNull { it.isNotBlank() } ?: why
        if (sent) {
            step(binding.stepDress, Step.FAILED, R.string.rw_step_failed, getString(R.string.result_error, words))
        } else {
            step(binding.stepSend, Step.FAILED, R.string.rw_step_failed, getString(R.string.result_error, words))
        }
        binding.tipText.visibility = View.GONE
        binding.retryButton.visibility = View.VISIBLE
    }

    /** A view is on the phone: read it in (and its framed photo, if there is one), and show it if nothing better is. */
    private fun arrived(index: Int) {
        frames[index] = BitmapFactory.decodeFile(Results.file(resultDir, Photos.VIEWS[index]).path) ?: return
        befores[index] = Results.beforeFile(resultDir, Photos.VIEWS[index]).takeIf { it.exists() }
            ?.let { BitmapFactory.decodeFile(it.path) }
        rebuildDots()
        // The first dressed view takes the place of the dimmed photo.
        if (binding.waitingLayer.visibility == View.VISIBLE) {
            stopScan()
            binding.waitingLayer.animate().alpha(0f).setDuration(300).withEndAction {
                binding.waitingLayer.visibility = View.GONE
                binding.waitingLayer.alpha = 1f
            }.start()
        }
        // The front is what the wearer wants first, unless they have already turned it themselves.
        if (showing < 0 || (index == 0 && !chosen)) show(index) else paintDots()
        if (frames.count { it != null } >= 2 && !comparing) binding.turnHint.visibility = if (chosen) View.GONE else View.VISIBLE
    }

    // ------------------------------------------------------------------------------ comparing

    /** On: the photo showing as it was against dressed, with a line to drag. Off: back to turning. */
    private fun setComparing(on: Boolean) {
        comparing = on && showing >= 0 && befores[showing] != null
        binding.compare.visibility = if (comparing) View.VISIBLE else View.GONE
        binding.pictureAbove.visibility = if (comparing) View.INVISIBLE else View.VISIBLE
        binding.pictureBelow.visibility = if (comparing) View.INVISIBLE else View.VISIBLE
        if (comparing) binding.compare.set(befores[showing], frames[showing])
        binding.compareButton.setText(if (comparing) R.string.rc_turn else R.string.rc_compare)
        binding.turnHint.setText(if (comparing) R.string.rc_hint else R.string.result_hint)
        binding.turnHint.visibility = if (comparing || (frames.count { it != null } >= 2 && !chosen)) View.VISIBLE else View.GONE
    }

    /** The compare button, for a view that has its framed photo. */
    private fun refreshCompareButton() {
        binding.compareButton.visibility = if (showing >= 0 && befores[showing] != null) View.VISIBLE else View.GONE
        if (comparing && (showing < 0 || befores[showing] == null)) setComparing(false)
        else if (comparing) binding.compare.set(befores[showing], frames[showing])
    }

    // ------------------------------------------------------------------------------ saving

    /** Save: the view showing, side by side with the photo as it was, or dressed only (asked when it has both). */
    private fun askSave() {
        val index = showing
        if (index < 0 || frames[index] == null || saving) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Toast.makeText(this, R.string.vr_save_old, Toast.LENGTH_LONG).show()
            return
        }
        if (befores[index] == null) {                    // no framed photo (an older engine): the dressed one only
            savePicture(index, sideBySide = false)
            return
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.rs_save_title)
            .setItems(arrayOf(getString(R.string.rs_save_side), getString(R.string.rs_save_dressed))) { _, which ->
                savePicture(index, sideBySide = which == 0)
            }
            .setNegativeButton(R.string.engine_cancel, null)
            .show()
    }

    /** View [index] into the phone's gallery (Pictures/Virtual Try-On), beside the photo as it was or on its own. */
    private fun savePicture(index: Int, sideBySide: Boolean) {
        val dressed = frames[index] ?: return
        val before = if (sideBySide) befores[index] ?: return else null
        if (saving || Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        saving = true
        val view = Photos.VIEWS[index]
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val name = "tryon_photo_${view}_" + (if (before != null) "side_by_side_" else "") + "$stamp.jpg"
        Thread {
            var uri: Uri? = null
            val ok = try {
                val picture = if (before != null) besideOriginal(before, dressed) else dressed
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Virtual Try-On")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw IllegalStateException("no gallery entry")
                contentResolver.openOutputStream(uri)!!.use { picture.compress(Bitmap.CompressFormat.JPEG, 95, it) }
                contentResolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
                if (picture !== dressed) picture.recycle()
                true
            } catch (e: Exception) {
                Log.w(TAG, "Could not save the picture to the gallery", e)
                uri?.let { runCatching { contentResolver.delete(it, null, null) } }    // no half-written entry left
                false
            }
            runOnUiThread {
                saving = false
                if (isDestroyed) return@runOnUiThread
                Toast.makeText(this, if (ok) R.string.vr_saved_toast else R.string.rs_save_failed, Toast.LENGTH_LONG).show()
            }
        }.start()
    }

    /** The photo as it was on the left and the dressed one on the right, at the dressed one's height (the engine
     *  frames both alike, so they match); no labels, like the video engine's side by side. */
    private fun besideOriginal(before: Bitmap, dressed: Bitmap): Bitmap {
        val height = dressed.height
        val width = (before.width * height.toFloat() / before.height).roundToInt()
        val out = Bitmap.createBitmap(width + dressed.width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.BLACK)
        canvas.drawBitmap(before, null, Rect(0, 0, width, height), Paint(Paint.FILTER_BITMAP_FLAG))
        canvas.drawBitmap(dressed, width.toFloat(), 0f, null)
        return out
    }

    // ------------------------------------------------------------------------------ the turntable

    /** Fades from the view showing to view [index]. */
    private fun show(index: Int) {
        val picture = frames[index] ?: return
        if (showing >= 0) binding.pictureBelow.setImageBitmap(frames[showing])
        binding.pictureAbove.animate().cancel()
        binding.pictureAbove.alpha = if (showing >= 0) 0f else 1f
        binding.pictureAbove.setImageBitmap(picture)
        binding.pictureAbove.animate().alpha(1f).setDuration(FADE_MS).start()
        showing = index
        paintDots()
        refreshCompareButton()
    }

    /** Steps [by] views round, over any that have not arrived. */
    private fun turn(by: Int) {
        if (showing < 0 || by == 0) return
        val n = frames.size
        val step = if (by > 0) 1 else -1
        var at = showing
        repeat(kotlin.math.abs(by)) {
            for (k in 1..n) {
                val next = ((at + step * k) % n + n) % n
                if (frames[next] != null) {
                    at = next
                    break
                }
            }
        }
        if (at != showing) show(at)
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setUpDrag() {
        val stepPx = STEP_DP * resources.displayMetrics.density
        var startX = 0f
        var used = 0f
        binding.turntable.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    startX = event.x
                    used = 0f
                }
                MotionEvent.ACTION_MOVE -> {
                    val steps = ((event.x - startX - used) / stepPx).toInt()
                    if (steps != 0) {
                        used += steps * stepPx
                        chosen = true
                        binding.turnHint.visibility = View.GONE
                        // Dragging to the left brings round the next view to the wearer's left.
                        turn(-steps)
                    }
                }
            }
            true
        }
    }

    /** One dot for each view that has arrived, in turning order; a tap shows that view. */
    private fun rebuildDots() {
        binding.dots.removeAllViews()
        dots.clear()
        val d = resources.displayMetrics.density
        val size = (12 * d).roundToInt()
        val gap = (7 * d).roundToInt()
        val arrived = frames.indices.filter { frames[it] != null }
        for ((n, view) in arrived.withIndex()) {
            val dot = View(this).apply {
                background = GradientDrawable().apply { shape = GradientDrawable.OVAL }
                contentDescription = getString(R.string.rc_dot, n + 1, arrived.size)
                isClickable = true
                setOnClickListener {
                    chosen = true
                    show(view)
                }
            }
            binding.dots.addView(dot, LinearLayout.LayoutParams(size, size).apply { setMargins(gap, 0, gap, 0) })
            dots += view to dot
        }
        paintDots()
    }

    /** White for the view showing, grey for the others that have arrived. */
    private fun paintDots() {
        for ((view, dot) in dots) {
            (dot.background as GradientDrawable).setColor(if (view == showing) 0xFFFFFFFF.toInt() else 0xFF5E6A73.toInt())
        }
    }
}
