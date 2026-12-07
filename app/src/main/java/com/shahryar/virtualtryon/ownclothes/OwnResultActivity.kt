package com.shahryar.virtualtryon.ownclothes

import android.app.AlertDialog
import android.app.Activity
import android.content.ContentValues
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.shahryar.virtualtryon.BuildConfig
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.TryOnCache
import com.shahryar.virtualtryon.databinding.ActivityOwnResultBinding
import java.io.File
import java.util.concurrent.Executors

/**
 * "Your own clothes", the result: the dressing runs on the engine (the front, then the back if both backs were
 * given; a ticking clock meanwhile), then the dressed photo is shown over the wearer's own with a slider to
 * compare, and a Front | Back switch when there is a back. "Another garment" goes back keeping the wearer's
 * photos; "Save to gallery" puts the picture shown in Pictures/Virtual Try-On.
 */
class OwnResultActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_SESSION = "own_session"
        const val EXTRA_BACK_SESSION = "own_back_session"
        const val EXTRA_GARMENT = "own_garment"
        const val EXTRA_CATEGORY = "own_category"
        const val RESULT_ANOTHER = Activity.RESULT_FIRST_USER + 1
        private const val TAG = "VTO-Own"
        private const val GIVE_UP_MS = 6 * 60_000L
        private const val FRONT = "front"
        private const val BACK = "back"
    }

    private lateinit var binding: ActivityOwnResultBinding
    private val worker = Executors.newSingleThreadExecutor()
    private val handler = Handler(Looper.getMainLooper())
    private val client by lazy { OwnClothesClient(BuildConfig.OWN_CLOTHES_ENGINE) }
    private lateinit var session: String
    private var backSession: String? = null
    private lateinit var garment: OwnGarment
    private lateinit var category: String
    @Volatile private var alive = true
    private var started = 0L
    private var shown = FRONT
    private var views = listOf(FRONT)
    private val saved = mutableSetOf<String>()

    private val tick = object : Runnable {
        override fun run() {
            val s = ((SystemClock.elapsedRealtime() - started) / 1000).toInt()
            binding.elapsedText.text = getString(if (backSession != null) R.string.own_waiting_elapsed_both else R.string.own_waiting_elapsed, s)
            handler.postDelayed(this, 1000)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityOwnResultBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()
        val s = intent.getStringExtra(EXTRA_SESSION)
        val g = intent.getStringExtra(EXTRA_GARMENT)?.let { OwnStore.garment(this, it) }
        if (s == null || g == null) {
            finish()
            return
        }
        session = s
        backSession = intent.getStringExtra(EXTRA_BACK_SESSION)
        garment = g
        category = intent.getStringExtra(EXTRA_CATEGORY) ?: g.category
        binding.compare.beforeLabel = getString(R.string.own_before)
        binding.compare.afterLabel = getString(R.string.own_after)
        binding.anotherButton.setOnClickListener {
            setResult(RESULT_ANOTHER)
            finish()
        }
        binding.saveButton.setOnClickListener { save() }
        binding.retryButton.setOnClickListener { dress() }
        binding.redoButton.setOnClickListener { askDressAgain() }
        binding.frontTab.setOnClickListener { show(FRONT) }
        binding.backTab.setOnClickListener { show(BACK) }
        dress()
    }

    override fun onDestroy() {
        super.onDestroy()
        alive = false
        handler.removeCallbacksAndMessages(null)
        worker.shutdownNow()
    }

    private fun personFile(id: String, cropped: Boolean) =
        File(OwnStore.peopleDir(this), if (cropped) "${id}_cropped.jpg" else "$id.jpg")

    /**
     * Where a side's dressed picture is kept: named by what was dressed - the wearer's photos (their names are
     * their content), the garment's cut-outs (by their content) and the kind of garment - so the same
     * combination is shown from the phone however it was picked again.
     */
    private fun resultFile(side: String): File {
        val cuts = listOf(garment.front, garment.back).joinToString("_") { TryOnCache.fingerprint(it) ?: "none" }
        val key = "${session}__${backSession ?: "none"}__${cuts}__$category"
        return File(OwnStore.resultsDir(this), key + if (side == BACK) "_back.jpg" else ".jpg")
    }

    /** Dress again: only when asked, as it uses engine credit. The saved picture is forgotten and made afresh. */
    private fun askDressAgain() {
        AlertDialog.Builder(this)
            .setTitle(R.string.cache_redo_title)
            .setMessage(R.string.cache_redo_photo)
            .setPositiveButton(R.string.cache_redo_go) { _, _ ->
                resultFile(FRONT).delete()
                resultFile(BACK).delete()
                dress()
            }
            .setNegativeButton(R.string.cache_redo_keep, null)
            .show()
    }

    private fun dress() {
        // Dressed before, this very combination: from the phone, no engine.
        if (resultFile(FRONT).isFile) {
            views = if (backSession != null && resultFile(BACK).isFile) listOf(FRONT, BACK) else listOf(FRONT)
            saved.clear()
            binding.redoButton.visibility = View.VISIBLE
            show(FRONT)
            return
        }
        binding.redoButton.visibility = View.GONE
        binding.compare.visibility = View.GONE
        binding.viewTabs.visibility = View.GONE
        binding.waitPanel.visibility = View.VISIBLE
        binding.spinner.visibility = View.VISIBLE
        binding.retryButton.visibility = View.GONE
        saveOn(false)
        binding.stageText.setText(R.string.own_waiting)
        started = SystemClock.elapsedRealtime()
        handler.removeCallbacks(tick)
        handler.post(tick)
        worker.execute {
            try {
                val job = start()
                val deadline = SystemClock.elapsedRealtime() + GIVE_UP_MS
                var status = client.status(job)
                while (alive && !status.finished) {
                    if (SystemClock.elapsedRealtime() > deadline) throw OwnEngineException("it took too long")
                    val back = status.stage.contains("back")
                    runOnUiThread { if (alive) binding.stageText.setText(if (back) R.string.own_waiting_back else R.string.own_waiting) }
                    Thread.sleep(2000)
                    status = try {
                        client.status(job)
                    } catch (e: OwnEngineException) {
                        if (e.code != 0) throw e         // a network blip: ask again next time round
                        status
                    }
                }
                if (!alive) return@execute
                if (status.state == "error") {
                    Log.w(TAG, "The engine failed: ${status.error}")
                    throw OwnEngineException(status.error?.trim()?.lines()?.lastOrNull()?.take(140) ?: "the engine stopped")
                }
                client.download(job, resultFile(FRONT))
                val made = mutableListOf(FRONT)
                if (BACK in status.views) {
                    try {
                        client.download(job, resultFile(BACK), "dressed_back.jpg")
                        made += BACK
                    } catch (e: Exception) {
                        Log.w(TAG, "The back could not be fetched", e)
                    }
                }
                runOnUiThread {
                    if (!alive) return@runOnUiThread
                    views = made
                    saved.clear()
                    binding.redoButton.visibility = View.VISIBLE
                    show(FRONT)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Dressing failed", e)
                runOnUiThread { if (alive) fail(e.message ?: "") }
            }
        }
    }

    /**
     * Starts the dressing. If the engine lacks something it is given only that: first the garment's cut-outs (a
     * plain upload - a cut-out taken from the phone has not been sent yet), and only if it still lacks the
     * wearer's photos are they sent again (which crops them again on its GPU).
     */
    private fun start(): String = try {
        client.startJob(session, garment.id, category, backSession)
    } catch (e: OwnEngineException) {
        if (e.code != 400) throw e
        client.putGarmentCut(garment.id, "front", garment.front.readBytes())
        if (garment.back.exists()) client.putGarmentCut(garment.id, "back", garment.back.readBytes())
        try {
            client.startJob(session, garment.id, category, backSession)
        } catch (e2: OwnEngineException) {
            if (e2.code != 400) throw e2
            for (id in listOfNotNull(session, backSession)) {
                val original = personFile(id, false)
                if (original.exists()) personFile(id, true).writeBytes(client.putPerson(id, OwnStore.uprightJpeg(original)))
            }
            client.startJob(session, garment.id, category, backSession)
        }
    }

    /** One side's dressed picture over the wearer's own photo of that side. */
    private fun show(side: String) {
        handler.removeCallbacks(tick)
        val after = OwnStore.thumbnail(resultFile(side), 1400)
        if (after == null) {
            fail(getString(R.string.own_save_failed))
            return
        }
        val id = if (side == BACK) backSession ?: session else session
        val before = OwnStore.thumbnail(personFile(id, true), 1400) ?: OwnStore.thumbnail(personFile(id, false), 1400)
        val first = binding.compare.visibility != View.VISIBLE
        shown = side
        binding.compare.set(before, after)
        binding.waitPanel.visibility = View.GONE
        binding.compare.visibility = View.VISIBLE
        if (first) {
            binding.compare.alpha = 0f
            binding.compare.animate().alpha(1f).setDuration(350).start()
        }
        binding.viewTabs.visibility = if (BACK in views) View.VISIBLE else View.GONE
        tab(binding.frontTab, side == FRONT)
        tab(binding.backTab, side == BACK)
        saveOn(side !in saved)
    }

    private fun tab(view: TextView, on: Boolean) {
        view.setBackgroundResource(if (on) R.drawable.bg_own_pill_on else R.drawable.bg_own_pill)
        view.setTextColor(ContextCompat.getColor(this, if (on) R.color.own_accent else R.color.home_text_secondary))
    }

    private fun fail(message: String) {
        handler.removeCallbacks(tick)
        binding.spinner.visibility = View.GONE
        binding.stageText.text = getString(R.string.own_failed, message)
        binding.elapsedText.text = ""
        binding.retryButton.visibility = View.VISIBLE
    }

    /** Save, faded while there is nothing (new) to save: a tinted button does not fade by itself. */
    private fun saveOn(on: Boolean) {
        binding.saveButton.isEnabled = on
        binding.saveButton.alpha = if (on) 1f else 0.4f
    }

    /** The dressed picture shown into the phone's gallery (Pictures/Virtual Try-On). */
    private fun save() {
        val file = resultFile(shown)
        if (!file.exists()) return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            Toast.makeText(this, R.string.own_save_failed, Toast.LENGTH_LONG).show()
            return
        }
        try {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "tryon_${OwnStore.stamp()}_$shown.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Virtual Try-On")
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("no gallery entry")
            contentResolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
            Toast.makeText(this, R.string.own_saved, Toast.LENGTH_SHORT).show()
            saved += shown
            saveOn(false)
        } catch (e: Exception) {
            Log.w(TAG, "Could not save to the gallery", e)
            Toast.makeText(this, R.string.own_save_failed, Toast.LENGTH_LONG).show()
        }
    }
}
