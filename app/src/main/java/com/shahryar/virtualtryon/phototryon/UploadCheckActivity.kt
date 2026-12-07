package com.shahryar.virtualtryon.phototryon

import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.databinding.ActivityUploadCheckBinding
import com.shahryar.virtualtryon.ownclothes.clearSystemBars
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * "Your photos" (Photo Try-On): the photos chosen from the phone, in the order picked, each marked "looks good"
 * or with one plain sentence on what is wrong and a fix (replace it, or remove it). Continue goes on with the
 * good ones.
 *
 * The photos are still sorted into views by which way the person faces ([UploadSorter]) - the profile measures
 * the body on the photo that faces the camera, and the result turns through the views in order - but quietly:
 * the wearer is never asked to sort. The one thing insisted on is a photo facing the camera.
 *
 * With [EXTRA_AUTO] (Free poses, each photo already guided and looked over) the screen only shows itself when
 * there is no photo facing the camera; otherwise it sorts and goes straight on.
 *
 * (It takes the place of [UploadSortActivity], whose code is kept.)
 */
class UploadCheckActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_DIR = GuidedCaptureActivity.EXTRA_PHOTOS_DIR
        const val EXTRA_AUTO = "upload_check_auto"
        private const val TAG = "VTO-Photo"
        private const val MAX = FreePoseGuide.MAX_PHOTOS

        /** A photo counts as facing the camera within this many degrees of straight on, with a face found. */
        private const val FRONT_WITHIN_DEG = 50f
    }

    /** One chosen photo: its file, small picture, which way the person faces, and the first rule it breaks. */
    private class Entry(val file: File, var thumb: Bitmap?, var direction: PhotoDirection?, var problem: PoseVerdict?,
                        var checked: Boolean = false)

    private lateinit var binding: ActivityUploadCheckBinding
    private lateinit var dir: File
    private val worker = Executors.newSingleThreadExecutor()
    private val photos = ArrayList<Entry>()
    private var replacing = -1                     // the photo a pick replaces; -1 adds one
    private var auto = false

    private val picker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) usePicked(uri, replacing)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityUploadCheckBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()
        dir = File(intent.getStringExtra(EXTRA_DIR) ?: run { finish(); return })
        auto = intent.getBooleanExtra(EXTRA_AUTO, false)
        val picks = generateSequence(0) { it + 1 }.map { UploadSortActivity.pickFile(dir, it) }.takeWhile { it.exists() }.toList()
        photos += picks.take(MAX).map { Entry(it, null, null, null) }
        binding.againButton.setOnClickListener {
            dir.deleteRecursively()
            finish()
        }
        binding.continueButton.setOnClickListener { goOn() }
        binding.working.visibility = View.VISIBLE
        binding.workingText.setText(if (auto) R.string.uc_ready else R.string.uc_checking)
        binding.content.visibility = View.GONE
        worker.execute {
            check(photos.toList())
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                if (auto && frontIndex(photos) != null) {
                    goOn()                              // Free poses: nothing to ask
                    return@runOnUiThread
                }
                binding.working.visibility = View.GONE
                binding.content.visibility = View.VISIBLE
                render()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.shutdown()
    }

    /** Thumbnails, directions and rule checks for [entries] (analysis thread). */
    private fun check(entries: List<Entry>) {
        if (entries.isEmpty()) return
        val files = entries.map { it.file }
        val directions = try {
            UploadSorter(applicationContext).directions(files)
        } catch (e: Exception) {
            Log.w(TAG, "Could not tell which way the photos face", e)
            files.map { PhotoDirection(null, false) }
        }
        val problems = try {
            PhotoChecker(applicationContext).check(files)
        } catch (e: Exception) {
            Log.w(TAG, "Could not check the photos", e)
            files.map { null }
        }
        for ((i, e) in entries.withIndex()) {
            e.thumb = Photos.loadUpright(e.file, 500)
            e.direction = directions.getOrNull(i)
            e.problem = if (e.thumb == null) PoseVerdict(PoseProblem.NO_PERSON) else problems.getOrNull(i)
            e.checked = true
        }
    }

    /** The photo that faces the camera most squarely, among [entries] that look good, or null. */
    private fun frontIndex(entries: List<Entry>): Int? = entries.withIndex()
        .filter { (_, e) -> e.problem == null && e.direction?.faceSeen == true && e.direction?.angleDeg != null &&
            abs(CaptureGuide.wrap(e.direction!!.angleDeg!!)) <= FRONT_WITHIN_DEG }
        .minByOrNull { (_, e) -> abs(CaptureGuide.wrap(e.direction!!.angleDeg!!)) }?.index

    // --- The screen ----------------------------------------------------------------------------------------------

    private fun render() {
        val good = photos.count { it.checked && it.problem == null }
        val bad = photos.count { it.checked && it.problem != null }
        val hasFront = frontIndex(photos) != null
        val all = bad == 0 && good > 0

        binding.summary.text = when {
            photos.isEmpty() -> getString(R.string.uc_none_chosen)
            all -> resources.getQuantityString(R.plurals.uc_all_good, good, good)
            else -> getString(R.string.uc_some_good, good, photos.size)
        }
        binding.summary.setBackgroundResource(if (all && hasFront) R.drawable.bg_own_badge_ok else R.drawable.bg_own_badge_warn)
        binding.summary.setTextColor(ContextCompat.getColor(this, if (all && hasFront) R.color.own_ok else R.color.own_warn))

        buildGrid()

        val note = when {
            good == 0 && photos.isNotEmpty() -> getString(R.string.uc_none_good)
            !hasFront && good > 0 -> getString(R.string.uc_need_front)
            else -> null
        }
        binding.note.visibility = if (note != null) View.VISIBLE else View.GONE
        binding.note.text = note
        val canGo = good > 0 && hasFront
        binding.continueButton.text = resources.getQuantityString(R.plurals.uc_continue, good, good)
        binding.continueButton.alpha = if (canGo) 1f else 0.45f
    }

    /** Two photos to a row: each with its tick or "!", and under it "Looks good" or what is wrong and the fix. */
    private fun buildGrid() {
        val grid = binding.grid
        grid.removeAllViews()
        val d = resources.displayMetrics.density
        val tiles = photos.indices.map { photoTile(it) }.toMutableList<View>()
        if (photos.size < MAX) tiles += addTile()
        for (r in tiles.indices step 2) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            for (c in 0..1) {
                val tile = tiles.getOrNull(r + c) ?: View(this)
                row.addView(tile, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (c == 1) marginStart = (12 * d).roundToInt()
                })
            }
            grid.addView(row, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                if (r > 0) topMargin = (14 * d).roundToInt()
            })
        }
    }

    private fun photoTile(i: Int): View {
        val e = photos[i]
        val d = resources.displayMetrics.density
        val tile = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }

        val frame = FrameLayout(this).apply {
            setBackgroundResource(R.drawable.bg_free_thumb)
            clipToOutline = true
        }
        frame.addView(ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            setImageBitmap(e.thumb)
            contentDescription = getString(R.string.uc_photo_desc, i + 1)
        }, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, (210 * d).roundToInt()))
        val ok = e.problem == null
        frame.addView(FrameLayout(this).apply {
            setBackgroundResource(R.drawable.bg_uc_icon)
            addView(ImageView(this@UploadCheckActivity).apply {
                setImageResource(if (ok) R.drawable.ic_check_done else R.drawable.ic_check_todo)
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }, FrameLayout.LayoutParams((26 * d).roundToInt(), (26 * d).roundToInt(), Gravity.CENTER))
        }, FrameLayout.LayoutParams((34 * d).roundToInt(), (34 * d).roundToInt(), Gravity.TOP or Gravity.END).apply {
            setMargins(0, (8 * d).roundToInt(), (8 * d).roundToInt(), 0)
        })
        tile.addView(frame)

        tile.addView(TextView(this).apply {
            text = if (ok) getString(R.string.uc_good) else problemWords(e.problem!!)
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@UploadCheckActivity, if (ok) R.color.home_text_secondary else R.color.own_warn))
            setPadding(0, (8 * d).roundToInt(), 0, 0)
        })
        val buttons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        if (!ok) buttons.addView(smallButton(R.string.uc_replace) { pick(i) },
            LinearLayout.LayoutParams(0, (40 * d).roundToInt(), 1f).apply { marginEnd = (6 * d).roundToInt() })
        buttons.addView(smallButton(R.string.uc_remove) { remove(i) },
            LinearLayout.LayoutParams(0, (40 * d).roundToInt(), 1f))
        tile.addView(buttons, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = (8 * d).roundToInt()
        })
        return tile
    }

    private fun addTile(): View {
        val d = resources.displayMetrics.density
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundResource(R.drawable.bg_free_thumb_empty)
            minimumHeight = (210 * d).roundToInt()
            isClickable = true
            isFocusable = true
            contentDescription = getString(R.string.uc_add)
            setOnClickListener { pick(-1) }
            addView(TextView(this@UploadCheckActivity).apply {
                text = "+"
                textSize = 28f
                gravity = Gravity.CENTER
                setTextColor(ContextCompat.getColor(this@UploadCheckActivity, R.color.home_text_secondary))
            })
            addView(TextView(this@UploadCheckActivity).apply {
                setText(R.string.uc_add)
                textSize = 13f
                gravity = Gravity.CENTER
                setTextColor(ContextCompat.getColor(this@UploadCheckActivity, R.color.home_text_secondary))
            })
        }
    }

    private fun smallButton(label: Int, onClick: () -> Unit) =
        MaterialButton(this, null, com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
            setText(label)
            textSize = 13f
            insetTop = 0
            insetBottom = 0
            setTextColor(ContextCompat.getColor(this@UploadCheckActivity, R.color.white))
            strokeColor = ContextCompat.getColorStateList(this@UploadCheckActivity, R.color.home_card_stroke)
            cornerRadius = (12 * resources.displayMetrics.density).roundToInt()
            setOnClickListener { onClick() }
        }

    /** What is wrong with a photo, in one plain sentence. */
    private fun problemWords(v: PoseVerdict): String = when (v.problem) {
        PoseProblem.NO_PERSON -> getString(R.string.uc_no_person)
        PoseProblem.TWO_PEOPLE -> getString(R.string.uc_two_people)
        PoseProblem.MOVE_AWAY -> getString(R.string.uc_cut_off)
        PoseProblem.COME_CLOSER -> getString(R.string.uc_too_far)
        PoseProblem.NOT_STANDING -> getString(R.string.uc_not_standing)
        PoseProblem.ARMS_ON_BODY -> getString(R.string.uc_arms_on_body)
        PoseProblem.HANDS_HIDDEN -> getString(R.string.uc_hands_hidden)
        PoseProblem.HOLDING -> getString(R.string.uc_holding, resources.getStringArray(R.array.holdable_names)
            .map { it.split('|') }.firstOrNull { it[0] == v.detail }?.get(1) ?: (v.detail ?: ""))
        PoseProblem.TOO_DARK -> getString(R.string.uc_too_dark)
    }

    // --- Changing the photos -------------------------------------------------------------------------------------

    private fun pick(index: Int) {
        replacing = index
        picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    /** A photo picked to replace photo [index] (or, -1, to add one): copied upright, then checked. */
    private fun usePicked(uri: Uri, index: Int) {
        binding.working.visibility = View.VISIBLE
        binding.workingText.setText(R.string.uc_checking)
        worker.execute {
            val file = File(dir, "pick_new_${System.currentTimeMillis()}.jpg")
            val ok = try {
                val raw = File(dir, "incoming.raw")
                contentResolver.openInputStream(uri)?.use { input -> raw.outputStream().use { input.copyTo(it) } }
                val upright = Photos.loadUpright(raw, 1600)
                raw.delete()
                upright != null && FileOutputStream(file).use { upright.compress(Bitmap.CompressFormat.JPEG, 92, it) }
            } catch (e: Exception) {
                Log.w(TAG, "Could not read the picked photo", e)
                false
            }
            val entry = Entry(file, null, null, null)
            if (ok) check(listOf(entry))
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                binding.working.visibility = View.GONE
                if (!ok) {
                    Toast.makeText(this, R.string.capture_upload_failed, Toast.LENGTH_LONG).show()
                    return@runOnUiThread
                }
                if (index in photos.indices) {
                    photos[index].file.delete()
                    photos[index] = entry
                } else if (photos.size < MAX) {
                    photos += entry
                }
                render()
            }
        }
    }

    private fun remove(index: Int) {
        val e = photos.getOrNull(index) ?: return
        photos.removeAt(index)
        e.file.delete()
        render()
    }

    /**
     * Continue: the good photos only, sorted into views quietly - the photo facing the camera most squarely is
     * the front - copied to the views they are in, then on to the profile, as a capture does. This screen stays
     * open behind the profile, with the photos as they were, so "Change photos" (or Back) returns to it; any
     * dressed results made from earlier photos are thrown away, as they no longer match.
     */
    private fun goOn() {
        val good = photos.filter { it.checked && it.problem == null }
        val front = frontIndex(good)
        if (good.isEmpty() || front == null) {
            if (binding.content.visibility != View.VISIBLE) {     // auto mode with nothing usable: show why
                binding.working.visibility = View.GONE
                binding.content.visibility = View.VISIBLE
            }
            render()
            return
        }
        val placed = IntArray(CaptureGuide.VIEWS) { -1 }
        for ((photo, view) in UploadSorter.assign(good.map { it.direction?.angleDeg }).withIndex()) if (view >= 0) placed[view] = photo
        // The front view must be the photo facing the camera: swap it there if the sorting put another.
        if (placed[0] != front) {
            val was = placed.indexOf(front)
            if (was >= 0) placed[was] = placed[0]
            placed[0] = front
        }
        for (view in Photos.VIEWS) Photos.file(dir, view).delete()
        File(dir, "results").deleteRecursively()
        try {
            for ((view, photo) in placed.withIndex()) {
                if (photo >= 0) good[photo].file.copyTo(Photos.file(dir, Photos.VIEWS[view]), overwrite = true)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Could not set out the photos", e)
        }
        if (!Photos.usable(dir)) {
            Toast.makeText(this, R.string.capture_upload_failed, Toast.LENGTH_LONG).show()
            return
        }
        // Coming back from the profile shows the photos, not the "Getting your photos ready" spinner.
        binding.working.visibility = View.GONE
        binding.content.visibility = View.VISIBLE
        render()
        startActivity(Intent(this, PhotoProfileActivity::class.java).putExtra(PhotoProfileActivity.EXTRA_PHOTOS_DIR, dir.absolutePath))
    }
}
