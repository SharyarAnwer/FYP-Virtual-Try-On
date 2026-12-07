package com.shahryar.virtualtryon.ownclothes

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.shahryar.virtualtryon.BuildConfig
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.TryOnCache
import com.shahryar.virtualtryon.databinding.ActivityOwnSetupBinding
import com.shahryar.virtualtryon.databinding.ItemOwnSlotBinding
import java.io.File
import java.util.concurrent.Executors

/**
 * "Your own clothes", the module's one screen, opened from the home screen: the wearer's photo (front, and back
 * if they want their back dressed), what kind of garment it is, the garment's photos (front, and back), and
 * Dress me. Each photo goes to the engine as soon as it is had: the wearer's comes back cropped, the garment's
 * cut out on white, each shown in its slot so a bad one can be redone before dressing. A photo of the wearer
 * chosen from the phone is checked here first (head to feet, the right side); one taken with the guided camera
 * already is. The back is dressed only when both backs are in. Opening the screen wakes the engine's GPU.
 */
class OwnSetupActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "VTO-Own"
        private const val FRONT = "front"
        private const val BACK = "back"
    }

    /** One photo of the wearer: people/<id>.jpg as given, <id>_cropped.jpg as the engine dresses it. */
    private class You(val id: String, @Volatile var ready: Boolean = false)

    private lateinit var binding: ActivityOwnSetupBinding
    private val pool = Executors.newFixedThreadPool(3)
    private val client by lazy { OwnClothesClient(BuildConfig.OWN_CLOTHES_ENGINE) }

    private val you = mutableMapOf<String, You>()          // by side
    private val youBusy = mutableSetOf<String>()
    private var garment: OwnGarment? = null
    private val garmentBusy = mutableSetOf<String>()
    private var category = OwnStore.TOPS
    private var pendingFace = FRONT                         // which garment side the picker or camera is for
    private var pendingSide = FRONT                         // which side of the wearer

    private val youPicker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { copied(it, "you_$pendingSide")?.let { f -> checkThenUse(pendingSide, f) } }
    }
    private val youCamera = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val path = r.data?.getStringExtra(PersonCameraActivity.EXTRA_FILE)
        val side = r.data?.getStringExtra(PersonCameraActivity.EXTRA_SIDE) ?: pendingSide
        if (r.resultCode == Activity.RESULT_OK && path != null) useYou(side, File(path))
    }
    private val garmentPicker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { copied(it, "garment_$pendingFace")?.let { f -> useGarment(pendingFace, f) } }
    }
    private val garmentCamera = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val path = r.data?.getStringExtra(GarmentCameraActivity.EXTRA_FILE)
        val face = r.data?.getStringExtra(GarmentCameraActivity.EXTRA_FACE) ?: pendingFace
        if (r.resultCode == Activity.RESULT_OK && path != null) useGarment(face, File(path))
    }
    private val resultScreen = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        if (r.resultCode == OwnResultActivity.RESULT_ANOTHER) {   // the same photos of you, a new garment
            garment = null
            showGarmentSlot(FRONT)
            showGarmentSlot(BACK)
            refresh()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityOwnSetupBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()
        for (side in listOf(FRONT, BACK)) {
            val s = youSlot(side)
            s.slotIcon.setImageResource(R.drawable.ic_own_person)
            s.slotLabel.setText(if (side == FRONT) R.string.own_front else R.string.own_back_optional)
            s.slotBusyText.setText(R.string.own_you_checking)
            s.slotImage.setPadding(0, 0, 0, 0)
            s.slotImage.scaleType = ImageView.ScaleType.CENTER_CROP
            s.root.clipToOutline = true
            s.root.setOnClickListener { askYouSource(side) }
        }
        binding.frontSlot.slotLabel.setText(R.string.own_front)
        binding.backSlot.slotLabel.setText(R.string.own_back_optional)
        binding.frontSlot.root.setOnClickListener { askGarmentSource(FRONT) }
        binding.backSlot.root.setOnClickListener { askGarmentSource(BACK) }
        binding.kindTop.setOnClickListener { setCategory(OwnStore.TOPS) }
        binding.kindBottom.setOnClickListener { setCategory(OwnStore.BOTTOMS) }
        binding.kindDress.setOnClickListener { setCategory(OwnStore.DRESSES) }
        binding.dressButton.setOnClickListener { dress() }

        for (side in listOf(FRONT, BACK)) {
            showYouSlot(side)
            showGarmentSlot(side)
        }
        setCategory(category)
        refresh()
        pool.execute { runCatching { client.warm() } }
    }

    override fun onDestroy() {
        super.onDestroy()
        pool.shutdown()
    }

    /** A picked picture copied into the app's own files (the picker's link does not last). */
    private fun copied(uri: Uri, name: String): File? = try {
        val file = File(cacheDir, "$name.jpg")
        contentResolver.openInputStream(uri)!!.use { input -> file.outputStream().use { input.copyTo(it) } }
        file
    } catch (e: Exception) {
        Log.w(TAG, "Could not read the chosen picture", e)
        Toast.makeText(this, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
        null
    }

    private fun sourceDialog(title: Int, onCamera: () -> Unit, onGallery: () -> Unit) {
        MaterialAlertDialogBuilder(this, R.style.OwnDialog)
            .setTitle(title)
            .setItems(arrayOf(getString(R.string.own_source_camera), getString(R.string.own_source_gallery))) { _, which ->
                if (which == 0) onCamera() else onGallery()
            }
            .show()
    }

    // --- The wearer --------------------------------------------------------------------------------------------

    private fun youSlot(side: String): ItemOwnSlotBinding = if (side == FRONT) binding.youFront else binding.youBack

    private fun askYouSource(side: String) {
        if (side in youBusy) return
        sourceDialog(if (side == FRONT) R.string.own_you_source_front else R.string.own_you_source_back,
            onCamera = {
                pendingSide = side
                youCamera.launch(Intent(this, PersonCameraActivity::class.java).putExtra(PersonCameraActivity.EXTRA_SIDE, side))
            },
            onGallery = {
                pendingSide = side
                youPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            })
    }

    /** A photo chosen from the phone: checked here (head to feet, the right side) before it is sent. */
    private fun checkThenUse(side: String, file: File) {
        youBusy += side
        showYouSlot(side)
        refresh()
        pool.execute {
            val problem = try {
                OwnPhotoCheck.problem(applicationContext, file, back = side == BACK)
            } catch (e: Exception) {
                Log.w(TAG, "The photo could not be checked", e)
                null                                         // the engine checks it as well
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                youBusy -= side
                if (problem != null) {
                    showYouSlot(side)
                    refresh()
                    youMessage(getString(problem), warn = true)
                } else {
                    useYou(side, file)
                }
            }
        }
    }

    private fun useYou(side: String, file: File) {
        // Named by the photo's own content: the same photo is the same name on the phone and on the engine, so its
        // crop is made once, and taken from the phone after that.
        val print = TryOnCache.fingerprint(file)
        val id = (if (print != null) "p_$print" else "p_${OwnStore.stamp()}") + if (side == BACK) "_b" else ""
        val original = File(OwnStore.peopleDir(this), "$id.jpg")
        val cropped = File(OwnStore.peopleDir(this), "${id}_cropped.jpg")
        try {
            file.copyTo(original, overwrite = true)
        } catch (e: Exception) {
            Toast.makeText(this, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
            return
        }
        if (print != null && cropped.isFile) {                 // cropped before: from the phone, no engine
            you[side] = You(id, ready = true)
            youMessage(getString(R.string.own_you_hint), warn = false)
            showYouSlot(side)
            refresh()
            return
        }
        val photo = You(id)
        you[side] = photo
        youBusy += side
        showYouSlot(side)
        youMessage(getString(R.string.own_you_hint), warn = false)
        refresh()
        pool.execute {
            var failure: String? = null
            try {
                File(OwnStore.peopleDir(this), "${id}_cropped.jpg").writeBytes(client.putPerson(id, OwnStore.uprightJpeg(original)))
                photo.ready = true
            } catch (e: Exception) {
                Log.w(TAG, "The photo could not be sent", e)
                failure = e.message ?: getString(R.string.own_cam_failed)
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                youBusy -= side
                if (failure != null) {
                    if (you[side] === photo) you.remove(side)
                    youMessage(failure, warn = true)
                }
                showYouSlot(side)
                refresh()
            }
        }
    }

    /** A wearer's slot: checking (spinner), their cropped photo with its tag, or empty (dashed, person icon). */
    private fun showYouSlot(side: String) {
        val s = youSlot(side)
        val photo = you[side]
        val busy = side in youBusy
        val file = photo?.let { File(OwnStore.peopleDir(this), "${it.id}_cropped.jpg") }
        val has = !busy && photo?.ready == true && file?.exists() == true
        s.slotBusy.visibility = if (busy) View.VISIBLE else View.GONE
        s.slotEmpty.visibility = if (!busy && !has) View.VISIBLE else View.GONE
        s.slotImage.visibility = if (has) View.VISIBLE else View.GONE
        s.slotTag.visibility = if (has) View.VISIBLE else View.GONE
        s.slotTag.text = if (side == FRONT) getString(R.string.own_front) else getString(R.string.own_back_optional).substringBefore(" (")
        s.root.setBackgroundResource(if (has) R.drawable.bg_own_filled else R.drawable.bg_own_slot)
        if (has) s.slotImage.setImageBitmap(OwnStore.thumbnail(file!!, 600))
    }

    private fun youMessage(text: String, warn: Boolean) {
        binding.youStatus.text = text
        binding.youStatus.setTextColor(ContextCompat.getColor(this, if (warn) R.color.own_warn else R.color.home_text_hint))
    }

    // --- The garment -------------------------------------------------------------------------------------------

    private fun garmentSlot(face: String): ItemOwnSlotBinding = if (face == FRONT) binding.frontSlot else binding.backSlot

    private fun askGarmentSource(face: String) {
        if (face in garmentBusy) return
        sourceDialog(if (face == FRONT) R.string.own_garment_source else R.string.own_garment_source_back,
            onCamera = {
                pendingFace = face
                garmentCamera.launch(Intent(this, GarmentCameraActivity::class.java).putExtra(GarmentCameraActivity.EXTRA_FACE, face))
            },
            onGallery = {
                pendingFace = face
                garmentPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            })
    }

    private fun useGarment(face: String, file: File) {
        val g = garment ?: OwnStore.newGarment(this).also {
            garment = it
            OwnStore.setCategory(it, category)
        }
        // Cut out of this very photo before: the cut-out is taken from the phone, not cut again. (The engine is
        // given it when dressing: a plain upload, no GPU.)
        val print = TryOnCache.fingerprint(file)
        val saved = print?.let { File(OwnStore.cutsDir(this), "$it.jpg") }
        if (saved != null && saved.isFile) {
            try {
                saved.copyTo(File(g.dir, "$face.jpg"), overwrite = true)
                showGarmentSlot(face)
                refresh()
                return
            } catch (e: Exception) {
                Log.w(TAG, "The saved cut-out could not be used; cutting it out again", e)
            }
        }
        garmentBusy += face
        showGarmentSlot(face)
        refresh()
        pool.execute {
            try {
                val cut = client.putGarment(g.id, face, OwnStore.uprightJpeg(file))
                File(g.dir, "$face.jpg").writeBytes(cut)
                saved?.writeBytes(cut)                            // kept for the next time this photo is picked
            } catch (e: Exception) {
                Log.w(TAG, "The garment could not be cut out", e)
                runOnUiThread {
                    if (!isDestroyed) Toast.makeText(this, e.message ?: getString(R.string.own_cam_failed), Toast.LENGTH_LONG).show()
                }
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                garmentBusy -= face
                showGarmentSlot(face)
                refresh()
            }
        }
    }

    /** A garment's slot: cutting (spinner), the cut-out on white with its tag, or empty (dashed, camera icon). */
    private fun showGarmentSlot(face: String) {
        val s = garmentSlot(face)
        val file = garment?.let { File(it.dir, "$face.jpg") }
        val cutting = face in garmentBusy
        val has = !cutting && file != null && file.exists()
        s.slotBusy.visibility = if (cutting) View.VISIBLE else View.GONE
        s.slotEmpty.visibility = if (!cutting && !has) View.VISIBLE else View.GONE
        s.slotImage.visibility = if (has) View.VISIBLE else View.GONE
        s.slotTag.visibility = if (has) View.VISIBLE else View.GONE
        s.slotTag.text = if (face == FRONT) getString(R.string.own_front) else getString(R.string.own_back_optional).substringBefore(" (")
        s.root.setBackgroundResource(if (has) R.drawable.bg_own_filled else R.drawable.bg_own_slot)
        if (has) s.slotImage.setImageBitmap(OwnStore.thumbnail(file!!, 600))
    }

    // --- The rest ----------------------------------------------------------------------------------------------

    private fun setCategory(c: String) {
        category = c
        garment?.let { OwnStore.setCategory(it, c) }
        for ((view, value) in listOf(binding.kindTop to OwnStore.TOPS, binding.kindBottom to OwnStore.BOTTOMS,
                                     binding.kindDress to OwnStore.DRESSES)) {
            pill(view, value == c)
        }
    }

    private fun pill(view: TextView, on: Boolean) {
        view.setBackgroundResource(if (on) R.drawable.bg_own_pill_on else R.drawable.bg_own_pill)
        view.setTextColor(ContextCompat.getColor(this, if (on) R.color.own_accent else R.color.home_text_secondary))
    }

    private fun youReady(side: String) = you[side]?.ready == true && side !in youBusy
    private fun garmentHas(face: String) = garment?.let { File(it.dir, "$face.jpg").exists() } == true && face !in garmentBusy

    /** The hints under the slots, and Dress me faded until the front photos are in. */
    private fun refresh() {
        val hasFront = garmentHas(FRONT)
        binding.cutHint.setText(if (hasFront) R.string.own_cut_hint else R.string.own_cut_empty_hint)
        val youBack = youReady(BACK)
        val garmentBack = garmentHas(BACK)
        binding.backHint.visibility = if (youBack || garmentBack) View.VISIBLE else View.GONE
        binding.backHint.setText(when {
            youBack && garmentBack -> R.string.own_back_both
            youBack -> R.string.own_back_need_garment
            else -> R.string.own_back_need_you
        })
        binding.dressButton.alpha = if (youReady(FRONT) && hasFront && youBusy.isEmpty() && garmentBusy.isEmpty()) 1f else 0.45f
    }

    private fun dress() {
        val g = garment
        val front = you[FRONT]
        if (front == null || !youReady(FRONT) || g == null || !garmentHas(FRONT) || youBusy.isNotEmpty() || garmentBusy.isNotEmpty()) {
            Toast.makeText(this, R.string.own_need_both, Toast.LENGTH_LONG).show()
            return
        }
        val back = you[BACK]?.takeIf { youReady(BACK) && garmentHas(BACK) }
        resultScreen.launch(Intent(this, OwnResultActivity::class.java)
            .putExtra(OwnResultActivity.EXTRA_SESSION, front.id)
            .putExtra(OwnResultActivity.EXTRA_BACK_SESSION, back?.id)
            .putExtra(OwnResultActivity.EXTRA_GARMENT, g.id)
            .putExtra(OwnResultActivity.EXTRA_CATEGORY, category))
    }
}
