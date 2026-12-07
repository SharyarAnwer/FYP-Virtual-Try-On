package com.shahryar.virtualtryon

import android.content.Context
import android.util.Log
import com.shahryar.virtualtryon.phototryon.Shoe
import java.io.File
import java.security.MessageDigest

/**
 * Try-on results kept on the phone by what was dressed, so the same photo or video in the same clothes is never
 * sent to the engine twice - not after going back and coming in again, not after uploading the same photo or
 * video again, not after closing the app. Only "Dress again" sends it once more.
 *
 * Results used to be kept in the folder of the capture or upload they came from, and each upload makes a new
 * folder, so the same photos uploaded again found nothing. Here they are kept by the photo's or video's own
 * content: a fingerprint of its bytes (SHA-256), the same however many times it is uploaded, and different for
 * any other photo. With it go the clothes, by their catalogue ids; for a photo, also the view it is (the views
 * facing away are dressed with the garments' back pictures).
 *
 * The store is in the app's own storage (files/tryon_cache): kept until the app is uninstalled or its storage
 * cleared. Each outfit is a few MB.
 */
object TryOnCache {

    private const val TAG = "VTO-Cache"
    private const val DIR = "tryon_cache"

    /** Fingerprints already worked out, by file path, size and time: a 20 MB video is read only once. */
    private val prints = HashMap<String, String>()

    /** The fingerprint of [file]'s content, or null if it cannot be read. */
    @Synchronized
    fun fingerprint(file: File): String? {
        if (!file.isFile) return null
        val key = "${file.absolutePath}|${file.length()}|${file.lastModified()}"
        prints[key]?.let { return it }
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(1 shl 16)
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    digest.update(buffer, 0, n)
                }
            }
            digest.digest().take(16).joinToString("") { "%02x".format(it) }.also { prints[key] = it }
        } catch (e: Exception) {
            Log.w(TAG, "Could not read ${file.name}", e)
            null
        }
    }

    /** The clothes by their ids; with shoes their id is added, so the outfits saved before shoes keep their names. */
    private fun outfit(top: Garment?, bottom: Garment?, shoe: Shoe? = null) =
        "${top?.id ?: "none"}__${bottom?.id ?: "none"}" + (shoe?.let { "__${it.id}" } ?: "")

    // --- Photo try-on: one dressed picture per view --------------------------------------------------------------

    /**
     * Which AI dressed the photo results: kept in their names, so results from the engine's earlier AI (FASHN, kept
     * under the old names) are not shown as the new one's. Change it when the engine's dressing AI changes.
     */
    // "flux2b" (2026-12-04): full-length trousers, clean hems and the colour fix that keeps white laces white; the
    // "flux2" results (cropped trousers) are not shown again.
    // "flux2c" (2026-12-04): the engine describes each side of a garment itself (back details stay on the back),
    // flat hems, nothing added, and what was not chosen stays the wearer's own.
    // "flux2d" (2026-12-04): colour from the front picture in every view, colour fix on each garment's own pixels,
    // nothing above the waist changes when no top is chosen, descriptions without creases.
    // "flux2e" (2026-12-05): a new top tucked in or out as the wearer wears their own, front and back described
    // together (dark garments brightened for it), black/white/grey garments' tint and lightness corrected.
    // "flux2f" (2026-12-05): a top worn out is told as it looks (hem to the hips, the waistband covered), a tucked one
    // likewise, and small parts (buttons, patch) described in their own colours.
    // "flux2g" (2026-12-05): a top worn out over chosen trousers is shown to the AI as one outfit picture, the top
    // laid over the trousers' waistband.
    // "flux2h" (2026-12-05): the outfit picture placed by the top's hem across the whole waist (a raglan's lower
    // cuffs and curved hem left the waistband's corners showing, and the AI tucked it).
    const val PHOTO_DRESSER = "flux2h"

    private fun photoEntry(context: Context, photo: File, view: String, top: Garment?, bottom: Garment?, shoe: Shoe?): File? {
        val print = fingerprint(photo) ?: return null
        return File(context.filesDir, "$DIR/photo/${print}_$view/${outfit(top, bottom, shoe)}@$PHOTO_DRESSER")
    }

    /**
     * Copies into [resultDir] each view of [photosDir] already dressed in this outfit, from the store; returns how
     * many. [dressed] gives a view's dressed file in [resultDir], [before] its framed photo.
     */
    fun restorePhotos(context: Context, photosDir: File, views: List<String>, top: Garment?, bottom: Garment?,
                      photo: (String) -> File, dressed: (String) -> File, before: (String) -> File,
                      shoe: Shoe? = null): Int {
        var restored = 0
        for (view in views) {
            val target = dressed(view)
            if (target.exists()) continue
            val entry = photoEntry(context, photo(view), view, top, bottom, shoe) ?: continue
            val saved = File(entry, "dressed.jpg")
            if (!saved.isFile) continue
            try {
                File(entry, "before.jpg").takeIf { it.isFile }?.copyTo(before(view), overwrite = true)
                saved.copyTo(target, overwrite = true)
                restored++
            } catch (e: Exception) {
                Log.w(TAG, "Could not restore $view", e)
            }
        }
        if (restored > 0) Log.i(TAG, "Photo try-on: $restored view(s) of ${outfit(top, bottom, shoe)} from the phone, not the engine")
        return restored
    }

    /** Keeps [view]'s dressed picture (and framed photo) in the store, for this photo and outfit. */
    fun storePhoto(context: Context, photo: File, view: String, top: Garment?, bottom: Garment?, dressed: File, before: File,
                   shoe: Shoe? = null) {
        if (!dressed.isFile) return
        val entry = photoEntry(context, photo, view, top, bottom, shoe) ?: return
        try {
            entry.mkdirs()
            if (before.isFile) before.copyTo(File(entry, "before.jpg"), overwrite = true)
            dressed.copyTo(File(entry, "dressed.jpg"), overwrite = true)
        } catch (e: Exception) {
            Log.w(TAG, "Could not keep $view", e)
        }
    }

    /** Forgets this outfit on these photos, so it is dressed afresh ("Dress again"). */
    fun forgetPhotos(context: Context, views: List<String>, top: Garment?, bottom: Garment?, shoe: Shoe? = null,
                     photo: (String) -> File) {
        for (view in views) photoEntry(context, photo(view), view, top, bottom, shoe)?.deleteRecursively()
    }

    // --- Video try-on: the dressed video and the original it is compared with -------------------------------------

    private val VIDEO_FILES = listOf("dressed.mp4", "original.mp4")

    /** Kept with them when there is one (the engine's side by side, fetched since 2026-12-06, for Save), but never
     *  needed: a result from before has none and is still shown from the phone, with no engine. */
    private val VIDEO_EXTRAS = listOf("side_by_side.mp4")

    /**
     * [engine]: which engine dressed it, in front of the outfit's name: "" for MagicTryOn (the names it always had),
     * [OUTFIT_ENGINE] for the full-outfit engine (FLUX.2 + VACE), so one engine's video is never shown as the other's.
     */
    private fun videoEntry(context: Context, video: File, top: Garment?, bottom: Garment?, shoe: Shoe? = null,
                           engine: String = ""): File? {
        val print = fingerprint(video) ?: return null
        return File(context.filesDir, "$DIR/video/$print/$engine${outfit(top, bottom, shoe)}")
    }

    /** The full-outfit engine's tag in a video result's name (videoEntry). */
    const val OUTFIT_ENGINE = "vace__"

    /** Copies this video's result in this outfit from the store into [out]; true if it was there. */
    fun restoreVideo(context: Context, video: File, top: Garment?, bottom: Garment?, out: File, shoe: Shoe? = null,
                     engine: String = ""): Boolean {
        val entry = videoEntry(context, video, top, bottom, shoe, engine) ?: return false
        if (!VIDEO_FILES.all { File(entry, it).isFile }) return false
        return try {
            out.mkdirs()
            for (name in VIDEO_FILES) File(entry, name).copyTo(File(out, name), overwrite = true)
            for (name in VIDEO_EXTRAS) File(entry, name).takeIf { it.isFile }?.copyTo(File(out, name), overwrite = true)
            Log.i(TAG, "Video try-on: $engine${outfit(top, bottom, shoe)} from the phone, not the engine")
            true
        } catch (e: Exception) {
            Log.w(TAG, "Could not restore the video", e)
            false
        }
    }

    /** Keeps the result in [out] in the store, for this video and outfit. */
    fun storeVideo(context: Context, video: File, top: Garment?, bottom: Garment?, out: File, shoe: Shoe? = null,
                   engine: String = "") {
        if (!VIDEO_FILES.all { File(out, it).isFile }) return
        val entry = videoEntry(context, video, top, bottom, shoe, engine) ?: return
        try {
            entry.mkdirs()
            for (name in VIDEO_FILES) File(out, name).copyTo(File(entry, name), overwrite = true)
            for (name in VIDEO_EXTRAS) File(out, name).takeIf { it.isFile }?.copyTo(File(entry, name), overwrite = true)
        } catch (e: Exception) {
            Log.w(TAG, "Could not keep the video", e)
        }
    }

    /** Whether this video has been dressed before, in any clothes (then it is not sent to the engine early). */
    fun videoSeen(context: Context, video: File): Boolean {
        val print = fingerprint(video) ?: return false
        return File(context.filesDir, "$DIR/video/$print").listFiles()?.any { d -> VIDEO_FILES.all { File(d, it).isFile } } == true
    }

    /** Forgets this outfit on this video, so it is dressed afresh ("Dress again"). */
    fun forgetVideo(context: Context, video: File, top: Garment?, bottom: Garment?, shoe: Shoe? = null,
                    engine: String = "") {
        videoEntry(context, video, top, bottom, shoe, engine)?.deleteRecursively()
    }
}
