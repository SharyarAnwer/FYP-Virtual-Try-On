package com.shahryar.virtualtryon.ownclothes

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** A garment the wearer photographed: its cut-outs on white, and what kind of garment it is. */
class OwnGarment(val id: String, val dir: File, val category: String) {
    val front get() = File(dir, "front.jpg")
    val back get() = File(dir, "back.jpg")
}

/**
 * What "Your own clothes" keeps on the phone, under files/own_clothes: the garments' cut-outs (sent again if the
 * engine no longer has them), the wearer's photos and the dressed results.
 */
object OwnStore {
    const val TOPS = "tops"
    const val BOTTOMS = "bottoms"
    const val DRESSES = "one-pieces"

    fun root(context: Context) = File(context.filesDir, "own_clothes")
    private fun garmentsDir(context: Context) = File(root(context), "garments")
    fun peopleDir(context: Context) = File(root(context), "people").apply { mkdirs() }
    fun resultsDir(context: Context) = File(root(context), "results").apply { mkdirs() }

    /**
     * Garment cut-outs by the photo they were cut from (its fingerprint, [com.shahryar.virtualtryon.TryOnCache]):
     * the same photo picked again is not cut out again.
     */
    fun cutsDir(context: Context) = File(root(context), "cuts").apply { mkdirs() }

    fun stamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())

    fun newGarment(context: Context): OwnGarment {
        val id = "g_${stamp()}"
        return OwnGarment(id, File(garmentsDir(context), id).apply { mkdirs() }, TOPS)
    }

    fun garment(context: Context, id: String): OwnGarment? =
        File(garmentsDir(context), id).takeIf { it.isDirectory }?.let { OwnGarment(id, it, category(it)) }

    fun setCategory(garment: OwnGarment, category: String) {
        File(garment.dir, "meta.json").writeText(JSONObject().put("category", category).toString())
    }

    private fun category(dir: File): String =
        runCatching { JSONObject(File(dir, "meta.json").readText()).getString("category") }.getOrDefault(TOPS)

    /** A photo file, turned upright and shrunk to at most [longest] pixels, as JPEG bytes for the engine. */
    fun uprightJpeg(file: File, longest: Int = 1600): ByteArray {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= longest) sample *= 2
        var bitmap = BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: throw IllegalArgumentException("not a picture")
        val turn = when (runCatching { ExifInterface(file.absolutePath).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1) }.getOrDefault(1)) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (turn != 0f) bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(turn) }, true)
        val scale = longest.toFloat() / maxOf(bitmap.width, bitmap.height)
        if (scale < 1f) bitmap = Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt(), (bitmap.height * scale).toInt(), true)
        return ByteArrayOutputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 92, it); it.toByteArray() }
    }

    /** A small bitmap for a tile or a preview. */
    fun thumbnail(file: File, longest: Int = 600): Bitmap? {
        if (!file.exists()) return null
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= longest) sample *= 2
        return BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample })
    }
}
