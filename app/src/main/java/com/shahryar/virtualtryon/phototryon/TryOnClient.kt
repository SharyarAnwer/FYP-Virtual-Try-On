package com.shahryar.virtualtryon.phototryon

import android.content.Context
import com.shahryar.virtualtryon.Garment
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/**
 * Where the engine is. It runs on Modal at a fixed address, built into the app from local.properties;
 * an address set on the profile screen takes its place - but only while the built-in address is the one it
 * was set under. A build with a new built-in address (the engine moved to another Modal account) uses that.
 */
class EngineSettings(context: Context) {
    private val prefs = context.getSharedPreferences("photo_tryon", Context.MODE_PRIVATE)
    private val builtIn = com.shahryar.virtualtryon.BuildConfig.PHOTO_TRYON_ENGINE
    var address: String
        get() = prefs.getString("engine_address", "")?.takeIf {
            it.isNotBlank() && prefs.getString("engine_address_under", null) == builtIn
        } ?: builtIn
        set(value) = prefs.edit().putString("engine_address", value.trim().trimEnd('/'))
            .putString("engine_address_under", builtIn).apply()
}

/** How far a job has got: [parts] are the pieces ready to fetch, in the order they were made. */
class JobStatus(val state: String, val stage: String, val parts: List<String>, val error: String?) {
    val finished get() = state == "done" || state == "error"
}

/** The engine answered with an error, or could not be reached. */
class EngineException(message: String, val code: Int = 0) : IOException(message)

/**
 * Talks to the Photo Try-On engine - the notebook on Kaggle, reached through its tunnel - with
 * plain web requests (stage 4). Every call blocks: use it off the main thread.
 */
class TryOnClient(address: String) {

    companion object {
        /** A job's pieces - the eight views, dressed - and the files they arrive as. */
        val FILES = Photos.VIEWS.associateWith { "$it.jpg" }
    }

    private val base = address.trim().trimEnd('/')

    /** The engine's own account of itself; throws if it cannot be reached. */
    fun health(): JSONObject = JSONObject(String(call("GET", "/health")))

    fun putPhoto(session: String, view: String, jpeg: ByteArray) {
        call("PUT", "/session/$session/$view", jpeg)
    }

    /**
     * A garment picture for the engine. [cutOut]: it is already the garment alone (the catalogue's pictures are,
     * cut out once when they were added), so the engine dresses with it as it is instead of cutting it out again.
     */
    fun putGarment(id: String, face: String, png: ByteArray, cutOut: Boolean = true) {
        call("PUT", "/garment/$id/$face" + if (cutOut) "?cut=1" else "", png)
    }

    /** Asks for an outfit to be put on a session's photos; asking twice gives the same job. */
    fun startJob(session: String, top: String?, bottom: String?, shoe: String? = null,
                 words: Map<String, String> = emptyMap()): String {
        val body = JSONObject().put("session", session).put("top", top ?: JSONObject.NULL)
            .put("bottom", bottom ?: JSONObject.NULL)
        if (shoe != null) body.put("shoe", shoe)                   // left out without shoes: as an older engine expects
        // Each item in words ("top", "bottom", "shoe"), for an engine that dresses by instruction (FLUX.2).
        if (words.isNotEmpty()) body.put("words", JSONObject(words as Map<*, *>))
        return JSONObject(String(call("POST", "/job", body.toString().toByteArray(), "application/json"))).getString("job")
    }

    fun status(job: String): JobStatus {
        val j = JSONObject(String(call("GET", "/job/$job")))
        val parts = j.getJSONArray("parts")
        return JobStatus(j.getString("state"), j.optString("stage"), List(parts.length()) { parts.getString(it) },
            if (j.isNull("error")) null else j.getString("error"))
    }

    /** Fetches one of a job's files into [to], whole or not at all. */
    fun download(job: String, name: String, to: File) {
        val partial = File(to.parentFile, to.name + ".part")
        partial.writeBytes(call("GET", "/job/$job/file/$name"))
        if (!partial.renameTo(to)) throw EngineException("could not save ${to.name}")
    }

    // --- Live try-on: one frame at a time, and the dressing GPU kept awake while the live screen is open. ---

    /** Whether the dressing GPUs are being kept awake, and how many. */
    fun awake(): JSONObject = JSONObject(String(call("GET", "/awake")))

    /** Keeps [machines] dressing GPUs awake (for two hours at most: the engine puts them to sleep after). */
    fun wake(machines: Int): JSONObject = JSONObject(String(call("POST", "/wake?machines=$machines", ByteArray(0))))

    /** Lets the dressing GPUs go to sleep. */
    fun sleep(): JSONObject = JSONObject(String(call("POST", "/sleep", ByteArray(0))))

    /** Returns once a dressing GPU has its model loaded (from cold this can take minutes, so it may time out). */
    fun ready() {
        call("POST", "/ready", ByteArray(0))
    }

    /** Asks for one frame, already cut to the person (3:4), to be dressed; [back] when it shows their back. */
    fun startLive(jpeg: ByteArray, top: String?, bottom: String?, back: Boolean): String {
        val query = "top=${top.orEmpty()}&bottom=${bottom.orEmpty()}&face=${if (back) "back" else "front"}"
        return JSONObject(String(call("POST", "/live?$query", jpeg, "image/jpeg"))).getString("job")
    }

    /** One of a job's files, in memory. */
    fun file(job: String, name: String): ByteArray = call("GET", "/job/$job/file/$name")

    /** Live AI: the engine's H100 starts loading the model, so the first frame does not wait for it. */
    fun liveAiWarm() {
        call("POST", "/live-ai/warm", ByteArray(0))
    }

    /**
     * Live AI: one frame (cut to the person, 3:4, JPEG) dressed in [top] and/or [bottom], the dressed picture
     * straight back. Unlike the other calls the connection is not closed, so the next frame reuses it: no new
     * connection and encryption set-up to the US for every frame (about half a second).
     */
    fun liveAi(jpeg: ByteArray, top: String?, bottom: String?): Pair<ByteArray, ByteArray?> {
        if (!base.startsWith("http")) throw EngineException("The engine's address is not set")
        val connection = try {
            URL("$base/live-ai?top=${top.orEmpty()}&bottom=${bottom.orEmpty()}").openConnection() as HttpURLConnection
        } catch (e: Exception) {
            throw EngineException("The engine's address is not a web address")
        }
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 15_000
            connection.readTimeout = 120_000                    // the first frame waits for the H100 to start
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "image/jpeg")
            connection.setFixedLengthStreamingMode(jpeg.size)
            connection.outputStream.use { it.write(jpeg) }
            val code = connection.responseCode
            if (code != 200) {
                val text = connection.errorStream?.use { String(it.readBytes()) }.orEmpty()
                val message = runCatching { JSONObject(text).getString("error") }.getOrDefault("the engine answered $code")
                throw EngineException(message, code)
            }
            val body = connection.inputStream.use { it.readBytes() }
            // The dressed JPEG, then where its clothes are (PNG): X-Jpeg-Bytes says where the one ends.
            val cut = connection.getHeaderField("X-Jpeg-Bytes")?.toIntOrNull()
            return if (cut != null && cut in 1 until body.size) body.copyOfRange(0, cut) to body.copyOfRange(cut, body.size)
            else body to null
        } catch (e: EngineException) {
            throw e
        } catch (e: IOException) {
            connection.disconnect()
            throw EngineException("The engine could not be reached: ${e.message}")
        }
    }

    /** Sends the engine the garments' pictures it does not have yet. */
    fun ensureGarments(context: Context, garments: List<Garment>) {
        val have = health().optJSONObject("garments")
        for (garment in garments) {
            val faces = have?.optJSONArray(garment.id)?.let { a -> List(a.length()) { a.getString(it) } }.orEmpty()
            for ((face, path) in listOf("front" to garment.frontPath, "back" to garment.backPath)) {
                if (path != null && face !in faces) putGarment(garment.id, face, context.assets.open(path).use { it.readBytes() })
            }
        }
    }

    private fun call(method: String, path: String, body: ByteArray? = null, type: String = "application/octet-stream"): ByteArray {
        if (!base.startsWith("http")) throw EngineException("The engine's address is not set")
        val connection = try {
            URL(base + path).openConnection() as HttpURLConnection
        } catch (e: Exception) {
            throw EngineException("The engine's address is not a web address")
        }
        try {
            connection.requestMethod = method
            connection.connectTimeout = 15_000
            connection.readTimeout = 120_000
            if (body != null) {
                connection.doOutput = true
                connection.setRequestProperty("Content-Type", type)
                connection.setFixedLengthStreamingMode(body.size)
                connection.outputStream.use { it.write(body) }
            }
            val code = connection.responseCode
            if (code != 200) {
                val text = connection.errorStream?.use { String(it.readBytes()) }.orEmpty()
                val message = runCatching { JSONObject(text).getString("error") }.getOrDefault("the engine answered $code")
                throw EngineException(message, code)
            }
            return connection.inputStream.use { it.readBytes() }
        } catch (e: EngineException) {
            throw e
        } catch (e: IOException) {
            throw EngineException("The engine could not be reached: ${e.message}")
        } finally {
            connection.disconnect()
        }
    }
}

/**
 * Gets an outfit onto a capture's photos: sends the engine whatever it does not have yet - the
 * four photos, the garments' pictures - and asks for the job. Blocking; use off the main thread.
 */
class TryOnRunner(private val context: Context, private val client: TryOnClient, private val photosDir: File,
                  fresh: Boolean = false) {

    /**
     * The engine's name for this capture: its folder's. [fresh] (Dress again) gives it a new name, so the engine,
     * which keeps a finished job by name while it runs, dresses the photos again instead of handing that job back.
     */
    private val session = if (fresh) "${photosDir.name}-again${System.currentTimeMillis() % 100000}" else photosDir.name

    fun request(top: Garment?, bottom: Garment?, shoe: Shoe? = null): String {
        val health = client.health()
        // An engine without the shoe step would dress the clothes and leave the feet, and the phone would keep that
        // as the outfit with shoes: shoes are only asked of an engine that says it can put them on.
        if (shoe != null && !health.optBoolean("shoes", false))
            throw EngineException(context.getString(com.shahryar.virtualtryon.R.string.shoes_not_ready))
        val have = health.optJSONObject("garments")
        for (garment in listOfNotNull(top, bottom)) {
            val faces = have?.optJSONArray(garment.id)?.let { a -> List(a.length()) { a.getString(it) } }.orEmpty()
            for ((face, path) in listOf("front" to garment.frontPath, "back" to garment.backPath)) {
                if (path != null && face !in faces) client.putGarment(garment.id, face, context.assets.open(path).use { it.readBytes() })
            }
        }
        // The shoes' picture goes with the garments' (one picture: the engine finds the shoes in every view).
        if (shoe != null && have?.optJSONArray(shoe.id) == null)
            client.putGarment(shoe.id, "front", context.assets.open(shoe.picturePath).use { it.readBytes() })
        val words = listOfNotNull(top?.describe?.let { "top" to it }, bottom?.describe?.let { "bottom" to it },
            shoe?.describe?.let { "shoe" to it }).toMap()
        return try {
            client.startJob(session, top?.id, bottom?.id, shoe?.id, words)
        } catch (e: EngineException) {
            // A fresh engine has never seen this capture: send the photos, then ask again.
            if (e.code != 400) throw e
            for (view in Photos.VIEWS) Photos.jpeg(Photos.file(photosDir, view))?.let { client.putPhoto(session, view, it) }
            client.startJob(session, top?.id, bottom?.id, shoe?.id, words)
        }
    }
}

/** Where an outfit's pieces are kept on the phone, so they are fetched once and shown without the engine after. */
object Results {
    /** Named by the clothes' ids, and the shoes' when there are shoes (the outfits saved before shoes keep their names). */
    fun dir(photosDir: File, top: Garment?, bottom: Garment?, shoe: Shoe? = null) =
        File(photosDir, "results/${top?.id ?: "none"}__${bottom?.id ?: "none"}" + (shoe?.let { "__${it.id}" } ?: "") +
            "@${com.shahryar.virtualtryon.TryOnCache.PHOTO_DRESSER}").apply { mkdirs() }

    fun file(resultDir: File, part: String) = File(resultDir, TryOnClient.FILES.getValue(part))

    /** The photo of [part] as the engine framed it for dressing: "before" on the compare slider. */
    fun beforeFile(resultDir: File, part: String) = File(resultDir, "${part}_before.jpg")

    /** True once every view the capture has a photo for is on the phone, dressed. */
    fun complete(photosDir: File, resultDir: File) = Photos.present(photosDir).let { views -> views.isNotEmpty() && views.all { file(resultDir, it).exists() } }
}
