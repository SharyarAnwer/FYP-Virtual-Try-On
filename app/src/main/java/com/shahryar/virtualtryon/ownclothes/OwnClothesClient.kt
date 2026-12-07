package com.shahryar.virtualtryon.ownclothes

import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/** The engine answered with an error, or could not be reached. */
class OwnEngineException(message: String, val code: Int = 0) : IOException(message)

/** How far a dressing has got; once done, [views] says which pictures there are ("front", and "back" if made). */
class OwnJobStatus(val state: String, val stage: String, val error: String?, val elapsed: Double, val views: List<String>) {
    val finished get() = state == "done" || state == "error"
}

/**
 * Talks to the "Your own clothes" engine on Modal (photo_tryon/modal/own_engine.py) with plain web requests.
 * Every call blocks: use it off the main thread.
 */
class OwnClothesClient(address: String) {

    private val base = address.trim().trimEnd('/')

    /** Wakes the dressing GPU, so it is ready by the time the photos are in. */
    fun warm() {
        call("POST", "/warm", ByteArray(0), "application/json")
    }

    /** Sends the wearer's photo; returns it cropped to them, as the engine will dress it. */
    fun putPerson(session: String, jpeg: ByteArray): ByteArray = call("PUT", "/person/$session", jpeg, "image/jpeg", 120_000)

    /** Sends a photo of the garment; returns the garment cut out on white. */
    fun putGarment(id: String, face: String, jpeg: ByteArray): ByteArray =
        call("PUT", "/garment/$id/$face", jpeg, "image/jpeg", 180_000)

    /** Sends a cut-out made before (kept on the phone), for an engine that no longer has it. */
    fun putGarmentCut(id: String, face: String, jpeg: ByteArray) {
        call("PUT", "/garment-cut/$id/$face", jpeg, "image/jpeg")
    }

    /** Starts a dressing: the front, and the back too if [backSession] is given (the garment's back must be in). */
    fun startJob(session: String, garment: String, category: String, backSession: String? = null): String {
        val body = JSONObject().put("session", session).put("garment", garment).put("category", category)
        if (backSession != null) body.put("back_session", backSession)
        return JSONObject(String(call("POST", "/job", body.toString().toByteArray(), "application/json"))).getString("job")
    }

    fun status(job: String): OwnJobStatus {
        val j = JSONObject(String(call("GET", "/job/$job")))
        val views = j.optJSONArray("views")?.let { a -> List(a.length()) { a.getString(it) } } ?: listOf("front")
        return OwnJobStatus(j.getString("state"), j.optString("stage"), if (j.isNull("error")) null else j.getString("error"),
            j.optDouble("elapsed", 0.0), views)
    }

    /** A dressed picture: "dressed.jpg" (the front) or "dressed_back.jpg". */
    fun download(job: String, to: File, name: String = "dressed.jpg") {
        val partial = File(to.parentFile, to.name + ".part")
        partial.writeBytes(call("GET", "/job/$job/file/$name", readTimeoutMs = 120_000))
        if (!partial.renameTo(to)) throw OwnEngineException("could not save ${to.name}")
    }

    private fun call(method: String, path: String, body: ByteArray? = null, type: String = "application/octet-stream",
                     readTimeoutMs: Int = 60_000): ByteArray {
        if (!base.startsWith("http")) throw OwnEngineException("The engine's address is not set")
        val connection = try {
            URL(base + path).openConnection() as HttpURLConnection
        } catch (e: Exception) {
            throw OwnEngineException("The engine's address is not a web address")
        }
        try {
            connection.requestMethod = method
            connection.connectTimeout = 20_000
            connection.readTimeout = readTimeoutMs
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
                throw OwnEngineException(message, code)
            }
            return connection.inputStream.use { it.readBytes() }
        } catch (e: OwnEngineException) {
            throw e
        } catch (e: IOException) {
            throw OwnEngineException("The engine could not be reached: ${e.message}")
        } finally {
            connection.disconnect()
        }
    }
}
