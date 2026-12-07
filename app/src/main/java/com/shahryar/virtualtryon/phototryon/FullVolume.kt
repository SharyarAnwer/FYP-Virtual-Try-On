package com.shahryar.virtualtryon.phototryon

import android.content.Context
import android.media.AudioManager
import android.util.Log

/**
 * The phone's media volume turned to full while a guided capture talks to a wearer standing across the room
 * (about three metres), then put back where it was. The voice and the beeps both play at media volume.
 */
class FullVolume(context: Context) {

    private val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private var saved = -1

    /** Full volume; the level before is kept for [restore]. Calling it again changes nothing. */
    fun raise() {
        if (saved >= 0) return
        try {
            saved = audio.getStreamVolume(AudioManager.STREAM_MUSIC)
            audio.setStreamVolume(AudioManager.STREAM_MUSIC, audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC), 0)
        } catch (e: Exception) {
            Log.w("VTO-Voice", "Could not turn the volume up", e)
        }
    }

    /** Back to the level before [raise]. */
    fun restore() {
        if (saved < 0) return
        try {
            audio.setStreamVolume(AudioManager.STREAM_MUSIC, saved, 0)
        } catch (e: Exception) {
            Log.w("VTO-Voice", "Could not put the volume back", e)
        }
        saved = -1
    }
}
