package com.shahryar.virtualtryon.videotryon

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.media.PlaybackParams
import android.util.AttributeSet
import android.util.Log
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import java.io.File
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The dressed video over the wearer's own, the two playing together frame for frame, split by a line the wearer
 * drags: their own video to the left of it, dressed to the right. The engine returns both as the same crop, length
 * and speed, so they line up exactly. With compare off only the dressed video shows (a "Dressed" label says so).
 *
 * A tap pauses or plays (a big play button shows while paused); slow motion plays both at half speed. They loop
 * together: when the dressed one ends both start again, and each second the wearer's own is put back in step if it
 * has drifted. No sound: the engine's videos have none.
 */
class VideoCompareView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    ViewGroup(context, attrs), TextureView.SurfaceTextureListener {

    companion object {
        private const val TAG = "VTO-VideoCompare"
        private const val DRIFT_MS = 120
    }

    private val mineView = TextureView(context)
    private val dressedView = TextureView(context)
    private var mine: MediaPlayer? = null
    private var dressed: MediaPlayer? = null
    private val surfaces = mutableListOf<Surface>()
    private var mineFile: File? = null
    private var dressedFile: File? = null
    private var prepared = 0
    /** Where to carry on from when the players are made again (their surfaces were lost). */
    private var resumeAt = 0
    private var videoW = 3
    private var videoH = 4
    private var split = 0.5f
    private val box = RectF()
    private var held: Boolean? = null

    private val d = resources.displayMetrics.density
    private val slop = ViewConfiguration.get(context).scaledTouchSlop
    private var downX = 0f
    private var downY = 0f
    private var dragging = false

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; strokeWidth = 2.5f * d }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF080B10.toInt() }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x99000000.toInt() }
    private val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 12 * d }
    private val pausedBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x8C000000.toInt() }

    var mineLabel = "Yours"
    var dressedLabel = "Dressed"

    /** Playing or paused, slow or not, comparing or not changed (a tap on the video pauses or plays it). */
    var onStateChanged: (() -> Unit)? = null

    var playing = true
        private set
    var slow = false
        private set
    var comparing = false
        set(value) {
            field = value
            if (value) split = 0.5f
            updateClip()
            invalidate()
        }

    private val check = object : Runnable {
        override fun run() {
            if (playing) inStep()
            if (prepared == 2) postDelayed(this, 1000)
        }
    }

    init {
        mineView.surfaceTextureListener = this
        dressedView.surfaceTextureListener = this
        addView(mineView)
        addView(dressedView)
        outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setRoundRect(box.left.roundToInt(), box.top.roundToInt(), box.right.roundToInt(),
                    box.bottom.roundToInt(), 18 * d)
            }
        }
        clipToOutline = true
        contentDescription = "Your video and the dressed video"
    }

    // --- Playing --------------------------------------------------------------------------------------------

    /** Plays [mineFile] and [dressedFile] together from the start. */
    fun play(mineFile: File, dressedFile: File) {
        release()
        this.mineFile = mineFile
        this.dressedFile = dressedFile
        resumeAt = 0
        // Ready while the screen is away (the dressing finished in the background): it starts when it is back.
        if (held != null) {
            held = true
            playing = false
        } else {
            playing = true
        }
        start()
        invalidate()
    }

    /** Stops and lets go of both players. */
    fun stop() {
        release()
        mineFile = null
        dressedFile = null
        held = null
    }

    fun setPlaying(on: Boolean) {
        playing = on
        val a = mine
        val b = dressed
        if (prepared == 2 && a != null && b != null) {
            try {
                if (on) {
                    inStep()
                    a.start()
                    b.start()
                } else {
                    a.pause()
                    b.pause()
                }
            } catch (e: IllegalStateException) {
                Log.w(TAG, "Could not ${if (on) "play" else "pause"}", e)
            }
        }
        invalidate()
    }

    /** Half speed, or normal. False if this phone's player cannot change speed. */
    fun setSlow(on: Boolean): Boolean {
        slow = on
        return applySpeed()
    }

    /** Paused while the screen is away (another app, the phone locked); playing again after if it was. */
    fun hold() {
        if (held != null) return
        held = playing
        setPlaying(false)
    }

    fun unhold() {
        val was = held ?: return
        held = null
        setPlaying(was)
    }

    private fun start() {
        val mf = mineFile ?: return
        val df = dressedFile ?: return
        val ms = mineView.surfaceTexture ?: return
        val ds = dressedView.surfaceTexture ?: return
        if (mine != null) return
        prepared = 0
        try {
            mine = player(mf, ms, lead = false)
            dressed = player(df, ds, lead = true)
        } catch (e: Exception) {
            Log.w(TAG, "Could not open the videos", e)
            release()
        }
    }

    private fun player(file: File, texture: SurfaceTexture, lead: Boolean): MediaPlayer {
        val surface = Surface(texture).also { surfaces += it }
        return MediaPlayer().apply {
            setSurface(surface)
            setDataSource(file.absolutePath)
            setVolume(0f, 0f)
            setOnPreparedListener { onPrepared() }
            setOnErrorListener { _, what, extra ->
                Log.w(TAG, "Player error $what/$extra on ${file.name}")
                true
            }
            if (lead) {
                setOnVideoSizeChangedListener { _, w, h ->
                    if (w > 0 && h > 0 && (w != videoW || h != videoH)) {
                        videoW = w
                        videoH = h
                        requestLayout()
                    }
                }
                setOnCompletionListener { again() }       // the dressed one leads the loop
            }
            prepareAsync()
        }
    }

    private fun onPrepared() {
        prepared++
        if (prepared < 2) return
        val a = mine ?: return
        val b = dressed ?: return
        try {
            if (resumeAt > 0) {
                a.seekTo(resumeAt.toLong(), MediaPlayer.SEEK_CLOSEST)
                b.seekTo(resumeAt.toLong(), MediaPlayer.SEEK_CLOSEST)
            }
            if (slow) applySpeed()
            if (playing) {
                a.start()
                b.start()
            }
        } catch (e: IllegalStateException) {
            Log.w(TAG, "Could not start", e)
        }
        removeCallbacks(check)
        postDelayed(check, 1000)
        invalidate()
    }

    /** Both from the start again, together. */
    private fun again() {
        val a = mine ?: return
        val b = dressed ?: return
        try {
            a.seekTo(0)
            b.seekTo(0)
            if (playing) {
                a.start()
                b.start()
            }
        } catch (e: IllegalStateException) {
            Log.w(TAG, "Could not loop", e)
        }
    }

    /** The wearer's own put back in step with the dressed one, if it has drifted. */
    private fun inStep() {
        val a = mine ?: return
        val b = dressed ?: return
        if (prepared < 2) return
        try {
            val at = b.currentPosition
            if (abs(a.currentPosition - at) > DRIFT_MS) a.seekTo(at.toLong(), MediaPlayer.SEEK_CLOSEST)
        } catch (e: IllegalStateException) {
            Log.w(TAG, "Could not keep in step", e)
        }
    }

    private fun applySpeed(): Boolean {
        val a = mine
        val b = dressed
        if (prepared < 2 || a == null || b == null) return true       // set when they are ready
        return try {
            // A speed above zero also starts a player, so pause again if it was paused.
            b.playbackParams = PlaybackParams().setSpeed(if (slow) 0.5f else 1f)
            a.playbackParams = PlaybackParams().setSpeed(if (slow) 0.5f else 1f)
            if (!playing) {
                a.pause()
                b.pause()
            }
            inStep()
            true
        } catch (e: Exception) {
            Log.w(TAG, "Could not change speed", e)
            slow = false
            false
        }
    }

    private fun release() {
        removeCallbacks(check)
        val lead = dressed
        if (lead != null && prepared == 2) {
            try {
                resumeAt = lead.currentPosition
            } catch (e: IllegalStateException) {
                resumeAt = 0
            }
        }
        mine?.release()
        dressed?.release()
        mine = null
        dressed = null
        prepared = 0
        surfaces.forEach { it.release() }
        surfaces.clear()
    }

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) = start()

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {}

    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        release()                      // made again, from where it was, when the surfaces come back
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {}

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        removeCallbacks(check)
    }

    // --- Layout and drawing -----------------------------------------------------------------------------------

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val h = MeasureSpec.getSize(heightMeasureSpec)
        setMeasuredDimension(w, h)
        // The video as large as fits, centred, in its own shape.
        val scale = min(w.toFloat() / videoW, h.toFloat() / videoH)
        val bw = videoW * scale
        val bh = videoH * scale
        box.set((w - bw) / 2, (h - bh) / 2, (w + bw) / 2, (h + bh) / 2)
        val ws = MeasureSpec.makeMeasureSpec(bw.roundToInt().coerceAtLeast(1), MeasureSpec.EXACTLY)
        val hs = MeasureSpec.makeMeasureSpec(bh.roundToInt().coerceAtLeast(1), MeasureSpec.EXACTLY)
        mineView.measure(ws, hs)
        dressedView.measure(ws, hs)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val left = box.left.roundToInt()
        val top = box.top.roundToInt()
        for (v in listOf(mineView, dressedView)) v.layout(left, top, left + v.measuredWidth, top + v.measuredHeight)
        updateClip()
        invalidateOutline()
    }

    /** The dressed video shows only to the right of the line while comparing; all of it otherwise. */
    private fun updateClip() {
        val w = dressedView.width
        val h = dressedView.height
        dressedView.clipBounds = if (comparing && w > 0) Rect((w * split).roundToInt(), 0, w, h) else null
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        if (box.width() <= 0) return
        val labelTop = box.top + 12 * d
        val dressedLeft = box.right - 12 * d - labelText.measureText(dressedLabel) - 20 * d
        if (comparing) {
            val x = box.left + box.width() * split
            canvas.drawLine(x, box.top, x, box.bottom, linePaint)
            val cy = box.centerY()
            canvas.drawCircle(x, cy, 18 * d, handlePaint)
            val s = 5 * d                                  // two small arrows: drag sideways
            canvas.drawPath(Path().apply { moveTo(x - 3 * d, cy - s); lineTo(x - 3 * d - s, cy); lineTo(x - 3 * d, cy + s); close() }, arrowPaint)
            canvas.drawPath(Path().apply { moveTo(x + 3 * d, cy - s); lineTo(x + 3 * d + s, cy); lineTo(x + 3 * d, cy + s); close() }, arrowPaint)
            label(canvas, mineLabel, box.left + 12 * d, labelTop)
        }
        label(canvas, dressedLabel, dressedLeft, labelTop)
        if (!playing) {
            val cx = box.centerX()
            val cy = if (comparing) box.centerY() + 70 * d else box.centerY()
            canvas.drawCircle(cx, cy, 34 * d, pausedBg)
            val t = 12 * d
            canvas.drawPath(Path().apply {
                moveTo(cx - t * 0.7f, cy - t); lineTo(cx + t, cy); lineTo(cx - t * 0.7f, cy + t); close()
            }, handlePaint)
        }
    }

    private fun label(canvas: Canvas, text: String, left: Float, top: Float) {
        val w = labelText.measureText(text) + 20 * d
        val h = 24 * d
        canvas.drawRoundRect(left, top, left + w, top + h, h / 2, h / 2, labelBg)
        canvas.drawText(text, left + 10 * d, top + h / 2 + labelText.textSize / 3, labelText)
    }

    // --- Touch: drag the line while comparing; a tap pauses or plays --------------------------------------------

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragging = false
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && comparing && abs(event.x - downX) > slop) {
                    dragging = true
                    parent?.requestDisallowInterceptTouchEvent(true)
                }
                if (dragging && box.width() > 0) {
                    split = ((event.x - box.left) / box.width()).coerceIn(0f, 1f)
                    updateClip()
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                if (!dragging && abs(event.x - downX) < slop && abs(event.y - downY) < slop) performClick()
                dragging = false
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                dragging = false
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        super.performClick()
        setPlaying(!playing)
        onStateChanged?.invoke()
        return true
    }
}
