package com.shahryar.virtualtryon.phototryon

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import android.view.animation.LinearInterpolator
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/** A part of the figure that can be lit up: the one the wearer needs to fix. */
enum class FigurePart { NONE, ARMS, FEET, BODY, HEAD }

/**
 * The pose a guided photo wants, drawn as a simple standing figure: facing the phone (or, with back, facing
 * away), standing straight, arms held a little away from the body, feet about hip-width apart - what
 * [CaptureGuide] checks. One drawing for the set-up panels ([PoseFigureView]) and for the outline drawn over the
 * camera ([CaptureOverlayView]), where the part to fix is lit.
 *
 * Laid out in units of the figure's height, x from its middle, y from the top of the head.
 */
object PoseFigure {

    /** Width over height of the figure with its arms out, with a little room. */
    const val ASPECT = 0.64f

    /** The arms' angle from hanging straight down: inside CaptureGuide's 14 to 45 degrees. */
    const val ARM_DEG = 26f

    /** Arms hanging by the sides, as most people stand: where the set-up panel's animation starts. */
    const val ARMS_DOWN_DEG = 5f

    private const val HEAD_Y = 0.075f
    private const val HEAD_R = 0.068f
    private const val SHOULDER_Y = 0.19f
    private const val SHOULDER_X = 0.115f
    private const val HIP_Y = 0.50f
    private const val HIP_X = 0.085f
    private const val ARM_LENGTH = 0.37f                  // fingertips at mid-thigh
    private const val HAND_R = 0.022f
    private const val LEG_X = 0.055f
    private const val FOOT_Y = 0.955f
    private const val FOOT_X = 0.10f
    private const val TOE_X = 0.145f

    /** The part a guidance prompt is about. */
    fun partFor(prompt: Prompt): FigurePart = when (prompt) {
        Prompt.ARMS_OUT, Prompt.ARMS_DOWN -> FigurePart.ARMS
        Prompt.FEET_APART, Prompt.FEET_CLOSER -> FigurePart.FEET
        Prompt.FACE_PHONE, Prompt.LOOK_AHEAD, Prompt.TURN_AROUND -> FigurePart.HEAD
        Prompt.NO_PERSON, Prompt.MOVE_AWAY, Prompt.COME_CLOSER, Prompt.MOVE_LEFT, Prompt.MOVE_RIGHT,
        Prompt.STEP_FORWARD, Prompt.STEP_BACKWARD, Prompt.STAND_STRAIGHT -> FigurePart.BODY
        else -> FigurePart.NONE
    }

    /**
     * Draws the figure as large as fits in [box], centred, with [paint] (a stroke); then the [lit] part again
     * with [litPaint]. [armDeg] is how far the arms are from hanging down; [armsPaint], if given, draws the arms.
     */
    fun draw(canvas: Canvas, box: RectF, paint: Paint, lit: FigurePart = FigurePart.NONE, litPaint: Paint? = null,
             back: Boolean = false, armDeg: Float = ARM_DEG, armsPaint: Paint? = null) {
        val s = min(box.height(), box.width() / ASPECT)
        val cx = box.centerX()
        val top = box.top + (box.height() - s) / 2
        fun x(u: Float) = cx + u * s
        fun y(v: Float) = top + v * s

        val head = Path().apply { addCircle(x(0f), y(HEAD_Y), HEAD_R * s, Path.Direction.CW) }
        val body = Path().apply {
            moveTo(x(0f), y(HEAD_Y + HEAD_R)); lineTo(x(0f), y(SHOULDER_Y - 0.01f))         // neck
            moveTo(x(-SHOULDER_X), y(SHOULDER_Y))
            lineTo(x(SHOULDER_X), y(SHOULDER_Y))
            lineTo(x(HIP_X), y(HIP_Y))
            lineTo(x(-HIP_X), y(HIP_Y))
            close()
            if (back) { moveTo(x(0f), y(SHOULDER_Y + 0.03f)); lineTo(x(0f), y(HIP_Y - 0.04f)) }   // the spine
        }
        val rad = Math.toRadians(armDeg.toDouble())
        val ax = (sin(rad) * ARM_LENGTH).toFloat()
        val ay = (cos(rad) * ARM_LENGTH).toFloat()
        val arms = Path().apply {
            for (side in floatArrayOf(-1f, 1f)) {
                moveTo(x(side * SHOULDER_X), y(SHOULDER_Y + 0.01f))
                lineTo(x(side * (SHOULDER_X + ax)), y(SHOULDER_Y + 0.01f + ay))
                addCircle(x(side * (SHOULDER_X + ax + HAND_R * 0.5f)), y(SHOULDER_Y + 0.01f + ay + HAND_R), HAND_R * s, Path.Direction.CW)
            }
        }
        val legs = Path().apply {
            for (side in floatArrayOf(-1f, 1f)) {
                moveTo(x(side * LEG_X), y(HIP_Y))
                lineTo(x(side * FOOT_X), y(FOOT_Y))
                lineTo(x(side * TOE_X), y(FOOT_Y))
            }
        }
        for (part in listOf(head, body, legs)) canvas.drawPath(part, paint)
        canvas.drawPath(arms, armsPaint ?: paint)
        if (!back) {                                         // eyes: this is the front
            val eye = Paint(paint).apply { style = Paint.Style.FILL; pathEffect = null }
            canvas.drawCircle(x(-0.024f), y(HEAD_Y - 0.005f), 0.009f * s, eye)
            canvas.drawCircle(x(0.024f), y(HEAD_Y - 0.005f), 0.009f * s, eye)
        }
        if (litPaint == null) return
        when (lit) {
            FigurePart.ARMS -> canvas.drawPath(arms, litPaint)
            FigurePart.FEET -> canvas.drawPath(legs, litPaint)
            FigurePart.HEAD -> canvas.drawPath(head, litPaint)
            FigurePart.BODY -> for (part in listOf(head, body, arms, legs)) canvas.drawPath(part, litPaint)
            FigurePart.NONE -> Unit
        }
    }
}

/**
 * "How to stand", for the set-up panels: the figure in gold, its arms moving out from the sides to where they
 * should be and turning green there, over and over, so "arms a little away from your body" is seen, not read.
 */
class PoseFigureView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    companion object {
        private const val GOLD = 0xFFFFC857.toInt()
        private const val CYCLE_MS = 3200L
    }

    /** The figure from behind (for a back photo). */
    var back = false
        set(value) {
            field = value
            invalidate()
        }

    private val d = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 3.2f * d; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND; color = GOLD
    }
    private val armsPaint = Paint(paint)
    private val box = RectF()
    private var phase = 0f
    private val animator = ValueAnimator.ofFloat(0f, 1f).apply {
        duration = CYCLE_MS
        repeatCount = ValueAnimator.INFINITE
        interpolator = LinearInterpolator()
        addUpdateListener { phase = it.animatedValue as Float; invalidate() }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        animator.start()
    }

    override fun onDetachedFromWindow() {
        animator.cancel()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        // A third of the cycle hanging down, a quarter moving out (eased), the rest held out, in green.
        val t = ((phase - 0.33f) / 0.25f).coerceIn(0f, 1f)
        val eased = t * t * (3 - 2 * t)
        val deg = PoseFigure.ARMS_DOWN_DEG + (PoseFigure.ARM_DEG - PoseFigure.ARMS_DOWN_DEG) * eased
        armsPaint.color = if (t >= 1f) CaptureOverlayView.GREEN else GOLD
        val pad = paint.strokeWidth
        box.set(pad, pad, width - pad, height - pad)
        PoseFigure.draw(canvas, box, paint, back = back, armDeg = deg, armsPaint = armsPaint)
    }
}
