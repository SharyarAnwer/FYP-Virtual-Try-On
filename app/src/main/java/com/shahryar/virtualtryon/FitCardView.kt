package com.shahryar.virtualtryon

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.util.AttributeSet
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import kotlin.math.roundToInt

/**
 * The fit check on screen: for each garment worn, the sizes to pick from (S, M, L, XL) and whether the one
 * picked will fit, in words and colour - green fits, amber may be snug or roomy, red will not fit.
 *
 * The size that fits best is picked to begin with and ringed in green; the wearer can pick another, and the
 * check follows. The picked size's button takes the colour of its verdict.
 *
 * Two looks: the card (Photo and Video try-on results: a headline and a sentence per garment, and where the
 * measurements came from), and [compact] (Live try-on: one garment, one line, over the camera picture).
 */
class FitCardView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    LinearLayout(context, attrs) {

    /** One line over the camera picture (Live try-on) rather than the card. Set before [show]. */
    var compact = false

    /** Called when the wearer picks a size for a garment. */
    var onSizePicked: ((Garment, String) -> Unit)? = null

    private var garments: List<Garment> = emptyList()
    private var body: FitBody? = null
    private var note: String? = null

    /** The size the wearer picked, by garment id; garments not here follow the best size. */
    private val picked = HashMap<String, String>()

    private val d = resources.displayMetrics.density
    private fun dp(v: Float) = (v * d).roundToInt()
    private fun colour(id: Int) = ContextCompat.getColor(context, id)

    init {
        orientation = VERTICAL
    }

    /**
     * Shows the fit of [garments] on [body]; with no body, [note] says why (still measuring, or nothing to go
     * on) and the sizes can still be picked. The sizes picked so far are kept.
     */
    fun show(garments: List<Garment>, body: FitBody?, note: String? = null) {
        this.garments = garments
        this.body = body
        this.note = note
        render()
    }

    /** The size shown for [garment]: the one picked, else the best for the body, else M. */
    fun sizeOf(garment: Garment): String =
        picked[garment.id] ?: body?.let { FitChecker.bestSize(garment, it) } ?: SizeChart.LABELS[1]

    private fun render() {
        removeAllViews()
        if (garments.isEmpty()) {
            visibility = View.GONE
            return
        }
        visibility = View.VISIBLE
        background = GradientDrawable().apply {
            setColor(colour(R.color.fit_card))
            cornerRadius = dp(if (compact) 16f else 18f).toFloat()
            setStroke(dp(1f), colour(R.color.home_card_stroke))
        }
        if (compact) renderCompact() else renderCard()
    }

    private fun renderCard() {
        setPadding(dp(14f), dp(12f), dp(14f), dp(12f))
        val body = body
        for ((i, g) in garments.withIndex()) {
            if (i > 0) addView(View(context).apply { setBackgroundColor(colour(R.color.home_card_stroke)) },
                LayoutParams(LayoutParams.MATCH_PARENT, dp(1f)).apply { topMargin = dp(10f); bottomMargin = dp(10f) })
            val size = sizeOf(g)
            val result = body?.let { FitChecker.check(g, size, it) }
            // The garment and its sizes.
            val top = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            top.addView(TextView(context).apply {
                text = g.name
                textSize = 13f
                setTextColor(colour(R.color.home_text_secondary))
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            top.addView(chips(g, size, result, height = 32f))
            addView(top)
            // What the size picked will be like.
            if (result != null) {
                val m = FitChecker.message(context, result)
                val line = LinearLayout(context).apply {
                    orientation = HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                line.addView(dot(m.level), LayoutParams(dp(9f), dp(9f)).apply { marginEnd = dp(8f) })
                line.addView(TextView(context).apply {
                    text = m.headline
                    textSize = 15f
                    setTypeface(typeface, Typeface.BOLD)
                    setTextColor(Color.WHITE)
                }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
                addView(line, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply { topMargin = dp(8f) })
                // A good fit needs no more words; a warning says what is wrong and what to pick instead.
                if (m.level != FitChecker.Level.GOOD) addView(TextView(context).apply {
                    text = m.detail
                    textSize = 13f
                    setTextColor(colour(R.color.home_text_secondary))
                    setPadding(dp(17f), dp(2f), 0, 0)
                })
            }
        }
        val footer = if (body != null) FitChecker.source(context, body) else note
        if (footer != null) addView(TextView(context).apply {
            text = footer
            textSize = if (body != null) 11f else 13f
            setTextColor(colour(R.color.home_text_secondary))
        }, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply { topMargin = dp(8f) })
    }

    private fun renderCompact() {
        setPadding(dp(12f), dp(8f), dp(8f), dp(8f))
        val g = garments.first()
        val size = sizeOf(g)
        val body = body
        val result = body?.let { FitChecker.check(g, size, it) }
        val row = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val text: String
        if (result != null) {
            val level = FitChecker.level(result.verdict)
            row.addView(dot(level), LayoutParams(dp(9f), dp(9f)).apply { marginEnd = dp(8f) })
            val best = result.bestSize
            val words = FitChecker.short(context, result)
            text = if (level != FitChecker.Level.GOOD && best != null && best != result.size)
                context.getString(R.string.fit_compact_try, words, best) else words
        } else {
            text = note ?: context.getString(R.string.fit_unknown)
        }
        row.addView(TextView(context).apply {
            this.text = text
            textSize = 13f
            maxLines = 2
            ellipsize = TextUtils.TruncateAt.END
            setTextColor(Color.WHITE)
            if (result != null) setTypeface(typeface, Typeface.BOLD)
        }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8f) })
        row.addView(chips(g, size, result, height = 28f))
        addView(row)
    }

    /** The size buttons: the picked one filled in its verdict's colour, the best one ringed in green. */
    private fun chips(g: Garment, size: String, result: FitResult?, height: Float): View {
        val row = LinearLayout(context).apply { orientation = HORIZONTAL }
        val best = result?.bestSize
        val good = colour(R.color.fit_good)
        for ((i, label) in SizeChart.LABELS.withIndex()) {
            val on = label == size
            val fill = when {
                !on -> Color.TRANSPARENT
                result == null -> Color.WHITE
                else -> levelColour(FitChecker.level(result.verdict))
            }
            row.addView(TextView(context).apply {
                text = label
                textSize = 13f
                gravity = Gravity.CENTER
                setTypeface(typeface, Typeface.BOLD)
                setTextColor(when {
                    on -> colour(R.color.fit_chip_text_on)
                    label == best -> good
                    else -> Color.WHITE
                })
                minWidth = dp(height + 4f)
                setPadding(dp(8f), 0, dp(8f), 0)
                background = GradientDrawable().apply {
                    setColor(fill)
                    cornerRadius = dp(height / 2f).toFloat()
                    setStroke(dp(if (label == best && !on) 1.5f else 1f),
                        if (label == best) good else colour(R.color.home_card_stroke))
                }
                contentDescription = context.getString(if (label == best) R.string.fit_size_best_desc else R.string.fit_size_desc, label)
                isClickable = true
                isFocusable = true
                setOnClickListener {
                    picked[g.id] = label
                    render()
                    onSizePicked?.invoke(g, label)
                }
            }, LayoutParams(LayoutParams.WRAP_CONTENT, dp(height)).apply { if (i > 0) marginStart = dp(5f) })
        }
        return row
    }

    private fun dot(level: FitChecker.Level) = View(context).apply {
        background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(levelColour(level))
        }
    }

    private fun levelColour(level: FitChecker.Level) = colour(when (level) {
        FitChecker.Level.GOOD -> R.color.fit_good
        FitChecker.Level.CAUTION -> R.color.fit_caution
        FitChecker.Level.WARNING -> R.color.fit_warning
    })
}
