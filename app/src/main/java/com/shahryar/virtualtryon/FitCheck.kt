package com.shahryar.virtualtryon

import android.content.Context
import com.shahryar.virtualtryon.phototryon.Measurements
import kotlin.math.abs
import kotlin.math.roundToInt

/*
 * The fit warning engine: will a garment, in the size chosen, fit the wearer in real life?
 *
 * It compares the wearer's body, in centimetres, with a size chart: for each size, the body measurements
 * it is made for, as a shop's size guide gives them. Each area the garment has to fit (chest, shoulders,
 * waist, hips, length) gets a verdict, the worst of them is the garment's, and the size that fits best is
 * found too, so a warning can say what to pick instead.
 *
 * It runs on the phone in a moment, with no engine. The same check serves Photo, Video and Live try-on;
 * only where the body comes from differs (see [FitBody.Source]).
 *
 * A single camera cannot measure like a tape: Photo try-on's figures are good to about one part in
 * twenty, Live's less. So a body known only roughly gets wider margins - it is warned about only when
 * clearly outside a size - and the words say "likely".
 */

/** Something a garment has to fit. */
enum class FitArea { CHEST, SHOULDERS, WAIST, HIPS, LENGTH }

/**
 * The wearer, centimetres; null where not known. [rough] when the figures are only approximate (no side
 * photo, an assumed scale, or measured live).
 */
data class FitBody(
    val heightCm: Float?,
    val shoulderCm: Float?,
    val chestCm: Float?,
    val waistCm: Float?,
    val hipCm: Float?,
    val rough: Boolean,
    val source: Source,
) {
    enum class Source {
        /** Measured from the Photo try-on photos. */
        PHOTOS,
        /** Measured from the live camera picture, to the wearer's height. */
        LIVE,
        /** Only the height typed in the profile. */
        HEIGHT,
    }

    /** Whether there is anything but the height. */
    val measured: Boolean get() = chestCm != null || waistCm != null || hipCm != null

    companion object {
        fun from(m: Measurements) = FitBody(m.heightCm, m.shoulderCm, m.chestCm, m.waistCm, m.hipCm,
            rough = !m.girthsFromSide || !m.scaleFromFace || m.looseClothes, source = Source.PHOTOS)

        fun height(cm: Int) = FitBody(cm.toFloat(), null, null, null, null, rough = false, source = Source.HEIGHT)
    }
}

/** One size: the body measurements it is made for, cm, from and to; null where the size guide says nothing. */
class FitSize(
    val label: String,
    val chest: FloatRange? = null,
    val shoulders: FloatRange? = null,
    val waist: FloatRange? = null,
    val hips: FloatRange? = null,
    val height: FloatRange? = null,
)

class FloatRange(val from: Float, val to: Float)

/**
 * The size charts, by kind of garment: body measurements per size, as a usual men's (and unisex) size guide
 * gives them. One chart serves every garment of a kind; a garment's [Garment.fitStyle] adjusts it - a relaxed
 * cut has room for a bigger body, a slim one less.
 *
 * Shoulders are the straight width across, as Photo try-on measures them (shoulder joints, widened to the
 * edge), not the across-the-back figure some guides use.
 */
object SizeChart {

    /** Sizes offered, smallest first. */
    val LABELS = listOf("S", "M", "L", "XL")

    private val TOPS = listOf(
        FitSize("S", chest = FloatRange(86f, 94f), shoulders = FloatRange(36.5f, 39.5f), waist = FloatRange(72f, 80f), height = FloatRange(162f, 172f)),
        FitSize("M", chest = FloatRange(94f, 102f), shoulders = FloatRange(39.5f, 42.5f), waist = FloatRange(80f, 88f), height = FloatRange(170f, 180f)),
        FitSize("L", chest = FloatRange(102f, 110f), shoulders = FloatRange(42.5f, 45.5f), waist = FloatRange(88f, 96f), height = FloatRange(176f, 186f)),
        FitSize("XL", chest = FloatRange(110f, 118f), shoulders = FloatRange(45.5f, 48.5f), waist = FloatRange(96f, 104f), height = FloatRange(180f, 190f)),
    )

    private val BOTTOMS = listOf(
        FitSize("S", waist = FloatRange(71f, 79f), hips = FloatRange(88f, 96f), height = FloatRange(162f, 172f)),
        FitSize("M", waist = FloatRange(79f, 87f), hips = FloatRange(96f, 104f), height = FloatRange(170f, 180f)),
        FitSize("L", waist = FloatRange(87f, 95f), hips = FloatRange(104f, 112f), height = FloatRange(176f, 186f)),
        FitSize("XL", waist = FloatRange(95f, 103f), hips = FloatRange(112f, 120f), height = FloatRange(180f, 190f)),
    )

    /** Extra room for a bigger body round the chest, waist and hips, cm, by cut. */
    fun ease(fitStyle: String): Float = when (fitStyle) {
        "slim" -> -2f
        "relaxed" -> 4f
        else -> 0f
    }

    fun sizes(garment: Garment): List<FitSize> = if (garment.category == "lower_body") BOTTOMS else TOPS

    /** A shirt size for a chest of [chestCm] round: the size whose range holds it, the nearest at the ends. */
    fun shirtSizeFor(chestCm: Float): String =
        TOPS.firstOrNull { chestCm < it.chest!!.to }?.label ?: TOPS.last().label
}

/** How one area fits, worst last. */
enum class FitVerdict { FITS, LOOSE, SNUG, TOO_BIG, TOO_SMALL }

/** How [area] fits: [verdict], from the wearer's [bodyCm] and the size's range. */
class AreaFit(val area: FitArea, val verdict: FitVerdict, val bodyCm: Float, val range: FloatRange)

/**
 * The fit of a garment in [size]: the [verdict] (the worst area's), each area's, and [bestSize], the size
 * that fits this body best (null if nothing is known to choose by).
 */
class FitResult(
    val garment: Garment,
    val size: String,
    val verdict: FitVerdict,
    val areas: List<AreaFit>,
    val bestSize: String?,
    val body: FitBody,
) {
    val heightOnly: Boolean get() = !body.measured
}

object FitChecker {

    /** Past a size's range by up to this much (cm, round the body) it is snug or roomy; further, too small or too big. */
    private const val GIRTH_MARGIN = 4f
    private const val HEIGHT_MARGIN = 4f
    /** Shoulders are measured less surely than the rest: a wider margin. */
    private const val SHOULDER_MARGIN = 2.5f
    /** How much wider every margin is when the body is known only roughly. */
    private const val ROUGH_MARGIN = 1.6f

    /** The fit of [garment] in [size] on [body]. */
    fun check(garment: Garment, size: String, body: FitBody): FitResult {
        val sizes = SizeChart.sizes(garment)
        val chosen = sizes.firstOrNull { it.label == size } ?: sizes[sizes.size / 2]
        val areas = areas(garment, chosen, body)
        val verdict = areas.maxOfOrNull { it.verdict } ?: FitVerdict.FITS
        return FitResult(garment, chosen.label, verdict, areas, bestSize(garment, body), body)
    }

    /**
     * The size that fits [body] best: the fewest centimetres outside its ranges, the main area (chest for a top,
     * waist for trousers) counting double; between equals, the one nearer the middle. Null with nothing to go on.
     */
    fun bestSize(garment: Garment, body: FitBody): String? {
        val sizes = SizeChart.sizes(garment)
        var best: FitSize? = null
        var bestCost = Float.MAX_VALUE
        for (s in sizes) {
            var cost = 0f
            var known = false
            for (a in areas(garment, s, body)) {
                known = true
                val outside = when {
                    a.bodyCm > a.range.to -> a.bodyCm - a.range.to
                    a.bodyCm < a.range.from -> a.range.from - a.bodyCm
                    else -> 0f
                }
                val middle = abs(a.bodyCm - (a.range.from + a.range.to) / 2f) * 0.01f
                val weight = if (a.area == mainArea(garment)) 2f else 1f
                cost += weight * outside + middle
            }
            if (!known) return null
            if (cost < bestCost) {
                bestCost = cost
                best = s
            }
        }
        return best?.label
    }

    private fun mainArea(garment: Garment) = if (garment.category == "lower_body") FitArea.WAIST else FitArea.CHEST

    /** Each area [size] of [garment] has to fit that [body] says anything about. */
    private fun areas(garment: Garment, size: FitSize, body: FitBody): List<AreaFit> {
        val out = ArrayList<AreaFit>()
        val ease = SizeChart.ease(garment.fitStyle)
        val rough = if (body.rough) ROUGH_MARGIN else 1f
        fun add(area: FitArea, bodyCm: Float?, range: FloatRange?, margin: Float, roomy: Float = 0f, loosenessMatters: Boolean = true) {
            if (bodyCm == null || range == null || bodyCm.isNaN()) return
            val r = FloatRange(range.from, range.to + roomy)
            val m = margin * rough
            val verdict = when {
                bodyCm > r.to + m -> FitVerdict.TOO_SMALL
                bodyCm > r.to -> FitVerdict.SNUG
                bodyCm >= r.from || !loosenessMatters -> FitVerdict.FITS
                bodyCm >= r.from - m -> FitVerdict.LOOSE
                else -> FitVerdict.TOO_BIG
            }
            out += AreaFit(area, verdict, bodyCm, r)
        }
        add(FitArea.CHEST, body.chestCm, size.chest, GIRTH_MARGIN, ease)
        // Shoulders a little narrow are noticed; a little wide, a dropped seam, is not.
        add(FitArea.SHOULDERS, body.shoulderCm, size.shoulders, SHOULDER_MARGIN, loosenessMatters = false)
        // A top hangs from the shoulders: only a waist too big for it matters.
        if (garment.category == "lower_body") add(FitArea.WAIST, body.waistCm, size.waist, GIRTH_MARGIN, ease)
        else add(FitArea.WAIST, body.waistCm, size.waist, GIRTH_MARGIN + 2f, ease, loosenessMatters = false)
        add(FitArea.HIPS, body.hipCm, size.hips, GIRTH_MARGIN, ease)
        add(FitArea.LENGTH, body.heightCm, size.height, HEIGHT_MARGIN)
        return out
    }

    // --- In words ---------------------------------------------------------------------------------------------------

    /** How a result looks to the wearer: a headline, a sentence of detail, and the colour of its dot. */
    class Message(val headline: String, val detail: String, val level: Level)

    enum class Level { GOOD, CAUTION, WARNING }

    fun level(v: FitVerdict) = when (v) {
        FitVerdict.FITS -> Level.GOOD
        FitVerdict.SNUG, FitVerdict.LOOSE -> Level.CAUTION
        FitVerdict.TOO_SMALL, FitVerdict.TOO_BIG -> Level.WARNING
    }

    fun message(context: Context, r: FitResult): Message {
        val trousers = r.garment.category == "lower_body"
        val likely = r.body.rough
        val tight = r.areas.filter { it.verdict == FitVerdict.TOO_SMALL || it.verdict == FitVerdict.SNUG }
        val loose = r.areas.filter { it.verdict == FitVerdict.TOO_BIG || it.verdict == FitVerdict.LOOSE }
        val best = r.bestSize
        val other = best != null && best != r.size
        val bestFits = best == null || check(r.garment, best, r.body).verdict != FitVerdict.TOO_SMALL &&
            check(r.garment, best, r.body).verdict != FitVerdict.TOO_BIG
        val s = r.size
        fun phrases(list: List<AreaFit>) = problems(context, list, trousers)
        return when (r.verdict) {
            FitVerdict.FITS -> Message(
                context.getString(R.string.fit_good, s),
                if (r.heightOnly) context.getString(R.string.fit_good_height, r.body.heightCm?.roundToInt() ?: 0)
                else context.getString(R.string.fit_good_detail),
                Level.GOOD)
            FitVerdict.SNUG, FitVerdict.LOOSE -> {
                val snug = r.verdict == FitVerdict.SNUG
                val list = if (snug) tight else loose
                val detail = context.getString(if (snug) R.string.fit_snug_detail else R.string.fit_roomy_detail, phrases(list)) +
                    if (other) " " + context.getString(if (snug) R.string.fit_more_room else R.string.fit_closer, best) else ""
                Message(context.getString(if (snug) R.string.fit_snug else R.string.fit_roomy, s), detail, Level.CAUTION)
            }
            FitVerdict.TOO_SMALL, FitVerdict.TOO_BIG -> {
                val small = r.verdict == FitVerdict.TOO_SMALL
                val mixed = tight.isNotEmpty() && loose.isNotEmpty()
                val headline = when {
                    mixed -> context.getString(if (likely) R.string.fit_poor_likely else R.string.fit_poor, s)
                    small -> context.getString(if (likely) R.string.fit_small_likely else R.string.fit_small, s)
                    else -> context.getString(if (likely) R.string.fit_big_likely else R.string.fit_big, s)
                }
                val problems = if (mixed) context.getString(R.string.fit_two, phrases(tight), phrases(loose))
                    else phrases(if (small) tight else loose)
                val then = when {
                    other && bestFits -> context.getString(R.string.fit_try, best)
                    other -> context.getString(R.string.fit_closest, best)
                    else -> context.getString(R.string.fit_no_size)
                }
                Message(headline, context.getString(if (likely) R.string.fit_would_likely else R.string.fit_would, problems) + " " + then,
                    Level.WARNING)
            }
        }
    }

    /** The verdict in a few words, for one line over the camera picture: "S is likely too small". */
    fun short(context: Context, r: FitResult): String {
        val likely = r.body.rough
        val tight = r.areas.any { it.verdict == FitVerdict.TOO_SMALL || it.verdict == FitVerdict.SNUG }
        val loose = r.areas.any { it.verdict == FitVerdict.TOO_BIG || it.verdict == FitVerdict.LOOSE }
        return context.getString(when (r.verdict) {
            FitVerdict.FITS -> R.string.fit_c_good
            FitVerdict.SNUG -> R.string.fit_c_snug
            FitVerdict.LOOSE -> R.string.fit_c_roomy
            FitVerdict.TOO_SMALL, FitVerdict.TOO_BIG -> when {
                tight && loose -> R.string.fit_c_poor
                r.verdict == FitVerdict.TOO_SMALL -> if (likely) R.string.fit_c_small_likely else R.string.fit_c_small
                else -> if (likely) R.string.fit_c_big_likely else R.string.fit_c_big
            }
        }, r.size)
    }

    /** Where the body's figures came from, in a few words. */
    fun source(context: Context, body: FitBody): String = when (body.source) {
        FitBody.Source.PHOTOS -> context.getString(if (body.rough) R.string.fit_from_photos_rough else R.string.fit_from_photos)
        FitBody.Source.LIVE -> context.getString(R.string.fit_from_live)
        FitBody.Source.HEIGHT -> context.getString(R.string.fit_from_height, body.heightCm?.roundToInt() ?: 0)
    }

    /**
     * What is wrong with the areas in [list], all too tight (or short) or all too loose (or long), in a few
     * words: "tight around the chest and shoulders, and short in the body and sleeves".
     */
    private fun problems(context: Context, list: List<AreaFit>, trousers: Boolean): String {
        if (list.isEmpty()) return ""
        val small = list.first().verdict.let { it == FitVerdict.TOO_SMALL || it == FitVerdict.SNUG }
        val nouns = list.filter { it.area != FitArea.LENGTH }.map {
            context.getString(when (it.area) {
                FitArea.CHEST -> R.string.fit_area_chest
                FitArea.SHOULDERS -> R.string.fit_area_shoulders
                FitArea.WAIST -> R.string.fit_area_waist
                else -> R.string.fit_area_hips
            })
        }
        val parts = ArrayList<String>()
        if (nouns.isNotEmpty()) {
            parts += context.getString(if (small) R.string.fit_tight_around else R.string.fit_loose_around, joinAnd(context, nouns))
        }
        if (list.any { it.area == FitArea.LENGTH }) {
            parts += context.getString(when {
                trousers -> if (small) R.string.fit_short_leg else R.string.fit_long_leg
                else -> if (small) R.string.fit_short_body else R.string.fit_long_body
            })
        }
        return if (parts.size == 1) parts[0] else context.getString(R.string.fit_two, parts[0], parts[1])
    }

    /** "a", "a and b", "a, b and c". */
    private fun joinAnd(context: Context, parts: List<String>): String {
        val and = context.getString(R.string.fit_and)
        return when (parts.size) {
            0 -> ""
            1 -> parts[0]
            else -> parts.dropLast(1).joinToString(", ") + " $and " + parts.last()
        }
    }
}
