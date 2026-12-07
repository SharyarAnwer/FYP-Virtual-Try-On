package com.shahryar.virtualtryon.phototryon

import android.content.Context
import android.util.Log
import com.shahryar.virtualtryon.Garment
import com.shahryar.virtualtryon.Gender
import com.shahryar.virtualtryon.Reason
import org.json.JSONObject

/**
 * A pair of shoes for Photo Try-On: their picture (assets/shoes, on transparent), and what the matcher and the engine
 * need to know. Shoes are not [Garment]s: nothing of them is drawn on the phone, so they have no anchors or parts.
 */
data class Shoe(
    val id: String,
    val name: String,
    /** "boat", "trainer", "formal" or "heel": the engine words its instruction by it (heels need their own). */
    val type: String,
    val picturePath: String,
    val colourName: String,
    val colourFamily: String?,
    /** The occasions they suit, as the garments' occasions: "casual", "smart-casual", "formal". */
    val occasions: List<String>,
    /** "unisex", "male" or "female", as the garments. */
    val gender: String,
    /** The shoes in words, for the engine's instruction (heels say how they are stood in: they came out flat without). */
    val describe: String? = null,
)

/** The shoes the app offers, from assets/shoes/catalog.json. */
object ShoeCatalog {

    private const val DIR = "shoes"

    fun load(context: Context): List<Shoe> = try {
        val json = JSONObject(context.assets.open("$DIR/catalog.json").bufferedReader().use { it.readText() })
        val list = json.getJSONArray("shoes")
        List(list.length()) { list.getJSONObject(it) }.map { o ->
            val colour = o.optJSONObject("colour")
            val occasions = o.optJSONArray("occasion")
            Shoe(
                id = o.getString("id"),
                name = o.getString("name"),
                type = o.optString("type", "trainer"),
                picturePath = "$DIR/${o.getString("picture")}",
                colourName = colour?.optString("name").orEmpty(),
                colourFamily = colour?.optString("family")?.ifEmpty { null },
                occasions = occasions?.let { a -> List(a.length()) { a.getString(it) } }.orEmpty(),
                gender = o.optString("gender", "unisex"),
                describe = o.optString("describe").ifEmpty { null },
            )
        }
    } catch (e: Exception) {
        Log.w("VTO-Shoes", "No shoe catalogue", e)
        emptyList()
    }

    fun byId(context: Context, id: String?): Shoe? = id?.let { wanted -> load(context).firstOrNull { it.id == wanted } }
}

/**
 * Which shoes go with an outfit, best first - the shoe tile on each suggested outfit (Photo Try-On).
 *
 * - **Occasion**: the outfit is as dressy as its dressier piece (a casual shirt with formal trousers is formal).
 *   Shoes made for that occasion gain [SAME_OCCASION]; for the one next to it, [NEAR_OCCASION].
 * - **Gender**: shoes made for the other gender are left out for a man (heels) and lose [OTHER_GENDER] for a
 *   woman (men's brogues can still be worn); an unspecified wearer is offered everything.
 * - **Colour**: a favourite colour gains [FAVOURITE_COLOUR]; a neutral pair (white, black, brown, grey) gains
 *   [NEUTRAL] as it goes with anything.
 *
 * Starting values, like the garments' rules; tune from use.
 */
object ShoeMatcher {

    const val SAME_OCCASION = 20
    const val NEAR_OCCASION = 8
    const val OTHER_GENDER = -15
    const val FAVOURITE_COLOUR = 10
    const val NEUTRAL = 4

    private val OCCASIONS = listOf("casual", "smart-casual", "formal")
    private val NEUTRALS = setOf("white", "black", "brown", "grey")
    private val TYPE_WORDS = mapOf("boat" to "Boat shoes", "trainer" to "Trainers", "formal" to "Formal shoes", "heel" to "Heels")

    class Match(val shoe: Shoe, val score: Int, val reasons: List<Reason>)

    /** The occasion an outfit of [top] and [bottom] dresses for (either may be missing). */
    fun occasionOf(top: Garment?, bottom: Garment?): String? =
        listOfNotNull(top?.occasion, bottom?.occasion).filter { it in OCCASIONS }.maxByOrNull { OCCASIONS.indexOf(it) }

    /** Every pair that may be offered with this outfit, best first. */
    fun rank(shoes: List<Shoe>, top: Garment?, bottom: Garment?, gender: Gender, favourites: Set<String>): List<Match> {
        val occasion = occasionOf(top, bottom)
        return shoes.mapNotNull { shoe ->
            val reasons = ArrayList<Reason>()
            val other = when (gender) {
                Gender.MALE -> shoe.gender == "female"
                Gender.FEMALE -> shoe.gender == "male"
                Gender.UNSPECIFIED -> false
            }
            if (other && gender == Gender.MALE) return@mapNotNull null
            if (other) reasons += Reason(OTHER_GENDER, "${shoe.name} are cut for men")
            val words = TYPE_WORDS[shoe.type] ?: shoe.name
            if (occasion != null) {
                val gap = shoe.occasions.minOfOrNull { kotlin.math.abs(OCCASIONS.indexOf(it) - OCCASIONS.indexOf(occasion)) }
                when (gap) {
                    0 -> reasons += Reason(SAME_OCCASION, "$words suit a $occasion outfit")
                    1 -> reasons += Reason(NEAR_OCCASION, "$words go well enough with a $occasion outfit")
                }
            }
            if (shoe.colourName in favourites) reasons += Reason(FAVOURITE_COLOUR, "${shoe.colourName.replaceFirstChar { it.uppercase() }} is one of your colours")
            else if (shoe.colourName in NEUTRALS) reasons += Reason(NEUTRAL, "${shoe.colourName.replaceFirstChar { it.uppercase() }} shoes go with anything")
            Match(shoe, reasons.sumOf { it.points }, reasons)
        }.sortedWith(compareByDescending<Match> { it.score }.thenBy { it.shoe.name })
    }
}
