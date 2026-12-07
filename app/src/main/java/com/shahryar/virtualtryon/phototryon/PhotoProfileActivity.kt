package com.shahryar.virtualtryon.phototryon

import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.View
import android.widget.EditText
import androidx.appcompat.app.AppCompatActivity
import com.shahryar.virtualtryon.Garment
import com.shahryar.virtualtryon.GarmentCatalog
import com.shahryar.virtualtryon.ProfileStore
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.TryOnCache
import com.shahryar.virtualtryon.ownclothes.clearSystemBars
import com.shahryar.virtualtryon.databinding.ActivityPhotoProfileBinding
import com.shahryar.virtualtryon.databinding.ItemPhotoOutfitBinding
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs

/**
 * Photo Try-On, stages 2 and 3: shows what the four photos say about the wearer - measurements,
 * skin tone, face shape - and the outfits ranked for them, each with its reasons and a button to
 * try it on.
 *
 * While the wearer reads this, the engine is already dressing the first outfit, so that tapping
 * it shows a picture straight away rather than starting a wait.
 *
 * The photos leave the phone only for the engine, and only after the wearer has said yes; the
 * answer is kept with the capture, so it is asked once.
 */
class PhotoProfileActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "VTO-Photo"
        const val EXTRA_PHOTOS_DIR = GuidedCaptureActivity.EXTRA_PHOTOS_DIR

        /** The file in a capture's folder that records the wearer agreeing to send its photos to the engine. */
        const val CONSENT_FILE = "consent"

        private const val OUTFITS_SHOWN = 6
        private const val REASONS_SHOWN = 4
        /** Garment and shoe pictures are decoded at least this tall: sharp in the large tiles (150 dp, ~450 px). */
        private const val PICTURE_PX = 512

        /**
         * Dressing the first outfit early, before it is tapped, saves the wearer a wait but spends GPU time on
         * an outfit they may not choose. Off (2026-11-26, the user's call: credit is short); the code is kept.
         */
        private const val PRE_DRESS = false
    }

    private lateinit var binding: ActivityPhotoProfileBinding
    private lateinit var photosDir: File
    private lateinit var settings: EngineSettings
    private val worker = Executors.newSingleThreadExecutor()
    private val network = Executors.newSingleThreadExecutor()
    private var outfits: List<RankedOutfit> = emptyList()
    private var engineUp = false
    private var preDressed = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityPhotoProfileBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.root.clearSystemBars()
        val path = intent.getStringExtra(EXTRA_PHOTOS_DIR)
        if (path == null) {
            finish()
            return
        }
        photosDir = File(path)
        settings = EngineSettings(this)
        // The engine's address is the one built into the app; the section to change it is hidden (askAddress kept).
        binding.engineSection.visibility = View.GONE
        // Back to the photos (the "Your photos" screen stays open behind this one), to change them.
        binding.changePhotosButton.setOnClickListener { finish() }

        worker.execute {
            val analysis = PhotoAnalyzer(applicationContext).analyse(photosDir)
            val store = ProfileStore(this)
            val saved = store.load()
            analysis.measurements?.let { store.saveBody(it) }        // for the fit check in every mode
            val profile = PhotoProfile(analysis.measurements, analysis.skin, analysis.faceShape, saved.gender, saved.colours)
            val garments = GarmentCatalog.load(this).filter { GarmentCatalog.offeredForAiTryOn(it) }
            val tops = garments.filter { it.category == "upper_body" }
            val bottoms = garments.filter { it.category == "lower_body" }
            val ranked = PhotoRecommender.rank(profile, tops, bottoms, OUTFITS_SHOWN)
            // Every garment's picture: the wearer may choose any of them, not only those we picked.
            val pictures = (tops + bottoms).associate { g -> g.id to g.shownPath?.let { picture(it) } }
            // The shoes to suggest with each outfit, best first, and their pictures.
            val shoes = ShoeCatalog.load(this)
            val shoeMatches = ranked.map { ShoeMatcher.rank(shoes, it.top, it.bottom, saved.gender, saved.colours) }
            val shoePictures = shoes.associate { it.id to picture(it.picturePath) }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                outfits = ranked
                showProfile(analysis)
                showPicker(tops, bottoms, shoes, pictures, shoePictures, ranked, shoeMatches)
                showOutfits(ranked, pictures, shoeMatches, shoePictures)
                preDress()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        checkEngine()
    }

    override fun onDestroy() {
        super.onDestroy()
        worker.shutdown()
        network.shutdown()
    }

    // ------------------------------------------------------------------------------ the profile

    private fun showProfile(a: PhotoAnalysis) {
        binding.working.visibility = View.GONE
        val m = a.measurements
        if (m == null) {
            binding.workingText.setText(R.string.photo_profile_failed)
            return
        }
        binding.workingText.visibility = View.GONE
        // The body in one line; its details (the card below it) unfold on a tap.
        binding.bodyCard.visibility = View.VISIBLE
        binding.bodySummary.text = getString(R.string.body_summary, m.heightCm, m.chestCm, PhotoRecommender.sizeFor(m.chestCm))
        binding.bodyCard.setOnClickListener {
            val open = binding.profileCard.visibility != View.VISIBLE
            binding.profileCard.visibility = if (open) View.VISIBLE else View.GONE
            binding.bodyChevron.animate().rotation(if (open) 270f else 90f).setDuration(150).start()
        }
        binding.measurementsText.text = getString(R.string.photo_profile_measurements, m.heightCm, m.shoulderCm, m.chestCm, m.waistCm, m.hipCm, m.armCm, m.legCm)
        binding.buildText.text = getString(R.string.photo_profile_build, PhotoRecommender.buildFor(m).id, PhotoRecommender.sizeFor(m.chestCm))
        val skin = a.skin
        if (skin != null) {
            binding.skinSwatch.setBackgroundColor(skin.rgb)
            binding.skinText.text = getString(R.string.photo_profile_skin, words(skin.depth.name), words(skin.undertone.name))
        } else {
            binding.skinSwatch.visibility = View.GONE
            binding.skinText.visibility = View.GONE
        }
        val face = a.faceShape
        if (face != null) binding.faceText.text = getString(R.string.photo_profile_face, face.id) else binding.faceText.visibility = View.GONE
        val notes = ArrayList<String>()
        if (!a.scaleKnown) notes += getString(R.string.photo_profile_note_no_scale)
        else if (!m.scaleFromFace) notes += getString(R.string.photo_profile_note_average_eyes)
        if (!m.girthsFromSide) notes += getString(R.string.photo_profile_note_no_side)
        if (m.looseClothes) notes += getString(R.string.photo_profile_note_loose)
        notes += getString(R.string.photo_profile_note_clothes)
        binding.notesText.text = notes.joinToString("\n")
    }

    private fun words(name: String) = name.lowercase(Locale.US).replace('_', ' ')

    // ------------------------------------------------------------------------------ the outfits

    // ------------------------------------------------------------------------------ the wearer's own choice

    private var pickTop: Garment? = null
    private var pickBottom: Garment? = null
    private var pickShoe: Shoe? = null

    /**
     * "Choose your outfit": every shirt, pair of pants and pair of shoes in the catalogue, one row each, with "None"
     * first; any of them, alone or together, is tried on. A star marks what is also in our picks.
     */
    private fun showPicker(tops: List<Garment>, bottoms: List<Garment>, shoes: List<Shoe>, pictures: Map<String, Bitmap?>,
                           shoePictures: Map<String, Bitmap?>, ranked: List<RankedOutfit>,
                           shoeMatches: List<List<ShoeMatcher.Match>>) {
        binding.pickSection.visibility = View.VISIBLE
        val starTops = ranked.map { it.top.id }.toSet()
        val starBottoms = ranked.map { it.bottom.id }.toSet()
        val starShoes = shoeMatches.mapNotNull { it.firstOrNull()?.shoe?.id }.toSet()
        fillRow(binding.pickTops, tops.map { Triple(it.id, it.name, pictures[it.id]) }, starTops) { id ->
            pickTop = tops.firstOrNull { it.id == id }
        }
        fillRow(binding.pickBottoms, bottoms.map { Triple(it.id, it.name, pictures[it.id]) }, starBottoms) { id ->
            pickBottom = bottoms.firstOrNull { it.id == id }
        }
        if (shoes.isEmpty()) {
            binding.pickShoesLabel.visibility = View.GONE
            binding.pickShoesScroll.visibility = View.GONE
        } else {
            fillRow(binding.pickShoes, shoes.map { Triple(it.id, it.name, shoePictures[it.id]) }, starShoes, wide = true) { id ->
                pickShoe = shoes.firstOrNull { it.id == id }
            }
        }
        binding.pickTryButton.setOnClickListener {
            val top = pickTop
            val bottom = pickBottom
            val shoe = pickShoe
            if (top != null || bottom != null || shoe != null) withConsent { open(top, bottom, shoe) }
        }
        updatePick()

        // Our picks: offered in one card, shown when asked for.
        binding.picksCard.visibility = if (ranked.isEmpty()) View.GONE else View.VISIBLE
        binding.picksTitle.text = getString(R.string.picks_title, ranked.size)
        binding.picksButton.setOnClickListener {
            val show = binding.outfits.visibility != View.VISIBLE
            binding.outfits.visibility = if (show) View.VISIBLE else View.GONE
            binding.picksButton.setText(if (show) R.string.picks_hide else R.string.picks_show)
            if (show) binding.profileRoot.post { binding.profileRoot.smoothScrollTo(0, binding.picksCard.top) }
        }
    }

    /**
     * One row of choices: "None", then [items] (id, name, picture); tapping a chosen one again un-chooses it.
     * Garments are tall pictures (104 x 132 dp tiles); shoes are [wide] ones (132 x 100 dp).
     */
    private fun fillRow(row: android.widget.LinearLayout, items: List<Triple<String, String, Bitmap?>>,
                        starred: Set<String>, wide: Boolean = false, onPick: (String?) -> Unit) {
        row.removeAllViews()
        val tiles = ArrayList<Pair<String?, com.shahryar.virtualtryon.databinding.ItemPickTileBinding>>()
        var current: String? = null
        fun select(id: String?) {
            current = id
            for ((tileId, tile) in tiles) {
                val on = tileId == id
                tile.tileSelected.visibility = if (on) View.VISIBLE else View.GONE
                val name = items.firstOrNull { it.first == tileId }?.second ?: getString(R.string.pick_none)
                tile.tileRoot.contentDescription = if (on) getString(R.string.pick_tile_on, name) else name
            }
            onPick(id)
            updatePick()
        }
        for (item in listOf<Triple<String, String, Bitmap?>?>(null) + items) {
            val tile = com.shahryar.virtualtryon.databinding.ItemPickTileBinding.inflate(layoutInflater, row, false)
            if (wide) tile.root.layoutParams = tile.root.layoutParams.apply {
                width = (132 * resources.displayMetrics.density).toInt()
                height = (100 * resources.displayMetrics.density).toInt()
            }
            if (item == null) {
                tile.tileNone.visibility = View.VISIBLE
            } else {
                tile.tilePicture.setImageBitmap(item.third)
                tile.tileStar.visibility = if (item.first in starred) View.VISIBLE else View.GONE
            }
            val id = item?.first
            tile.tileRoot.setOnClickListener { select(if (current == id) null else id) }
            tiles += id to tile
            row.addView(tile.root)
        }
        select(null)
    }

    /** What is chosen, in words, and the button that tries it on. */
    private fun updatePick() {
        val names = listOfNotNull(pickTop?.name, pickBottom?.name, pickShoe?.name)
        binding.pickSummary.text = if (names.isEmpty()) getString(R.string.pick_nothing) else names.joinToString(" + ")
        binding.pickTryButton.setText(tryWords(pickTop != null, pickBottom != null, pickShoe != null))
        binding.pickTryButton.isEnabled = names.isNotEmpty()
        binding.pickTryButton.alpha = if (names.isNotEmpty()) 1f else 0.45f
    }

    // ------------------------------------------------------------------------------ our picks

    /** The recommended outfits (shown under "See our picks"), each with its shoes and its own Try button. */
    private fun showOutfits(ranked: List<RankedOutfit>, pictures: Map<String, Bitmap?>,
                            shoeMatches: List<List<ShoeMatcher.Match>>, shoePictures: Map<String, Bitmap?>) {
        binding.outfits.removeAllViews()
        for ((index, outfit) in ranked.withIndex()) {
            val card = ItemPhotoOutfitBinding.inflate(layoutInflater, binding.outfits, false)
            card.topPicture.setImageBitmap(pictures[outfit.top.id])
            card.bottomPicture.setImageBitmap(pictures[outfit.bottom.id])
            // All three start chosen; tapping one leaves it out (or adds it back), so any of them, alone or
            // together, are tried on. The shoes are the best match for this outfit; "Change shoes" offers the rest.
            var wantTop = true
            var wantBottom = true
            val matches = shoeMatches.getOrNull(index).orEmpty()
            val firstShoe = matches.firstOrNull()?.shoe
            var shoe: Shoe? = firstShoe
            var wantShoes = firstShoe != null
            if (firstShoe == null) {
                card.shoeTile.visibility = View.GONE
                card.shoeChange.visibility = View.GONE
            } else {
                card.shoePicture.setImageBitmap(shoePictures[firstShoe.id])
            }
            val outfitReasons = outfit.reasons.sortedByDescending { abs(it.points) }.take(REASONS_SHOWN).map {
                (if (it.points > 0) "+ " else if (it.points < 0) "− " else "· ") + it.text
            }
            fun update() {
                val chosenShoe = shoe?.takeIf { wantShoes }
                card.topTile.alpha = if (wantTop) 1f else 0.35f
                card.bottomTile.alpha = if (wantBottom) 1f else 0.35f
                card.shoeTile.alpha = if (chosenShoe != null) 1f else 0.35f
                card.topCheck.setImageResource(if (wantTop) R.drawable.ic_check_done else R.drawable.ic_check_off)
                card.bottomCheck.setImageResource(if (wantBottom) R.drawable.ic_check_done else R.drawable.ic_check_off)
                card.shoeCheck.setImageResource(if (chosenShoe != null) R.drawable.ic_check_done else R.drawable.ic_check_off)
                card.topTile.contentDescription = getString(if (wantTop) R.string.outfit_tile_on else R.string.outfit_tile_off, outfit.top.name)
                card.bottomTile.contentDescription = getString(if (wantBottom) R.string.outfit_tile_on else R.string.outfit_tile_off, outfit.bottom.name)
                shoe?.let { card.shoeTile.contentDescription = getString(if (wantShoes) R.string.outfit_tile_on else R.string.outfit_tile_off, it.name) }
                card.outfitName.text = listOfNotNull(outfit.top.name.takeIf { wantTop }, outfit.bottom.name.takeIf { wantBottom }, chosenShoe?.name)
                    .joinToString(" + ").ifEmpty { "${outfit.top.name} + ${outfit.bottom.name}" }
                card.tryButton.setText(tryWords(wantTop, wantBottom, chosenShoe != null))
                card.tryButton.alpha = if (wantTop || wantBottom || chosenShoe != null) 1f else 0.45f
                // Why these shoes, under why this outfit.
                val shoeWhy = chosenShoe?.let { s -> matches.firstOrNull { it.shoe.id == s.id } }?.reasons
                    ?.maxByOrNull { abs(it.points) }?.let { (if (it.points >= 0) "+ " else "− ") + it.text }
                card.outfitReasons.text = (outfitReasons + listOfNotNull(shoeWhy)).joinToString("\n")
            }
            card.topTile.setOnClickListener { wantTop = !wantTop; update() }
            card.bottomTile.setOnClickListener { wantBottom = !wantBottom; update() }
            card.shoeTile.setOnClickListener { wantShoes = !wantShoes; update() }
            // Why this outfit: folded, so the card is pictures, a name and a button.
            card.whyButton.setOnClickListener {
                val open = card.outfitReasons.visibility != View.VISIBLE
                card.outfitReasons.visibility = if (open) View.VISIBLE else View.GONE
                card.whyButton.setText(if (open) R.string.outfit_why_hide else R.string.outfit_why)
            }
            card.shoeChange.setOnClickListener {
                chooseShoes(matches, shoe?.takeIf { wantShoes }, shoePictures) { picked ->
                    if (picked != null) {
                        shoe = picked
                        card.shoePicture.setImageBitmap(shoePictures[picked.id])
                    }
                    wantShoes = picked != null
                    update()
                }
            }
            update()
            if (outfit.size != null) card.outfitSize.text = getString(R.string.photo_profile_size, outfit.size) else card.outfitSize.visibility = View.GONE
            card.tryButton.setOnClickListener {
                val chosenShoe = shoe?.takeIf { wantShoes }
                if (wantTop || wantBottom || chosenShoe != null) withConsent {
                    open(outfit.top.takeIf { wantTop }, outfit.bottom.takeIf { wantBottom }, chosenShoe)
                }
            }
            binding.outfits.addView(card.root)
        }
    }

    /** The try-on button's words for what is chosen. */
    private fun tryWords(top: Boolean, bottom: Boolean, shoes: Boolean) = when {
        top && bottom && shoes -> R.string.outfit_try_all
        top && bottom -> R.string.outfit_try_both
        top && shoes -> R.string.outfit_try_top_shoes
        bottom && shoes -> R.string.outfit_try_bottom_shoes
        top -> R.string.outfit_try_top
        bottom -> R.string.outfit_try_bottom
        shoes -> R.string.outfit_try_shoes
        else -> R.string.outfit_pick_one
    }

    /** "Change shoes": every pair that goes with the outfit, best first, and "No shoes"; [then] gets the pick. */
    private fun chooseShoes(matches: List<ShoeMatcher.Match>, current: Shoe?, pictures: Map<String, Bitmap?>,
                            then: (Shoe?) -> Unit) {
        val rows: List<ShoeMatcher.Match?> = matches + listOf(null)          // null: no shoes
        val adapter = object : android.widget.BaseAdapter() {
            override fun getCount() = rows.size
            override fun getItem(position: Int) = rows[position]
            override fun getItemId(position: Int) = position.toLong()
            override fun getView(position: Int, convertView: View?, parent: android.view.ViewGroup): View {
                val row = com.shahryar.virtualtryon.databinding.ItemShoeChoiceBinding.inflate(layoutInflater, parent, false)
                val match = rows[position]
                if (match == null) {
                    row.choicePicture.setImageResource(R.drawable.ic_check_off)
                    row.choiceName.setText(R.string.outfit_shoes_none)
                    row.choiceWhy.setText(R.string.outfit_shoes_none_why)
                } else {
                    row.choicePicture.setImageBitmap(pictures[match.shoe.id])
                    row.choiceName.text = match.shoe.name
                    row.choiceWhy.text = match.reasons.maxByOrNull { abs(it.points) }?.text.orEmpty()
                    row.choiceWhy.visibility = if (match.reasons.isEmpty()) View.GONE else View.VISIBLE
                }
                row.choiceTick.visibility = if (match?.shoe?.id == current?.id) View.VISIBLE else View.INVISIBLE
                return row.root
            }
        }
        AlertDialog.Builder(this).setTitle(R.string.outfit_choose_shoes)
            .setAdapter(adapter) { _, which -> then(rows[which]?.shoe) }
            .setNegativeButton(R.string.engine_cancel, null).show()
    }

    /** Dresses the photos in [top], [bottom] and/or [shoe] (anything left out stays as the wearer has it). */
    private fun open(top: Garment?, bottom: Garment?, shoe: Shoe? = null) {
        if (top == null && bottom == null && shoe == null) return
        startActivity(Intent(this, TryOnResultActivity::class.java)
            .putExtra(EXTRA_PHOTOS_DIR, photosDir.absolutePath)
            .apply { if (top != null) putExtra(TryOnResultActivity.EXTRA_TOP, top.id) }
            .apply { if (bottom != null) putExtra(TryOnResultActivity.EXTRA_BOTTOM, bottom.id) }
            .apply { if (shoe != null) putExtra(TryOnResultActivity.EXTRA_SHOE, shoe.id) })
    }

    private fun picture(path: String): Bitmap? = try {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        assets.open(path).use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outHeight / (sample * 2) >= PICTURE_PX) sample *= 2
        assets.open(path).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample }) }
    } catch (e: Exception) {
        Log.w(TAG, "No picture for $path", e)
        null
    }

    // ------------------------------------------------------------------------------ the engine

    /** Runs [then] once the wearer has agreed to their photos going to the engine; asks if they have not yet. */
    private fun withConsent(then: () -> Unit) {
        val flag = File(photosDir, CONSENT_FILE)
        if (flag.exists()) {
            then()
            return
        }
        AlertDialog.Builder(this).setMessage(R.string.result_consent)
            .setPositiveButton(R.string.result_send) { _, _ ->
                flag.writeText("yes")
                then()
            }
            .setNegativeButton(R.string.engine_cancel, null).show()
    }

    private fun askAddress() {
        val box = EditText(this).apply {
            setText(settings.address)
            setHint(R.string.engine_hint)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        }
        AlertDialog.Builder(this).setTitle(R.string.engine_title).setView(box)
            .setPositiveButton(R.string.engine_save) { _, _ ->
                settings.address = box.text.toString()
                checkEngine()
            }
            .setNegativeButton(R.string.engine_cancel, null).show()
    }

    private fun checkEngine() {
        val address = settings.address
        if (address.isBlank()) {
            binding.engineStatus.setText(R.string.engine_not_set)
            return
        }
        binding.engineStatus.setText(R.string.engine_checking)
        network.execute {
            val problem = try {
                TryOnClient(address).health()
                null
            } catch (e: Exception) {
                e.message ?: "unknown"
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                engineUp = problem == null
                binding.engineStatus.text = if (problem == null) getString(R.string.engine_connected) else getString(R.string.engine_unreachable, problem)
                preDress()
            }
        }
    }

    /**
     * Starts the engine on the first outfit before the wearer asks for it. Only once they have agreed
     * to their photos being sent - asked here, as soon as the engine is reachable and the outfits are up.
     */
    private fun preDress() {
        if (!PRE_DRESS) return
        val first = outfits.firstOrNull() ?: return
        if (!engineUp || preDressed) return
        val firstDir = Results.dir(photosDir, first.top, first.bottom)
        TryOnCache.restorePhotos(this, photosDir, Photos.present(photosDir), first.top, first.bottom,
            { Photos.file(photosDir, it) }, { Results.file(firstDir, it) }, { Results.beforeFile(firstDir, it) })
        if (Results.complete(photosDir, firstDir)) return
        preDressed = true
        withConsent {
            val address = settings.address
            network.execute {
                try {
                    TryOnRunner(applicationContext, TryOnClient(address), photosDir).request(first.top, first.bottom)
                } catch (e: Exception) {
                    Log.w(TAG, "Could not start the first outfit early", e)
                }
            }
        }
    }
}
