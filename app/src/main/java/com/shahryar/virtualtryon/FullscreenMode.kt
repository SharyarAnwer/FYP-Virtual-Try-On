package com.shahryar.virtualtryon

import android.app.Activity
import android.view.View
import androidx.activity.OnBackPressedCallback
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

/**
 * Full screen for a try-on result (Photo and Video try-on): the picture or video fills the phone.
 *
 * Everything else on the screen ([others]) is hidden, each view remembered as it was, and so are the status and
 * gesture bars (a swipe from the edge shows them for a moment). Nothing about the picture or video itself changes,
 * so it works as before: drag to turn, the compare slider, tap to pause. [toggle] again, or Back, puts it all
 * back. [onChange] is told each time, for what the screen does itself (the button's icon, its own margins).
 *
 * [back] is the Back button's part: add it to the screen's back dispatcher after the screen's own callbacks, so
 * Back leaves full screen first.
 */
class FullscreenMode(
    private val activity: Activity,
    private val others: () -> List<View>,
    private val onChange: (Boolean) -> Unit,
) {
    var on = false
        private set

    private val saved = LinkedHashMap<View, Int>()

    val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = set(false)
    }

    fun toggle() = set(!on)

    fun set(value: Boolean) {
        if (value == on) return
        on = value
        back.isEnabled = value
        val bars = WindowCompat.getInsetsController(activity.window, activity.window.decorView)
        if (value) {
            saved.clear()
            for (v in others()) {
                saved[v] = v.visibility
                v.visibility = View.GONE
            }
            bars.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            bars.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            for ((v, visibility) in saved) v.visibility = visibility
            saved.clear()
            bars.show(WindowInsetsCompat.Type.systemBars())
        }
        onChange(value)
    }
}
