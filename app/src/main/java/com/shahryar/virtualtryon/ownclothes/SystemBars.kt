package com.shahryar.virtualtryon.ownclothes

import android.view.View
import android.view.ViewGroup
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

/**
 * The app draws under the status bar and the gesture bar (Android 15 and later always do), so each screen keeps
 * its content clear of them: the bars' heights are added to the view's own padding (or, [asMargin], its margins),
 * on the sides asked for.
 */
internal fun View.clearSystemBars(top: Boolean = true, bottom: Boolean = true, asMargin: Boolean = false) {
    val start = if (asMargin) (layoutParams as? ViewGroup.MarginLayoutParams)?.let {
        intArrayOf(it.leftMargin, it.topMargin, it.rightMargin, it.bottomMargin)
    } else null
    val pad = intArrayOf(paddingLeft, paddingTop, paddingRight, paddingBottom)
    ViewCompat.setOnApplyWindowInsetsListener(this) { view, insets ->
        val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
        val t = if (top) bars.top else 0
        val b = if (bottom) bars.bottom else 0
        if (start != null) {
            (view.layoutParams as ViewGroup.MarginLayoutParams).setMargins(
                start[0] + bars.left, start[1] + t, start[2] + bars.right, start[3] + b)
            view.requestLayout()
        } else {
            view.setPadding(pad[0] + bars.left, pad[1] + t, pad[2] + bars.right, pad[3] + b)
        }
        insets
    }
    ViewCompat.requestApplyInsets(this)
}
