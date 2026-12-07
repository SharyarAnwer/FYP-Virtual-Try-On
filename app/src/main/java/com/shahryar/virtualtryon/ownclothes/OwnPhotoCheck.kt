package com.shahryar.virtualtryon.ownclothes

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.shahryar.virtualtryon.FaceTracker
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.phototryon.CaptureGuide
import com.shahryar.virtualtryon.phototryon.Photos
import java.io.File
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Checks a photo of the wearer chosen from the phone before it is sent ("Your own clothes"): somebody is in it,
 * all of them, head to feet, and it is the side asked for. The front shows a face; the back does not. The same
 * pose model and face finder as Photo try-on's uploads ([com.shahryar.virtualtryon.phototryon.UploadSorter]).
 * A photo taken with the guided camera needs no check: it only takes one that passes.
 */
object OwnPhotoCheck {

    /** Room the head may run past the top of the photo, as a share of its height. */
    private const val HEAD_SLACK = 0.02f

    /** The head is cropped this many shoulder widths round the nose, for the face finder. */
    private const val HEAD_REACH = 0.6f
    private const val FACE_SIDE = 480

    /** What is wrong with the photo, as a message to show, or null if it will do. Call off the main thread. */
    fun problem(context: Context, file: File, back: Boolean): Int? {
        val photo = Photos.loadUpright(file, 1600) ?: return R.string.own_check_no_person
        val pose = PoseLandmarker.createFromOptions(context, PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").setDelegate(Delegate.CPU).build())
            .setRunningMode(RunningMode.IMAGE).setNumPoses(1).build())
        try {
            val p = pose.detect(BitmapImageBuilder(photo).build()).landmarks().firstOrNull()
            if (p == null || p.size < CaptureGuide.POINTS) return R.string.own_check_no_person
            fun seen(i: Int) = p[i].visibility().orElse(0f) >= CaptureGuide.SEEN
            if (!seen(CaptureGuide.LEFT_SHOULDER) || !seen(CaptureGuide.RIGHT_SHOULDER) ||
                !seen(CaptureGuide.LEFT_HIP) || !seen(CaptureGuide.RIGHT_HIP)
            ) return R.string.own_check_no_person

            // Head to feet: a foot inside the photo, and the top of the head (about six tenths of the
            // shoulders-to-hips length above the shoulders; the face may not be seen from behind) not cut off.
            val shoulderY = (p[CaptureGuide.LEFT_SHOULDER].y() + p[CaptureGuide.RIGHT_SHOULDER].y()) / 2
            val hipY = (p[CaptureGuide.LEFT_HIP].y() + p[CaptureGuide.RIGHT_HIP].y()) / 2
            val headTop = shoulderY - 0.6f * (hipY - shoulderY)
            val footIn = (seen(CaptureGuide.LEFT_ANKLE) && p[CaptureGuide.LEFT_ANKLE].y() < 1f) ||
                (seen(CaptureGuide.RIGHT_ANKLE) && p[CaptureGuide.RIGHT_ANKLE].y() < 1f)
            if (!footIn || headTop < -HEAD_SLACK) return R.string.own_check_not_whole

            // Which side: a face found in the head, enlarged.
            val nose = p[CaptureGuide.NOSE]
            val shoulders = abs(p[CaptureGuide.LEFT_SHOULDER].x() - p[CaptureGuide.RIGHT_SHOULDER].x()) * photo.width
            val half = (maxOf(shoulders, 0.12f * photo.width) * HEAD_REACH).roundToInt().coerceAtLeast(24)
            val left = (nose.x() * photo.width - half).roundToInt().coerceIn(0, photo.width - 2)
            val top = (nose.y() * photo.height - half).roundToInt().coerceIn(0, photo.height - 2)
            val side = minOf(2 * half, photo.width - left, photo.height - top)
            val head = Bitmap.createScaledBitmap(Bitmap.createBitmap(photo, left, top, side, side), FACE_SIDE, FACE_SIDE, true)
            val faces = FaceTracker.create(context)
            val faceSeen = try {
                faces.detect(head, 1L) != null || faces.detect(head, 2L) != null
            } finally {
                faces.close()
            }
            if (back && faceSeen) return R.string.own_check_not_back
            if (!back && !faceSeen) return R.string.own_check_not_front
            return null
        } finally {
            runCatching { pose.close() }
        }
    }
}
