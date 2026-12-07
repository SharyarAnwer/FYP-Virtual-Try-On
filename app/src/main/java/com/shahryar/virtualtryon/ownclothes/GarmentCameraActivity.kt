package com.shahryar.virtualtryon.ownclothes

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.shahryar.virtualtryon.R
import com.shahryar.virtualtryon.databinding.ActivityGarmentCameraBinding
import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * "Your own clothes": the garment, laid flat and photographed from above with the back camera. A gold frame shows
 * where it should sit and a badge turns green when the phone is held flat, so the garment is not stretched.
 * The gallery button chooses a photo already on the phone instead. Hands back a file path and which face it is.
 */
class GarmentCameraActivity : AppCompatActivity(), SensorEventListener {

    companion object {
        const val EXTRA_FILE = "own_garment_file"
        const val EXTRA_FACE = "own_garment_face"
        private const val TAG = "VTO-Own"
        private const val FLAT = 0.93f           // gravity this much along the screen's axis = pointing down
    }

    private lateinit var binding: ActivityGarmentCameraBinding
    private var capture: ImageCapture? = null
    private var sensors: SensorManager? = null
    private var flat: Boolean? = null
    private var shooting = false
    private val face by lazy { intent.getStringExtra(EXTRA_FACE) ?: "front" }

    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else {
            Toast.makeText(this, R.string.own_cam_permission, Toast.LENGTH_LONG).show()
            finish()
        }
    }

    private val picker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri == null) return@registerForActivityResult
        try {
            val file = File(cacheDir, "own_garment_${face}_${OwnStore.stamp()}.jpg")
            contentResolver.openInputStream(uri)!!.use { input -> file.outputStream().use { input.copyTo(it) } }
            done(file)
        } catch (e: Exception) {
            Log.w(TAG, "Could not read the chosen picture", e)
            Toast.makeText(this, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityGarmentCameraBinding.inflate(layoutInflater)
        setContentView(binding.root)
        binding.topBar.clearSystemBars(bottom = false)
        binding.bottomBar.clearSystemBars(top = false)
        binding.levelBadge.clearSystemBars(bottom = false, asMargin = true)
        binding.frame.clearSystemBars(asMargin = true)
        binding.titleText.setText(if (face == "back") R.string.own_cam_garment_back else R.string.own_cam_garment_front)
        binding.tipsButton.setOnClickListener { tips() }
        binding.closeButton.setOnClickListener { finish() }
        binding.galleryButton.setOnClickListener {
            picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        binding.shutter.setOnClickListener { shoot() }
        sensors = getSystemService(SENSOR_SERVICE) as? SensorManager
        showLevel(false)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        sensors?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
            sensors?.registerListener(this, it, SensorManager.SENSOR_DELAY_UI)
        }
    }

    override fun onPause() {
        super.onPause()
        sensors?.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent) {
        val (x, y, z) = event.values
        val g = sqrt(x * x + y * y + z * z)
        if (g < 1f) return
        showLevel(abs(z) / g > FLAT)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun showLevel(isFlat: Boolean) {
        if (flat == isFlat) return
        flat = isFlat
        binding.levelBadge.setBackgroundResource(if (isFlat) R.drawable.bg_own_badge_ok else R.drawable.bg_own_badge_warn)
        binding.levelBadge.setText(if (isFlat) R.string.own_cam_flat else R.string.own_cam_not_flat)
        binding.levelBadge.setTextColor(ContextCompat.getColor(this, if (isFlat) R.color.own_ok else R.color.own_warn))
    }

    private fun tips() {
        MaterialAlertDialogBuilder(this, R.style.OwnDialog)
            .setTitle(R.string.own_cam_tips)
            .setMessage(R.string.own_cam_tips_text)
            .setPositiveButton(R.string.own_cam_tips_ok, null)
            .show()
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                val preview = Preview.Builder().build().also { it.surfaceProvider = binding.previewView.surfaceProvider }
                val still = ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).build()
                // Not unbindAll(): the main screen's own camera use is left bound, so it comes back when this closes.
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, still)
                capture = still
            } catch (e: Exception) {
                Log.e(TAG, "Camera could not start", e)
                Toast.makeText(this, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun shoot() {
        val still = capture ?: return
        if (shooting) return
        shooting = true
        binding.shutter.alpha = 0.5f
        val file = File(cacheDir, "own_garment_${face}_${OwnStore.stamp()}.jpg")
        still.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) = done(file)

                override fun onError(e: ImageCaptureException) {
                    Log.e(TAG, "Photo failed", e)
                    shooting = false
                    binding.shutter.alpha = 1f
                    Toast.makeText(this@GarmentCameraActivity, R.string.own_cam_failed, Toast.LENGTH_LONG).show()
                }
            })
    }

    private fun done(file: File) {
        setResult(Activity.RESULT_OK, Intent().putExtra(EXTRA_FILE, file.absolutePath).putExtra(EXTRA_FACE, face))
        finish()
    }
}
