package com.example.assetcapturerig

import android.content.Context
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.media.Image
import android.media.ToneGenerator
import android.opengl.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import android.view.Gravity
import android.view.MotionEvent
import android.view.PixelCopy
import android.view.ScaleGestureDetector
import android.view.SurfaceView
import android.view.View
import android.view.ViewConfiguration
import android.widget.*
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.google.ar.core.Anchor
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import io.github.sceneview.ar.ARSceneView
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlin.math.*

class MainActivity : AppCompatActivity() {

    private val modalEndpoint = "https://emmanuelnwalema--mobile-6dof-capture-ui.modal.run/upload_plate"
    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(20, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .build()

    private lateinit var rootLayout: FrameLayout
    private lateinit var sceneView: ARSceneView
    private lateinit var overlayView: OrbitalPointerOverlayView
    private lateinit var snapFlash: View

    private lateinit var targetBadge: TextView
    private lateinit var chkListLeft: TextView
    private lateinit var chkListRight: TextView
    private lateinit var valDist: TextView
    private lateinit var valAlign: TextView
    private lateinit var valScale: TextView
    private lateinit var torchToggleBtn: TextView
    private lateinit var cardinalSnapBtn: TextView
    private lateinit var resetLineBtn: TextView

    private lateinit var distIndicator: TextView
    private lateinit var normalIndicator: TextView
    private lateinit var centerIndicator: TextView

    private lateinit var scaleBar: LinearLayout
    private lateinit var scaleReadout: TextView
    private lateinit var btnScaleDown: Button
    private lateinit var btnScaleUp: Button
    private lateinit var forceSnapBtn: Button
    private lateinit var batchUploadBtn: Button
    private lateinit var actionButton: Button

    private lateinit var previewScrollView: HorizontalScrollView
    private lateinit var previewContainer: LinearLayout

    private lateinit var fullPreviewLayout: FrameLayout
    private lateinit var fullImageView: ImageView
    private lateinit var fullPreviewLabel: TextView
    private lateinit var closePreviewBtn: Button

    private val debugLog = StringBuilder("App Initialized (Cardinal N/E/S/W Snap + Drift-Fixed Baseline + 5-Shot Rig)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    // =========================================================
    // MAGNETIC CARDINAL SNAP SENSOR (TYPE_ROTATION_VECTOR)
    // =========================================================
    private lateinit var sensorManager: SensorManager
    private var rotationVectorSensor: Sensor? = null
    private val sensorRotMatrix = FloatArray(9)
    private var hasCompassHeading = false
    private var smoothCompassSin = 0f
    private var smoothCompassCos = 1f
    @Volatile private var currentCompassHeadingRad = 0f
    @Volatile private var compassAccuracy = SensorManager.SENSOR_STATUS_UNRELIABLE

    private var isCardinalSnapEnabled = true
    private var lockedCardinalTag = "FREE"
    private var lockedBaselineLineLabel = "FRONT LINE"

    private val compassListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR) return
            SensorManager.getRotationMatrixFromVector(sensorRotMatrix, event.values)

            // Rear camera forward (-Z in device coords) in World ENU = (-R[2], -R[5], -R[8])
            val fwdEast = -sensorRotMatrix[2]
            val fwdNorth = -sensorRotMatrix[5]
            val rawHeading = if (hypot(fwdEast, fwdNorth) >= 0.18f) {
                atan2(fwdEast, fwdNorth)
            } else {
                // Phone nearly flat: fall back to device top edge (+Y) in World ENU = (R[1], R[4])
                atan2(sensorRotMatrix[1], sensorRotMatrix[4])
            }

            val s = sin(rawHeading)
            val c = cos(rawHeading)
            if (!hasCompassHeading) {
                smoothCompassSin = s
                smoothCompassCos = c
                hasCompassHeading = true
            } else {
                smoothCompassSin += 0.25f * (s - smoothCompassSin)
                smoothCompassCos += 0.25f * (c - smoothCompassCos)
            }
            currentCompassHeadingRad = atan2(smoothCompassSin, smoothCompassCos)
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
            compassAccuracy = accuracy
        }
    }

    private var currentStepIdx = 0
    private var isBaselinePlaced = false
    private var isPointerPlaced = false
    private var isCapturing = false
    private var isBatchUploading = false
    private var isTorchEnabled = false
    private var lastFrame: Frame? = null
    private var baselineAnchor: Anchor? = null
    private var centerAnchor: Anchor? = null
    private var trackedTablePlane: Plane? = null
    private var lockedTablePlane: Plane? = null
    private var baselineAzimuth = 0f
    private var initialAzimuth = 0f

    // Plane-height settlement gate (prevents frame-1 height parallax drift)
    private var settleCandidatePlane: Plane? = null
    private var settleStableFrames = 0
    private var settleFirstSeenMs = 0L
    private var lastCandidateY = 0f

    // 3-Second Anti-Blur Countdown State
    private val captureHoldDurationMs = 3000L
    private var alignStartTime: Long? = null
    private var lastCountdownBeepSec: Int = 0
    private var lastHudCountdownSec: Int = 0
    private var cooldownUntil: Long = 0L
    private var lastHudUpdateMs: Long = 0L

    // Reusable per-frame camera matrices (frameProjMatrix[0] = fx, frameProjMatrix[5] = fy)
    private val frameViewMatrix = FloatArray(16)
    private val frameProjMatrix = FloatArray(16)
    private val frameVpMatrix = FloatArray(16)
    private val frameInvVpMatrix = FloatArray(16)

    // =========================================================
    // ASSET-DRIVEN ARM LENGTH & LENS-FOV CAPTURE ENVELOPE
    // =========================================================
    private var assetRadius = 0.035f
    private var armRadius = 0.060f
    private var hasManualArmOverride = false
    private val heightPresets = floatArrayOf(0.015f, 0.03f, 0.05f, 0.08f, 0.12f, 0.18f, 0.28f, 0.40f)
    private var targetCenterY = 0.03f
    private var measuredAssetFullHeight = 0.06f

    private val capturedThumbnails = mutableMapOf<Int, Bitmap>()
    private val previewCardViews = mutableListOf<ImageView>()

    data class SequenceStep(
        val id: String,
        val label: String,
        val hint: String,
        val targetTilt: Int,
        val targetOrbit: Int
    )

    private data class AssetBoundsProbe(
        val radiusM: Float,
        val fullHeightM: Float,
        val detected: Boolean
    )

    private data class SnappedOrientation(
        val azimuthRad: Float,
        val hudTag: String,
        val lineLabel: String
    )

    // Streamlined 5-shot cardinal capture set aligned to the tabletop baseline
    private val sequence = listOf(
        SequenceStep("front", "1. FRONT (0° LEVEL)", "SQUARE TO FRONT BASELINE", 0, 0),
        SequenceStep("right", "2. RIGHT PROFILE (0° LEVEL)", "SQUARE TO RIGHT BASELINE", 0, 90),
        SequenceStep("back", "3. BACK VIEW (0° LEVEL)", "SQUARE TO BACK BASELINE", 0, 180),
        SequenceStep("left", "4. LEFT PROFILE (0° LEVEL)", "SQUARE TO LEFT BASELINE", 0, 270),
        SequenceStep("top", "5. TOP OVERHEAD (90° DOWN)", "HOLD DIRECTLY OVERHEAD", 90, 0)
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        rotationVectorSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if (rotationVectorSensor == null) {
            isCardinalSnapEnabled = false
            logDebug("⚠️ TYPE_ROTATION_VECTOR unavailable — defaulting to FREE baseline")
        }

        rootLayout = findViewById(R.id.rootLayout)
        sceneView = findViewById(R.id.arSceneView)
        snapFlash = findViewById(R.id.snapFlash)

        targetBadge = findViewById(R.id.targetBadge)
        chkListLeft = findViewById(R.id.chkListLeft)
        chkListRight = findViewById(R.id.chkListRight)
        valDist = findViewById(R.id.valDist)
        valAlign = findViewById(R.id.valAlign)
        valScale = findViewById(R.id.valScale)

        distIndicator = findViewById(R.id.distIndicator)
        normalIndicator = findViewById(R.id.normalIndicator)
        centerIndicator = findViewById(R.id.centerIndicator)

        scaleBar = findViewById(R.id.scaleBar)
        scaleReadout = findViewById(R.id.scaleReadout)
        btnScaleDown = findViewById(R.id.btnScaleDown)
        btnScaleUp = findViewById(R.id.btnScaleUp)
        forceSnapBtn = findViewById(R.id.forceSnapBtn)
        batchUploadBtn = findViewById(R.id.batchUploadBtn)
        actionButton = findViewById(R.id.actionButton)

        previewScrollView = findViewById(R.id.previewScrollView)
        previewContainer = findViewById(R.id.previewContainer)

        fullPreviewLayout = findViewById(R.id.fullPreviewLayout)
        fullImageView = findViewById(R.id.fullImageView)
        fullPreviewLabel = findViewById(R.id.fullPreviewLabel)
        closePreviewBtn = findViewById(R.id.closePreviewBtn)

        actionButton.text = "SCANNING TABLE..."

        setupTelemetryButtons()

        // Lift status banner above the center aiming zone
        (distIndicator.parent as? View)?.let { hudBanner ->
            hudBanner.post {
                val liftPx = -resources.displayMetrics.heightPixels * 0.22f
                hudBanner.translationY = liftPx
                hudBanner.alpha = 0.88f
            }
        }

        try {
            toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
        } catch (e: Exception) {}

        overlayView = OrbitalPointerOverlayView(this)
        rootLayout.addView(overlayView, 1)

        buildThumbnailStrip()

        // 60 FPS ARCore SLAM + horizontal planes + passive depth (sampled once on Drop) + Torch
        sceneView.sessionConfiguration = { session, config ->
            config.focusMode = Config.FocusMode.AUTO
            config.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            config.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            if (session.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) {
                config.depthMode = Config.DepthMode.AUTOMATIC
            }
            config.flashMode = if (isTorchEnabled && isFlashAvailable(session)) {
                Config.FlashMode.TORCH
            } else {
                Config.FlashMode.OFF
            }
        }

        sceneView.planeRenderer.isEnabled = false
        sceneView.planeRenderer.isVisible = false

        sceneView.onSessionUpdated = { _, frame ->
            lastFrame = frame
            onTrackingFrame(frame)
        }

        actionButton.setOnClickListener {
            if (!isPointerPlaced) placeCenterPointer()
        }

        forceSnapBtn.setOnClickListener {
            if (!isCapturing && currentStepIdx < sequence.size) {
                triggerLocalCapture()
            }
        }

        batchUploadBtn.setOnClickListener {
            if (!isBatchUploading && capturedThumbnails.isNotEmpty()) {
                startBatchUpload()
            }
        }

        closePreviewBtn.setOnClickListener {
            fullPreviewLayout.visibility = View.GONE
        }

        btnScaleUp.setOnClickListener { adjustArmRadius(1.14f) }
        btnScaleDown.setOnClickListener { adjustArmRadius(0.88f) }

        // Tap readout to step through fine height presets (auto-updates FOV capture distance & arms)
        scaleReadout.setOnClickListener {
            val nextIdx = heightPresets.indexOfFirst { it > targetCenterY + 0.004f }
            targetCenterY = heightPresets[if (nextIdx >= 0) nextIdx else 0]
            applyUpdatedOrbHeight()
            Toast.makeText(
                this,
                "Center Orb Height: ${formatCm(targetCenterY)} (Min Dist: ${formatCm(computeCaptureDistanceBoundsM(currentStepIdx)[0])})",
                Toast.LENGTH_SHORT
            ).show()
        }

        // Long-press readout to re-drop the baseline & center pointer
        scaleReadout.setOnLongClickListener {
            if (capturedThumbnails.isEmpty()) {
                resetPointerPlacement()
            } else {
                AlertDialog.Builder(this)
                    .setTitle("Re-Drop Baseline & Pointer?")
                    .setMessage("Returns to baseline aiming mode (your captured plates stay saved).")
                    .setPositiveButton("Re-Drop") { _, _ -> resetPointerPlacement() }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
            true
        }

        valScale.setOnClickListener { showDebugDialog() }
        targetBadge.setOnClickListener { showDebugDialog() }

        updateChecklistUI()
        updateScaleLabels()
    }

    override fun onResume() {
        super.onResume()
        rotationVectorSensor?.let { sensor ->
            sensorManager.registerListener(compassListener, sensor, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(compassListener)
        if (isTorchEnabled) {
            setTorchEnabled(false, showToast = false)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            sensorManager.unregisterListener(compassListener)
            if (isTorchEnabled) {
                setTorchEnabled(false, showToast = false)
            }
            baselineAnchor?.detach()
            baselineAnchor = null
            centerAnchor?.detach()
            centerAnchor = null
        } catch (e: Exception) {}
    }

    // =========================================================================
    // TELEMETRY CONTROLS: ARCORE TORCH, CARDINAL/FREE TOGGLE & RE-SET LINE
    // =========================================================================
    private fun setupTelemetryButtons() {
        val density = resources.displayMetrics.density
        val padH = (9 * density).roundToInt()
        val padV = (5 * density).roundToInt()
        val gapPx = (5 * density).roundToInt()

        torchToggleBtn = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                setTorchEnabled(!isTorchEnabled, showToast = true)
            }
        }

        cardinalSnapBtn = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                toggleCardinalSnapMode()
            }
        }

        resetLineBtn = TextView(this).apply {
            text = "↺ RE-SET LINE"
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Color.parseColor("#58A6FF"))
            setPadding(padH, padV, padH, padV)
            background = GradientDrawable().apply {
                cornerRadius = 8f * density
                setColor(Color.parseColor("#112233"))
                setStroke((1.2f * density).roundToInt(), Color.parseColor("#58A6FF"))
            }
            visibility = View.GONE
            isClickable = true
            isFocusable = true
            setOnClickListener {
                reDropBaselineNow()
            }
        }

        val telemetryBox = valScale.parent as? LinearLayout
        if (telemetryBox != null) {
            fun boxParams(topMarginPx: Int) = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = topMarginPx
            }
            telemetryBox.addView(torchToggleBtn, boxParams((7 * density).roundToInt()))
            telemetryBox.addView(cardinalSnapBtn, boxParams(gapPx))
            telemetryBox.addView(resetLineBtn, boxParams(gapPx))
        } else {
            fun floatParams(topDp: Int) = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            ).apply {
                topMargin = (topDp * density).roundToInt()
                rightMargin = (12 * density).roundToInt()
            }
            rootLayout.addView(torchToggleBtn, floatParams(118))
            rootLayout.addView(cardinalSnapBtn, floatParams(150))
            rootLayout.addView(resetLineBtn, floatParams(182))
        }

        updateTorchButtonUI()
        updateCardinalSnapButtonUI()
    }

    private fun toggleCardinalSnapMode() {
        if (isPointerPlaced) return
        if (!isCardinalSnapEnabled && rotationVectorSensor == null) {
            Toast.makeText(this, "Compass sensor unavailable on this device", Toast.LENGTH_SHORT).show()
            return
        }

        isCardinalSnapEnabled = !isCardinalSnapEnabled
        updateCardinalSnapButtonUI()

        // Immediately re-orient the active Phase 1 baseline so the switch is visible live
        val frame = lastFrame
        if (isBaselinePlaced && frame != null) {
            val snapped = computeBaselineOrientation(frame.camera.pose)
            baselineAzimuth = snapped.azimuthRad
            initialAzimuth = snapped.azimuthRad
            lockedCardinalTag = snapped.hudTag
            lockedBaselineLineLabel = snapped.lineLabel
            requestOverlayRedraw()
            logDebug("✓ Mode Switched -> ${snapped.hudTag} | Azimuth: ${Math.toDegrees(baselineAzimuth.toDouble()).roundToInt()}°")
            Toast.makeText(
                this,
                if (isCardinalSnapEnabled) "Snapped to Cardinal ${snapped.hudTag}" else "Free facing baseline enabled",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun updateCardinalSnapButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isCardinalSnapEnabled) {
                setColor(Color.parseColor("#0F2A1A"))
                setStroke((1.3f * density).roundToInt(), Color.parseColor("#3FB950"))
            } else {
                setColor(Color.parseColor("#161B22"))
                setStroke((1f * density).roundToInt(), Color.parseColor("#30363D"))
            }
        }
        cardinalSnapBtn.background = bg
        if (isCardinalSnapEnabled) {
            cardinalSnapBtn.text = "🧭 SNAP: N/E/S/W"
            cardinalSnapBtn.setTextColor(Color.parseColor("#3FB950"))
        } else {
            cardinalSnapBtn.text = "SNAP: FREE"
            cardinalSnapBtn.setTextColor(Color.parseColor("#8B949E"))
        }
    }

    private fun isFlashAvailable(session: Session): Boolean {
        return runCatching {
            val cameraManager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val cameraId = session.cameraConfig.cameraId
            val characteristics = cameraManager.getCameraCharacteristics(cameraId)
            characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        }.getOrDefault(false)
    }

    private fun setTorchEnabled(enable: Boolean, showToast: Boolean) {
        val session = sceneView.session
        if (session == null) {
            isTorchEnabled = false
            updateTorchButtonUI()
            if (showToast) {
                Toast.makeText(this, "AR camera initializing — try again in a moment", Toast.LENGTH_SHORT).show()
            }
            return
        }

        if (enable && !isFlashAvailable(session)) {
            isTorchEnabled = false
            updateTorchButtonUI()
            logDebug("⚠️ Flashlight unavailable for active AR camera config")
            if (showToast) {
                Toast.makeText(this, "Flashlight not supported on this camera", Toast.LENGTH_SHORT).show()
            }
            return
        }

        try {
            val config = session.config
            config.flashMode = if (enable) Config.FlashMode.TORCH else Config.FlashMode.OFF
            session.configure(config)
            isTorchEnabled = enable
            updateTorchButtonUI()
            logDebug("✓ ARCore Torch ${if (enable) "ON" else "OFF"}")
        } catch (e: Exception) {
            isTorchEnabled = false
            updateTorchButtonUI()
            logDebug("❌ Torch Toggle Failed: ${e.javaClass.simpleName}: ${e.message}")
            if (showToast) {
                Toast.makeText(this, "Unable to toggle flashlight right now", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun updateTorchButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isTorchEnabled) {
                setColor(Color.parseColor("#3B2E0D"))
                setStroke((1.5f * density).roundToInt(), Color.parseColor("#E3B341"))
            } else {
                setColor(Color.parseColor("#161B22"))
                setStroke((1f * density).roundToInt(), Color.parseColor("#30363D"))
            }
        }
        torchToggleBtn.background = bg
        if (isTorchEnabled) {
            torchToggleBtn.text = "⚡ FLASH: ON"
            torchToggleBtn.setTextColor(Color.parseColor("#F2CC60"))
        } else {
            torchToggleBtn.text = "FLASH: OFF"
            torchToggleBtn.setTextColor(Color.parseColor("#8B949E"))
        }
    }

    private fun normalizeAngleRad(rad: Float): Float {
        var a = rad
        val twoPi = (2.0 * Math.PI).toFloat()
        val pi = Math.PI.toFloat()
        while (a > pi) a -= twoPi
        while (a < -pi) a += twoPi
        return a
    }

    private fun getCameraArFacingAzimuth(camPose: Pose): Float {
        // Baseline +Z points back toward the camera (opposite of look vector -zAxis -> +zAxis)
        val backX = camPose.zAxis[0]
        val backZ = camPose.zAxis[2]
        return if (hypot(backX, backZ) >= 0.18f) {
            atan2(backX, backZ)
        } else {
            // Nearly flat fallback: opposite of phone top edge (+yAxis) -> -yAxis
            atan2(-camPose.yAxis[0], -camPose.yAxis[2])
        }
    }

    /**
     * Converts the live Magnetic North compass heading into an ARCore world-space azimuth
     * snapped to the nearest 90° cardinal axis (0° N, 90° E, 180° S, 270° W).
     */
    private fun computeBaselineOrientation(camPose: Pose): SnappedOrientation {
        val freeAz = getCameraArFacingAzimuth(camPose)
        if (!isCardinalSnapEnabled || !hasCompassHeading) {
            return SnappedOrientation(
                azimuthRad = freeAz,
                hudTag = "FREE",
                lineLabel = "FRONT LINE"
            )
        }

        val headingDeg = ((Math.toDegrees(currentCompassHeadingRad.toDouble()) % 360.0) + 360.0) % 360.0
        val quadrant = ((headingDeg + 45.0) / 90.0).toInt() % 4
        val snappedRad = Math.toRadians(quadrant * 90.0).toFloat()

        // Compass heading increases clockwise; ARCore atan2(backX, backZ) increases CCW
        val headingDeltaRad = normalizeAngleRad(snappedRad - currentCompassHeadingRad)
        val snappedAz = normalizeAngleRad(freeAz - headingDeltaRad)

        return when (quadrant) {
            0 -> SnappedOrientation(snappedAz, "N (E–W)", "FRONT · E–W LINE")
            1 -> SnappedOrientation(snappedAz, "E (N–S)", "FRONT · N–S LINE")
            2 -> SnappedOrientation(snappedAz, "S (E–W)", "FRONT · E–W LINE")
            else -> SnappedOrientation(snappedAz, "W (N–S)", "FRONT · N–S LINE")
        }
    }

    private fun formatCm(meters: Float): String {
        val cm = meters * 100f
        return if (cm < 10f) String.format(Locale.US, "%.1fcm", cm) else "${cm.roundToInt()}cm"
    }

    private fun requestOverlayRedraw() {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            overlayView.invalidate()
        } else {
            overlayView.postInvalidate()
        }
    }

    private fun setTextIfChanged(tv: TextView, text: String, colorInt: Int? = null) {
        if (tv.text.toString() != text) {
            tv.text = text
        }
        if (colorInt != null && tv.currentTextColor != colorInt) {
            tv.setTextColor(colorInt)
        }
    }

    private fun logDebug(msg: String) {
        Log.d("RigDebug", msg)
        debugLog.append("[${System.currentTimeMillis() % 100000}] $msg\n")
    }

    private fun showDebugDialog() {
        runOnUiThread {
            val tv = TextView(this).apply {
                text = debugLog.toString()
                textSize = 12f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor("#0D1117"))
                setPadding(32, 32, 32, 32)
                setTextIsSelectable(true)
            }
            val sv = ScrollView(this).apply { addView(tv) }
            AlertDialog.Builder(this)
                .setTitle("Cardinal Baseline Capture Diagnostics")
                .setView(sv)
                .setPositiveButton("OK", null)
                .setNeutralButton("Clear") { _, _ -> debugLog.clear() }
                .show()
        }
    }

    private fun buildThumbnailStrip() {
        previewContainer.removeAllViews()
        previewCardViews.clear()

        val dpWidth = (64 * resources.displayMetrics.density).toInt()
        val dpHeight = (64 * resources.displayMetrics.density).toInt()
        val dpMargin = (4 * resources.displayMetrics.density).toInt()

        for (i in sequence.indices) {
            val frame = FrameLayout(this)
            val params = LinearLayout.LayoutParams(dpWidth, dpHeight).apply {
                setMargins(dpMargin, 0, dpMargin, 0)
            }
            frame.layoutParams = params
            frame.setBackgroundColor(Color.parseColor("#21262D"))

            val iv = ImageView(this).apply {
                layoutParams = FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)
                scaleType = ImageView.ScaleType.CENTER_CROP
            }

            val badge = TextView(this).apply {
                layoutParams = FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT).apply {
                    gravity = Gravity.BOTTOM
                }
                text = "${i + 1}"
                textSize = 9f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor("#B30D1117"))
                gravity = Gravity.CENTER
            }

            frame.addView(iv)
            frame.addView(badge)
            frame.setOnClickListener { showFullPreview(i) }

            previewContainer.addView(frame)
            previewCardViews.add(iv)
        }
    }

    private fun showFullPreview(idx: Int) {
        val file = File(cacheDir, "plate_${sequence[idx].id}.jpg")
        if (file.exists()) {
            val bmp = BitmapFactory.decodeFile(file.absolutePath)
            fullImageView.setImageBitmap(bmp)
            fullPreviewLabel.text = "${sequence[idx].label} (LOCAL FILE SAVED)"
            fullPreviewLayout.visibility = View.VISIBLE
        } else {
            Toast.makeText(this, "Facet ${idx + 1} not captured yet", Toast.LENGTH_SHORT).show()
        }
    }

    private fun computeDynamicArmRadius(): Float {
        return max(assetRadius + 0.025f, targetCenterY * 0.45f).coerceIn(0.042f, 0.45f)
    }

    private fun applyUpdatedOrbHeight() {
        measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.02f, 1.10f)
        if (!hasManualArmOverride) {
            armRadius = computeDynamicArmRadius()
        }
        alignStartTime = null
        lastCountdownBeepSec = 0
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun adjustArmRadius(factor: Float) {
        hasManualArmOverride = true
        armRadius = (armRadius * factor).coerceIn(0.040f, 0.48f)
        assetRadius = (armRadius - 0.025f).coerceAtLeast(0.015f)
        alignStartTime = null
        lastCountdownBeepSec = 0
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun updateScaleLabels() {
        scaleReadout.text = "ARM: ${formatCm(armRadius)} | H: ${formatCm(targetCenterY)}"
        valScale.text = "ARM: ${formatCm(armRadius)}"
    }

    private fun updateChecklistUI() {
        val sbL = StringBuilder()
        val sbR = StringBuilder()
        for (i in sequence.indices) {
            val icon = if (capturedThumbnails.containsKey(i)) "🟩" else if (i == currentStepIdx) "▶" else "⬜"
            val line = "$icon ${sequence[i].label.substring(3)}\n"
            if (i < 3) sbL.append(line) else sbR.append(line)
        }
        chkListLeft.text = sbL.toString().trimEnd()
        chkListRight.text = sbR.toString().trimEnd()

        val total = sequence.size
        val capturedCount = capturedThumbnails.size
        batchUploadBtn.text = if (capturedCount == total) {
            "UPLOAD ALL $total PLATES TO MODAL"
        } else {
            "UPLOAD PLATES TO MODAL ($capturedCount/$total)"
        }
        batchUploadBtn.visibility = if (capturedCount > 0) View.VISIBLE else View.GONE
    }

    // =========================================================================
    // EXACT LENS-FOV DUAL-AXIS (WIDTH + HEIGHT) CAPTURE DISTANCE SOLVER
    // =========================================================================
    private fun computeCaptureDistanceBoundsM(stepIdx: Int): FloatArray {
        val safeStep = stepIdx.coerceIn(0, sequence.lastIndex)
        val tiltRad = Math.toRadians(abs(sequence[safeStep].targetTilt).toDouble()).toFloat()
        val cosT = cos(tiltRad)
        val sinT = sin(tiltRad)

        val fx = abs(frameProjMatrix[0]).let { if (it > 0.5f) it.coerceIn(0.8f, 4.0f) else 2.0f }
        val fy = abs(frameProjMatrix[5]).let { if (it > 0.5f) it.coerceIn(0.8f, 4.0f) else 1.45f }

        val halfH = (measuredAssetFullHeight * 0.50f).coerceAtLeast(0.01f)
        val rAsset = assetRadius.coerceAtLeast(0.015f)
        val activeArmR = getWaypointArmRadius(safeStep)

        val projHalfVert = halfH * cosT + rAsset * sinT
        val frontOffset = rAsset * cosT + halfH * sinT

        val minDistHoriz = (rAsset * fx) / 0.78f + frontOffset
        val minDistVert = (projHalfVert * fy) / 0.65f + frontOffset
        val minDistArm = activeArmR + 0.055f

        val minOptDistM = max(max(0.09f, minDistArm), max(minDistHoriz, minDistVert)).coerceAtMost(1.80f)
        val idealDistM = (minOptDistM * 1.18f).coerceAtMost(2.05f)
        val maxOptDistM = max(minOptDistM + 0.18f, minOptDistM * 1.55f).coerceAtMost(2.40f)

        return floatArrayOf(minOptDistM, idealDistM, maxOptDistM)
    }

    // =========================================================================
    // ANTI-CAKE-TOP DUAL-RING TABLE-PLANE GROUNDING + ONE-SHOT 3D BOUNDS PROBE
    // =========================================================================
    private fun followSubsumedPlane(plane: Plane): Plane {
        var p = plane
        while (p.subsumedBy != null) {
            p = p.subsumedBy!!
        }
        return p
    }

    private fun getActiveRootPlane(sourcePlane: Plane? = trackedTablePlane): Plane? {
        val p = sourcePlane ?: return null
        val root = followSubsumedPlane(p)
        if (root.trackingState == TrackingState.TRACKING) {
            if (sourcePlane == trackedTablePlane) trackedTablePlane = root
            if (sourcePlane == lockedTablePlane) lockedTablePlane = root
            return root
        }
        return null
    }

    private fun hitUpwardPlane(frame: Frame, x: Float, y: Float): Pair<Plane, Pose>? {
        val hits = frame.hitTest(x, y)
        val pHit = hits.firstOrNull { hit ->
            val t = hit.trackable
            t is Plane &&
                t.trackingState == TrackingState.TRACKING &&
                t.type == Plane.Type.HORIZONTAL_UPWARD_FACING
        } ?: return null
        return Pair(followSubsumedPlane(pHit.trackable as Plane), pHit.hitPose)
    }

    private fun resolveStrictTableSurface(frame: Frame): Pair<Plane?, Pose?> {
        val sW = sceneView.width.toFloat()
        val sH = sceneView.height.toFloat()
        if (sW <= 0f || sH <= 0f) return Pair(null, null)

        val cx = sW * 0.5f
        val cy = sH * 0.5f
        val activeRoot = getActiveRootPlane()
        val centerHit = hitUpwardPlane(frame, cx, cy)

        if (centerHit != null) {
            val (centerPlane, centerPose) = centerHit
            val centerY = centerPlane.centerPose.ty()
            val higherThanActive = activeRoot != null && centerPlane != activeRoot &&
                centerY > activeRoot.centerPose.ty() + 0.03f

            var lowerFloorDetected = false
            if (!higherThanActive) {
                var lowerVotes = 0
                val lowY = (sH * 0.85f).coerceIn(8f, sH - 9f)
                for (frac in floatArrayOf(0.22f, 0.42f, 0.58f, 0.78f)) {
                    val lh = hitUpwardPlane(frame, sW * frac, lowY)
                    if (lh != null && lh.first.centerPose.ty() < centerY - 0.04f) {
                        lowerVotes++
                    }
                }
                if (lowerVotes >= 2) lowerFloorDetected = true
            }

            if (!higherThanActive && !lowerFloorDetected) {
                trackedTablePlane = centerPlane
                val pose = Pose(
                    floatArrayOf(centerPose.tx(), centerY, centerPose.tz()),
                    floatArrayOf(0f, 0f, 0f, 1f)
                )
                return Pair(centerPlane, pose)
            }
        }

        val minDim = min(sW, sH)
        val planeVotes = mutableMapOf<Plane, Int>()
        var fallbackPose: Pose? = null

        fun voteRay(px: Float, py: Float) {
            val hit = hitUpwardPlane(frame, px.coerceIn(8f, sW - 9f), py.coerceIn(8f, sH - 9f)) ?: return
            planeVotes[hit.first] = (planeVotes[hit.first] ?: 0) + 1
            if (fallbackPose == null) fallbackPose = hit.second
        }

        for (ringFactor in floatArrayOf(0.28f, 0.44f)) {
            val ringR = minDim * ringFactor
            for (i in 0 until 8) {
                val ang = (2.0 * Math.PI * i / 8.0).toFloat()
                voteRay(cx + ringR * cos(ang), cy + ringR * sin(ang))
            }
        }

        val lowerY = sH * 0.84f
        for (frac in floatArrayOf(0.18f, 0.39f, 0.61f, 0.82f)) {
            voteRay(sW * frac, lowerY)
        }

        val winningPlane = if (planeVotes.isNotEmpty()) {
            val minPlaneY = planeVotes.keys.minOf { it.centerPose.ty() }
            planeVotes.entries
                .filter { it.key.centerPose.ty() <= minPlaneY + 0.04f }
                .maxByOrNull { it.value }?.key
                ?: planeVotes.maxByOrNull { it.value }?.key
        } else {
            activeRoot
        }

        if (winningPlane != null) {
            trackedTablePlane = winningPlane
            val tableY = winningPlane.centerPose.ty()
            if (Matrix.invertM(frameInvVpMatrix, 0, frameVpMatrix, 0)) {
                val centerOnTable = intersectScreenRayWithHorizontalPlane(cx, cy, sW, sH, frameInvVpMatrix, tableY)
                if (centerOnTable != null) {
                    return Pair(winningPlane, Pose(centerOnTable, floatArrayOf(0f, 0f, 0f, 1f)))
                }
            }
            val ref = fallbackPose ?: winningPlane.centerPose
            return Pair(winningPlane, Pose(floatArrayOf(ref.tx(), tableY, ref.tz()), floatArrayOf(0f, 0f, 0f, 1f)))
        }

        return Pair(null, null)
    }

    private fun extractCentralClusterBounds(samples: List<Pair<Float, Float>>): AssetBoundsProbe? {
        if (samples.size < 6) return null
        val sortedByR = samples.sortedBy { it.first }

        if (sortedByR.first().first > 0.14f) return null

        val cluster = mutableListOf<Pair<Float, Float>>()
        cluster.add(sortedByR[0])
        val radialGapCutoffM = 0.045f

        for (i in 1 until sortedByR.size) {
            val prevR = sortedByR[i - 1].first
            val currR = sortedByR[i].first
            if (cluster.size >= 6 && (currR - prevR) > radialGapCutoffM) {
                break
            }
            cluster.add(sortedByR[i])
        }

        if (cluster.size < 6) return null

        val radii = cluster.map { it.first }.sorted()
        val heights = cluster.map { it.second }.sorted()

        val p90Radius = radii[(radii.size * 0.90f).toInt().coerceAtMost(radii.lastIndex)]
        val p90Height = heights[(heights.size * 0.90f).toInt().coerceAtMost(heights.lastIndex)]

        return AssetBoundsProbe(
            radiusM = p90Radius.coerceIn(0.020f, 0.42f),
            fullHeightM = p90Height.coerceIn(0.018f, 0.85f),
            detected = true
        )
    }

    private fun measureAssetBoundsAtAnchor(
        frame: Frame,
        invVpMatrix: FloatArray,
        tableY: Float,
        anchorX: Float,
        anchorZ: Float
    ): AssetBoundsProbe {
        val fallback = AssetBoundsProbe(radiusM = 0.035f, fullHeightM = 0.06f, detected = false)
        val sW = sceneView.width.toFloat()
        val sH = sceneView.height.toFloat()
        if (sW <= 0f || sH <= 0f) return fallback

        val cx = sW * 0.5f
        val cy = sH * 0.5f
        val minDim = min(sW, sH)
        val maxSearchRadiusM = 0.48f

        var depthImg: Image? = null
        try {
            depthImg = frame.acquireDepthImage16Bits()
            val dW = depthImg.width
            val dH = depthImg.height
            val plane = depthImg.planes[0]
            val buf = plane.buffer
            val rowStride = plane.rowStride
            val pixStride = plane.pixelStride

            val cols = 11
            val rows = 11
            val viewPts = FloatArray(cols * rows * 2)
            val texPts = FloatArray(cols * rows * 2)
            var idx = 0
            for (r in 0 until rows) {
                val tY = r / (rows - 1f)
                val sy = (cy + (0.14f - 0.50f * tY) * minDim).coerceIn(8f, sH - 9f)
                for (c in 0 until cols) {
                    val tX = (c / (cols - 1f)) * 2f - 1f
                    val sx = (cx + tX * 0.34f * minDim).coerceIn(8f, sW - 9f)
                    viewPts[idx++] = sx
                    viewPts[idx++] = sy
                }
            }

            frame.transformCoordinates2d(
                Coordinates2d.VIEW, viewPts,
                Coordinates2d.TEXTURE_NORMALIZED, texPts
            )

            val camPose = frame.camera.pose
            val camFwdX = -camPose.zAxis[0]
            val camFwdY = -camPose.zAxis[1]
            val camFwdZ = -camPose.zAxis[2]

            val samples = mutableListOf<Pair<Float, Float>>()
            for (i in 0 until (cols * rows)) {
                val dx = (texPts[i * 2] * dW).toInt().coerceIn(0, dW - 1)
                val dy = (texPts[i * 2 + 1] * dH).toInt().coerceIn(0, dH - 1)
                val off = dy * rowStride + dx * pixStride
                val lo = buf.get(off).toInt() and 0xFF
                val hi = buf.get(off + 1).toInt() and 0xFF
                val depthMm = lo or (hi shl 8)
                if (depthMm !in 80..2400) continue

                val sx = viewPts[i * 2]
                val sy = viewPts[i * 2 + 1]
                val ray = unprojectScreenRay(sx, sy, sW, sH, invVpMatrix) ?: continue
                val cosTheta = ray[3] * camFwdX + ray[4] * camFwdY + ray[5] * camFwdZ
                if (cosTheta <= 0.25f) continue

                val rayDist = (depthMm * 0.001f) / cosTheta
                val wx = ray[0] + rayDist * ray[3]
                val wy = ray[1] + rayDist * ray[4]
                val wz = ray[2] + rayDist * ray[5]

                val radialDist = sqrt((wx - anchorX).pow(2) + (wz - anchorZ).pow(2))
                val hAbove = wy - tableY
                if (radialDist <= maxSearchRadiusM && hAbove in 0.012f..0.85f) {
                    samples.add(Pair(radialDist, hAbove))
                }
            }

            val depthBounds = extractCentralClusterBounds(samples)
            if (depthBounds != null) return depthBounds
        } catch (_: Throwable) {
        } finally {
            try { depthImg?.close() } catch (_: Exception) {}
        }

        try {
            val pc = frame.acquirePointCloud()
            val pBuf = pc.points
            val pCount = pBuf.remaining() / 4
            val pcSamples = mutableListOf<Pair<Float, Float>>()
            for (p in 0 until pCount) {
                if (pBuf.get(p * 4 + 3) < 0.20f) continue
                val px = pBuf.get(p * 4) - anchorX
                val py = pBuf.get(p * 4 + 1) - tableY
                val pz = pBuf.get(p * 4 + 2) - anchorZ
                val rDist = sqrt(px * px + pz * pz)
                if (py in 0.012f..0.80f && rDist <= maxSearchRadiusM) {
                    pcSamples.add(Pair(rDist, py))
                }
            }
            pc.close()
            val pcBounds = extractCentralClusterBounds(pcSamples)
            if (pcBounds != null) return pcBounds
        } catch (_: Exception) {}

        return fallback
    }

    private fun createTableAnchor(plane: Plane?, x: Float, y: Float, z: Float): Anchor? {
        val identityQuat = floatArrayOf(0f, 0f, 0f, 1f)
        val rootPlane = getActiveRootPlane(plane ?: lockedTablePlane ?: trackedTablePlane)
        if (rootPlane != null) {
            try {
                val planePose = Pose(floatArrayOf(x, rootPlane.centerPose.ty(), z), identityQuat)
                return rootPlane.createAnchor(planePose)
            } catch (_: Exception) {}
        }
        return try {
            sceneView.session?.createAnchor(Pose(floatArrayOf(x, y, z), identityQuat))
        } catch (_: Exception) {
            null
        }
    }

    // =========================================================================
    // PHASE 1: AUTO-DROP SETTLED BASELINE (SNAPPED TO N/E/S/W OR FREE)
    // =========================================================================
    private fun lockInitialBaseline(frame: Frame, tablePlane: Plane, tablePose: Pose) {
        val rootPlane = followSubsumedPlane(tablePlane)
        val tableY = rootPlane.centerPose.ty()
        val anchor = createTableAnchor(rootPlane, tablePose.tx(), tableY, tablePose.tz()) ?: return

        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = anchor
        lockedTablePlane = rootPlane
        settleCandidatePlane = null
        settleStableFrames = 0

        val snapped = computeBaselineOrientation(frame.camera.pose)
        baselineAzimuth = snapped.azimuthRad
        initialAzimuth = snapped.azimuthRad
        lockedCardinalTag = snapped.hudTag
        lockedBaselineLineLabel = snapped.lineLabel
        isBaselinePlaced = true

        actionButton.text = "DROP ASSET POINTER"
        resetLineBtn.visibility = View.VISIBLE

        val compassDeg = (((Math.toDegrees(currentCompassHeadingRad.toDouble()) % 360.0) + 360.0) % 360.0).roundToInt()
        logDebug(
            "✓ Baseline Locked [${snapped.hudTag}] | Compass: ${compassDeg}° (acc=$compassAccuracy) " +
                "| Plane: ${String.format(Locale.US, "%.2f×%.2fm", rootPlane.extentX, rootPlane.extentZ)}"
        )
        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 80)
        } catch (_: Exception) {}
    }

    private fun reDropBaselineNow() {
        if (isPointerPlaced) return
        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null
        lockedTablePlane = null
        settleCandidatePlane = null
        settleStableFrames = 0
        isBaselinePlaced = false

        val frame = lastFrame
        if (frame != null) {
            val (plane, pose) = resolveStrictTableSurface(frame)
            if (plane != null && pose != null) {
                lockInitialBaseline(frame, plane, pose)
                Toast.makeText(
                    this,
                    if (isCardinalSnapEnabled) "Baseline snapped to $lockedCardinalTag" else "Baseline re-set to facing angle",
                    Toast.LENGTH_SHORT
                ).show()
                requestOverlayRedraw()
                return
            }
        }
        resetLineBtn.visibility = View.GONE
        actionButton.text = "SCANNING TABLE..."
        requestOverlayRedraw()
    }

    // =========================================================================
    // PHASE 1 -> PHASE 2: DROP POINTER (ON EXACT LOCKED BASELINE PLANE & ANGLE)
    // =========================================================================
    private fun placeCenterPointer() {
        val frame = lastFrame ?: return
        val sW = sceneView.width.toFloat()
        val sH = sceneView.height.toFloat()
        if (sW <= 0f || sH <= 0f) return

        val vMat = FloatArray(16)
        val pMat = FloatArray(16)
        val vpMat = FloatArray(16)
        val invVpMat = FloatArray(16)
        frame.camera.getViewMatrix(vMat, 0)
        frame.camera.getProjectionMatrix(pMat, 0, 0.03f, 50.0f)
        System.arraycopy(pMat, 0, frameProjMatrix, 0, 16)
        Matrix.multiplyMM(vpMat, 0, pMat, 0, vMat, 0)
        val hasInv = Matrix.invertM(invVpMat, 0, vpMat, 0)

        // Intersect screen center directly against the locked baseline plane so Y never jumps
        val bAnchor = baselineAnchor
        val dropPlane: Plane?
        val dropX: Float
        val dropY: Float
        val dropZ: Float

        if (isBaselinePlaced && bAnchor != null && bAnchor.trackingState == TrackingState.TRACKING && hasInv) {
            val lockedY = bAnchor.pose.ty()
            val pt = intersectScreenRayWithHorizontalPlane(sW * 0.5f, sH * 0.5f, sW, sH, invVpMat, lockedY)
            if (pt == null) {
                Toast.makeText(this, "Aim camera down at the asset base on the table", Toast.LENGTH_SHORT).show()
                return
            }
            dropPlane = getActiveRootPlane(lockedTablePlane)
            dropX = pt[0]
            dropY = lockedY
            dropZ = pt[2]
        } else {
            val (tablePlane, tablePose) = resolveStrictTableSurface(frame)
            if (tablePlane == null || tablePose == null) {
                Toast.makeText(this, "Move phone slightly so the table surface locks first", Toast.LENGTH_SHORT).show()
                return
            }
            dropPlane = followSubsumedPlane(tablePlane)
            dropX = tablePose.tx()
            dropY = dropPlane.centerPose.ty()
            dropZ = tablePose.tz()
        }

        val anchor = createTableAnchor(dropPlane, dropX, dropY, dropZ)
        if (anchor == null) {
            Toast.makeText(this, "Table anchor not ready — move slightly", Toast.LENGTH_SHORT).show()
            return
        }

        // Inherit the exact locked cardinal/free baseline azimuth
        initialAzimuth = if (isBaselinePlaced) {
            baselineAzimuth
        } else {
            computeBaselineOrientation(frame.camera.pose).azimuthRad
        }

        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null

        centerAnchor?.detach()
        centerAnchor = anchor

        var probe = AssetBoundsProbe(radiusM = 0.035f, fullHeightM = targetCenterY * 2f, detected = false)
        if (hasInv) {
            probe = measureAssetBoundsAtAnchor(
                frame = frame,
                invVpMatrix = invVpMat,
                tableY = anchor.pose.ty(),
                anchorX = anchor.pose.tx(),
                anchorZ = anchor.pose.tz()
            )
        }

        hasManualArmOverride = false
        if (probe.detected) {
            assetRadius = probe.radiusM
            measuredAssetFullHeight = probe.fullHeightM
            targetCenterY = (measuredAssetFullHeight * 0.50f).coerceIn(0.012f, 0.45f)
            armRadius = computeDynamicArmRadius()
        } else {
            assetRadius = 0.035f
            measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.03f, 1.10f)
            armRadius = computeDynamicArmRadius()
        }

        isPointerPlaced = true
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0

        val camPose = frame.camera.pose
        val displayPose = frame.camera.displayOrientedPose
        overlayView.updateLockedSnapshot(
            vpMat = vpMat,
            anchorPose = anchor.pose,
            camPose = camPose,
            dwellProgress = 0f,
            countdownSec = 0,
            upDotX = displayPose.xAxis[1],
            upDotY = displayPose.yAxis[1],
            rollLevel = true
        )

        actionButton.visibility = View.GONE
        cardinalSnapBtn.visibility = View.GONE
        resetLineBtn.visibility = View.GONE
        scaleBar.visibility = View.VISIBLE
        previewScrollView.visibility = View.VISIBLE
        forceSnapBtn.visibility = View.VISIBLE
        forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx.coerceAtMost(sequence.lastIndex)].id.uppercase(Locale.US)}]"
        targetBadge.text = if (currentStepIdx < sequence.size) sequence[currentStepIdx].label else "✓ ALL ${sequence.size} PLATES STORED"
        updateChecklistUI()
        updateScaleLabels()
        requestOverlayRedraw()

        val distBounds = computeCaptureDistanceBoundsM(currentStepIdx)
        val modeTag = if (probe.detected) "Auto-Depth" else "Compact-Fallback"
        logDebug(
            "✓ Pointer Dropped [$modeTag · $lockedCardinalTag] | Asset ~${formatCm(assetRadius * 2f)}×${formatCm(measuredAssetFullHeight)} " +
                "| Arm:${formatCm(armRadius)} | Orb H:${formatCm(targetCenterY)} | MinDist:${formatCm(distBounds[0])}"
        )
        Toast.makeText(
            this,
            "Locked [$lockedCardinalTag] · H: ${formatCm(targetCenterY)} · Min: ${formatCm(distBounds[0])}",
            Toast.LENGTH_SHORT
        ).show()

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 140)
        } catch (e: Exception) {}
    }

    private fun resetPointerPlacement() {
        try { centerAnchor?.detach() } catch (_: Exception) {}
        centerAnchor = null
        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null
        lockedTablePlane = null
        settleCandidatePlane = null
        settleStableFrames = 0
        hasManualArmOverride = false
        isBaselinePlaced = false
        isPointerPlaced = false
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0
        overlayView.isAligned = false

        actionButton.text = "SCANNING TABLE..."
        actionButton.visibility = View.VISIBLE
        cardinalSnapBtn.visibility = View.VISIBLE
        resetLineBtn.visibility = View.GONE
        scaleBar.visibility = View.GONE
        forceSnapBtn.visibility = View.GONE
        requestOverlayRedraw()
        Toast.makeText(this, "Face the asset front to auto-drop a fresh baseline", Toast.LENGTH_SHORT).show()
    }

    // =========================================================================
    // ORBITAL WAYPOINT GEOMETRY (LOCAL -> WORLD)
    // =========================================================================
    private fun getWaypointLocalDirection(stepIdx: Int): FloatArray {
        val step = sequence[stepIdx]
        val elev = Math.toRadians(step.targetTilt.toDouble()).toFloat()
        val azim = Math.toRadians(step.targetOrbit.toDouble()).toFloat()
        val cosE = cos(elev)
        return floatArrayOf(
            cosE * sin(azim),
            sin(elev),
            cosE * cos(azim)
        )
    }

    private fun rotateByAzimuth(x: Float, y: Float, z: Float, azimuth: Float = initialAzimuth): FloatArray {
        val c = cos(azimuth)
        val s = sin(azimuth)
        return floatArrayOf(x * c + z * s, y, -x * s + z * c)
    }

    private fun getCenterOrbWorld(anchorPose: Pose): FloatArray {
        return floatArrayOf(anchorPose.tx(), anchorPose.ty() + targetCenterY, anchorPose.tz())
    }

    private fun getWaypointWorldDirection(stepIdx: Int): FloatArray {
        val localDir = getWaypointLocalDirection(stepIdx)
        return rotateByAzimuth(localDir[0], localDir[1], localDir[2], initialAzimuth)
    }

    private fun getWaypointArmRadius(stepIdx: Int): Float {
        return if (sequence[stepIdx].id == "top") {
            max(armRadius, (measuredAssetFullHeight * 0.50f) + 0.025f).coerceIn(0.042f, 0.60f)
        } else {
            armRadius
        }
    }

    private fun unprojectScreenRay(
        screenX: Float, screenY: Float,
        screenWidth: Float, screenHeight: Float,
        invVpMatrix: FloatArray
    ): FloatArray? {
        val ndcX = (screenX / screenWidth) * 2f - 1f
        val ndcY = 1f - (screenY / screenHeight) * 2f

        val nearVec = floatArrayOf(ndcX, ndcY, -1f, 1f)
        val farVec = floatArrayOf(ndcX, ndcY, 1f, 1f)
        val nearWorld = FloatArray(4)
        val farWorld = FloatArray(4)

        Matrix.multiplyMV(nearWorld, 0, invVpMatrix, 0, nearVec, 0)
        Matrix.multiplyMV(farWorld, 0, invVpMatrix, 0, farVec, 0)

        val wNear = nearWorld[3]
        val wFar = farWorld[3]
        if (abs(wNear) < 1e-5f || abs(wFar) < 1e-5f) return null

        val rOx = nearWorld[0] / wNear
        val rOy = nearWorld[1] / wNear
        val rOz = nearWorld[2] / wNear

        val dirX = (farWorld[0] / wFar) - rOx
        val dirY = (farWorld[1] / wFar) - rOy
        val dirZ = (farWorld[2] / wFar) - rOz
        val len = sqrt(dirX * dirX + dirY * dirY + dirZ * dirZ)
        if (len < 1e-4f) return null

        return floatArrayOf(rOx, rOy, rOz, dirX / len, dirY / len, dirZ / len)
    }

    private fun intersectScreenRayWithHorizontalPlane(
        screenX: Float, screenY: Float,
        screenWidth: Float, screenHeight: Float,
        invVpMatrix: FloatArray,
        planeY: Float
    ): FloatArray? {
        val ray = unprojectScreenRay(screenX, screenY, screenWidth, screenHeight, invVpMatrix) ?: return null
        if (abs(ray[4]) < 1e-4f) return null
        val t = (planeY - ray[1]) / ray[4]
        if (t <= 0.05f || t > 5.0f) return null
        return floatArrayOf(ray[0] + t * ray[3], planeY, ray[2] + t * ray[5])
    }

    // =========================================================================
    // 60 FPS PER-FRAME ARCORE TRACKING LOOP (DRIFT-FIXED RIGID ANCHORS)
    // =========================================================================
    private fun onTrackingFrame(frame: Frame) {
        val camera = frame.camera
        if (camera.trackingState != TrackingState.TRACKING) return

        camera.getViewMatrix(frameViewMatrix, 0)
        camera.getProjectionMatrix(frameProjMatrix, 0, 0.03f, 50.0f)
        Matrix.multiplyMM(frameVpMatrix, 0, frameProjMatrix, 0, frameViewMatrix, 0)

        val now = System.currentTimeMillis()
        val shouldUpdateHud = (now - lastHudUpdateMs) >= 100L

        if (!isPointerPlaced) {
            val sW = sceneView.width.toFloat()
            val sH = sceneView.height.toFloat()

            if (!isBaselinePlaced) {
                // Only run plane discovery while settling the initial table elevation
                val (tablePlane, tablePose) = resolveStrictTableSurface(frame)
                if (tablePlane != null && tablePose != null) {
                    val root = followSubsumedPlane(tablePlane)
                    val y = root.centerPose.ty()
                    val samePlane = settleCandidatePlane != null && followSubsumedPlane(settleCandidatePlane!!) == root
                    if (!samePlane) {
                        settleCandidatePlane = root
                        settleStableFrames = 1
                        settleFirstSeenMs = now
                        lastCandidateY = y
                    } else {
                        if (abs(y - lastCandidateY) < 0.004f) {
                            settleStableFrames++
                        } else {
                            settleStableFrames = 1
                        }
                        lastCandidateY = y
                    }

                    val planeArea = root.extentX * root.extentZ
                    val settledMs = now - settleFirstSeenMs
                    val isSettled = (settleStableFrames >= 12 && planeArea >= 0.03f) ||
                        (settleStableFrames >= 18 && settledMs >= 1100L)

                    if (isSettled) {
                        lockInitialBaseline(frame, root, tablePose)
                    } else {
                        overlayView.updatePreLockSnapshot(frameVpMatrix, tablePose, null)
                        requestOverlayRedraw()
                        if (shouldUpdateHud) {
                            lastHudUpdateMs = now
                            val pct = ((settleStableFrames / 12f) * 100f).roundToInt().coerceIn(8, 99)
                            setTextIfChanged(valDist, "SETTLE: $pct%")
                            setTextIfChanged(valAlign, if (isCardinalSnapEnabled) "CARDINAL" else "FREE")
                            setTextIfChanged(distIndicator, "STABILIZING TABLE HEIGHT ($pct%)...", Color.parseColor("#E3B341"))
                            setTextIfChanged(normalIndicator, "KEEP PHONE STEADY OVER TABLE", Color.parseColor("#8B949E"))
                            setTextIfChanged(centerIndicator, "PREVENTS LINE PARALLAX DRIFT", Color.parseColor("#8B949E"))
                        }
                        return
                    }
                } else {
                    settleCandidatePlane = null
                    settleStableFrames = 0
                    overlayView.updatePreLockSnapshot(frameVpMatrix, null, null)
                    requestOverlayRedraw()
                    if (shouldUpdateHud) {
                        lastHudUpdateMs = now
                        setTextIfChanged(distIndicator, "SCANNING FOR TABLE SURFACE...", Color.parseColor("#E3B341"))
                        setTextIfChanged(normalIndicator, "FACE ASSET FRONT WHILE TABLE LOCKS", Color.parseColor("#8B949E"))
                        setTextIfChanged(centerIndicator, "BASELINE DROPS AUTOMATICALLY ON LOCK", Color.parseColor("#8B949E"))
                    }
                    return
                }
            }

            // Baseline is locked: bind rigidly to raw Anchor.pose (no damping, no plane-hopping!)
            val bAnchor = baselineAnchor
            if (bAnchor == null || bAnchor.trackingState == TrackingState.STOPPED) {
                isBaselinePlaced = false
                baselineAnchor = null
                lockedTablePlane = null
                settleCandidatePlane = null
                settleStableFrames = 0
                resetLineBtn.visibility = View.GONE
                actionButton.text = "SCANNING TABLE..."
                return
            }

            val rigidBaselinePose = if (bAnchor.trackingState == TrackingState.TRACKING) bAnchor.pose else null

            // Project gliding blue dot strictly onto the locked baseline plane (exact shared Y)
            var hitOnLockedPlane: Pose? = null
            if (rigidBaselinePose != null && sW > 0f && sH > 0f && Matrix.invertM(frameInvVpMatrix, 0, frameVpMatrix, 0)) {
                val pt = intersectScreenRayWithHorizontalPlane(
                    sW * 0.5f, sH * 0.5f, sW, sH, frameInvVpMatrix, rigidBaselinePose.ty()
                )
                if (pt != null) {
                    hitOnLockedPlane = Pose(pt, floatArrayOf(0f, 0f, 0f, 1f))
                }
            }

            overlayView.updatePreLockSnapshot(frameVpMatrix, hitOnLockedPlane, rigidBaselinePose)
            requestOverlayRedraw()

            if (shouldUpdateHud && rigidBaselinePose != null) {
                lastHudUpdateMs = now
                val refPose = hitOnLockedPlane ?: rigidBaselinePose
                val cp = camera.pose
                val dCm = (sqrt(
                    (cp.tx() - refPose.tx()).pow(2) +
                        (cp.ty() - refPose.ty()).pow(2) +
                        (cp.tz() - refPose.tz()).pow(2)
                ) * 100f).roundToInt()
                setTextIfChanged(valDist, "DIST: ${dCm}cm")
                setTextIfChanged(valAlign, if (isCardinalSnapEnabled) "SNAP: $lockedCardinalTag" else "LINE: FREE")
                setTextIfChanged(distIndicator, "═ SQUARE ASSET FRONT TO GREEN LINE", Color.parseColor("#3FB950"))
                setTextIfChanged(normalIndicator, "THEN AIM DOT AT ASSET BASE & TAP DROP", Color.parseColor("#58A6FF"))
                setTextIfChanged(
                    centerIndicator,
                    if (isCardinalSnapEnabled) "LOCKED TO CARDINAL $lockedCardinalTag · ↺ TO MOVE" else "FREE ANGLE MODE · ↺ TO RE-SET LINE",
                    Color.parseColor("#8B949E")
                )
            }
            return
        }

        // Phase 2: Rigidly bound to raw centerAnchor.pose (zero damping lag against vpMatrix)
        val anchor = centerAnchor ?: return
        if (anchor.trackingState != TrackingState.TRACKING) return

        val rigidAnchorPose = anchor.pose
        val camPose = camera.pose
        val displayPose = camera.displayOrientedPose
        val upDotX = displayPose.xAxis[1]
        val upDotY = displayPose.yAxis[1]

        if (currentStepIdx >= sequence.size) {
            overlayView.updateLockedSnapshot(frameVpMatrix, rigidAnchorPose, camPose, 0f, 0, upDotX, upDotY, true)
            requestOverlayRedraw()
            return
        }

        val step = sequence[currentStepIdx]
        val centerOrbWorld = getCenterOrbWorld(rigidAnchorPose)
        val waypointDirWorld = getWaypointWorldDirection(currentStepIdx)

        val camFromCenterX = camPose.tx() - centerOrbWorld[0]
        val camFromCenterY = camPose.ty() - centerOrbWorld[1]
        val camFromCenterZ = camPose.tz() - centerOrbWorld[2]
        val distMeters = sqrt(
            camFromCenterX * camFromCenterX +
                camFromCenterY * camFromCenterY +
                camFromCenterZ * camFromCenterZ
        )
        val safeDist = distMeters.coerceAtLeast(0.001f)
        val distCm = distMeters * 100f

        val camDirFromCenterX = camFromCenterX / safeDist
        val camDirFromCenterY = camFromCenterY / safeDist
        val camDirFromCenterZ = camFromCenterZ / safeDist

        val dotOrbit = (
            camDirFromCenterX * waypointDirWorld[0] +
                camDirFromCenterY * waypointDirWorld[1] +
                camDirFromCenterZ * waypointDirWorld[2]
            ).coerceIn(-1.0f, 1.0f)
        val orbitAngleErr = Math.toDegrees(acos(dotOrbit.toDouble())).toFloat()

        val camForward = floatArrayOf(-camPose.zAxis[0], -camPose.zAxis[1], -camPose.zAxis[2])
        val dotCenter = (
            camForward[0] * (-camDirFromCenterX) +
                camForward[1] * (-camDirFromCenterY) +
                camForward[2] * (-camDirFromCenterZ)
            ).coerceIn(-1.0f, 1.0f)
        val centAngleErr = Math.toDegrees(acos(dotCenter.toDouble())).toFloat()

        // Horizon roll angle relative to gravity (enforced on the 4 horizontal cardinal sides)
        val rollDeg = Math.toDegrees(asin(upDotX.coerceIn(-1.0f, 1.0f).toDouble())).toFloat()

        // Exact Lens-FOV dual-axis (height + width) capture distance bounds
        val distBounds = computeCaptureDistanceBoundsM(currentStepIdx)
        val minOptDistCm = distBounds[0] * 100f
        val idealDistCm = distBounds[1] * 100f
        val maxOptDistCm = distBounds[2] * 100f
        val idealLowCm = (minOptDistCm + 1f).roundToInt()
        val idealHighCm = (idealDistCm * 1.15f).roundToInt().coerceAtLeast(idealLowCm + 8)
        val isDistanceOptimal = distCm in minOptDistCm..maxOptDistCm

        // Hold hysteresis while the 3-second countdown is active prevents minor tremors resetting it
        val isHolding = alignStartTime != null
        val angleTol = if (isHolding) 14.0f else 11.0f
        val rollTol = if (isHolding) 5.5f else 4.0f

        val isWaypointAligned = orbitAngleErr <= angleTol
        val isCentered = centAngleErr <= angleTol
        val isSideShot = step.targetTilt == 0
        val isRollLevel = if (isSideShot) abs(rollDeg) <= rollTol else true

        val actualTiltDeg = Math.toDegrees(asin((-camForward[1]).coerceIn(-1.0f, 1.0f).toDouble())).roundToInt()
        val isAdjusting = overlayView.isDraggingHeight || overlayView.isPinchingArms
        val isReadyToCapture = isWaypointAligned && isCentered && isDistanceOptimal && isRollLevel && !isAdjusting

        var snapProgress = 0f
        var countdownSec = 0

        if (isReadyToCapture && !isCapturing && now >= cooldownUntil) {
            overlayView.isAligned = true
            if (alignStartTime == null) {
                alignStartTime = now
                lastCountdownBeepSec = 4
            }
            val elapsed = now - alignStartTime!!
            if (elapsed >= captureHoldDurationMs) {
                alignStartTime = null
                lastCountdownBeepSec = 0
                snapProgress = 1f
                countdownSec = 0
                triggerLocalCapture()
            } else {
                snapProgress = (elapsed.toFloat() / captureHoldDurationMs).coerceIn(0f, 1f)
                val remainingMs = (captureHoldDurationMs - elapsed).coerceAtLeast(1L)
                countdownSec = ceil(remainingMs / 1000.0).toInt().coerceIn(1, 3)

                if (countdownSec < lastCountdownBeepSec) {
                    lastCountdownBeepSec = countdownSec
                    try {
                        toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 35)
                    } catch (_: Exception) {}
                }
            }
        } else {
            if (!isCapturing) {
                overlayView.isAligned = false
                alignStartTime = null
                lastCountdownBeepSec = 0
            }
        }

        overlayView.updateLockedSnapshot(
            vpMat = frameVpMatrix,
            anchorPose = rigidAnchorPose,
            camPose = camPose,
            dwellProgress = snapProgress,
            countdownSec = countdownSec,
            upDotX = upDotX,
            upDotY = upDotY,
            rollLevel = isRollLevel
        )
        requestOverlayRedraw()

        if (shouldUpdateHud || countdownSec != lastHudCountdownSec) {
            lastHudUpdateMs = now
            lastHudCountdownSec = countdownSec
            setTextIfChanged(valDist, "DIST: ${distCm.roundToInt()}cm")
            if (isSideShot) {
                setTextIfChanged(valAlign, "ROLL: ${rollDeg.roundToInt()}° | T:${actualTiltDeg}°")
            } else {
                setTextIfChanged(valAlign, "TILT: ${actualTiltDeg}° [${step.targetTilt}°]")
            }

            if (distCm < minOptDistCm) {
                setTextIfChanged(distIndicator, "⚠️ TOO CLOSE (${distCm.roundToInt()}cm) — BACK TO ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#F85149"))
            } else if (distCm > maxOptDistCm) {
                setTextIfChanged(distIndicator, "MOVE CLOSER (${distCm.roundToInt()}cm) — AIM ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#E3B341"))
            } else {
                setTextIfChanged(distIndicator, "✓ FULL-FRAME DISTANCE: ${distCm.roundToInt()}cm (SHARP)", Color.parseColor("#3FB950"))
            }

            if (countdownSec > 0) {
                setTextIfChanged(normalIndicator, "✓ SQUARED TO BASELINE — HOLD (${countdownSec}s)", Color.parseColor("#3FB950"))
                setTextIfChanged(centerIndicator, "CAPTURING SHARP PLATE IN ${countdownSec}...", Color.parseColor("#3FB950"))
            } else {
                if (isWaypointAligned) {
                    setTextIfChanged(normalIndicator, "✓ ${step.id.uppercase(Locale.US)} LINE ALIGNED (${String.format(Locale.US, "%.1f", orbitAngleErr)}°)", Color.parseColor("#3FB950"))
                } else {
                    setTextIfChanged(normalIndicator, "SQUARE TO POINTER #${currentStepIdx + 1} (DEV: ${String.format(Locale.US, "%.1f", orbitAngleErr)}°)", Color.parseColor("#F85149"))
                }

                if (!isCentered) {
                    setTextIfChanged(centerIndicator, "LINE UP POINTER OVER CENTER ORB (${String.format(Locale.US, "%.1f", centAngleErr)}°)", Color.parseColor("#8B949E"))
                } else if (!isRollLevel) {
                    setTextIfChanged(centerIndicator, "LEVEL PHONE HORIZON (ROLL: ${String.format(Locale.US, "%.1f", rollDeg)}°)", Color.parseColor("#E3B341"))
                } else {
                    setTextIfChanged(centerIndicator, "✓ CENTERED & HORIZON LEVEL", Color.parseColor("#3FB950"))
                }
            }
        }
    }

    private fun triggerLocalCapture() {
        if (isCapturing || currentStepIdx >= sequence.size) return
        isCapturing = true

        val snappedStepIdx = currentStepIdx
        val step = sequence[snappedStepIdx]

        playSnapFeedback()

        val bitmap = Bitmap.createBitmap(sceneView.width, sceneView.height, Bitmap.Config.ARGB_8888)
        PixelCopy.request(
            sceneView as SurfaceView,
            bitmap,
            PixelCopy.OnPixelCopyFinishedListener { copyResult ->
                if (copyResult == PixelCopy.SUCCESS) {
                    Thread {
                        try {
                            val file = File(cacheDir, "plate_${step.id}.jpg")
                            val fos = FileOutputStream(file)
                            bitmap.compress(Bitmap.CompressFormat.JPEG, 95, fos)
                            fos.flush()
                            fos.close()

                            val thumb = Bitmap.createScaledBitmap(bitmap, 128, 128, false)
                            capturedThumbnails[snappedStepIdx] = thumb

                            runOnUiThread {
                                previewCardViews[snappedStepIdx].setImageBitmap(thumb)

                                currentStepIdx++
                                isCapturing = false
                                cooldownUntil = System.currentTimeMillis() + 800L
                                alignStartTime = null
                                lastCountdownBeepSec = 0
                                lastHudCountdownSec = 0
                                updateChecklistUI()

                                if (currentStepIdx >= sequence.size) {
                                    targetBadge.text = "✓ ALL ${sequence.size} PLATES STORED LOCALLY"
                                    targetBadge.setTextColor(Color.parseColor("#3FB950"))
                                    distIndicator.text = "CAPTURE COMPLETE"
                                    distIndicator.setTextColor(Color.parseColor("#3FB950"))
                                    normalIndicator.text = "READY FOR MODAL BATCH UPLOAD"
                                    centerIndicator.text = "TAP UPLOAD BELOW"
                                    forceSnapBtn.visibility = View.GONE
                                    scaleBar.visibility = View.GONE
                                } else {
                                    targetBadge.text = sequence[currentStepIdx].label
                                    forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx].id.uppercase(Locale.US)}]"
                                }
                                requestOverlayRedraw()
                            }
                        } catch (e: Exception) {
                            Log.e("Capture", "Error saving plate locally", e)
                            isCapturing = false
                        }
                    }.start()
                } else {
                    isCapturing = false
                }
            },
            mainHandler
        )
    }

    private fun startBatchUpload() {
        isBatchUploading = true
        batchUploadBtn.isEnabled = false
        batchUploadBtn.text = "UPLOADING 0/${capturedThumbnails.size}..."

        Thread {
            val total = capturedThumbnails.size
            var uploaded = 0

            val estWidth = (assetRadius * 2.0f).coerceIn(0.03f, 0.90f)
            val estHeight = measuredAssetFullHeight.coerceIn(0.02f, 1.10f)

            for (entry in capturedThumbnails.entries.sortedBy { it.key }) {
                val idx = entry.key
                val step = sequence[idx]
                val file = File(cacheDir, "plate_${step.id}.jpg")
                if (!file.exists()) continue

                val bytes = file.readBytes()
                val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)

                val json = JSONObject().apply {
                    put("target_id", step.id)
                    put("b64", b64)
                    put("dimensions", JSONObject().apply {
                        put("w", estWidth)
                        put("h", estHeight)
                        put("d", estWidth)
                    })
                }

                val body = json.toString().toRequestBody("application/json".toMediaType())
                val request = Request.Builder().url(modalEndpoint).post(body).build()

                try {
                    val response = httpClient.newCall(request).execute()
                    response.close()
                    uploaded++
                    runOnUiThread {
                        batchUploadBtn.text = "UPLOADING $uploaded/$total..."
                    }
                } catch (e: Exception) {
                    Log.e("BatchUpload", "Failed on ${step.id}", e)
                }
            }

            runOnUiThread {
                isBatchUploading = false
                batchUploadBtn.isEnabled = true
                batchUploadBtn.text = "✓ ALL $uploaded PLATES ON MODAL VOLUME"
                batchUploadBtn.setBackgroundColor(Color.parseColor("#238636"))
                Toast.makeText(this, "Batch upload complete ($uploaded plates)", Toast.LENGTH_LONG).show()
            }
        }.start()
    }

    private fun playSnapFeedback() {
        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 130)
        } catch (e: Exception) {}

        snapFlash.alpha = 0.5f
        snapFlash.visibility = View.VISIBLE
        snapFlash.animate()
            .alpha(0f)
            .setDuration(180)
            .withEndAction { snapFlash.visibility = View.GONE }
            .start()
    }

    // =========================================================================
    // 60 FPS TABLETOP ALIGNMENT BASELINE, 5-SHOT CARDINAL POINTERS & ROLL HUD
    // =========================================================================
    inner class OrbitalPointerOverlayView(context: Context) : View(context) {

        var isAligned = false
        var isDraggingHeight = false
        var isPinchingArms = false

        private val touchSlopPx = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
        private var dragStartY = 0f
        private var dragStartHeight = 0f

        private val scaleDetector = ScaleGestureDetector(
            context,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                    if (!isPointerPlaced) return false
                    isPinchingArms = true
                    isDraggingHeight = false
                    hasManualArmOverride = true
                    alignStartTime = null
                    lastCountdownBeepSec = 0
                    return true
                }

                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    if (!isPointerPlaced) return false
                    val sf = detector.scaleFactor.coerceIn(0.85f, 1.18f)
                    armRadius = (armRadius * sf).coerceIn(0.040f, 0.48f)
                    assetRadius = (armRadius - 0.025f).coerceAtLeast(0.015f)
                    updateScaleLabels()
                    invalidate()
                    return true
                }

                override fun onScaleEnd(detector: ScaleGestureDetector) {
                    isPinchingArms = false
                    invalidate()
                }
            }
        )

        private var hasSnapshot = false
        private val vpMatrix = FloatArray(16)
        private var snapAnchorPose: Pose? = null
        private var snapCamPose: Pose? = null
        private var snapHitPose: Pose? = null
        private var snapBaselinePose: Pose? = null
        private var snapDwellProgress = 0f
        private var snapCountdownSec = 0
        private var snapUpDotX = 0f
        private var snapUpDotY = 1f
        private var snapRollLevel = true

        private val scratchClipVec = FloatArray(4)
        private val scratchClipVec2 = FloatArray(4)
        private val scratchWorldVec = FloatArray(4)
        private val dwellArcRect = RectF()
        private val timerBadgeRect = RectF()
        private val dragBadgeRect = RectF()
        private val arrowPath = Path()

        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (fullPreviewLayout.visibility == View.VISIBLE) return false

            scaleDetector.onTouchEvent(event)
            if (scaleDetector.isInProgress || event.pointerCount > 1) {
                isDraggingHeight = false
                return true
            }

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    dragStartY = event.y
                    dragStartHeight = targetCenterY
                    isDraggingHeight = false
                    return true
                }
                MotionEvent.ACTION_MOVE -> {
                    if (isPinchingArms) return true
                    val dy = dragStartY - event.y
                    if (!isDraggingHeight && abs(dy) > touchSlopPx) {
                        isDraggingHeight = true
                        alignStartTime = null
                        lastCountdownBeepSec = 0
                    }
                    if (isDraggingHeight && height > 0) {
                        val spanMeters = (armRadius * 2.5f).coerceIn(0.18f, 0.65f)
                        val deltaMeters = (dy / (height * 0.65f)) * spanMeters
                        val rawH = (dragStartHeight + deltaMeters).coerceIn(0.010f, 0.55f)
                        targetCenterY = (rawH * 200f).roundToInt() / 200f
                        applyUpdatedOrbHeight()
                    }
                    return true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (isDraggingHeight || isPinchingArms) {
                        isDraggingHeight = false
                        isPinchingArms = false
                        invalidate()
                    }
                    return true
                }
            }
            return super.onTouchEvent(event)
        }

        fun updatePreLockSnapshot(vpMat: FloatArray, hitPose: Pose?, basePose: Pose?) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapHitPose = hitPose
            snapBaselinePose = basePose
            hasSnapshot = true
        }

        fun updateLockedSnapshot(
            vpMat: FloatArray,
            anchorPose: Pose,
            camPose: Pose,
            dwellProgress: Float,
            countdownSec: Int,
            upDotX: Float,
            upDotY: Float,
            rollLevel: Boolean
        ) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapAnchorPose = anchorPose
            snapCamPose = camPose
            snapDwellProgress = dwellProgress
            snapCountdownSec = countdownSec
            snapUpDotX = upDotX
            snapUpDotY = upDotY
            snapRollLevel = rollLevel
            hasSnapshot = true
        }

        private val baselineGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(95, 63, 185, 80)
            style = Paint.Style.STROKE
            strokeWidth = 14.0f
            strokeCap = Paint.Cap.ROUND
        }

        private val baselineCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            style = Paint.Style.STROKE
            strokeWidth = 5.5f
            strokeCap = Paint.Cap.ROUND
        }

        private val baselineTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(200, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
            strokeCap = Paint.Cap.ROUND
        }

        private val baselineSubGuidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(115, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
            strokeCap = Paint.Cap.ROUND
        }

        private val groundRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(150, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
        }

        private val orbitRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(75, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.2f
        }

        private val stemPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(170, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.0f
        }

        private val sightlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 4.5f
            strokeCap = Paint.Cap.ROUND
        }

        private val centerOrbRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(230, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 4.0f
        }

        private val centerOrbCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.FILL
        }

        private val nodeFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }

        private val nodeStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
        }

        private val nodeLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val baselineTagPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            textSize = 22f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val hudCrosshairPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(135, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.0f
        }

        private val horizonBarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 4.0f
            strokeCap = Paint.Cap.ROUND
        }

        private val dwellTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(65, 63, 185, 80)
            style = Paint.Style.STROKE
            strokeWidth = 8.0f
        }

        private val dwellArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            style = Paint.Style.STROKE
            strokeWidth = 8.0f
            strokeCap = Paint.Cap.ROUND
        }

        private val timerBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(215, 13, 17, 23)
            style = Paint.Style.FILL
        }

        private val timerBadgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
        }

        private val timerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            textSize = 44f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val dragTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F2CC60")
            textSize = 26f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val offscreenArrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F85149")
            style = Paint.Style.FILL
        }

        private val pointerDiskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(45, 88, 166, 255)
            style = Paint.Style.FILL
        }

        private fun drawAdjustPill(canvas: Canvas, anchorPt: PointF, label: String, screenW: Float) {
            val pillW = (dragTextPaint.measureText(label) + 38f).coerceAtLeast(180f)
            val pillH = 48f
            val left = (anchorPt.x + 26f).coerceIn(16f, (screenW - pillW - 16f).coerceAtLeast(16f))
            val top = anchorPt.y - pillH * 0.5f
            dragBadgeRect.set(left, top, left + pillW, top + pillH)

            canvas.drawRoundRect(dragBadgeRect, 14f, 14f, timerBadgeBgPaint)
            timerBadgeBorderPaint.color = Color.parseColor("#E3B341")
            canvas.drawRoundRect(dragBadgeRect, 14f, 14f, timerBadgeBorderPaint)
            val ty = dragBadgeRect.centerY() - (dragTextPaint.descent() + dragTextPaint.ascent()) * 0.5f
            canvas.drawText(label, dragBadgeRect.centerX(), ty, dragTextPaint)
        }

        /**
         * Homogeneous clip-space near-plane clipped tabletop segment so lines stay smooth
         * and never vanish or jump when one endpoint passes behind the camera.
         */
        private fun drawTableSegment(
            canvas: Canvas,
            originPose: Pose,
            azimuth: Float,
            lx0: Float, lz0: Float,
            lx1: Float, lz1: Float,
            screenW: Float, screenH: Float,
            paint: Paint
        ) {
            val r0 = rotateByAzimuth(lx0, 0f, lz0, azimuth)
            val r1 = rotateByAzimuth(lx1, 0f, lz1, azimuth)

            scratchWorldVec[0] = originPose.tx() + r0[0]
            scratchWorldVec[1] = originPose.ty()
            scratchWorldVec[2] = originPose.tz() + r0[2]
            scratchWorldVec[3] = 1.0f
            Matrix.multiplyMV(scratchClipVec, 0, vpMatrix, 0, scratchWorldVec, 0)

            scratchWorldVec[0] = originPose.tx() + r1[0]
            scratchWorldVec[1] = originPose.ty()
            scratchWorldVec[2] = originPose.tz() + r1[2]
            scratchWorldVec[3] = 1.0f
            Matrix.multiplyMV(scratchClipVec2, 0, vpMatrix, 0, scratchWorldVec, 0)

            val eps = 0.03f
            var x0 = scratchClipVec[0]; var y0 = scratchClipVec[1]; var w0 = scratchClipVec[3]
            var x1 = scratchClipVec2[0]; var y1 = scratchClipVec2[1]; var w1 = scratchClipVec2[3]

            if (w0 <= eps && w1 <= eps) return
            if (w0 <= eps) {
                val t = (eps - w0) / (w1 - w0)
                x0 += t * (x1 - x0)
                y0 += t * (y1 - y0)
                w0 = eps
            } else if (w1 <= eps) {
                val t = (eps - w1) / (w0 - w1)
                x1 += t * (x0 - x1)
                y1 += t * (y0 - y1)
                w1 = eps
            }

            val sx0 = ((x0 / w0) * 0.5f + 0.5f) * screenW
            val sy0 = (-(y0 / w0) * 0.5f + 0.5f) * screenH
            val sx1 = ((x1 / w1) * 0.5f + 0.5f) * screenW
            val sy1 = (-(y1 / w1) * 0.5f + 0.5f) * screenH

            canvas.drawLine(sx0, sy0, sx1, sy1, paint)
        }

        private fun drawPreLockAlignmentBaseline(
            canvas: Canvas,
            basePose: Pose,
            screenW: Float,
            screenH: Float
        ) {
            val frontZ = 0.065f
            val halfWidth = 0.17f
            val tickLen = 0.011f

            baselineGlowPaint.color = Color.argb(95, 63, 185, 80)
            baselineCorePaint.color = Color.parseColor("#3FB950")
            drawTableSegment(canvas, basePose, baselineAzimuth, -halfWidth, frontZ, halfWidth, frontZ, screenW, screenH, baselineGlowPaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, -halfWidth, frontZ, halfWidth, frontZ, screenW, screenH, baselineCorePaint)

            drawTableSegment(canvas, basePose, baselineAzimuth, -halfWidth, frontZ - 0.018f, -halfWidth, frontZ + 0.018f, screenW, screenH, baselineCorePaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, halfWidth, frontZ - 0.018f, halfWidth, frontZ + 0.018f, screenW, screenH, baselineCorePaint)
            var tx = -0.14f
            while (tx <= 0.141f) {
                if (abs(tx) > 0.005f) {
                    drawTableSegment(canvas, basePose, baselineAzimuth, tx, frontZ - tickLen, tx, frontZ + tickLen, screenW, screenH, baselineTickPaint)
                }
                tx += 0.02f
            }

            drawTableSegment(canvas, basePose, baselineAzimuth, 0f, -0.10f, 0f, frontZ + 0.035f, screenW, screenH, baselineSubGuidePaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, -0.05f, 0f, 0.05f, 0f, screenW, screenH, baselineSubGuidePaint)

            val tipZ = frontZ + 0.038f
            drawTableSegment(canvas, basePose, baselineAzimuth, 0f, frontZ, 0f, tipZ, screenW, screenH, baselineCorePaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, 0f, tipZ, -0.016f, tipZ - 0.018f, screenW, screenH, baselineCorePaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, 0f, tipZ, 0.016f, tipZ - 0.018f, screenW, screenH, baselineCorePaint)

            val labelRot = rotateByAzimuth(0f, 0f, tipZ + 0.022f, baselineAzimuth)
            val labelPt = projectPoint(
                basePose.tx() + labelRot[0],
                basePose.ty(),
                basePose.tz() + labelRot[2],
                screenW, screenH
            )
            if (labelPt != null) {
                baselineTagPaint.color = Color.parseColor("#3FB950")
                canvas.drawText(lockedBaselineLineLabel, labelPt.x, labelPt.y + 8f, baselineTagPaint)
            }
        }

        private fun drawLockedCardinalBaselines(
            canvas: Canvas,
            anchorPose: Pose,
            lineDist: Float,
            screenW: Float,
            screenH: Float,
            activeColor: Int
        ) {
            val halfSpan = (lineDist * 1.38f).coerceAtLeast(0.085f)
            val tickOut = (lineDist * 0.36f).coerceIn(0.022f, 0.08f)
            val activeStepId = if (currentStepIdx < sequence.size) sequence[currentStepIdx].id else ""

            fun drawCardinalSide(sideId: String, lx0: Float, lz0: Float, lx1: Float, lz1: Float, nx: Float, nz: Float) {
                val isHighlight = (sideId == activeStepId) || (activeStepId == "top" && sideId == "front")
                if (isHighlight) {
                    val c = if (activeStepId == "top") Color.parseColor("#3FB950") else activeColor
                    baselineGlowPaint.color = Color.argb(90, Color.red(c), Color.green(c), Color.blue(c))
                    baselineCorePaint.color = c
                    drawTableSegment(canvas, anchorPose, initialAzimuth, lx0, lz0, lx1, lz1, screenW, screenH, baselineGlowPaint)
                    drawTableSegment(canvas, anchorPose, initialAzimuth, lx0, lz0, lx1, lz1, screenW, screenH, baselineCorePaint)

                    val mx = (lx0 + lx1) * 0.5f
                    val mz = (lz0 + lz1) * 0.5f
                    val tx = mx + nx * tickOut
                    val tz = mz + nz * tickOut
                    drawTableSegment(canvas, anchorPose, initialAzimuth, mx, mz, tx, tz, screenW, screenH, baselineCorePaint)

                    val px = -nz * (tickOut * 0.42f)
                    val pz = nx * (tickOut * 0.42f)
                    val bx = tx - nx * (tickOut * 0.45f)
                    val bz = tz - nz * (tickOut * 0.45f)
                    drawTableSegment(canvas, anchorPose, initialAzimuth, tx, tz, bx + px, bz + pz, screenW, screenH, baselineCorePaint)
                    drawTableSegment(canvas, anchorPose, initialAzimuth, tx, tz, bx - px, bz - pz, screenW, screenH, baselineCorePaint)
                } else {
                    baselineSubGuidePaint.color = if (isPinchingArms) {
                        Color.parseColor("#E3B341")
                    } else {
                        Color.argb(95, 88, 166, 255)
                    }
                    baselineSubGuidePaint.strokeWidth = if (isPinchingArms) 4.0f else 2.6f
                    drawTableSegment(canvas, anchorPose, initialAzimuth, lx0, lz0, lx1, lz1, screenW, screenH, baselineSubGuidePaint)
                }
            }

            drawCardinalSide("front", -halfSpan, lineDist, halfSpan, lineDist, 0f, 1f)
            drawCardinalSide("right", lineDist, -halfSpan, lineDist, halfSpan, 1f, 0f)
            drawCardinalSide("back", -halfSpan, -lineDist, halfSpan, -lineDist, 0f, -1f)
            drawCardinalSide("left", -lineDist, -halfSpan, -lineDist, halfSpan, -1f, 0f)
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            if (!hasSnapshot) return

            val screenW = width.toFloat()
            val screenH = height.toFloat()
            val cx = screenW * 0.5f
            val cy = screenH * 0.5f
            val goldColor = Color.parseColor("#E3B341")

            // =========================================================================
            // PHASE 1: SETTLED CARDINAL/FREE BASELINE + GLIDING POINTER PREVIEW
            // =========================================================================
            if (!isPointerPlaced) {
                canvas.drawCircle(cx, cy, 18f, hudCrosshairPaint)
                canvas.drawCircle(cx, cy, 4f, centerOrbCorePaint)

                val bp = snapBaselinePose
                if (isBaselinePlaced && bp != null) {
                    drawPreLockAlignmentBaseline(canvas, bp, screenW, screenH)
                }

                val hp = snapHitPose ?: return
                val outerR = 0.042f
                val innerR = 0.012f
                val pinH = targetCenterY

                val outerPts = mutableListOf<PointF?>()
                val innerPts = mutableListOf<PointF?>()
                val steps = 32
                for (i in 0 until steps) {
                    val ang = (2.0 * Math.PI * i / steps).toFloat()
                    val c = cos(ang); val s = sin(ang)
                    outerPts.add(projectPoint(hp.tx() + outerR * c, hp.ty(), hp.tz() + outerR * s, screenW, screenH))
                    innerPts.add(projectPoint(hp.tx() + innerR * c, hp.ty(), hp.tz() + innerR * s, screenW, screenH))
                }

                groundRingPaint.color = Color.parseColor("#58A6FF")
                groundRingPaint.strokeWidth = 4.0f
                for (i in 0 until steps) {
                    val next = (i + 1) % steps
                    val o0 = outerPts[i]; val o1 = outerPts[next]
                    if (o0 != null && o1 != null) canvas.drawLine(o0.x, o0.y, o1.x, o1.y, groundRingPaint)
                    val i0 = innerPts[i]; val i1 = innerPts[next]
                    if (i0 != null && i1 != null) canvas.drawLine(i0.x, i0.y, i1.x, i1.y, orbitRingPaint)
                }

                val basePt = projectPoint(hp.tx(), hp.ty(), hp.tz(), screenW, screenH)
                val tipPt = projectPoint(hp.tx(), hp.ty() + pinH, hp.tz(), screenW, screenH)
                if (basePt != null && tipPt != null) {
                    stemPaint.color = if (isDraggingHeight) goldColor else Color.argb(170, 88, 166, 255)
                    stemPaint.strokeWidth = if (isDraggingHeight) 5.0f else 3.0f
                    centerOrbRingPaint.color = if (isDraggingHeight) goldColor else Color.argb(230, 88, 166, 255)
                    canvas.drawLine(basePt.x, basePt.y, tipPt.x, tipPt.y, stemPaint)
                    canvas.drawCircle(basePt.x, basePt.y, 7f, centerOrbCorePaint)
                    canvas.drawCircle(tipPt.x, tipPt.y, 13f, centerOrbRingPaint)
                    canvas.drawCircle(tipPt.x, tipPt.y, 5f, centerOrbCorePaint)
                    if (isDraggingHeight) {
                        drawAdjustPill(canvas, tipPt, "↕ H: ${formatCm(targetCenterY)}", screenW)
                    }
                }
                return
            }

            // =========================================================================
            // PHASE 2: LOCKED 4-SIDED CARDINAL BASELINES + 5-SHOT POINTER DOME
            // =========================================================================
            val anchorPose = snapAnchorPose ?: return
            val centerOrb = getCenterOrbWorld(anchorPose)
            val ringR = armRadius
            val greenColor = Color.parseColor("#3FB950")
            val activeRed = Color.parseColor("#F85149")
            val mutedGrey = Color.argb(140, 180, 195, 210)
            val activeColor = if (isAligned) greenColor else activeRed

            drawLockedCardinalBaselines(canvas, anchorPose, ringR, screenW, screenH, activeColor)

            val ringSteps = 40
            val equatorPts = arrayOfNulls<PointF>(ringSteps)
            for (i in 0 until ringSteps) {
                val ang = (2.0 * Math.PI * i / ringSteps).toFloat()
                val rot = rotateByAzimuth(cos(ang), 0f, sin(ang), initialAzimuth)
                equatorPts[i] = projectPoint(
                    centerOrb[0] + rot[0] * ringR,
                    centerOrb[1],
                    centerOrb[2] + rot[2] * ringR,
                    screenW, screenH
                )
            }
            for (i in 0 until ringSteps step 2) {
                val next = (i + 1) % ringSteps
                val e0 = equatorPts[i]; val e1 = equatorPts[next]
                if (e0 != null && e1 != null) canvas.drawLine(e0.x, e0.y, e1.x, e1.y, orbitRingPaint)
            }

            val baseCenterPt = projectPoint(anchorPose.tx(), anchorPose.ty(), anchorPose.tz(), screenW, screenH)
            val orbPt = projectPoint(centerOrb[0], centerOrb[1], centerOrb[2], screenW, screenH)
            if (baseCenterPt != null && orbPt != null) {
                stemPaint.color = if (isDraggingHeight) goldColor else Color.argb(170, 88, 166, 255)
                stemPaint.strokeWidth = if (isDraggingHeight) 5.5f else 3.0f
                canvas.drawLine(baseCenterPt.x, baseCenterPt.y, orbPt.x, orbPt.y, stemPaint)
                canvas.drawCircle(baseCenterPt.x, baseCenterPt.y, 6f, pointerDiskPaint)
            }

            for (i in sequence.indices) {
                if (i == currentStepIdx) continue
                val dir = getWaypointWorldDirection(i)
                val nodeR = getWaypointArmRadius(i)
                val wx = centerOrb[0] + dir[0] * nodeR
                val wy = centerOrb[1] + dir[1] * nodeR
                val wz = centerOrb[2] + dir[2] * nodeR
                val pt = projectPoint(wx, wy, wz, screenW, screenH) ?: continue

                val isCaptured = capturedThumbnails.containsKey(i)
                if (isCaptured) {
                    nodeFillPaint.color = Color.argb(200, 63, 185, 80)
                    nodeStrokePaint.color = Color.WHITE
                    canvas.drawCircle(pt.x, pt.y, 13f, nodeFillPaint)
                    canvas.drawCircle(pt.x, pt.y, 13f, nodeStrokePaint)
                } else {
                    nodeFillPaint.color = Color.argb(70, 13, 17, 23)
                    nodeStrokePaint.color = mutedGrey
                    canvas.drawCircle(pt.x, pt.y, 11f, nodeFillPaint)
                    canvas.drawCircle(pt.x, pt.y, 11f, nodeStrokePaint)
                }
            }

            if (orbPt != null) {
                centerOrbRingPaint.color = when {
                    isDraggingHeight || isPinchingArms -> goldColor
                    isAligned -> greenColor
                    else -> Color.parseColor("#58A6FF")
                }
                canvas.drawCircle(orbPt.x, orbPt.y, 18f, centerOrbRingPaint)
                canvas.drawCircle(orbPt.x, orbPt.y, 6.5f, centerOrbCorePaint)
                if (isDraggingHeight) {
                    val liveMinM = computeCaptureDistanceBoundsM(currentStepIdx)[0]
                    drawAdjustPill(canvas, orbPt, "↕ H:${formatCm(targetCenterY)} · MIN ${formatCm(liveMinM)}", screenW)
                } else if (isPinchingArms) {
                    val liveMinM = computeCaptureDistanceBoundsM(currentStepIdx)[0]
                    drawAdjustPill(canvas, orbPt, "↔ ARM:${formatCm(armRadius)} · MIN ${formatCm(liveMinM)}", screenW)
                }
            }

            if (currentStepIdx < sequence.size) {
                val activeDir = getWaypointWorldDirection(currentStepIdx)
                val activeArmR = getWaypointArmRadius(currentStepIdx)
                val awx = centerOrb[0] + activeDir[0] * activeArmR
                val awy = centerOrb[1] + activeDir[1] * activeArmR
                val awz = centerOrb[2] + activeDir[2] * activeArmR

                val activePt = projectPoint(awx, awy, awz, screenW, screenH)
                val isOnScreen = activePt != null &&
                    activePt.x in 36f..(screenW - 36f) &&
                    activePt.y in 120f..(screenH - 160f)

                if (activePt != null && isOnScreen) {
                    if (orbPt != null) {
                        sightlinePaint.color = Color.argb(200, Color.red(activeColor), Color.green(activeColor), Color.blue(activeColor))
                        canvas.drawLine(orbPt.x, orbPt.y, activePt.x, activePt.y, sightlinePaint)
                    }

                    nodeFillPaint.color = Color.argb(65, Color.red(activeColor), Color.green(activeColor), Color.blue(activeColor))
                    canvas.drawCircle(activePt.x, activePt.y, 34f, nodeFillPaint)

                    nodeFillPaint.color = activeColor
                    nodeStrokePaint.color = Color.WHITE
                    canvas.drawCircle(activePt.x, activePt.y, 22f, nodeFillPaint)
                    canvas.drawCircle(activePt.x, activePt.y, 22f, nodeStrokePaint)

                    canvas.drawText("${currentStepIdx + 1}", activePt.x, activePt.y + 9f, nodeLabelPaint)
                } else {
                    drawOffscreenGuidanceArrow(canvas, awx, awy, awz, screenW, screenH, activeColor)
                }
            }

            val reticleR = 64f
            hudCrosshairPaint.color = if (isAligned) greenColor else Color.argb(145, 255, 255, 255)
            hudCrosshairPaint.strokeWidth = if (isAligned) 4.5f else 3.0f
            canvas.drawCircle(cx, cy, reticleR, hudCrosshairPaint)
            canvas.drawCircle(cx, cy, 8f, hudCrosshairPaint)

            if (currentStepIdx < sequence.size && sequence[currentStepIdx].targetTilt == 0) {
                canvas.drawLine(cx - reticleR - 20f, cy, cx - reticleR - 5f, cy, hudCrosshairPaint)
                canvas.drawLine(cx + reticleR + 5f, cy, cx + reticleR + 20f, cy, hudCrosshairPaint)

                val hLen = hypot(snapUpDotY, snapUpDotX).coerceAtLeast(1e-4f)
                val hdx = snapUpDotY / hLen
                val hdy = snapUpDotX / hLen
                val innerGap = 24f
                val outerEnd = reticleR - 8f

                horizonBarPaint.color = if (snapRollLevel) greenColor else goldColor
                canvas.drawLine(cx - hdx * outerEnd, cy - hdy * outerEnd, cx - hdx * innerGap, cy - hdy * innerGap, horizonBarPaint)
                canvas.drawLine(cx + hdx * innerGap, cy + hdy * innerGap, cx + hdx * outerEnd, cy + hdy * outerEnd, horizonBarPaint)
            }

            if (snapCountdownSec > 0 || snapDwellProgress > 0.01f) {
                val arcR = reticleR + 10f
                dwellArcRect.set(cx - arcR, cy - arcR, cx + arcR, cy + arcR)
                canvas.drawCircle(cx, cy, arcR, dwellTrackPaint)
                canvas.drawArc(dwellArcRect, -90f, snapDwellProgress * 360f, false, dwellArcPaint)
            }

            if (snapCountdownSec > 0) {
                val badgeW = 210f
                val badgeH = 62f
                val badgeBottom = cy - reticleR - 24f
                val badgeTop = badgeBottom - badgeH
                timerBadgeRect.set(cx - badgeW * 0.5f, badgeTop, cx + badgeW * 0.5f, badgeBottom)

                canvas.drawRoundRect(timerBadgeRect, 18f, 18f, timerBadgeBgPaint)
                timerBadgeBorderPaint.color = greenColor
                canvas.drawRoundRect(timerBadgeRect, 18f, 18f, timerBadgeBorderPaint)

                val textY = timerBadgeRect.centerY() - (timerTextPaint.descent() + timerTextPaint.ascent()) * 0.5f
                canvas.drawText("HOLD · $snapCountdownSec", cx, textY, timerTextPaint)
            }
        }

        private fun drawOffscreenGuidanceArrow(
            canvas: Canvas,
            wx: Float, wy: Float, wz: Float,
            screenW: Float, screenH: Float,
            color: Int
        ) {
            scratchWorldVec[0] = wx
            scratchWorldVec[1] = wy
            scratchWorldVec[2] = wz
            scratchWorldVec[3] = 1.0f
            Matrix.multiplyMV(scratchClipVec, 0, vpMatrix, 0, scratchWorldVec, 0)

            val w = scratchClipVec[3]
            val absW = abs(w).coerceAtLeast(1e-4f)
            var ndcX = scratchClipVec[0] / absW
            var ndcY = scratchClipVec[1] / absW
            if (w < 0f) {
                ndcX = -ndcX
                ndcY = -ndcY
            }

            val targetX = (ndcX * 0.5f + 0.5f) * screenW
            val targetY = (-ndcY * 0.5f + 0.5f) * screenH

            val cx = screenW * 0.5f
            val cy = screenH * 0.5f
            val angle = atan2(targetY - cy, targetX - cx)

            val rx = screenW * 0.40f
            val ry = screenH * 0.30f
            val ax = cx + cos(angle) * rx
            val ay = cy + sin(angle) * ry

            val tipLen = 28f
            val wingLen = 22f
            val wingSpread = 0.55f

            val tipX = ax + cos(angle) * tipLen
            val tipY = ay + sin(angle) * tipLen
            val leftX = ax - cos(angle - wingSpread) * wingLen
            val leftY = ay - sin(angle - wingSpread) * wingLen
            val rightX = ax - cos(angle + wingSpread) * wingLen
            val rightY = ay - sin(angle + wingSpread) * wingLen

            arrowPath.reset()
            arrowPath.moveTo(tipX, tipY)
            arrowPath.lineTo(leftX, leftY)
            arrowPath.lineTo(rightX, rightY)
            arrowPath.close()

            offscreenArrowPaint.color = color
            canvas.drawPath(arrowPath, offscreenArrowPaint)
            nodeStrokePaint.color = Color.WHITE
            canvas.drawPath(arrowPath, nodeStrokePaint)
        }

        private fun projectPoint(x: Float, y: Float, z: Float, screenW: Float, screenH: Float): PointF? {
            scratchWorldVec[0] = x
            scratchWorldVec[1] = y
            scratchWorldVec[2] = z
            scratchWorldVec[3] = 1.0f
            Matrix.multiplyMV(scratchClipVec, 0, vpMatrix, 0, scratchWorldVec, 0)
            val w = scratchClipVec[3]
            if (w <= 0.02f) return null
            val ndcX = scratchClipVec[0] / w
            val ndcY = scratchClipVec[1] / w
            val sx = (ndcX * 0.5f + 0.5f) * screenW
            val sy = (-ndcY * 0.5f + 0.5f) * screenH
            return PointF(sx, sy)
        }
    }
}
