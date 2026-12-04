package com.example.assetcapturerig

import android.content.Context
import android.graphics.*
import android.graphics.drawable.GradientDrawable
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

    private val debugLog = StringBuilder("App Initialized (Projected 2cm Line Matrix -> 3-Tap Center -> 5-Shot Cardinal Rig)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    private enum class RigStage {
        ALIGN_MATRIX,   // Stage 1: Auto-dropped crossing line matrix + 3 direct taps (Left, Right, Back)
        VERIFY_BOUNDS,  // Stage 2: Exact calculated center pointer + optional fine trim before locking
        CAPTURE         // Stage 3: Locked 5-shot cardinal capture with rectangular arms & horizon leveler
    }

    private var stage = RigStage.ALIGN_MATRIX
    private var currentStepIdx = 0
    private var isBaselinePlaced = false
    private var isCapturing = false
    private var isBatchUploading = false
    private var isTorchEnabled = false
    private var lastFrame: Frame? = null
    private var baselineAnchor: Anchor? = null
    private var centerAnchor: Anchor? = null
    private var trackedTablePlane: Plane? = null
    private var baselineAzimuth = 0f
    private var initialAzimuth = 0f

    // =========================================================
    // PROJECTED 2cm CROSSING LINE MATRIX PARAMETERS
    // =========================================================
    private val matrixStepM = 0.02f        // 2cm line spacing for crisp edge snapping
    private val matrixHalfW = 0.28f        // 56cm total width (-28cm .. +28cm)
    private val matrixDepth = 0.40f        // 40cm depth behind the green FRONT LINE
    private val frontLineZ = 0.06f         // Front baseline offset (+Z toward user)
    private val outwardOverhangM = 0.03f   // Projects vertical lines cleanly past the front baseline

    // 3-Tap Matrix Selection State (0 = Left, 1 = Right, 2 = Back, 3 = Complete)
    private var matrixTapCount = 0
    private var tappedSideU1 = 0f
    private var tappedSideU2 = 0f

    // 4 Selected / Editable Asset Edges in baselineAnchor local (u=Right, v=Front) coordinates
    private var boxUMin = -0.04f
    private var boxUMax = 0.04f
    private var boxVMin = frontLineZ - 0.08f
    private var boxVMax = frontLineZ

    // 3-Second Anti-Blur Countdown State
    private val captureHoldDurationMs = 3000L
    private var alignStartTime: Long? = null
    private var lastCountdownBeepSec: Int = 0
    private var lastHudCountdownSec: Int = 0
    private var cooldownUntil: Long = 0L
    private var lastHudUpdateMs: Long = 0L

    // Adaptive Anchor-Translation Damper (absorbs ARCore micro-jitter with 0ms camera lag)
    private var hasStableAnchor = false
    private var stableAnchorX = 0f
    private var stableAnchorY = 0f
    private var stableAnchorZ = 0f

    // Reusable per-frame camera matrices (frameProjMatrix[0] = fx, frameProjMatrix[5] = fy)
    private val frameViewMatrix = FloatArray(16)
    private val frameProjMatrix = FloatArray(16)
    private val frameVpMatrix = FloatArray(16)

    // =========================================================
    // RECTANGULAR ASSET DIMENSIONS & ARM CLEARANCES
    // =========================================================
    private var assetWidth = 0.08f      // Left-Right (boxUMax - boxUMin)
    private var assetDepth = 0.08f      // Front-Back (boxVMax - boxVMin)
    private var armHalfX = 0.065f       // Right/Left pointer arm clearance
    private var armHalfZ = 0.065f       // Front/Back pointer arm clearance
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

        // 60 FPS ARCore SLAM + horizontal planes + passive depth (height-only probe on tap 3) + Torch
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
            when (stage) {
                RigStage.ALIGN_MATRIX -> {
                    val prompt = when {
                        !isBaselinePlaced -> "Sweep phone slowly over the table to drop the line matrix"
                        matrixTapCount == 0 -> "Tap directly on the vertical line closest to the asset's LEFT edge"
                        matrixTapCount == 1 -> "Tap directly on the vertical line closest to the asset's RIGHT edge"
                        else -> "Tap directly on the horizontal line closest to the asset's BACK edge"
                    }
                    Toast.makeText(this, prompt, Toast.LENGTH_SHORT).show()
                }
                RigStage.VERIFY_BOUNDS -> confirmPointerAndStartCapture()
                RigStage.CAPTURE -> {}
            }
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

        btnScaleUp.setOnClickListener { adjustArmScale(1.14f) }
        btnScaleDown.setOnClickListener { adjustArmScale(0.88f) }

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

        scaleReadout.setOnLongClickListener {
            if (capturedThumbnails.isEmpty()) {
                resetToBaselineStage()
            } else {
                AlertDialog.Builder(this)
                    .setTitle("Re-Drop Baseline & Matrix?")
                    .setMessage("Returns to baseline alignment mode (your captured plates stay saved).")
                    .setPositiveButton("Re-Drop") { _, _ -> resetToBaselineStage() }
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

    override fun onPause() {
        super.onPause()
        if (isTorchEnabled) {
            setTorchEnabled(false, showToast = false)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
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
    // LIVE ARCORE FLASHLIGHT (TORCH) & BASELINE / UNDO CONTROLS
    // =========================================================================
    private fun setupTelemetryButtons() {
        val density = resources.displayMetrics.density
        val padH = (10 * density).roundToInt()
        val padV = (6 * density).roundToInt()
        val topMarginPx = (8 * density).roundToInt()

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
                when (stage) {
                    RigStage.ALIGN_MATRIX -> {
                        if (matrixTapCount > 0) {
                            undoLastMatrixTap()
                        } else {
                            reDropBaselineNow()
                        }
                    }
                    RigStage.VERIFY_BOUNDS -> clearMatrixTapsToRetap()
                    RigStage.CAPTURE -> {}
                }
            }
            setOnLongClickListener {
                if (stage == RigStage.ALIGN_MATRIX || stage == RigStage.VERIFY_BOUNDS) {
                    reDropBaselineNow()
                    true
                } else {
                    false
                }
            }
        }

        val telemetryBox = valScale.parent as? LinearLayout
        if (telemetryBox != null) {
            val lpTorch = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = topMarginPx
            }
            val lpReset = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = (6 * density).roundToInt()
            }
            telemetryBox.addView(torchToggleBtn, lpTorch)
            telemetryBox.addView(resetLineBtn, lpReset)
        } else {
            val lpTorch = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            ).apply {
                topMargin = (118 * density).roundToInt()
                rightMargin = (12 * density).roundToInt()
            }
            val lpReset = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            ).apply {
                topMargin = (154 * density).roundToInt()
                rightMargin = (12 * density).roundToInt()
            }
            rootLayout.addView(torchToggleBtn, lpTorch)
            rootLayout.addView(resetLineBtn, lpReset)
        }

        updateTorchButtonUI()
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
                .setTitle("Projected Matrix Capture Diagnostics")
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

    private fun syncDimensionsFromBoxEdges() {
        assetWidth = (boxUMax - boxUMin).coerceIn(0.02f, 0.90f)
        assetDepth = (boxVMax - boxVMin).coerceIn(0.02f, 0.90f)
        if (!hasManualArmOverride) {
            armHalfX = max(assetWidth * 0.50f + 0.025f, targetCenterY * 0.40f).coerceIn(0.040f, 0.48f)
            armHalfZ = max(assetDepth * 0.50f + 0.025f, targetCenterY * 0.40f).coerceIn(0.040f, 0.48f)
        }
    }

    private fun applyUpdatedOrbHeight() {
        measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.02f, 1.10f)
        syncDimensionsFromBoxEdges()
        alignStartTime = null
        lastCountdownBeepSec = 0
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun adjustArmScale(factor: Float) {
        hasManualArmOverride = true
        armHalfX = (armHalfX * factor).coerceIn(0.040f, 0.48f)
        armHalfZ = (armHalfZ * factor).coerceIn(0.040f, 0.48f)
        assetWidth = ((armHalfX - 0.025f) * 2f).coerceIn(0.02f, 0.90f)
        assetDepth = ((armHalfZ - 0.025f) * 2f).coerceIn(0.02f, 0.90f)
        alignStartTime = null
        lastCountdownBeepSec = 0
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun updateStageButtons() {
        when (stage) {
            RigStage.ALIGN_MATRIX -> {
                if (!isBaselinePlaced) {
                    actionButton.text = "SCANNING TABLE..."
                    resetLineBtn.visibility = View.GONE
                } else {
                    actionButton.text = when (matrixTapCount) {
                        0 -> "TAP LEFT LINE ON MATRIX (0/3)"
                        1 -> "TAP RIGHT LINE ON MATRIX (1/3)"
                        else -> "TAP BACK LINE ON MATRIX (2/3)"
                    }
                    resetLineBtn.text = if (matrixTapCount == 0) "↺ RE-SET LINE" else "↶ UNDO TAP"
                    resetLineBtn.visibility = View.VISIBLE
                }
            }
            RigStage.VERIFY_BOUNDS -> {
                actionButton.text = "LOCK & START CAPTURE"
                resetLineBtn.text = "↶ RE-TAP"
                resetLineBtn.visibility = View.VISIBLE
            }
            RigStage.CAPTURE -> {
                actionButton.visibility = View.GONE
                resetLineBtn.visibility = View.GONE
            }
        }
    }

    private fun updateScaleLabels() {
        val wStr = formatCm(assetWidth)
        val dStr = formatCm(assetDepth)
        scaleReadout.text = "${wStr}×${dStr} | H:${formatCm(targetCenterY)}"
        valScale.text = if (stage == RigStage.ALIGN_MATRIX) {
            "GRID: 2cm"
        } else {
            "BOX: ${(assetWidth * 100).roundToInt()}×${(assetDepth * 100).roundToInt()}"
        }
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
    // RECTANGULAR LENS-FOV DUAL-AXIS (W, D, H) CAPTURE DISTANCE SOLVER
    // =========================================================================
    private fun computeCaptureDistanceBoundsM(stepIdx: Int): FloatArray {
        val safeStep = stepIdx.coerceIn(0, sequence.lastIndex)
        val step = sequence[safeStep]

        val fx = abs(frameProjMatrix[0]).let { if (it > 0.5f) it.coerceIn(0.8f, 4.0f) else 2.0f }
        val fy = abs(frameProjMatrix[5]).let { if (it > 0.5f) it.coerceIn(0.8f, 4.0f) else 1.45f }

        val halfW = (assetWidth * 0.50f).coerceAtLeast(0.015f)
        val halfD = (assetDepth * 0.50f).coerceAtLeast(0.015f)
        val halfH = (measuredAssetFullHeight * 0.50f).coerceAtLeast(0.010f)
        val activeArmR = getWaypointArmRadius(safeStep)

        val visHalfHoriz: Float
        val visHalfVert: Float
        val frontSurfaceOffset: Float
        when (step.id) {
            "front", "back" -> {
                visHalfHoriz = halfW
                visHalfVert = halfH
                frontSurfaceOffset = halfD
            }
            "right", "left" -> {
                visHalfHoriz = halfD
                visHalfVert = halfH
                frontSurfaceOffset = halfW
            }
            else -> { // top overhead
                visHalfHoriz = halfW
                visHalfVert = halfD
                frontSurfaceOffset = halfH
            }
        }

        val minDistHoriz = (visHalfHoriz * fx) / 0.78f + frontSurfaceOffset
        val minDistVert = (visHalfVert * fy) / 0.65f + frontSurfaceOffset
        val minDistArm = activeArmR + 0.055f

        val minOptDistM = max(max(0.09f, minDistArm), max(minDistHoriz, minDistVert)).coerceAtMost(1.85f)
        val idealDistM = (minOptDistM * 1.18f).coerceAtMost(2.10f)
        val maxOptDistM = max(minOptDistM + 0.18f, minOptDistM * 1.55f).coerceAtMost(2.45f)

        return floatArrayOf(minOptDistM, idealDistM, maxOptDistM)
    }

    // =========================================================================
    // TABLE-PLANE GROUNDING & ONE-SHOT HEIGHT PROBE INSIDE TAPPED BOX
    // =========================================================================
    private fun followSubsumedPlane(plane: Plane): Plane {
        var p = plane
        while (p.subsumedBy != null) {
            p = p.subsumedBy!!
        }
        return p
    }

    private fun getActiveRootPlane(): Plane? {
        val p = trackedTablePlane ?: return null
        val root = followSubsumedPlane(p)
        if (root.trackingState == TrackingState.TRACKING) {
            trackedTablePlane = root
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
            val invVp = FloatArray(16)
            if (Matrix.invertM(invVp, 0, frameVpMatrix, 0)) {
                val centerOnTable = intersectScreenRayWithHorizontalPlane(cx, cy, sW, sH, invVp, tableY)
                if (centerOnTable != null) {
                    return Pair(winningPlane, Pose(centerOnTable, floatArrayOf(0f, 0f, 0f, 1f)))
                }
            }
            val ref = fallbackPose ?: winningPlane.centerPose
            return Pair(winningPlane, Pose(floatArrayOf(ref.tx(), tableY, ref.tz()), floatArrayOf(0f, 0f, 0f, 1f)))
        }

        return Pair(null, null)
    }

    private fun worldToBaselineUV(wx: Float, wz: Float, basePose: Pose, azimuth: Float): FloatArray {
        val dx = wx - basePose.tx()
        val dz = wz - basePose.tz()
        val c = cos(azimuth)
        val s = sin(azimuth)
        val u = dx * c - dz * s
        val v = dx * s + dz * c
        return floatArrayOf(u, v)
    }

    private fun baselineUVToWorld(u: Float, y: Float, v: Float, basePose: Pose, azimuth: Float): FloatArray {
        val r = rotateByAzimuth(u, 0f, v, azimuth)
        return floatArrayOf(basePose.tx() + r[0], y, basePose.tz() + r[2])
    }

    /**
     * One-shot height probe strictly constrained to the exact (boxUMin..boxUMax, boxVMin..boxVMax)
     * rectangle the user tapped on the matrix—prevents nearby table clutter from skewing orb height.
     */
    private fun measureHeightInsideTappedBox(
        frame: Frame,
        invVpMatrix: FloatArray,
        basePose: Pose,
        tableY: Float
    ): Float {
        val sW = sceneView.width.toFloat()
        val sH = sceneView.height.toFloat()
        if (sW <= 0f || sH <= 0f) return 0f

        val heights = mutableListOf<Float>()
        val pad = 0.008f

        var depthImg: Image? = null
        try {
            depthImg = frame.acquireDepthImage16Bits()
            val dW = depthImg.width
            val dH = depthImg.height
            val plane = depthImg.planes[0]
            val buf = plane.buffer
            val rowStride = plane.rowStride
            val pixStride = plane.pixelStride

            val nX = 15
            val nY = 15
            val viewPts = FloatArray(nX * nY * 2)
            val texPts = FloatArray(nX * nY * 2)
            var idx = 0
            for (ry in 0 until nY) {
                val sy = (sH * (0.14f + 0.72f * (ry / (nY - 1f)))).coerceIn(8f, sH - 9f)
                for (rx in 0 until nX) {
                    val sx = (sW * (0.12f + 0.76f * (rx / (nX - 1f)))).coerceIn(8f, sW - 9f)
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

            for (i in 0 until (nX * nY)) {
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
                val hAbove = wy - tableY
                if (hAbove !in 0.010f..0.85f) continue

                val uv = worldToBaselineUV(wx, wz, basePose, baselineAzimuth)
                if (uv[0] in (boxUMin - pad)..(boxUMax + pad) && uv[1] in (boxVMin - pad)..(boxVMax + pad)) {
                    heights.add(hAbove)
                }
            }

            if (heights.size >= 4) {
                heights.sort()
                return heights[(heights.size * 0.88f).toInt().coerceAtMost(heights.lastIndex)].coerceIn(0.018f, 0.85f)
            }
        } catch (_: Throwable) {
        } finally {
            try { depthImg?.close() } catch (_: Exception) {}
        }

        return 0f
    }

    private fun createStabilizedTableAnchor(x: Float, y: Float, z: Float): Anchor? {
        val identityQuat = floatArrayOf(0f, 0f, 0f, 1f)
        val rootPlane = getActiveRootPlane()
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

    private fun resetAnchorDamper(pose: Pose) {
        stableAnchorX = pose.tx()
        stableAnchorY = pose.ty()
        stableAnchorZ = pose.tz()
        hasStableAnchor = true
    }

    private fun getStabilizedAnchorPose(rawPose: Pose): Pose {
        val rx = rawPose.tx()
        val ry = rawPose.ty()
        val rz = rawPose.tz()

        if (!hasStableAnchor) {
            stableAnchorX = rx; stableAnchorY = ry; stableAnchorZ = rz
            hasStableAnchor = true
        } else {
            val dx = rx - stableAnchorX
            val dy = ry - stableAnchorY
            val dz = rz - stableAnchorZ
            val dist = sqrt(dx * dx + dy * dy + dz * dz)

            when {
                dist < 0.0012f -> {}
                dist > 0.018f -> {
                    stableAnchorX = rx; stableAnchorY = ry; stableAnchorZ = rz
                }
                else -> {
                    val alpha = ((dist - 0.0012f) / 0.0168f).coerceIn(0.12f, 0.55f)
                    stableAnchorX += alpha * dx
                    stableAnchorY += alpha * dy
                    stableAnchorZ += alpha * dz
                }
            }
        }
        return Pose(floatArrayOf(stableAnchorX, stableAnchorY, stableAnchorZ), floatArrayOf(0f, 0f, 0f, 1f))
    }

    // =========================================================================
    // STAGE 1: AUTO-DROP CROSSING LINE MATRIX & HANDLE 3 DIRECT MATRIX TAPS
    // =========================================================================
    private fun lockInitialBaseline(frame: Frame, tablePlane: Plane, tablePose: Pose) {
        val tableY = tablePlane.centerPose.ty()
        val anchor = createStabilizedTableAnchor(tablePose.tx(), tableY, tablePose.tz()) ?: return

        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = anchor
        resetAnchorDamper(anchor.pose)

        val camPose = frame.camera.pose
        val dx = camPose.tx() - anchor.pose.tx()
        val dz = camPose.tz() - anchor.pose.tz()
        baselineAzimuth = atan2(dx, dz)
        initialAzimuth = baselineAzimuth
        isBaselinePlaced = true
        stage = RigStage.ALIGN_MATRIX
        matrixTapCount = 0

        updateStageButtons()
        updateScaleLabels()

        val yawDeg = Math.toDegrees(baselineAzimuth.toDouble()).roundToInt()
        logDebug("✓ 2cm Crossing Line Matrix Dropped | Facing Yaw: ${yawDeg}°")
        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 80)
        } catch (_: Exception) {}
    }

    private fun reDropBaselineNow() {
        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null
        hasStableAnchor = false
        isBaselinePlaced = false
        stage = RigStage.ALIGN_MATRIX
        matrixTapCount = 0

        val frame = lastFrame
        if (frame != null) {
            val (plane, pose) = resolveStrictTableSurface(frame)
            if (plane != null && pose != null) {
                lockInitialBaseline(frame, plane, pose)
                Toast.makeText(this, "Line matrix re-aligned to your current facing direction", Toast.LENGTH_SHORT).show()
                requestOverlayRedraw()
                return
            }
        }
        updateStageButtons()
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun undoLastMatrixTap() {
        if (stage != RigStage.ALIGN_MATRIX || matrixTapCount <= 0) return
        matrixTapCount--
        updateStageButtons()
        requestOverlayRedraw()
        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 40)
        } catch (_: Exception) {}
    }

    private fun clearMatrixTapsToRetap() {
        stage = RigStage.ALIGN_MATRIX
        matrixTapCount = 0
        updateStageButtons()
        updateScaleLabels()
        requestOverlayRedraw()
        Toast.makeText(this, "Tap Left, Right, and Back lines on the matrix", Toast.LENGTH_SHORT).show()
    }

    private fun handleMatrixLineTap(uRaw: Float, vRaw: Float) {
        if (stage != RigStage.ALIGN_MATRIX || !isBaselinePlaced) return

        // Reject far-off background taps outside the projected matrix footprint
        if (abs(uRaw) > matrixHalfW + 0.08f ||
            vRaw > frontLineZ + 0.08f ||
            vRaw < (frontLineZ - matrixDepth - 0.08f)
        ) {
            Toast.makeText(this, "Tap directly on a grid line around the asset", Toast.LENGTH_SHORT).show()
            return
        }

        val snappedU = ((uRaw / matrixStepM).roundToInt() * matrixStepM).coerceIn(-matrixHalfW, matrixHalfW)
        val stepsBack = (((frontLineZ - vRaw) / matrixStepM).roundToInt())
            .coerceIn(1, (matrixDepth / matrixStepM).roundToInt())
        val snappedVBack = frontLineZ - stepsBack * matrixStepM

        when (matrixTapCount) {
            0 -> {
                tappedSideU1 = snappedU
                matrixTapCount = 1
                updateStageButtons()
                requestOverlayRedraw()
                try { toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 50) } catch (_: Exception) {}
            }
            1 -> {
                if (abs(snappedU - tappedSideU1) < matrixStepM * 0.75f) {
                    Toast.makeText(this, "Tap the opposite outer side line", Toast.LENGTH_SHORT).show()
                    return
                }
                tappedSideU2 = snappedU
                boxUMin = min(tappedSideU1, tappedSideU2)
                boxUMax = max(tappedSideU1, tappedSideU2)
                matrixTapCount = 2
                updateStageButtons()
                requestOverlayRedraw()
                try { toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 50) } catch (_: Exception) {}
            }
            else -> {
                boxVMax = frontLineZ
                boxVMin = snappedVBack
                matrixTapCount = 3
                finalizeTappedMatrixBounds()
            }
        }
    }

    // =========================================================================
    // STAGE 1 -> STAGE 2: COMPUTE EXACT CENTER POINTER FROM THE 3 TAPPED LINES
    // =========================================================================
    private fun finalizeTappedMatrixBounds() {
        val frame = lastFrame
        val bAnchor = baselineAnchor
        val tableY = getActiveRootPlane()?.centerPose?.ty() ?: bAnchor?.pose?.ty() ?: 0f

        var detectedH = 0f
        if (frame != null && bAnchor != null && bAnchor.trackingState == TrackingState.TRACKING) {
            val vMat = FloatArray(16)
            val pMat = FloatArray(16)
            val vpMat = FloatArray(16)
            val invVpMat = FloatArray(16)
            frame.camera.getViewMatrix(vMat, 0)
            frame.camera.getProjectionMatrix(pMat, 0, 0.03f, 50.0f)
            System.arraycopy(pMat, 0, frameProjMatrix, 0, 16)
            Matrix.multiplyMM(vpMat, 0, pMat, 0, vMat, 0)
            if (Matrix.invertM(invVpMat, 0, vpMat, 0)) {
                val basePose = Pose(
                    floatArrayOf(bAnchor.pose.tx(), tableY, bAnchor.pose.tz()),
                    floatArrayOf(0f, 0f, 0f, 1f)
                )
                detectedH = measureHeightInsideTappedBox(frame, invVpMat, basePose, tableY)
            }
        }

        if (detectedH > 0.015f) {
            measuredAssetFullHeight = detectedH
            targetCenterY = (detectedH * 0.50f).coerceIn(0.012f, 0.45f)
        } else {
            measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.04f, 1.10f)
        }

        hasManualArmOverride = false
        syncDimensionsFromBoxEdges()

        stage = RigStage.VERIFY_BOUNDS
        updateStageButtons()
        updateScaleLabels()
        requestOverlayRedraw()

        val uMid = (boxUMin + boxUMax) * 0.5f
        val vMid = (boxVMin + boxVMax) * 0.5f
        logDebug(
            "✓ 3-Tap Matrix Centered | W:${formatCm(assetWidth)} × D:${formatCm(assetDepth)} × H:${formatCm(measuredAssetFullHeight)} " +
                "| Center UV:(${formatCm(uMid)}, ${formatCm(vMid)})"
        )
        Toast.makeText(
            this,
            "Pointer centered (${formatCm(assetWidth)}×${formatCm(assetDepth)}). Drag L/R/F/B or H to fine-trim, or tap Lock.",
            Toast.LENGTH_SHORT
        ).show()

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP2, 95)
        } catch (_: Exception) {}
    }

    // =========================================================================
    // STAGE 2 -> STAGE 3: PROMOTE COMPUTED CENTER TO LOCKED 5-SHOT CAPTURE RIG
    // =========================================================================
    private fun confirmPointerAndStartCapture() {
        val frame = lastFrame ?: return
        val bAnchor = baselineAnchor
        if (bAnchor == null || bAnchor.trackingState != TrackingState.TRACKING) {
            Toast.makeText(this, "Table anchor lost — long-press ↶ RE-TAP to reset", Toast.LENGTH_SHORT).show()
            return
        }

        val tableY = getActiveRootPlane()?.centerPose?.ty() ?: bAnchor.pose.ty()
        val uCenter = (boxUMin + boxUMax) * 0.5f
        val vCenter = (boxVMin + boxVMax) * 0.5f
        val centerWorld = baselineUVToWorld(uCenter, tableY, vCenter, bAnchor.pose, baselineAzimuth)

        val anchor = createStabilizedTableAnchor(centerWorld[0], tableY, centerWorld[2])
        if (anchor == null) {
            Toast.makeText(this, "Table anchor not ready — move slightly", Toast.LENGTH_SHORT).show()
            return
        }

        initialAzimuth = baselineAzimuth
        syncDimensionsFromBoxEdges()

        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null

        centerAnchor?.detach()
        centerAnchor = anchor
        resetAnchorDamper(anchor.pose)

        stage = RigStage.CAPTURE
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0

        val vMat = FloatArray(16)
        val pMat = FloatArray(16)
        val vpMat = FloatArray(16)
        frame.camera.getViewMatrix(vMat, 0)
        frame.camera.getProjectionMatrix(pMat, 0, 0.03f, 50.0f)
        System.arraycopy(pMat, 0, frameProjMatrix, 0, 16)
        Matrix.multiplyMM(vpMat, 0, pMat, 0, vMat, 0)

        val displayPose = frame.camera.displayOrientedPose
        overlayView.updateCaptureSnapshot(
            vpMat = vpMat,
            anchorPose = anchor.pose,
            camPose = frame.camera.pose,
            dwellProgress = 0f,
            countdownSec = 0,
            upDotX = displayPose.xAxis[1],
            upDotY = displayPose.yAxis[1],
            rollLevel = true
        )

        updateStageButtons()
        scaleBar.visibility = View.VISIBLE
        previewScrollView.visibility = View.VISIBLE
        forceSnapBtn.visibility = View.VISIBLE
        forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx.coerceAtMost(sequence.lastIndex)].id.uppercase(Locale.US)}]"
        targetBadge.text = if (currentStepIdx < sequence.size) sequence[currentStepIdx].label else "✓ ALL ${sequence.size} PLATES STORED"
        updateChecklistUI()
        updateScaleLabels()
        requestOverlayRedraw()

        val distBounds = computeCaptureDistanceBoundsM(currentStepIdx)
        logDebug(
            "✓ Capture Rig Locked | Box:${formatCm(assetWidth)}×${formatCm(assetDepth)}×${formatCm(measuredAssetFullHeight)} " +
                "| Arms:(${formatCm(armHalfX)}, ${formatCm(armHalfZ)}) | MinDist:${formatCm(distBounds[0])} " +
                "| Baseline Yaw:${Math.toDegrees(initialAzimuth.toDouble()).roundToInt()}°"
        )

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 140)
        } catch (_: Exception) {}
    }

    private fun resetToBaselineStage() {
        try { centerAnchor?.detach() } catch (_: Exception) {}
        centerAnchor = null
        try { baselineAnchor?.detach() } catch (_: Exception) {}
        baselineAnchor = null
        hasStableAnchor = false
        hasManualArmOverride = false
        isBaselinePlaced = false
        stage = RigStage.ALIGN_MATRIX
        matrixTapCount = 0
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0
        overlayView.isAligned = false

        actionButton.visibility = View.VISIBLE
        scaleBar.visibility = View.GONE
        forceSnapBtn.visibility = View.GONE
        updateStageButtons()
        updateScaleLabels()
        requestOverlayRedraw()
        Toast.makeText(this, "Face the asset front to auto-drop a fresh line matrix", Toast.LENGTH_SHORT).show()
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
        return when (sequence[stepIdx].id) {
            "front", "back" -> armHalfZ
            "right", "left" -> armHalfX
            else -> max(max(armHalfX, armHalfZ), (measuredAssetFullHeight * 0.50f) + 0.025f).coerceIn(0.042f, 0.60f)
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
    // 60 FPS PER-FRAME ARCORE TRACKING LOOP
    // =========================================================================
    private fun onTrackingFrame(frame: Frame) {
        val camera = frame.camera
        if (camera.trackingState != TrackingState.TRACKING) return

        camera.getViewMatrix(frameViewMatrix, 0)
        camera.getProjectionMatrix(frameProjMatrix, 0, 0.03f, 50.0f)
        Matrix.multiplyMM(frameVpMatrix, 0, frameProjMatrix, 0, frameViewMatrix, 0)

        val now = System.currentTimeMillis()
        val shouldUpdateHud = (now - lastHudUpdateMs) >= 100L

        // ---------------------------------------------------------------------
        // STAGE 1 & STAGE 2: CROSSING MATRIX 3-TAP SELECTION & EDGE VERIFICATION
        // ---------------------------------------------------------------------
        if (stage != RigStage.CAPTURE) {
            val (tablePlane, tablePose) = resolveStrictTableSurface(frame)

            if (stage == RigStage.ALIGN_MATRIX) {
                if (!isBaselinePlaced && tablePlane != null && tablePose != null) {
                    lockInitialBaseline(frame, tablePlane, tablePose)
                } else if (isBaselinePlaced) {
                    val bAnchor = baselineAnchor
                    if (bAnchor == null || bAnchor.trackingState == TrackingState.STOPPED) {
                        isBaselinePlaced = false
                        baselineAnchor = null
                        hasStableAnchor = false
                        matrixTapCount = 0
                        updateStageButtons()
                    }
                }
            }

            val stableBaselinePose = baselineAnchor?.let { a ->
                if (a.trackingState == TrackingState.TRACKING) {
                    val p = getStabilizedAnchorPose(a.pose)
                    val tableY = tablePlane?.centerPose?.ty() ?: getActiveRootPlane()?.centerPose?.ty() ?: p.ty()
                    Pose(floatArrayOf(p.tx(), tableY, p.tz()), floatArrayOf(0f, 0f, 0f, 1f))
                } else {
                    null
                }
            }

            overlayView.updateBaselineSnapshot(frameVpMatrix, stableBaselinePose)
            requestOverlayRedraw()

            if (shouldUpdateHud) {
                lastHudUpdateMs = now
                if (stage == RigStage.ALIGN_MATRIX) {
                    if (isBaselinePlaced && stableBaselinePose != null) {
                        val cp = camera.pose
                        val dCm = (sqrt(
                            (cp.tx() - stableBaselinePose.tx()).pow(2) +
                                (cp.ty() - stableBaselinePose.ty()).pow(2) +
                                (cp.tz() - stableBaselinePose.tz()).pow(2)
                        ) * 100f).roundToInt()
                        setTextIfChanged(valDist, "DIST: ${dCm}cm")
                        setTextIfChanged(valAlign, "TAP ${matrixTapCount}/3")

                        when (matrixTapCount) {
                            0 -> {
                                setTextIfChanged(distIndicator, "1/3: SQUARE FRONT TO GREEN LINE, TAP LEFT LINE", Color.parseColor("#3FB950"))
                                setTextIfChanged(normalIndicator, "TAP VERTICAL LINE CLOSEST TO ASSET LEFT SIDE", Color.parseColor("#58A6FF"))
                                setTextIfChanged(centerIndicator, "TAP ↺ RE-SET LINE TO MOVE MATRIX", Color.parseColor("#8B949E"))
                            }
                            1 -> {
                                setTextIfChanged(distIndicator, "2/3: TAP VERTICAL LINE AT ASSET RIGHT SIDE", Color.parseColor("#E3B341"))
                                setTextIfChanged(normalIndicator, "LEFT LINE SET — NOW TAP OPPOSITE SIDE", Color.parseColor("#58A6FF"))
                                setTextIfChanged(centerIndicator, "TAP ↶ UNDO TAP TO RE-PICK LEFT LINE", Color.parseColor("#8B949E"))
                            }
                            else -> {
                                setTextIfChanged(distIndicator, "3/3: TAP HORIZONTAL LINE AT ASSET BACK EDGE", Color.parseColor("#E3B341"))
                                setTextIfChanged(normalIndicator, "WIDTH LOCKED: ${formatCm(boxUMax - boxUMin)}", Color.parseColor("#3FB950"))
                                setTextIfChanged(centerIndicator, "CENTER POINTER DROPS AUTOMATICALLY ON TAP 3", Color.parseColor("#8B949E"))
                            }
                        }
                    } else {
                        setTextIfChanged(distIndicator, "SCANNING FOR TABLE SURFACE...", Color.parseColor("#E3B341"))
                        setTextIfChanged(normalIndicator, "FACE ASSET FRONT WHILE TABLE LOCKS", Color.parseColor("#8B949E"))
                        setTextIfChanged(centerIndicator, "CROSSING LINE MATRIX DROPS AUTOMATICALLY", Color.parseColor("#8B949E"))
                    }
                } else {
                    val minDistCm = (computeCaptureDistanceBoundsM(0)[0] * 100f).roundToInt()
                    setTextIfChanged(valDist, "MIN: ${minDistCm}cm")
                    setTextIfChanged(valAlign, "H: ${formatCm(targetCenterY)}")
                    setTextIfChanged(
                        distIndicator,
                        "✓ CENTERED: ${formatCm(assetWidth)} × ${formatCm(assetDepth)} × ${formatCm(measuredAssetFullHeight)}",
                        Color.parseColor("#3FB950")
                    )
                    setTextIfChanged(normalIndicator, "DRAG L/R/F/B OR UP/DOWN FOR HEIGHT", Color.parseColor("#58A6FF"))
                    setTextIfChanged(centerIndicator, "TAP LOCK TO START · ↶ RE-TAP TO RE-PICK", Color.parseColor("#8B949E"))
                }
            }
            return
        }

        // ---------------------------------------------------------------------
        // STAGE 3: LOCKED 5-SHOT CARDINAL CAPTURE
        // ---------------------------------------------------------------------
        val anchor = centerAnchor ?: return
        if (anchor.trackingState != TrackingState.TRACKING) return

        val stablePose = getStabilizedAnchorPose(anchor.pose)
        val camPose = camera.pose
        val displayPose = camera.displayOrientedPose
        val upDotX = displayPose.xAxis[1]
        val upDotY = displayPose.yAxis[1]

        if (currentStepIdx >= sequence.size) {
            overlayView.updateCaptureSnapshot(frameVpMatrix, stablePose, camPose, 0f, 0, upDotX, upDotY, true)
            requestOverlayRedraw()
            return
        }

        val step = sequence[currentStepIdx]
        val centerOrbWorld = getCenterOrbWorld(stablePose)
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

        val rollDeg = Math.toDegrees(asin(upDotX.coerceIn(-1.0f, 1.0f).toDouble())).toFloat()

        val distBounds = computeCaptureDistanceBoundsM(currentStepIdx)
        val minOptDistCm = distBounds[0] * 100f
        val idealDistCm = distBounds[1] * 100f
        val maxOptDistCm = distBounds[2] * 100f
        val idealLowCm = (minOptDistCm + 1f).roundToInt()
        val idealHighCm = (idealDistCm * 1.15f).roundToInt().coerceAtLeast(idealLowCm + 8)
        val isDistanceOptimal = distCm in minOptDistCm..maxOptDistCm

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

        overlayView.updateCaptureSnapshot(
            vpMat = frameVpMatrix,
            anchorPose = stablePose,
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

            val uploadW = assetWidth.coerceIn(0.02f, 0.90f)
            val uploadH = measuredAssetFullHeight.coerceIn(0.02f, 1.10f)
            val uploadD = assetDepth.coerceIn(0.02f, 0.90f)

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
                        put("w", uploadW)
                        put("h", uploadH)
                        put("d", uploadD)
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
    // 60 FPS PROJECTED LINE MATRIX, 3-TAP EDGE SELECTION & 5-SHOT OVERLAY
    // =========================================================================
    private enum class EdgeHandle { NONE, LEFT, RIGHT, FRONT, BACK, HEIGHT }

    inner class OrbitalPointerOverlayView(context: Context) : View(context) {

        var isAligned = false
        var isDraggingHeight = false
        var isPinchingArms = false

        private val touchSlopPx = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
        private val edgeHitRadiusPx = 68f * resources.displayMetrics.density
        private var activeEdgeDrag = EdgeHandle.NONE
        private var touchDownX = 0f
        private var touchDownY = 0f
        private var dragStartHeight = 0f
        private var movedPastSlop = false

        // Cached screen coordinates of the 4 edge trim handles in Stage 2 (VERIFY_BOUNDS)
        private var handleLeftPt: PointF? = null
        private var handleRightPt: PointF? = null
        private var handleFrontPt: PointF? = null
        private var handleBackPt: PointF? = null
        private var handleOrbPt: PointF? = null

        private val scaleDetector = ScaleGestureDetector(
            context,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                    if (stage != RigStage.CAPTURE) return false
                    isPinchingArms = true
                    isDraggingHeight = false
                    hasManualArmOverride = true
                    alignStartTime = null
                    lastCountdownBeepSec = 0
                    return true
                }

                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    if (stage != RigStage.CAPTURE) return false
                    val sf = detector.scaleFactor.coerceIn(0.85f, 1.18f)
                    adjustArmScale(sf)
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
        private val invVpMatrix = FloatArray(16)
        private var hasInvVp = false
        private var snapAnchorPose: Pose? = null
        private var snapCamPose: Pose? = null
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

            if (stage == RigStage.CAPTURE) {
                scaleDetector.onTouchEvent(event)
                if (scaleDetector.isInProgress || event.pointerCount > 1) {
                    isDraggingHeight = false
                    return true
                }
            }

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    touchDownX = event.x
                    touchDownY = event.y
                    dragStartHeight = targetCenterY
                    movedPastSlop = false
                    isDraggingHeight = false
                    activeEdgeDrag = EdgeHandle.NONE

                    if (stage == RigStage.VERIFY_BOUNDS) {
                        var bestHandle = EdgeHandle.NONE
                        var bestDist = edgeHitRadiusPx

                        fun checkHandle(h: EdgeHandle, pt: PointF?) {
                            if (pt == null) return
                            val d = hypot(event.x - pt.x, event.y - pt.y)
                            if (d < bestDist) {
                                bestDist = d
                                bestHandle = h
                            }
                        }

                        checkHandle(EdgeHandle.LEFT, handleLeftPt)
                        checkHandle(EdgeHandle.RIGHT, handleRightPt)
                        checkHandle(EdgeHandle.FRONT, handleFrontPt)
                        checkHandle(EdgeHandle.BACK, handleBackPt)
                        checkHandle(EdgeHandle.HEIGHT, handleOrbPt)

                        activeEdgeDrag = bestHandle
                        if (bestHandle == EdgeHandle.HEIGHT) {
                            isDraggingHeight = true
                        }
                    }
                    return true
                }
                MotionEvent.ACTION_MOVE -> {
                    if (isPinchingArms) return true

                    if (!movedPastSlop && hypot(event.x - touchDownX, event.y - touchDownY) > touchSlopPx) {
                        movedPastSlop = true
                    }

                    // Stage 1 ignores drags so only intentional taps snap matrix lines
                    if (stage == RigStage.ALIGN_MATRIX) {
                        return true
                    }

                    // Stage 2: Direct tabletop ray-plane sliding of Left / Right / Front / Back handles
                    if (stage == RigStage.VERIFY_BOUNDS &&
                        activeEdgeDrag != EdgeHandle.NONE &&
                        activeEdgeDrag != EdgeHandle.HEIGHT
                    ) {
                        val bp = snapBaselinePose
                        if (bp != null && hasInvVp && width > 0 && height > 0) {
                            val pt3d = intersectScreenRayWithHorizontalPlane(
                                event.x, event.y, width.toFloat(), height.toFloat(), invVpMatrix, bp.ty()
                            )
                            if (pt3d != null) {
                                val uv = worldToBaselineUV(pt3d[0], pt3d[2], bp, baselineAzimuth)
                                val minSpan = 0.02f
                                when (activeEdgeDrag) {
                                    EdgeHandle.LEFT -> boxUMin = uv[0].coerceIn(-matrixHalfW - 0.15f, boxUMax - minSpan)
                                    EdgeHandle.RIGHT -> boxUMax = uv[0].coerceIn(boxUMin + minSpan, matrixHalfW + 0.15f)
                                    EdgeHandle.FRONT -> boxVMax = uv[1].coerceIn(boxVMin + minSpan, frontLineZ + 0.15f)
                                    EdgeHandle.BACK -> boxVMin = uv[1].coerceIn(frontLineZ - matrixDepth - 0.20f, boxVMax - minSpan)
                                    else -> {}
                                }
                                hasManualArmOverride = false
                                syncDimensionsFromBoxEdges()
                                updateScaleLabels()
                                invalidate()
                            }
                        }
                        return true
                    }

                    // Height drag (available in Stage 2 on orb/open area and in Stage 3 anywhere)
                    if (stage == RigStage.VERIFY_BOUNDS || stage == RigStage.CAPTURE) {
                        val dy = touchDownY - event.y
                        if (!isDraggingHeight && abs(dy) > touchSlopPx) {
                            isDraggingHeight = true
                            activeEdgeDrag = EdgeHandle.HEIGHT
                            alignStartTime = null
                            lastCountdownBeepSec = 0
                        }
                        if (isDraggingHeight && height > 0) {
                            val spanMeters = (max(armHalfX, armHalfZ) * 2.5f).coerceIn(0.18f, 0.65f)
                            val deltaMeters = (dy / (height * 0.65f)) * spanMeters
                            val rawH = (dragStartHeight + deltaMeters).coerceIn(0.010f, 0.55f)
                            targetCenterY = (rawH * 200f).roundToInt() / 200f
                            applyUpdatedOrbHeight()
                        }
                    }
                    return true
                }
                MotionEvent.ACTION_UP -> {
                    // Stage 1: Clean single tap directly snaps the closest Left / Right / Back matrix line
                    if (stage == RigStage.ALIGN_MATRIX && !movedPastSlop && isBaselinePlaced) {
                        val bp = snapBaselinePose
                        if (bp != null && hasInvVp && width > 0 && height > 0) {
                            val pt3d = intersectScreenRayWithHorizontalPlane(
                                event.x, event.y, width.toFloat(), height.toFloat(), invVpMatrix, bp.ty()
                            )
                            if (pt3d != null) {
                                val uv = worldToBaselineUV(pt3d[0], pt3d[2], bp, baselineAzimuth)
                                handleMatrixLineTap(uv[0], uv[1])
                            }
                        }
                    }
                    if (isDraggingHeight || isPinchingArms || activeEdgeDrag != EdgeHandle.NONE) {
                        isDraggingHeight = false
                        isPinchingArms = false
                        activeEdgeDrag = EdgeHandle.NONE
                        invalidate()
                    }
                    return true
                }
                MotionEvent.ACTION_CANCEL -> {
                    isDraggingHeight = false
                    isPinchingArms = false
                    activeEdgeDrag = EdgeHandle.NONE
                    invalidate()
                    return true
                }
            }
            return super.onTouchEvent(event)
        }

        fun updateBaselineSnapshot(vpMat: FloatArray, basePose: Pose?) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            hasInvVp = Matrix.invertM(invVpMatrix, 0, vpMatrix, 0)
            snapBaselinePose = basePose
            hasSnapshot = true
        }

        fun updateCaptureSnapshot(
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
            hasInvVp = Matrix.invertM(invVpMatrix, 0, vpMatrix, 0)
            snapAnchorPose = anchorPose
            snapCamPose = camPose
            snapDwellProgress = dwellProgress
            snapCountdownSec = countdownSec
            snapUpDotX = upDotX
            snapUpDotY = upDotY
            snapRollLevel = rollLevel
            hasSnapshot = true
        }

        private val matrixMinorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(65, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 1.7f
        }

        private val matrixMajorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(125, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
        }

        private val matrixCenterAxisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(170, 140, 200, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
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
            strokeWidth = 2.2f
            strokeCap = Paint.Cap.ROUND
        }

        private val baselineSubGuidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(115, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.6f
            strokeCap = Paint.Cap.ROUND
        }

        private val boxDiagonalPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(120, 63, 185, 80)
            style = Paint.Style.STROKE
            strokeWidth = 2.2f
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

        private val handleLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#0D1117")
            textSize = 22f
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
         * Draws a tabletop segment with homogeneous clip-space near-plane clipping so long
         * outward-projected matrix lines never pop out when one endpoint passes behind the camera.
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

        private fun drawEdgeHandle(canvas: Canvas, pt: PointF?, label: String, fillColor: Int, radius: Float = 17f) {
            if (pt == null) return
            nodeFillPaint.color = fillColor
            nodeStrokePaint.color = Color.WHITE
            canvas.drawCircle(pt.x, pt.y, radius, nodeFillPaint)
            canvas.drawCircle(pt.x, pt.y, radius, nodeStrokePaint)
            val ty = pt.y - (handleLabelPaint.descent() + handleLabelPaint.ascent()) * 0.5f
            canvas.drawText(label, pt.x, ty, handleLabelPaint)
        }

        /**
         * Draws the world-locked horizontal FRONT LINE plus the full 2cm crossing matrix
         * (vertical + horizontal lines projected outwards across the table) and highlights
         * any lines already tapped in Stage 1.
         */
        private fun drawProjectedCrossingMatrix(
            canvas: Canvas,
            basePose: Pose,
            screenW: Float,
            screenH: Float,
            dimmed: Boolean
        ) {
            val backZ = frontLineZ - matrixDepth
            val frontOverZ = frontLineZ + outwardOverhangM
            val nColsHalf = (matrixHalfW / matrixStepM).roundToInt()
            val nRows = (matrixDepth / matrixStepM).roundToInt()

            matrixMinorPaint.color = if (dimmed) Color.argb(32, 88, 166, 255) else Color.argb(72, 88, 166, 255)
            matrixMajorPaint.color = if (dimmed) Color.argb(55, 88, 166, 255) else Color.argb(130, 88, 166, 255)
            matrixCenterAxisPaint.color = if (dimmed) Color.argb(70, 140, 200, 255) else Color.argb(175, 140, 200, 255)

            // Vertical lines (front-to-back) crossing the horizontal lines and projecting past the baseline
            for (c in -nColsHalf..nColsHalf) {
                val u = c * matrixStepM
                val paint = when {
                    c == 0 -> matrixCenterAxisPaint
                    c % 3 == 0 -> matrixMajorPaint
                    else -> matrixMinorPaint
                }
                drawTableSegment(canvas, basePose, baselineAzimuth, u, backZ, u, frontOverZ, screenW, screenH, paint)
            }

            // Horizontal lines (left-to-right) parallel to FRONT LINE, crossing all vertical lines
            for (r in 1..nRows) {
                val v = frontLineZ - r * matrixStepM
                val paint = if (r % 3 == 0) matrixMajorPaint else matrixMinorPaint
                drawTableSegment(canvas, basePose, baselineAzimuth, -matrixHalfW, v, matrixHalfW, v, screenW, screenH, paint)
            }

            // Main glowing green FRONT LINE
            val glowAlpha = if (dimmed) 45 else 100
            val coreAlpha = if (dimmed) 150 else 255
            baselineGlowPaint.color = Color.argb(glowAlpha, 63, 185, 80)
            baselineCorePaint.color = Color.argb(coreAlpha, 63, 185, 80)
            drawTableSegment(canvas, basePose, baselineAzimuth, -matrixHalfW, frontLineZ, matrixHalfW, frontLineZ, screenW, screenH, baselineGlowPaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, -matrixHalfW, frontLineZ, matrixHalfW, frontLineZ, screenW, screenH, baselineCorePaint)

            if (!dimmed) {
                // Ruler ticks + outward FRONT arrow
                for (c in -nColsHalf..nColsHalf) {
                    if (c == 0) continue
                    val u = c * matrixStepM
                    val tickHalf = if (c % 3 == 0) 0.010f else 0.005f
                    drawTableSegment(canvas, basePose, baselineAzimuth, u, frontLineZ - tickHalf, u, frontLineZ + tickHalf, screenW, screenH, baselineTickPaint)
                }

                val tipZ = frontLineZ + 0.045f
                drawTableSegment(canvas, basePose, baselineAzimuth, 0f, frontLineZ, 0f, tipZ, screenW, screenH, baselineCorePaint)
                drawTableSegment(canvas, basePose, baselineAzimuth, 0f, tipZ, -0.014f, tipZ - 0.015f, screenW, screenH, baselineCorePaint)
                drawTableSegment(canvas, basePose, baselineAzimuth, 0f, tipZ, 0.014f, tipZ - 0.015f, screenW, screenH, baselineCorePaint)

                val labelRot = rotateByAzimuth(0f, 0f, tipZ + 0.020f, baselineAzimuth)
                val labelPt = projectPoint(
                    basePose.tx() + labelRot[0],
                    basePose.ty(),
                    basePose.tz() + labelRot[2],
                    screenW, screenH
                )
                if (labelPt != null) {
                    baselineTagPaint.color = Color.parseColor("#3FB950")
                    canvas.drawText("FRONT LINE", labelPt.x, labelPt.y + 8f, baselineTagPaint)
                }

                // Highlight tapped vertical side lines immediately in bright gold
                val goldColor = Color.parseColor("#F2CC60")
                fun highlightSideLine(uLine: Float, tag: String) {
                    baselineGlowPaint.color = Color.argb(115, 242, 204, 96)
                    baselineCorePaint.color = goldColor
                    drawTableSegment(canvas, basePose, baselineAzimuth, uLine, backZ, uLine, frontOverZ, screenW, screenH, baselineGlowPaint)
                    drawTableSegment(canvas, basePose, baselineAzimuth, uLine, backZ, uLine, frontOverZ, screenW, screenH, baselineCorePaint)

                    val wPt = baselineUVToWorld(uLine, basePose.ty(), frontLineZ + 0.018f, basePose, baselineAzimuth)
                    val sPt = projectPoint(wPt[0], wPt[1], wPt[2], screenW, screenH)
                    drawEdgeHandle(canvas, sPt, tag, goldColor, 16f)
                }

                if (matrixTapCount == 1) {
                    highlightSideLine(tappedSideU1, "S1")
                } else if (matrixTapCount >= 2) {
                    highlightSideLine(boxUMin, "L")
                    highlightSideLine(boxUMax, "R")
                }
            }
        }

        /**
         * Stage 2: Draws the 4 selected boundary lines on the matrix, corner diagonals meeting
         * at the exact calculated center (uMid, vMid), the automatic Center Pointer, and
         * draggable L / R / F / B handles for optional sub-2cm trimming.
         */
        private fun drawSelectedBoxAndAutoPointer(
            canvas: Canvas,
            basePose: Pose,
            screenW: Float,
            screenH: Float
        ) {
            val greenColor = Color.parseColor("#3FB950")
            val goldColor = Color.parseColor("#E3B341")

            fun drawEdge(h: EdgeHandle, lx0: Float, lz0: Float, lx1: Float, lz1: Float) {
                val active = (activeEdgeDrag == h)
                val c = if (active) goldColor else greenColor
                baselineGlowPaint.color = Color.argb(if (active) 125 else 85, Color.red(c), Color.green(c), Color.blue(c))
                baselineCorePaint.color = c
                drawTableSegment(canvas, basePose, baselineAzimuth, lx0, lz0, lx1, lz1, screenW, screenH, baselineGlowPaint)
                drawTableSegment(canvas, basePose, baselineAzimuth, lx0, lz0, lx1, lz1, screenW, screenH, baselineCorePaint)
            }

            drawEdge(EdgeHandle.LEFT, boxUMin, boxVMin, boxUMin, boxVMax)
            drawEdge(EdgeHandle.RIGHT, boxUMax, boxVMin, boxUMax, boxVMax)
            drawEdge(EdgeHandle.FRONT, boxUMin, boxVMax, boxUMax, boxVMax)
            drawEdge(EdgeHandle.BACK, boxUMin, boxVMin, boxUMax, boxVMin)

            // Corner diagonals crossing right at the calculated center
            drawTableSegment(canvas, basePose, baselineAzimuth, boxUMin, boxVMin, boxUMax, boxVMax, screenW, screenH, boxDiagonalPaint)
            drawTableSegment(canvas, basePose, baselineAzimuth, boxUMin, boxVMax, boxUMax, boxVMin, screenW, screenH, boxDiagonalPaint)

            val uMid = (boxUMin + boxUMax) * 0.5f
            val vMid = (boxVMin + boxVMax) * 0.5f

            fun projUV(u: Float, yOff: Float, v: Float): PointF? {
                val w = baselineUVToWorld(u, basePose.ty() + yOff, v, basePose, baselineAzimuth)
                return projectPoint(w[0], w[1], w[2], screenW, screenH)
            }

            handleLeftPt = projUV(boxUMin, 0f, vMid)
            handleRightPt = projUV(boxUMax, 0f, vMid)
            handleFrontPt = projUV(uMid, 0f, boxVMax)
            handleBackPt = projUV(uMid, 0f, boxVMin)

            fun handleColor(h: EdgeHandle) = if (activeEdgeDrag == h) Color.parseColor("#F2CC60") else greenColor
            fun handleR(h: EdgeHandle) = if (activeEdgeDrag == h) 22f else 17f

            drawEdgeHandle(canvas, handleLeftPt, "L", handleColor(EdgeHandle.LEFT), handleR(EdgeHandle.LEFT))
            drawEdgeHandle(canvas, handleRightPt, "R", handleColor(EdgeHandle.RIGHT), handleR(EdgeHandle.RIGHT))
            drawEdgeHandle(canvas, handleFrontPt, "F", handleColor(EdgeHandle.FRONT), handleR(EdgeHandle.FRONT))
            drawEdgeHandle(canvas, handleBackPt, "B", handleColor(EdgeHandle.BACK), handleR(EdgeHandle.BACK))

            // Automatic Center Pointer rising directly from exact (uMid, vMid)
            val basePt = projUV(uMid, 0f, vMid)
            val orbPt = projUV(uMid, targetCenterY, vMid)
            handleOrbPt = orbPt

            if (basePt != null && orbPt != null) {
                stemPaint.color = if (isDraggingHeight) goldColor else Color.parseColor("#58A6FF")
                stemPaint.strokeWidth = if (isDraggingHeight) 5.5f else 4.0f
                canvas.drawLine(basePt.x, basePt.y, orbPt.x, orbPt.y, stemPaint)
                canvas.drawCircle(basePt.x, basePt.y, 8f, centerOrbCorePaint)

                centerOrbRingPaint.color = if (isDraggingHeight) goldColor else greenColor
                canvas.drawCircle(orbPt.x, orbPt.y, 18f, centerOrbRingPaint)
                canvas.drawCircle(orbPt.x, orbPt.y, 7f, centerOrbCorePaint)

                if (isDraggingHeight) {
                    val liveMinM = computeCaptureDistanceBoundsM(0)[0]
                    drawAdjustPill(canvas, orbPt, "↕ H:${formatCm(targetCenterY)} · MIN ${formatCm(liveMinM)}", screenW)
                } else if (activeEdgeDrag != EdgeHandle.NONE) {
                    drawAdjustPill(canvas, orbPt, "BOX ${formatCm(assetWidth)} × ${formatCm(assetDepth)}", screenW)
                }
            }
        }

        /**
         * Stage 3: Locked 4-sided rectangular cardinal baselines on the table matching armHalfX / armHalfZ.
         */
        private fun drawLockedCardinalBaselines(
            canvas: Canvas,
            anchorPose: Pose,
            screenW: Float,
            screenH: Float,
            activeColor: Int
        ) {
            val halfSpanX = (armHalfX * 1.28f).coerceAtLeast(0.075f)
            val halfSpanZ = (armHalfZ * 1.28f).coerceAtLeast(0.075f)
            val tickOut = (min(armHalfX, armHalfZ) * 0.36f).coerceIn(0.022f, 0.08f)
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

            drawCardinalSide("front", -halfSpanX, armHalfZ, halfSpanX, armHalfZ, 0f, 1f)
            drawCardinalSide("right", armHalfX, -halfSpanZ, armHalfX, halfSpanZ, 1f, 0f)
            drawCardinalSide("back", -halfSpanX, -armHalfZ, halfSpanX, -armHalfZ, 0f, -1f)
            drawCardinalSide("left", -armHalfX, -halfSpanZ, -armHalfX, halfSpanZ, -1f, 0f)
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
            // STAGE 1: CROSSING 2cm MATRIX — TAP LEFT, RIGHT, BACK LINES DIRECTLY
            // =========================================================================
            if (stage == RigStage.ALIGN_MATRIX) {
                val bp = snapBaselinePose
                if (isBaselinePlaced && bp != null) {
                    drawProjectedCrossingMatrix(canvas, bp, screenW, screenH, dimmed = false)
                } else {
                    canvas.drawCircle(cx, cy, 16f, hudCrosshairPaint)
                    canvas.drawCircle(cx, cy, 3.5f, centerOrbCorePaint)
                }
                return
            }

            // =========================================================================
            // STAGE 2: TAPPED EDGES + EXACT COMPUTED CENTER POINTER + OPTIONAL TRIM
            // =========================================================================
            if (stage == RigStage.VERIFY_BOUNDS) {
                val bp = snapBaselinePose ?: return
                drawProjectedCrossingMatrix(canvas, bp, screenW, screenH, dimmed = true)
                drawSelectedBoxAndAutoPointer(canvas, bp, screenW, screenH)
                return
            }

            // =========================================================================
            // STAGE 3: LOCKED 5-SHOT RECTANGULAR CARDINAL CAPTURE RIG
            // =========================================================================
            val anchorPose = snapAnchorPose ?: return
            val centerOrb = getCenterOrbWorld(anchorPose)
            val greenColor = Color.parseColor("#3FB950")
            val activeRed = Color.parseColor("#F85149")
            val mutedGrey = Color.argb(140, 180, 195, 210)
            val activeColor = if (isAligned) greenColor else activeRed

            // 1. 4-Sided Rectangular Cardinal Baselines flat on table + elliptical level ring
            drawLockedCardinalBaselines(canvas, anchorPose, screenW, screenH, activeColor)

            val ringSteps = 40
            val equatorPts = arrayOfNulls<PointF>(ringSteps)
            for (i in 0 until ringSteps) {
                val ang = (2.0 * Math.PI * i / ringSteps).toFloat()
                val rot = rotateByAzimuth(cos(ang) * armHalfX, 0f, sin(ang) * armHalfZ, initialAzimuth)
                equatorPts[i] = projectPoint(
                    centerOrb[0] + rot[0],
                    centerOrb[1],
                    centerOrb[2] + rot[2],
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

            // 2. Non-active waypoint nodes (captured = green, pending = muted grey)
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

            // 3. Center Target Orb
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
                    drawAdjustPill(canvas, orbPt, "↔ ${formatCm(armHalfX)}×${formatCm(armHalfZ)} · MIN ${formatCm(liveMinM)}", screenW)
                }
            }

            // 4. Active Floating Waypoint Pointer + 3D Iron-Sight Line (or off-screen chevron)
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

            // 5. Center Bullseye Reticle + Live Horizon Roll-Level Bar + 3-Second Countdown HUD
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
