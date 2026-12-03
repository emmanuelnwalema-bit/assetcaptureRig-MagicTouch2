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

    private val debugLog = StringBuilder("App Initialized (60 FPS Orbital Pointers + Auto Mid-Height + Drag + Torch)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    private var currentStepIdx = 0
    private var isPointerPlaced = false
    private var isCapturing = false
    private var isBatchUploading = false
    private var isTorchEnabled = false
    private var lastFrame: Frame? = null
    private var centerAnchor: Anchor? = null
    private var trackedTablePlane: Plane? = null
    private var initialAzimuth = 0f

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

    // Reusable per-frame camera matrices
    private val frameViewMatrix = FloatArray(16)
    private val frameProjMatrix = FloatArray(16)
    private val frameVpMatrix = FloatArray(16)

    // =========================================================
    // ORBITAL CAPTURE DOME PARAMETERS (TRUE ASSET MID-HEIGHT)
    // =========================================================
    private var orbitRadius = 0.22f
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
        SequenceStep("front", "1. FRONT (0° LEVEL)", "ALIGN FRONT WAYPOINT", 0, 0),
        SequenceStep("hero_3_4", "2. HERO SEED (45° / 30° TILT)", "ORBIT 45° & RAISE 30°", 30, 45),
        SequenceStep("right", "3. RIGHT PROFILE (0° LEVEL)", "ORBIT 90° RIGHT (LEVEL)", 0, 90),
        SequenceStep("back_r", "4. REAR-RIGHT (30° TILT)", "ORBIT 135° & RAISE 30°", 30, 135),
        SequenceStep("back", "5. BACK VIEW (0° LEVEL)", "ORBIT 180° BACK (LEVEL)", 0, 180),
        SequenceStep("back_l", "6. REAR-LEFT (30° TILT)", "ORBIT 225° & RAISE 30°", 30, 225),
        SequenceStep("left", "7. LEFT PROFILE (0° LEVEL)", "ORBIT 270° LEFT (LEVEL)", 0, 270),
        SequenceStep("front_l", "8. FRONT-LEFT (30° TILT)", "ORBIT 315° & RAISE 30°", 30, 315),
        SequenceStep("top", "9. TOP OVERHEAD (90° DOWN)", "HOLD DIRECTLY OVERHEAD", 90, 0),
        SequenceStep("bottom", "10. UNDERSIDE (60° UP)", "AIM UPWARD AT ASSET BASE", -60, 0)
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

        actionButton.text = "DROP ASSET POINTER"

        setupTorchToggleButton()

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

        btnScaleUp.setOnClickListener { adjustOrbitRadius(1.14f) }
        btnScaleDown.setOnClickListener { adjustOrbitRadius(0.88f) }

        // Tap readout to step through fine height presets (or drag vertically anywhere on screen)
        scaleReadout.setOnClickListener {
            val nextIdx = heightPresets.indexOfFirst { it > targetCenterY + 0.004f }
            targetCenterY = heightPresets[if (nextIdx >= 0) nextIdx else 0]
            measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.02f, 0.85f)
            alignStartTime = null
            lastCountdownBeepSec = 0
            updateScaleLabels()
            requestOverlayRedraw()
            Toast.makeText(
                this,
                "Center Orb Height: ${formatCm(targetCenterY)} (Drag screen up/down to fine-tune)",
                Toast.LENGTH_SHORT
            ).show()
        }

        // Long-press readout to re-drop the center pointer on the table
        scaleReadout.setOnLongClickListener {
            if (capturedThumbnails.isEmpty()) {
                resetPointerPlacement()
            } else {
                AlertDialog.Builder(this)
                    .setTitle("Re-Drop Center Pointer?")
                    .setMessage("This moves the center anchor back to aiming mode (your captured plates stay saved).")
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
            centerAnchor?.detach()
            centerAnchor = null
        } catch (e: Exception) {}
    }

    // =========================================================================
    // LIVE ARCORE FLASHLIGHT (TORCH) API CONTROL
    // =========================================================================
    private fun setupTorchToggleButton() {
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

        val telemetryBox = valScale.parent as? LinearLayout
        if (telemetryBox != null) {
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = topMarginPx
            }
            telemetryBox.addView(torchToggleBtn, lp)
        } else {
            val lp = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            ).apply {
                topMargin = (118 * density).roundToInt()
                rightMargin = (12 * density).roundToInt()
            }
            rootLayout.addView(torchToggleBtn, lp)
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
                .setTitle("Orbital Pointer Capture Diagnostics")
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

    private fun adjustOrbitRadius(factor: Float) {
        orbitRadius = (orbitRadius * factor).coerceIn(0.10f, 1.40f)
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun updateScaleLabels() {
        val rCm = (orbitRadius * 100).roundToInt()
        scaleReadout.text = "ORBIT: ${rCm}cm | H: ${formatCm(targetCenterY)}"
        valScale.text = "ORBIT: ${rCm}cm"
    }

    private fun updateChecklistUI() {
        val sbL = StringBuilder()
        val sbR = StringBuilder()
        for (i in 0 until 5) {
            val icon = if (capturedThumbnails.containsKey(i)) "🟩" else if (i == currentStepIdx) "▶" else "⬜"
            sbL.append("$icon ${sequence[i].label.substring(3)}\n")
        }
        for (i in 5 until 10) {
            val icon = if (capturedThumbnails.containsKey(i)) "🟩" else if (i == currentStepIdx) "▶" else "⬜"
            sbR.append("$icon ${sequence[i].label.substring(3)}\n")
        }
        chkListLeft.text = sbL.toString().trimEnd()
        chkListRight.text = sbR.toString().trimEnd()

        val capturedCount = capturedThumbnails.size
        batchUploadBtn.text = if (capturedCount == 10) "UPLOAD ALL 10 PLATES TO MODAL" else "UPLOAD PLATES TO MODAL ($capturedCount/10)"
        batchUploadBtn.visibility = if (capturedCount > 0) View.VISIBLE else View.GONE
    }

    // =========================================================================
    // ANTI-CAKE-TOP DUAL-RING TABLE-PLANE GROUNDING + ONE-SHOT HEIGHT PROBE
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

    /**
     * One-shot height probe executed strictly when the user taps DROP ASSET POINTER.
     * Samples a 7x9 upward column over the pointer in ARCore's 16-bit depth map, filtered to a
     * tight 18cm horizontal cylinder above the anchor so background walls never skew the height.
     */
    private fun measureAssetHeightAtAnchor(
        frame: Frame,
        invVpMatrix: FloatArray,
        tableY: Float,
        anchorX: Float,
        anchorZ: Float
    ): Float {
        val sW = sceneView.width.toFloat()
        val sH = sceneView.height.toFloat()
        if (sW <= 0f || sH <= 0f) return 0f

        val cx = sW * 0.5f
        val cy = sH * 0.5f
        val minDim = min(sW, sH)
        val cylinderRadiusM = 0.18f

        var depthImg: Image? = null
        try {
            depthImg = frame.acquireDepthImage16Bits()
            val dW = depthImg.width
            val dH = depthImg.height
            val plane = depthImg.planes[0]
            val buf = plane.buffer
            val rowStride = plane.rowStride
            val pixStride = plane.pixelStride

            val cols = 7
            val rows = 9
            val viewPts = FloatArray(cols * rows * 2)
            val texPts = FloatArray(cols * rows * 2)
            var idx = 0
            for (r in 0 until rows) {
                val tY = r / (rows - 1f)
                // Bias upward from screen center (cy + 6% up to cy - 34%) where the object body rises
                val sy = (cy + (0.06f - 0.40f * tY) * minDim).coerceIn(8f, sH - 9f)
                for (c in 0 until cols) {
                    val tX = (c / (cols - 1f)) * 2f - 1f
                    val sx = (cx + tX * 0.14f * minDim).coerceIn(8f, sW - 9f)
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

            val heights = mutableListOf<Float>()
            for (i in 0 until (cols * rows)) {
                val dx = (texPts[i * 2] * dW).toInt().coerceIn(0, dW - 1)
                val dy = (texPts[i * 2 + 1] * dH).toInt().coerceIn(0, dH - 1)
                val off = dy * rowStride + dx * pixStride
                val lo = buf.get(off).toInt() and 0xFF
                val hi = buf.get(off + 1).toInt() and 0xFF
                val depthMm = lo or (hi shl 8)
                if (depthMm !in 80..2200) continue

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
                if (radialDist <= cylinderRadiusM && hAbove in 0.008f..0.75f) {
                    heights.add(hAbove)
                }
            }

            if (heights.size >= 4) {
                heights.sort()
                val p88 = heights[(heights.size * 0.88f).toInt().coerceAtMost(heights.lastIndex)]
                return p88.coerceIn(0.018f, 0.75f)
            }
        } catch (_: Throwable) {
        } finally {
            try { depthImg?.close() } catch (_: Exception) {}
        }

        // Sparse feature point cloud fallback if 16-bit depth isn't supported or ready
        try {
            val pc = frame.acquirePointCloud()
            val pBuf = pc.points
            val pCount = pBuf.remaining() / 4
            val pcHeights = mutableListOf<Float>()
            for (p in 0 until pCount) {
                if (pBuf.get(p * 4 + 3) < 0.20f) continue
                val px = pBuf.get(p * 4) - anchorX
                val py = pBuf.get(p * 4 + 1) - tableY
                val pz = pBuf.get(p * 4 + 2) - anchorZ
                if (py in 0.008f..0.70f && sqrt(px * px + pz * pz) <= cylinderRadiusM) {
                    pcHeights.add(py)
                }
            }
            pc.close()
            if (pcHeights.size >= 3) {
                pcHeights.sort()
                val p88 = pcHeights[(pcHeights.size * 0.88f).toInt().coerceAtMost(pcHeights.lastIndex)]
                return p88.coerceIn(0.018f, 0.70f)
            }
        } catch (_: Exception) {}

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
    // PHASE 1 -> PHASE 2: DROP POINTER + ONE-SHOT LITERAL MID-HEIGHT AUTO-FIT
    // =========================================================================
    private fun placeCenterPointer() {
        val frame = lastFrame ?: return
        val (tablePlane, tablePose) = resolveStrictTableSurface(frame)

        if (tablePlane == null || tablePose == null) {
            Toast.makeText(this, "Move phone slightly so the table surface locks first", Toast.LENGTH_SHORT).show()
            return
        }

        val tableY = tablePlane.centerPose.ty()
        val anchor = createStabilizedTableAnchor(tablePose.tx(), tableY, tablePose.tz())
        if (anchor == null) {
            Toast.makeText(this, "Table anchor not ready — move slightly", Toast.LENGTH_SHORT).show()
            return
        }

        centerAnchor?.detach()
        centerAnchor = anchor
        resetAnchorDamper(anchor.pose)

        val vMat = FloatArray(16)
        val pMat = FloatArray(16)
        val vpMat = FloatArray(16)
        val invVpMat = FloatArray(16)
        frame.camera.getViewMatrix(vMat, 0)
        frame.camera.getProjectionMatrix(pMat, 0, 0.03f, 50.0f)
        Matrix.multiplyMM(vpMat, 0, pMat, 0, vMat, 0)

        // Probe literal asset height once right over the anchor and place the orb at 50% mid-height
        var autoMeasured = false
        if (Matrix.invertM(invVpMat, 0, vpMat, 0)) {
            val detectedFullH = measureAssetHeightAtAnchor(
                frame = frame,
                invVpMatrix = invVpMat,
                tableY = tableY,
                anchorX = anchor.pose.tx(),
                anchorZ = anchor.pose.tz()
            )
            if (detectedFullH > 0.015f) {
                measuredAssetFullHeight = detectedFullH
                targetCenterY = (detectedFullH * 0.50f).coerceIn(0.012f, 0.45f)
                autoMeasured = true
            }
        }
        if (!autoMeasured) {
            measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.03f, 0.85f)
        }

        val camPose = frame.camera.pose
        val dx = camPose.tx() - anchor.pose.tx()
        val dy = camPose.ty() - (tableY + targetCenterY)
        val dz = camPose.tz() - anchor.pose.tz()

        // Lock Front (+Z) directly to your capture angle and seed orbitRadius from your standing distance
        initialAzimuth = atan2(dx, dz)
        val initialDist = sqrt(dx * dx + dy * dy + dz * dz)
        orbitRadius = initialDist.coerceIn(0.12f, 1.30f)

        isPointerPlaced = true
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0

        overlayView.updateLockedSnapshot(vpMat, anchor.pose, camPose, 0f, 0)

        actionButton.visibility = View.GONE
        scaleBar.visibility = View.VISIBLE
        previewScrollView.visibility = View.VISIBLE
        forceSnapBtn.visibility = View.VISIBLE
        forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx.coerceAtMost(sequence.lastIndex)].id.uppercase(Locale.US)}]"
        targetBadge.text = if (currentStepIdx < sequence.size) sequence[currentStepIdx].label else "✓ ALL 10 PLATES STORED"
        updateChecklistUI()
        updateScaleLabels()
        requestOverlayRedraw()

        val heightTag = if (autoMeasured) "Auto-H" else "Default-H"
        logDebug("✓ Pointer Dropped | Orbit: ${(orbitRadius * 100).roundToInt()}cm | $heightTag: ${formatCm(targetCenterY)} (Asset ~${formatCm(measuredAssetFullHeight)})")
        Toast.makeText(
            this,
            "Orb height: ${formatCm(targetCenterY)} — drag screen up/down to fine-tune",
            Toast.LENGTH_SHORT
        ).show()

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 140)
        } catch (e: Exception) {}
    }

    private fun resetPointerPlacement() {
        try { centerAnchor?.detach() } catch (_: Exception) {}
        centerAnchor = null
        hasStableAnchor = false
        isPointerPlaced = false
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0
        overlayView.isAligned = false

        actionButton.text = "DROP ASSET POINTER"
        actionButton.visibility = View.VISIBLE
        scaleBar.visibility = View.GONE
        forceSnapBtn.visibility = View.GONE
        requestOverlayRedraw()
        Toast.makeText(this, "Aim at asset base and tap DROP ASSET POINTER", Toast.LENGTH_SHORT).show()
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

    private fun getMarkerRadius(): Float {
        return (orbitRadius * 0.38f).coerceIn(0.055f, 0.52f)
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

        if (!isPointerPlaced) {
            val (tablePlane, tablePose) = resolveStrictTableSurface(frame)
            overlayView.updatePreLockSnapshot(frameVpMatrix, tablePose)
            requestOverlayRedraw()

            if (shouldUpdateHud) {
                lastHudUpdateMs = now
                if (tablePlane != null && tablePose != null) {
                    val cp = camera.pose
                    val dCm = (sqrt(
                        (cp.tx() - tablePose.tx()).pow(2) +
                            (cp.ty() - tablePose.ty()).pow(2) +
                            (cp.tz() - tablePose.tz()).pow(2)
                    ) * 100f).roundToInt()
                    setTextIfChanged(valDist, "DIST: ${dCm}cm")
                    setTextIfChanged(valAlign, "H: ${formatCm(targetCenterY)}")
                    setTextIfChanged(distIndicator, "◎ AIM POINTER AT ASSET BASE — TAP DROP", Color.parseColor("#3FB950"))
                    setTextIfChanged(normalIndicator, "AUTO-MEASURES ASSET MID-HEIGHT ON DROP", Color.parseColor("#58A6FF"))
                    setTextIfChanged(centerIndicator, "DRAG UP/DOWN ANYTIME TO ADJUST ORB HEIGHT", Color.parseColor("#8B949E"))
                } else {
                    setTextIfChanged(distIndicator, "SCANNING FOR TABLE SURFACE...", Color.parseColor("#E3B341"))
                    setTextIfChanged(normalIndicator, "SWEEP PHONE SLOWLY OVER TABLE", Color.parseColor("#8B949E"))
                    setTextIfChanged(centerIndicator, "CENTERING: --°", Color.parseColor("#8B949E"))
                }
            }
            return
        }

        val anchor = centerAnchor ?: return
        if (anchor.trackingState != TrackingState.TRACKING) return

        val stablePose = getStabilizedAnchorPose(anchor.pose)
        val camPose = camera.pose

        if (currentStepIdx >= sequence.size) {
            overlayView.updateLockedSnapshot(frameVpMatrix, stablePose, camPose, 0f, 0)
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

        // Closer minimum capture distance (down to 8cm) for richer surface detail
        val minOptDistCm = (orbitRadius * 0.55f * 100f).coerceAtLeast(8f)
        val maxOptDistCm = (orbitRadius * 1.35f * 100f).coerceAtLeast(24f)
        val idealLowCm = (orbitRadius * 0.70f * 100f).coerceAtLeast(10f).roundToInt()
        val idealHighCm = (orbitRadius * 1.15f * 100f).roundToInt()
        val isDistanceOptimal = distCm in minOptDistCm..maxOptDistCm

        // 2° hold hysteresis while the 3-second countdown is active prevents minor hand tremors resetting it
        val isHolding = alignStartTime != null
        val angleTol = if (isHolding) 14.0f else 12.0f
        val isWaypointAligned = orbitAngleErr <= angleTol
        val isCentered = centAngleErr <= angleTol

        val actualTiltDeg = Math.toDegrees(asin((-camForward[1]).coerceIn(-1.0f, 1.0f).toDouble())).roundToInt()
        val isReadyToCapture = isWaypointAligned && isCentered && isDistanceOptimal && !overlayView.isDraggingHeight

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

        overlayView.updateLockedSnapshot(frameVpMatrix, stablePose, camPose, snapProgress, countdownSec)
        requestOverlayRedraw()

        if (shouldUpdateHud || countdownSec != lastHudCountdownSec) {
            lastHudUpdateMs = now
            lastHudCountdownSec = countdownSec
            setTextIfChanged(valDist, "DIST: ${distCm.roundToInt()}cm")
            setTextIfChanged(valAlign, "TILT: ${actualTiltDeg}° [${step.targetTilt}°]")

            if (distCm < minOptDistCm) {
                setTextIfChanged(distIndicator, "⚠️ TOO CLOSE (${distCm.roundToInt()}cm) — BACK TO ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#F85149"))
            } else if (distCm > maxOptDistCm) {
                setTextIfChanged(distIndicator, "MOVE CLOSER (${distCm.roundToInt()}cm) — AIM ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#E3B341"))
            } else {
                setTextIfChanged(distIndicator, "✓ DETAIL DISTANCE: ${distCm.roundToInt()}cm (SHARP)", Color.parseColor("#3FB950"))
            }

            if (countdownSec > 0) {
                setTextIfChanged(normalIndicator, "✓ LOCKED — HOLD STEADY (${countdownSec}s)", Color.parseColor("#3FB950"))
                setTextIfChanged(centerIndicator, "CAPTURING SHARP PLATE IN ${countdownSec}...", Color.parseColor("#3FB950"))
            } else {
                if (isWaypointAligned) {
                    setTextIfChanged(normalIndicator, "✓ POINTER #${currentStepIdx + 1} ALIGNED (${String.format(Locale.US, "%.1f", orbitAngleErr)}°)", Color.parseColor("#3FB950"))
                } else {
                    setTextIfChanged(normalIndicator, "MOVE TOWARD POINTER #${currentStepIdx + 1} (DEV: ${String.format(Locale.US, "%.1f", orbitAngleErr)}°)", Color.parseColor("#F85149"))
                }

                if (isCentered) {
                    setTextIfChanged(centerIndicator, "✓ CENTER ORB LOCKED (OFFSET: ${String.format(Locale.US, "%.1f", centAngleErr)}°)", Color.parseColor("#3FB950"))
                } else {
                    setTextIfChanged(centerIndicator, "LINE UP POINTER OVER CENTER ORB (${String.format(Locale.US, "%.1f", centAngleErr)}°)", Color.parseColor("#8B949E"))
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
                                    targetBadge.text = "✓ ALL 10 PLATES STORED LOCALLY"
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

            val estWidth = (orbitRadius * 0.65f).coerceIn(0.06f, 1.0f)
            val estHeight = measuredAssetFullHeight.coerceIn(0.02f, 0.85f)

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
    // 60 FPS FLOATING 3D POINTER, LIVE HEIGHT DRAG & 3-SECOND COUNTDOWN HUD
    // =========================================================================
    inner class OrbitalPointerOverlayView(context: Context) : View(context) {

        var isAligned = false
        var isDraggingHeight = false

        private val touchSlopPx = ViewConfiguration.get(context).scaledTouchSlop.toFloat()
        private var dragStartY = 0f
        private var dragStartHeight = 0f

        private var hasSnapshot = false
        private val vpMatrix = FloatArray(16)
        private var snapAnchorPose: Pose? = null
        private var snapCamPose: Pose? = null
        private var snapHitPose: Pose? = null
        private var snapDwellProgress = 0f
        private var snapCountdownSec = 0

        private val scratchClipVec = FloatArray(4)
        private val scratchWorldVec = FloatArray(4)
        private val dwellArcRect = RectF()
        private val timerBadgeRect = RectF()
        private val dragBadgeRect = RectF()
        private val arrowPath = Path()

        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (fullPreviewLayout.visibility == View.VISIBLE) return false

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    dragStartY = event.y
                    dragStartHeight = targetCenterY
                    isDraggingHeight = false
                    return true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dy = dragStartY - event.y
                    if (!isDraggingHeight && abs(dy) > touchSlopPx) {
                        isDraggingHeight = true
                        alignStartTime = null
                        lastCountdownBeepSec = 0
                    }
                    if (isDraggingHeight && height > 0) {
                        // Adaptive vertical drag sensitivity: ultra-fine up close, wider range when stepped back
                        val spanMeters = (orbitRadius * 1.15f).coerceIn(0.22f, 0.70f)
                        val deltaMeters = (dy / (height * 0.65f)) * spanMeters
                        val rawH = (dragStartHeight + deltaMeters).coerceIn(0.010f, 0.55f)
                        // Snap to clean 0.5cm increments
                        targetCenterY = (rawH * 200f).roundToInt() / 200f
                        measuredAssetFullHeight = (targetCenterY * 2.0f).coerceIn(0.02f, 0.85f)
                        updateScaleLabels()
                        invalidate()
                    }
                    return true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (isDraggingHeight) {
                        isDraggingHeight = false
                        invalidate()
                    }
                    return true
                }
            }
            return super.onTouchEvent(event)
        }

        fun updatePreLockSnapshot(vpMat: FloatArray, hitPose: Pose?) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapHitPose = hitPose
            hasSnapshot = true
        }

        fun updateLockedSnapshot(
            vpMat: FloatArray,
            anchorPose: Pose,
            camPose: Pose,
            dwellProgress: Float,
            countdownSec: Int
        ) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapAnchorPose = anchorPose
            snapCamPose = camPose
            snapDwellProgress = dwellProgress
            snapCountdownSec = countdownSec
            hasSnapshot = true
        }

        private val groundRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(150, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
        }

        private val frontTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            style = Paint.Style.STROKE
            strokeWidth = 5.0f
            strokeCap = Paint.Cap.ROUND
        }

        private val orbitRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(75, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.2f
        }

        private val upperOrbitRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(55, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.0f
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

        private val hudCrosshairPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(135, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 3.0f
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
            textSize = 28f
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

        private fun drawDragHeightPill(canvas: Canvas, anchorPt: PointF, screenW: Float) {
            val label = "↕ H: ${formatCm(targetCenterY)}"
            val pillW = 190f
            val pillH = 48f
            val left = (anchorPt.x + 28f).coerceAtMost(screenW - pillW - 16f)
            val top = anchorPt.y - pillH * 0.5f
            dragBadgeRect.set(left, top, left + pillW, top + pillH)

            canvas.drawRoundRect(dragBadgeRect, 14f, 14f, timerBadgeBgPaint)
            timerBadgeBorderPaint.color = Color.parseColor("#E3B341")
            canvas.drawRoundRect(dragBadgeRect, 14f, 14f, timerBadgeBorderPaint)
            val ty = dragBadgeRect.centerY() - (dragTextPaint.descent() + dragTextPaint.ascent()) * 0.5f
            canvas.drawText(label, dragBadgeRect.centerX(), ty, dragTextPaint)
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
            // PHASE 1: 60 FPS TABLE POINTER PLACEMENT
            // =========================================================================
            if (!isPointerPlaced) {
                canvas.drawCircle(cx, cy, 18f, hudCrosshairPaint)
                canvas.drawCircle(cx, cy, 4f, centerOrbCorePaint)

                val hp = snapHitPose ?: return
                val outerR = 0.055f
                val innerR = 0.015f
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
                groundRingPaint.strokeWidth = 4.5f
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
                        drawDragHeightPill(canvas, tipPt, screenW)
                    }
                }
                return
            }

            // =========================================================================
            // PHASE 2: FLOATING 3D ORBITAL DOME & IRON-SIGHT WAYPOINT POINTERS
            // =========================================================================
            val anchorPose = snapAnchorPose ?: return
            val centerOrb = getCenterOrbWorld(anchorPose)
            val markerR = getMarkerRadius()

            // 1. Ground ring + canonical front chevron + orbital rings
            val groundY = anchorPose.ty()
            val ringSteps = 40
            val groundPts = arrayOfNulls<PointF>(ringSteps)
            val equatorPts = arrayOfNulls<PointF>(ringSteps)
            val upperPts = arrayOfNulls<PointF>(ringSteps)

            val cos30 = cos(Math.toRadians(30.0)).toFloat()
            val sin30 = sin(Math.toRadians(30.0)).toFloat()
            val upperR = markerR * cos30
            val upperY = centerOrb[1] + markerR * sin30

            for (i in 0 until ringSteps) {
                val ang = (2.0 * Math.PI * i / ringSteps).toFloat()
                val lx = cos(ang); val lz = sin(ang)
                val rot = rotateByAzimuth(lx, 0f, lz, initialAzimuth)
                groundPts[i] = projectPoint(anchorPose.tx() + rot[0] * markerR, groundY, anchorPose.tz() + rot[2] * markerR, screenW, screenH)
                equatorPts[i] = projectPoint(centerOrb[0] + rot[0] * markerR, centerOrb[1], centerOrb[2] + rot[2] * markerR, screenW, screenH)
                upperPts[i] = projectPoint(centerOrb[0] + rot[0] * upperR, upperY, centerOrb[2] + rot[2] * upperR, screenW, screenH)
            }

            groundRingPaint.color = Color.argb(110, 88, 166, 255)
            groundRingPaint.strokeWidth = 3.0f
            for (i in 0 until ringSteps) {
                val next = (i + 1) % ringSteps
                val g0 = groundPts[i]; val g1 = groundPts[next]
                if (g0 != null && g1 != null) canvas.drawLine(g0.x, g0.y, g1.x, g1.y, groundRingPaint)

                val e0 = equatorPts[i]; val e1 = equatorPts[next]
                if (e0 != null && e1 != null && i % 2 == 0) canvas.drawLine(e0.x, e0.y, e1.x, e1.y, orbitRingPaint)

                val u0 = upperPts[i]; val u1 = upperPts[next]
                if (u0 != null && u1 != null && i % 2 == 0) canvas.drawLine(u0.x, u0.y, u1.x, u1.y, upperOrbitRingPaint)
            }

            // Front (+Z) directional chevron on the ground ring
            val fBase = rotateByAzimuth(0f, 0f, markerR * 0.85f, initialAzimuth)
            val fTip = rotateByAzimuth(0f, 0f, markerR * 1.22f, initialAzimuth)
            val fLeft = rotateByAzimuth(-markerR * 0.14f, 0f, markerR * 1.04f, initialAzimuth)
            val fRight = rotateByAzimuth(markerR * 0.14f, 0f, markerR * 1.04f, initialAzimuth)
            val pFBase = projectPoint(anchorPose.tx() + fBase[0], groundY, anchorPose.tz() + fBase[2], screenW, screenH)
            val pFTip = projectPoint(anchorPose.tx() + fTip[0], groundY, anchorPose.tz() + fTip[2], screenW, screenH)
            val pFLeft = projectPoint(anchorPose.tx() + fLeft[0], groundY, anchorPose.tz() + fLeft[2], screenW, screenH)
            val pFRight = projectPoint(anchorPose.tx() + fRight[0], groundY, anchorPose.tz() + fRight[2], screenW, screenH)
            if (pFBase != null && pFTip != null) {
                canvas.drawLine(pFBase.x, pFBase.y, pFTip.x, pFTip.y, frontTickPaint)
                if (pFLeft != null) canvas.drawLine(pFTip.x, pFTip.y, pFLeft.x, pFLeft.y, frontTickPaint)
                if (pFRight != null) canvas.drawLine(pFTip.x, pFTip.y, pFRight.x, pFRight.y, frontTickPaint)
            }

            val baseCenterPt = projectPoint(anchorPose.tx(), groundY, anchorPose.tz(), screenW, screenH)
            val orbPt = projectPoint(centerOrb[0], centerOrb[1], centerOrb[2], screenW, screenH)
            if (baseCenterPt != null && orbPt != null) {
                stemPaint.color = if (isDraggingHeight) goldColor else Color.argb(170, 88, 166, 255)
                stemPaint.strokeWidth = if (isDraggingHeight) 5.5f else 3.0f
                canvas.drawLine(baseCenterPt.x, baseCenterPt.y, orbPt.x, orbPt.y, stemPaint)
                canvas.drawCircle(baseCenterPt.x, baseCenterPt.y, 6f, pointerDiskPaint)
            }

            // 2. Non-active orbital waypoint nodes (captured = green, pending = muted grey)
            val greenColor = Color.parseColor("#3FB950")
            val activeRed = Color.parseColor("#F85149")
            val mutedGrey = Color.argb(140, 180, 195, 210)

            for (i in sequence.indices) {
                if (i == currentStepIdx) continue
                val dir = getWaypointWorldDirection(i)
                val wx = centerOrb[0] + dir[0] * markerR
                val wy = centerOrb[1] + dir[1] * markerR
                val wz = centerOrb[2] + dir[2] * markerR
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
                    isDraggingHeight -> goldColor
                    isAligned -> greenColor
                    else -> Color.parseColor("#58A6FF")
                }
                canvas.drawCircle(orbPt.x, orbPt.y, 18f, centerOrbRingPaint)
                canvas.drawCircle(orbPt.x, orbPt.y, 6.5f, centerOrbCorePaint)
                if (isDraggingHeight) {
                    drawDragHeightPill(canvas, orbPt, screenW)
                }
            }

            // 4. Active Floating Waypoint Pointer + 3D Iron-Sight Line (or off-screen chevron)
            if (currentStepIdx < sequence.size) {
                val activeDir = getWaypointWorldDirection(currentStepIdx)
                val awx = centerOrb[0] + activeDir[0] * markerR
                val awy = centerOrb[1] + activeDir[1] * markerR
                val awz = centerOrb[2] + activeDir[2] * markerR

                val activeColor = if (isAligned) greenColor else activeRed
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

            // 5. Center Bullseye Reticle + Visible 3-Second Anti-Blur Countdown Ring & Badge
            val reticleR = 64f
            hudCrosshairPaint.color = if (isAligned) greenColor else Color.argb(145, 255, 255, 255)
            hudCrosshairPaint.strokeWidth = if (isAligned) 4.5f else 3.0f
            canvas.drawCircle(cx, cy, reticleR, hudCrosshairPaint)
            canvas.drawCircle(cx, cy, 8f, hudCrosshairPaint)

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
