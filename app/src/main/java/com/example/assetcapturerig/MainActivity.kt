package com.example.assetcapturerig

import android.content.Context
import android.content.res.AssetFileDescriptor
import android.graphics.*
import android.media.AudioManager
import android.media.ToneGenerator
import android.opengl.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import android.view.PixelCopy
import android.view.SurfaceView
import android.view.View
import android.widget.*
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.google.ar.core.Anchor
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.TrackingState
import io.github.sceneview.ar.ARSceneView
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.ArrayDeque
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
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

    private val debugLog = StringBuilder("App Initialized (60 FPS Orbital Pointers + MagicTouch Canonical Front)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    // =========================================================
    // ONE-SHOT MAGICTOUCH ENGINE (CANONICAL FRONT ORIENTATION ONLY)
    // =========================================================
    private val mlExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    @Volatile private var magicTouchInterpreter: Interpreter? = null
    private val magicTouchAssetName = "magic_touch.tflite"

    private var mtInH = 512
    private var mtInW = 512
    private var mtInC = 4
    private var mtInType = DataType.FLOAT32
    private var mtOutShape = intArrayOf(1, 512, 512, 1)
    private var mtOutType = DataType.FLOAT32
    private var mtInputBuf: ByteBuffer? = null
    private var mtOutputBuf: ByteBuffer? = null
    private var mtPixelBuf: IntArray? = null
    private var mtFloatInput: FloatArray? = null
    private var mtFloatOutput: FloatArray? = null
    private var mtLetterboxBmp: Bitmap? = null
    private var mtLetterboxCanvas: Canvas? = null

    private var currentStepIdx = 0
    private var isPointerPlaced = false
    private var isCapturing = false
    private var isBatchUploading = false
    private var lastFrame: Frame? = null
    private var centerAnchor: Anchor? = null
    private var trackedTablePlane: Plane? = null
    private var initialAzimuth = 0f
    private var alignStartTime: Long? = null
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
    // ORBITAL CAPTURE DOME PARAMETERS (SCALES FROM EARBUDS TO CAKES)
    // =========================================================
    private var orbitRadius = 0.34f
    private val heightPresets = floatArrayOf(0.05f, 0.10f, 0.16f, 0.24f, 0.35f)
    private var heightPresetIdx = 1
    private var targetCenterY = heightPresets[heightPresetIdx]

    private val capturedThumbnails = mutableMapOf<Int, Bitmap>()
    private val previewCardViews = mutableListOf<ImageView>()

    data class SequenceStep(
        val id: String,
        val label: String,
        val hint: String,
        val targetTilt: Int,
        val targetOrbit: Int
    )

    private data class LetterboxSpec(
        val drawW: Int,
        val drawH: Int,
        val padX: Int,
        val padY: Int
    )

    private data class OrientationResult(
        val headingRad: Float,
        val isCircular: Boolean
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

        initMagicTouchModel()

        overlayView = OrbitalPointerOverlayView(this)
        rootLayout.addView(overlayView, 1)

        buildThumbnailStrip()

        // Pure 60 FPS ARCore SLAM + horizontal plane tracking (no continuous ML or depth overhead)
        sceneView.sessionConfiguration = { _, config ->
            config.focusMode = Config.FocusMode.AUTO
            config.planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
            config.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            config.depthMode = Config.DepthMode.DISABLED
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

        // Tap readout to cycle Center Target Orb height (flat gadgets -> tall bottles -> cakes)
        scaleReadout.setOnClickListener {
            heightPresetIdx = (heightPresetIdx + 1) % heightPresets.size
            targetCenterY = heightPresets[heightPresetIdx]
            updateScaleLabels()
            requestOverlayRedraw()
            Toast.makeText(
                this,
                "Center Orb Height: ${(targetCenterY * 100).roundToInt()}cm (Long-press to re-drop pointer)",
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

    override fun onDestroy() {
        super.onDestroy()
        try {
            centerAnchor?.detach()
            centerAnchor = null
            mlExecutor.execute {
                try { magicTouchInterpreter?.close() } catch (_: Exception) {}
                magicTouchInterpreter = null
                try { mtLetterboxBmp?.recycle() } catch (_: Exception) {}
                mtLetterboxBmp = null
            }
            mlExecutor.shutdown()
        } catch (e: Exception) {}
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
                .setTitle("Orbital Pointer + MagicTouch Front Diagnostics")
                .setView(sv)
                .setPositiveButton("OK", null)
                .setNeutralButton("Clear") { _, _ -> debugLog.clear() }
                .show()
        }
    }

    private fun computeLetterboxSpec(sW: Int, sH: Int): LetterboxSpec {
        val scale = min(mtInW.toFloat() / sW.toFloat(), mtInH.toFloat() / sH.toFloat())
        val drawW = (sW * scale).roundToInt().coerceIn(32, mtInW)
        val drawH = (sH * scale).roundToInt().coerceIn(32, mtInH)
        val padX = (mtInW - drawW) / 2
        val padY = (mtInH - drawH) / 2
        return LetterboxSpec(drawW, drawH, padX, padY)
    }

    private fun initMagicTouchModel() {
        mlExecutor.execute {
            try {
                logDebug("Loading $magicTouchAssetName on CPU-XNNPACK (Orientation Only)...")
                val fd: AssetFileDescriptor = assets.openFd(magicTouchAssetName)
                val inputStream = FileInputStream(fd.fileDescriptor)
                val fileChannel = inputStream.channel
                val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)

                val options = Interpreter.Options().apply {
                    setNumThreads(4)
                    setUseXNNPACK(true)
                }
                val interp = Interpreter(modelBuffer, options)

                val inTensor = interp.getInputTensor(0)
                val inShape = inTensor.shape()
                mtInH = if (inShape.size >= 3) inShape[1] else 512
                mtInW = if (inShape.size >= 3) inShape[2] else 512
                mtInC = if (inShape.size >= 4) inShape[3] else 4
                mtInType = inTensor.dataType()

                val outTensor = interp.getOutputTensor(0)
                mtOutShape = outTensor.shape()
                mtOutType = outTensor.dataType()

                mtInputBuf = ByteBuffer.allocateDirect(inTensor.numBytes()).order(ByteOrder.nativeOrder())
                mtOutputBuf = ByteBuffer.allocateDirect(outTensor.numBytes()).order(ByteOrder.nativeOrder())
                mtPixelBuf = IntArray(mtInW * mtInH)

                if (mtInType == DataType.FLOAT32) {
                    mtFloatInput = FloatArray(mtInW * mtInH * mtInC)
                }
                if (mtOutType == DataType.FLOAT32) {
                    var outElems = 1
                    for (d in mtOutShape) outElems *= d
                    mtFloatOutput = FloatArray(outElems)
                }

                mtLetterboxBmp = Bitmap.createBitmap(mtInW, mtInH, Bitmap.Config.ARGB_8888)
                mtLetterboxCanvas = Canvas(mtLetterboxBmp!!)

                magicTouchInterpreter = interp
                logDebug("✓ MagicTouch Ready [CPU-XNNPACK]! In:${inShape.contentToString()} Out:${mtOutShape.contentToString()}")
            } catch (e: Exception) {
                logDebug("❌ MagicTouch Load Failed: ${e.javaClass.simpleName}: ${e.message}")
            }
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
                    gravity = android.view.Gravity.BOTTOM
                }
                text = "${i + 1}"
                textSize = 9f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor("#B30D1117"))
                gravity = android.view.Gravity.CENTER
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
        orbitRadius = (orbitRadius * factor).coerceIn(0.20f, 1.40f)
        updateScaleLabels()
        requestOverlayRedraw()
    }

    private fun updateScaleLabels() {
        val rCm = (orbitRadius * 100).roundToInt()
        val hCm = (targetCenterY * 100).roundToInt()
        scaleReadout.text = "ORBIT: ${rCm}cm | H: ${hCm}cm"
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
    // ANTI-CAKE-TOP DUAL-RING TABLE-PLANE GROUNDING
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

    private fun projectWorldToScreen(
        wx: Float, wy: Float, wz: Float,
        vpMat: FloatArray,
        screenW: Float, screenH: Float
    ): PointF? {
        val clip = FloatArray(4)
        Matrix.multiplyMV(clip, 0, vpMat, 0, floatArrayOf(wx, wy, wz, 1.0f), 0)
        val w = clip[3]
        if (w <= 0.01f) return null
        val ndcX = clip[0] / w
        val ndcY = clip[1] / w
        val sx = (ndcX * 0.5f + 0.5f) * screenW
        val sy = (-ndcY * 0.5f + 0.5f) * screenH
        return PointF(sx, sy)
    }

    // =========================================================================
    // PHASE 1 -> PHASE 2: DROP POINTER + ONE-SHOT MAGICTOUCH FRONT ALIGNMENT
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

        val camPose = frame.camera.pose
        val dx = camPose.tx() - anchor.pose.tx()
        val dy = camPose.ty() - (tableY + targetCenterY)
        val dz = camPose.tz() - anchor.pose.tz()

        // Immediately seed Front (+Z) toward camera & orbitRadius from standing distance
        val initialCamAzimuth = atan2(dx, dz)
        initialAzimuth = initialCamAzimuth
        val initialDist = sqrt(dx * dx + dy * dy + dz * dz)
        orbitRadius = initialDist.coerceIn(0.24f, 1.30f)

        isPointerPlaced = true
        alignStartTime = null

        val vMat = FloatArray(16)
        val pMat = FloatArray(16)
        val vpMat = FloatArray(16)
        val invVpMat = FloatArray(16)
        frame.camera.getViewMatrix(vMat, 0)
        frame.camera.getProjectionMatrix(pMat, 0, 0.05f, 50.0f)
        Matrix.multiplyMM(vpMat, 0, pMat, 0, vMat, 0)
        val hasInvVp = Matrix.invertM(invVpMat, 0, vpMat, 0)

        overlayView.updateLockedSnapshot(vpMat, anchor.pose, camPose, 0f)

        // Fire one-shot MagicTouch pass strictly to snap initialAzimuth to the asset's canonical front
        if (hasInvVp && magicTouchInterpreter != null) {
            val sW = sceneView.width.toFloat()
            val sH = sceneView.height.toFloat()
            val orbScreen = projectWorldToScreen(
                anchor.pose.tx(),
                tableY + targetCenterY * 0.55f,
                anchor.pose.tz(),
                vpMat, sW, sH
            )
            runMagicTouchCanonicalFrontAlign(
                invVpMatrix = invVpMat,
                tableY = tableY,
                camX = camPose.tx(),
                camZ = camPose.tz(),
                fallbackAzimuth = initialCamAzimuth,
                secondaryPromptX = (orbScreen?.x ?: (sW * 0.5f)).coerceIn(sW * 0.12f, sW * 0.88f),
                secondaryPromptY = (orbScreen?.y ?: (sH * 0.45f)).coerceIn(sH * 0.12f, sH * 0.88f)
            )
        }

        actionButton.visibility = View.GONE
        scaleBar.visibility = View.VISIBLE
        previewScrollView.visibility = View.VISIBLE
        forceSnapBtn.visibility = View.VISIBLE
        forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx.coerceAtMost(sequence.lastIndex)].id.uppercase(Locale.US)}]"
        targetBadge.text = if (currentStepIdx < sequence.size) sequence[currentStepIdx].label else "✓ ALL 10 PLATES STORED"
        updateChecklistUI()
        updateScaleLabels()
        requestOverlayRedraw()

        logDebug("✓ Pointer Dropped | Orbit: ${(orbitRadius * 100).roundToInt()}cm | Center H: ${(targetCenterY * 100).roundToInt()}cm")

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 140)
        } catch (e: Exception) {}
    }

    private fun runMagicTouchCanonicalFrontAlign(
        invVpMatrix: FloatArray,
        tableY: Float,
        camX: Float,
        camZ: Float,
        fallbackAzimuth: Float,
        secondaryPromptX: Float,
        secondaryPromptY: Float
    ) {
        val sW = sceneView.width
        val sH = sceneView.height
        if (sW <= 0 || sH <= 0) return

        val lbSpec = computeLetterboxSpec(sW, sH)
        val bitmap = Bitmap.createBitmap(lbSpec.drawW, lbSpec.drawH, Bitmap.Config.ARGB_8888)
        PixelCopy.request(
            sceneView as SurfaceView,
            bitmap,
            PixelCopy.OnPixelCopyFinishedListener { copyResult ->
                if (copyResult == PixelCopy.SUCCESS) {
                    mlExecutor.execute {
                        try {
                            val interp = magicTouchInterpreter ?: return@execute
                            val t0 = System.currentTimeMillis()

                            // Pass 1: Prompt at screen center (where the user aimed the pointer)
                            var result = solveCanonicalFrontOnWorker(
                                interp = interp,
                                viewportBmp = bitmap,
                                lbSpec = lbSpec,
                                promptScreenX = sW * 0.5f,
                                promptScreenY = sH * 0.5f,
                                sWidth = sW.toFloat(),
                                sHeight = sH.toFloat(),
                                invVpMatrix = invVpMatrix,
                                tableY = tableY,
                                camX = camX,
                                camZ = camZ
                            )

                            // Pass 2: If base aim slightly touched table foreground, retry higher on the asset body
                            if (result == null && (abs(secondaryPromptX - sW * 0.5f) > 10f || abs(secondaryPromptY - sH * 0.5f) > 10f)) {
                                result = solveCanonicalFrontOnWorker(
                                    interp = interp,
                                    viewportBmp = bitmap,
                                    lbSpec = lbSpec,
                                    promptScreenX = secondaryPromptX,
                                    promptScreenY = secondaryPromptY,
                                    sWidth = sW.toFloat(),
                                    sHeight = sH.toFloat(),
                                    invVpMatrix = invVpMatrix,
                                    tableY = tableY,
                                    camX = camX,
                                    camZ = camZ
                                )
                            }

                            val elapsed = System.currentTimeMillis() - t0
                            val solved = result
                            runOnUiThread {
                                // Only apply if pointer is still active and user hasn't already snapped a plate
                                if (!isPointerPlaced || capturedThumbnails.isNotEmpty()) return@runOnUiThread

                                if (solved != null && !solved.isCircular) {
                                    initialAzimuth = solved.headingRad
                                    alignStartTime = null
                                    requestOverlayRedraw()

                                    // Compute shortest signed angle delta for user feedback
                                    var deltaRad = solved.headingRad - fallbackAzimuth
                                    while (deltaRad > Math.PI) deltaRad -= (2.0 * Math.PI).toFloat()
                                    while (deltaRad < -Math.PI) deltaRad += (2.0 * Math.PI).toFloat()
                                    val deltaDeg = Math.toDegrees(deltaRad.toDouble()).roundToInt()
                                    val signStr = if (deltaDeg >= 0) "+$deltaDeg°" else "$deltaDeg°"

                                    logDebug("✓ MagicTouch Canonical Front Aligned (${elapsed}ms): $signStr")
                                    Toast.makeText(
                                        this@MainActivity,
                                        "✓ Canonical Front Aligned ($signStr)",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                } else if (solved != null && solved.isCircular) {
                                    logDebug("ℹ️ Circular footprint (${elapsed}ms) — kept camera front")
                                    Toast.makeText(
                                        this@MainActivity,
                                        "✓ Round Asset — Kept Camera Front",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                } else {
                                    logDebug("ℹ️ MagicTouch front skipped (${elapsed}ms) — kept camera front")
                                }
                            }
                        } catch (e: Exception) {
                            logDebug("⚠️ MagicTouch Orientation Err: ${e.javaClass.simpleName}: ${e.message}")
                        } finally {
                            try { bitmap.recycle() } catch (_: Exception) {}
                        }
                    }
                } else {
                    try { bitmap.recycle() } catch (_: Exception) {}
                }
            },
            mainHandler
        )
    }

    /**
     * Segments the asset with magic_touch.tflite, unprojects its outer contour onto the
     * horizontal table plane (XZ), and runs a 1° Rotating-Calipers sweep to identify the
     * asset's true orthogonal face normal closest to the camera (ignoring circular objects).
     */
    private fun solveCanonicalFrontOnWorker(
        interp: Interpreter,
        viewportBmp: Bitmap,
        lbSpec: LetterboxSpec,
        promptScreenX: Float,
        promptScreenY: Float,
        sWidth: Float,
        sHeight: Float,
        invVpMatrix: FloatArray,
        tableY: Float,
        camX: Float,
        camZ: Float
    ): OrientationResult? {
        val lbBmp = mtLetterboxBmp ?: Bitmap.createBitmap(mtInW, mtInH, Bitmap.Config.ARGB_8888).also {
            mtLetterboxBmp = it
            mtLetterboxCanvas = Canvas(it)
        }
        val lbCanvas = mtLetterboxCanvas ?: Canvas(lbBmp).also { mtLetterboxCanvas = it }

        lbCanvas.drawColor(Color.BLACK)
        lbCanvas.drawBitmap(viewportBmp, lbSpec.padX.toFloat(), lbSpec.padY.toFloat(), null)

        val pixCount = mtInW * mtInH
        val pixels = mtPixelBuf ?: IntArray(pixCount).also { mtPixelBuf = it }
        lbBmp.getPixels(pixels, 0, mtInW, 0, 0, mtInW, mtInH)

        val inputBuf = mtInputBuf ?: return null
        val outputBuf = mtOutputBuf ?: return null
        inputBuf.clear()

        val keyPxX = lbSpec.padX + (promptScreenX / sWidth) * lbSpec.drawW
        val keyPxY = lbSpec.padY + (promptScreenY / sHeight) * lbSpec.drawH
        val normKeyX = (keyPxX / mtInW).coerceIn(0.05f, 0.95f)
        val normKeyY = (keyPxY / mtInH).coerceIn(0.05f, 0.95f)

        val invTwoSigmaSq = 1.0f / (2.0f * 10.5f * 10.5f)
        val inv255 = 1.0f / 255.0f

        if (mtInType == DataType.FLOAT32) {
            val fIn = mtFloatInput ?: FloatArray(pixCount * mtInC).also { mtFloatInput = it }
            var outIdx = 0
            var pIdx = 0
            for (y in 0 until mtInH) {
                val dy = y - keyPxY
                val dySq = dy * dy
                for (x in 0 until mtInW) {
                    val px = pixels[pIdx++]
                    fIn[outIdx++] = ((px shr 16) and 0xFF) * inv255
                    fIn[outIdx++] = ((px shr 8) and 0xFF) * inv255
                    fIn[outIdx++] = (px and 0xFF) * inv255
                    if (mtInC >= 4) {
                        val dx = x - keyPxX
                        fIn[outIdx++] = exp(-(dx * dx + dySq) * invTwoSigmaSq)
                    }
                }
            }
            inputBuf.asFloatBuffer().put(fIn)
        } else {
            var pIdx = 0
            for (y in 0 until mtInH) {
                val dy = y - keyPxY
                val dySq = dy * dy
                for (x in 0 until mtInW) {
                    val px = pixels[pIdx++]
                    inputBuf.put(((px shr 16) and 0xFF).toByte())
                    inputBuf.put(((px shr 8) and 0xFF).toByte())
                    inputBuf.put((px and 0xFF).toByte())
                    if (mtInC >= 4) {
                        val dx = x - keyPxX
                        val g = exp(-(dx * dx + dySq) * invTwoSigmaSq)
                        inputBuf.put((g * 255f).toInt().coerceIn(0, 255).toByte())
                    }
                }
            }
        }
        inputBuf.rewind()
        outputBuf.clear()

        interp.run(inputBuf, outputBuf)
        outputBuf.rewind()

        val mH: Int; val mW: Int; val mC: Int
        when (mtOutShape.size) {
            4 -> if (mtOutShape[3] <= 4) { mH = mtOutShape[1]; mW = mtOutShape[2]; mC = mtOutShape[3] } else { mC = mtOutShape[1]; mH = mtOutShape[2]; mW = mtOutShape[3] }
            3 -> { mH = mtOutShape[1]; mW = mtOutShape[2]; mC = 1 }
            else -> return null
        }

        val floatOut = if (mtOutType == DataType.FLOAT32) {
            val arr = mtFloatOutput ?: FloatArray(mW * mH * mC).also { mtFloatOutput = it }
            outputBuf.asFloatBuffer().get(arr)
            arr
        } else {
            null
        }

        fun scoreAt(mx: Int, my: Int): Float {
            val i = my * mW + mx
            return if (floatOut != null) {
                if (mC == 1) floatOut[i] else (floatOut[i * mC + (mC - 1)] - floatOut[i * mC])
            } else {
                (outputBuf.get(i * mC + (mC - 1)).toInt() and 0xFF) * inv255
            }
        }

        val mMinX = ((lbSpec.padX.toFloat() / mtInW) * mW).roundToInt().coerceIn(0, mW - 8)
        val mMaxX = (((lbSpec.padX + lbSpec.drawW).toFloat() / mtInW) * mW).roundToInt().coerceIn(mMinX + 8, mW)
        val mMinY = ((lbSpec.padY.toFloat() / mtInH) * mH).roundToInt().coerceIn(0, mH - 8)
        val mMaxY = (((lbSpec.padY + lbSpec.drawH).toFloat() / mtInH) * mH).roundToInt().coerceIn(mMinY + 8, mH)
        val mActW = (mMaxX - mMinX).coerceAtLeast(8)
        val mActH = (mMaxY - mMinY).coerceAtLeast(8)

        val seedX = (normKeyX * mW).toInt().coerceIn(mMinX + 4, mMaxX - 5)
        val seedY = (normKeyY * mH).toInt().coerceIn(mMinY + 4, mMaxY - 5)
        var seedSum = 0f; var seedCnt = 0
        for (dy in -3..3) {
            for (dx in -3..3) {
                seedSum += scoreAt(seedX + dx, seedY + dy)
                seedCnt++
            }
        }
        val seedMean = seedSum / seedCnt

        var borderSum = 0f; var borderCnt = 0
        val bTopY = (mMinY + 2).coerceIn(0, mH - 1)
        val bBotY = (mMaxY - 3).coerceIn(0, mH - 1)
        val bLeftX = (mMinX + 2).coerceIn(0, mW - 1)
        val bRightX = (mMaxX - 3).coerceIn(0, mW - 1)

        for (x in bLeftX..bRightX step 4) {
            borderSum += scoreAt(x, bTopY) + scoreAt(x, bBotY)
            borderCnt += 2
        }
        for (y in bTopY..bBotY step 4) {
            borderSum += scoreAt(bLeftX, y) + scoreAt(bRightX, y)
            borderCnt += 2
        }
        val borderMean = borderSum / borderCnt.coerceAtLeast(1)

        if (abs(seedMean - borderMean) < 0.04f) return null

        val thresh = borderMean + (seedMean - borderMean) * 0.48f
        val seedIsHigher = seedMean > borderMean

        val gSize = 128
        val gridMask = BooleanArray(gSize * gSize)
        for (gy in 1 until gSize - 1) {
            val my = (mMinY + (gy * mActH) / gSize).coerceIn(mMinY, mMaxY - 1)
            for (gx in 1 until gSize - 1) {
                val mx = (mMinX + (gx * mActW) / gSize).coerceIn(mMinX, mMaxX - 1)
                val s = scoreAt(mx, my)
                gridMask[gy * gSize + gx] = if (seedIsHigher) (s >= thresh) else (s <= thresh)
            }
        }

        val seedGX = ((promptScreenX / sWidth) * gSize).toInt().coerceIn(4, gSize - 5)
        val seedGY = ((promptScreenY / sHeight) * gSize).toInt().coerceIn(4, gSize - 5)
        var startIdx = -1
        var bestDist = Int.MAX_VALUE
        for (gy in (seedGY - 8)..(seedGY + 8)) {
            for (gx in (seedGX - 8)..(seedGX + 8)) {
                if (gx in 1 until (gSize - 1) && gy in 1 until (gSize - 1)) {
                    val idx = gy * gSize + gx
                    if (gridMask[idx]) {
                        val d = (gx - seedGX) * (gx - seedGX) + (gy - seedGY) * (gy - seedGY)
                        if (d < bestDist) { bestDist = d; startIdx = idx }
                    }
                }
            }
        }
        if (startIdx == -1) return null

        val visited = BooleanArray(gSize * gSize)
        val queue = ArrayDeque<Int>()
        queue.add(startIdx)
        visited[startIdx] = true

        val compCells = mutableListOf<Int>()
        var touchesLeft = false; var touchesRight = false
        var touchesTop = false; var touchesBottom = false

        while (!queue.isEmpty()) {
            val curr = queue.removeFirst()
            val cx = curr % gSize
            val cy = curr / gSize

            if (cx <= 2) touchesLeft = true
            if (cx >= gSize - 3) touchesRight = true
            if (cy <= 2) touchesTop = true
            if (cy >= gSize - 3) touchesBottom = true

            compCells.add(curr)

            for (ny in (cy - 1)..(cy + 1)) {
                for (nx in (cx - 1)..(cx + 1)) {
                    if (nx in 1 until (gSize - 1) && ny in 1 until (gSize - 1)) {
                        val nIdx = ny * gSize + nx
                        if (gridMask[nIdx] && !visited[nIdx]) {
                            visited[nIdx] = true
                            queue.add(nIdx)
                        }
                    }
                }
            }
        }

        val compCount = compCells.size
        val totalGrid = gSize * gSize
        val edgeCount = (if (touchesLeft) 1 else 0) + (if (touchesRight) 1 else 0) +
            (if (touchesTop) 1 else 0) + (if (touchesBottom) 1 else 0)

        if (compCount < 20 || compCount > (totalGrid * 0.78f).toInt() ||
            edgeCount >= 4 || (edgeCount >= 3 && compCount > (totalGrid * 0.56f).toInt())
        ) {
            return null
        }

        // Unproject outer contour onto the low horizontal plane (minimizes tall-object parallax)
        val projPlaneY = tableY + min(targetCenterY * 0.35f, 0.04f)
        val wxList = mutableListOf<Float>()
        val wzList = mutableListOf<Float>()
        var sumWX = 0f
        var sumWZ = 0f
        val useAllCells = compCount < 120

        for (cell in compCells) {
            val cx = cell % gSize
            val cy = cell / gSize
            if (!useAllCells) {
                val isInterior = visited[cell - 1] && visited[cell + 1] &&
                    visited[cell - gSize] && visited[cell + gSize]
                if (isInterior) continue
            }
            val sx = ((cx + 0.5f) / gSize) * sWidth
            val sy = ((cy + 0.5f) / gSize) * sHeight
            val pt3d = intersectScreenRayWithHorizontalPlane(sx, sy, sWidth, sHeight, invVpMatrix, projPlaneY) ?: continue
            wxList.add(pt3d[0])
            wzList.add(pt3d[2])
            sumWX += pt3d[0]
            sumWZ += pt3d[2]
        }

        val bCount = wxList.size
        if (bCount < 12) return null

        val barWX = sumWX / bCount
        val barWZ = sumWZ / bCount

        // 1° Rotating-Calipers sweep in true 3D world XZ space
        var minArea = Float.MAX_VALUE
        var maxArea = 0f
        var bestRad = 0f
        for (deg in 0 until 90) {
            val rad = Math.toRadians(deg.toDouble()).toFloat()
            val c = cos(rad); val s = sin(rad)
            var min1 = Float.MAX_VALUE; var max1 = -Float.MAX_VALUE
            var min2 = Float.MAX_VALUE; var max2 = -Float.MAX_VALUE

            for (i in 0 until bCount) {
                val dx = wxList[i] - barWX
                val dz = wzList[i] - barWZ
                val p1 = dx * c + dz * s
                val p2 = -dx * s + dz * c
                if (p1 < min1) min1 = p1
                if (p1 > max1) max1 = p1
                if (p2 < min2) min2 = p2
                if (p2 > max2) max2 = p2
            }
            val area = (max1 - min1).coerceAtLeast(0.015f) * (max2 - min2).coerceAtLeast(0.015f)
            if (area < minArea) {
                minArea = area
                bestRad = rad
            }
            if (area > maxArea) {
                maxArea = area
            }
        }

        // Rotationally symmetric footprints (round cakes / round bottles) have nearly constant OBB area
        val areaRatio = maxArea / minArea.coerceAtLeast(1e-6f)
        if (areaRatio < 1.06f) {
            return OrientationResult(headingRad = atan2(camX - barWX, camZ - barWZ), isCircular = true)
        }

        val u1X = cos(bestRad); val u1Z = sin(bestRad)
        val u2X = -u1Z; val u2Z = u1X

        val camAngle = atan2(camX - barWX, camZ - barWZ)
        val camDirX = sin(camAngle); val camDirZ = cos(camAngle)

        val dot0 = u1X * camDirX + u1Z * camDirZ
        val dot1 = -dot0
        val dot2 = u2X * camDirX + u2Z * camDirZ
        val dot3 = -dot2

        val dots = floatArrayOf(dot0, dot1, dot2, dot3)
        var bestIdx = 0
        var maxDot = -Float.MAX_VALUE
        for (i in 0 until 4) {
            if (dots[i] > maxDot) { maxDot = dots[i]; bestIdx = i }
        }

        val headingAngle = when (bestIdx) {
            0 -> atan2(u1X, u1Z)
            1 -> atan2(-u1X, -u1Z)
            2 -> atan2(u2X, u2Z)
            else -> atan2(-u2X, -u2Z)
        }

        return OrientationResult(headingRad = headingAngle, isCircular = false)
    }

    private fun resetPointerPlacement() {
        try { centerAnchor?.detach() } catch (_: Exception) {}
        centerAnchor = null
        hasStableAnchor = false
        isPointerPlaced = false
        alignStartTime = null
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
        return (orbitRadius * 0.42f).coerceIn(0.085f, 0.52f)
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
        camera.getProjectionMatrix(frameProjMatrix, 0, 0.05f, 50.0f)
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
                    setTextIfChanged(valAlign, if (magicTouchInterpreter != null) "MT-READY" else "60 FPS")
                    setTextIfChanged(distIndicator, "◎ AIM POINTER AT ASSET BASE — TAP DROP", Color.parseColor("#3FB950"))
                    setTextIfChanged(normalIndicator, "MAGICTOUCH AUTO-ALIGNS FRONT ON DROP", Color.parseColor("#58A6FF"))
                    setTextIfChanged(centerIndicator, "STAND AT YOUR DESIRED FRONT DISTANCE", Color.parseColor("#8B949E"))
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
            overlayView.updateLockedSnapshot(frameVpMatrix, stablePose, camPose, 0f)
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
        val isWaypointAligned = orbitAngleErr <= 12.0f

        val camForward = floatArrayOf(-camPose.zAxis[0], -camPose.zAxis[1], -camPose.zAxis[2])
        val dotCenter = (
            camForward[0] * (-camDirFromCenterX) +
                camForward[1] * (-camDirFromCenterY) +
                camForward[2] * (-camDirFromCenterZ)
            ).coerceIn(-1.0f, 1.0f)
        val centAngleErr = Math.toDegrees(acos(dotCenter.toDouble())).toFloat()
        val isCentered = centAngleErr <= 12.0f

        val minOptDistCm = (orbitRadius * 0.72f * 100f).coerceAtLeast(16f)
        val maxOptDistCm = (orbitRadius * 1.40f * 100f).coerceAtLeast(36f)
        val idealLowCm = (orbitRadius * 0.85f * 100f).roundToInt()
        val idealHighCm = (orbitRadius * 1.15f * 100f).roundToInt()
        val isDistanceOptimal = distCm in minOptDistCm..maxOptDistCm

        val actualTiltDeg = Math.toDegrees(asin((-camForward[1]).coerceIn(-1.0f, 1.0f).toDouble())).roundToInt()
        val isReadyToCapture = isWaypointAligned && isCentered && isDistanceOptimal

        val dwellDurationMs = 450L
        var snapProgress = 0f

        if (isReadyToCapture && !isCapturing && now >= cooldownUntil) {
            overlayView.isAligned = true
            if (alignStartTime == null) {
                alignStartTime = now
            } else {
                val elapsed = now - alignStartTime!!
                snapProgress = (elapsed.toFloat() / dwellDurationMs).coerceIn(0f, 1f)
                if (elapsed >= dwellDurationMs) {
                    alignStartTime = null
                    snapProgress = 1f
                    triggerLocalCapture()
                }
            }
        } else {
            if (!isCapturing) {
                overlayView.isAligned = false
                alignStartTime = null
            }
        }

        overlayView.updateLockedSnapshot(frameVpMatrix, stablePose, camPose, snapProgress)
        requestOverlayRedraw()

        if (shouldUpdateHud) {
            lastHudUpdateMs = now
            setTextIfChanged(valDist, "DIST: ${distCm.roundToInt()}cm")
            setTextIfChanged(valAlign, "TILT: ${actualTiltDeg}° [${step.targetTilt}°]")

            if (distCm < minOptDistCm) {
                setTextIfChanged(distIndicator, "⚠️ TOO CLOSE (${distCm.roundToInt()}cm) — STEP BACK TO ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#F85149"))
            } else if (distCm > maxOptDistCm) {
                setTextIfChanged(distIndicator, "MOVE CLOSER (${distCm.roundToInt()}cm) — AIM ${idealLowCm}-${idealHighCm}cm", Color.parseColor("#E3B341"))
            } else {
                setTextIfChanged(distIndicator, "✓ ORBIT DISTANCE: ${distCm.roundToInt()}cm (LOCKED)", Color.parseColor("#3FB950"))
            }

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
            val estHeight = (targetCenterY * 2.0f).coerceIn(0.04f, 0.85f)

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
            toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 120)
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
    // 60 FPS FLOATING 3D POINTER & ORBITAL WAYPOINT OVERLAY
    // =========================================================================
    inner class OrbitalPointerOverlayView(context: Context) : View(context) {

        var isAligned = false

        private var hasSnapshot = false
        private val vpMatrix = FloatArray(16)
        private var snapAnchorPose: Pose? = null
        private var snapCamPose: Pose? = null
        private var snapHitPose: Pose? = null
        private var snapDwellProgress = 0f

        private val scratchClipVec = FloatArray(4)
        private val scratchWorldVec = FloatArray(4)
        private val dwellArcRect = RectF()
        private val arrowPath = Path()

        fun updatePreLockSnapshot(vpMat: FloatArray, hitPose: Pose?) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapHitPose = hitPose
            hasSnapshot = true
        }

        fun updateLockedSnapshot(vpMat: FloatArray, anchorPose: Pose, camPose: Pose, dwellProgress: Float) {
            System.arraycopy(vpMat, 0, vpMatrix, 0, 16)
            snapAnchorPose = anchorPose
            snapCamPose = camPose
            snapDwellProgress = dwellProgress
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

        private val dwellArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#3FB950")
            style = Paint.Style.STROKE
            strokeWidth = 7.0f
            strokeCap = Paint.Cap.ROUND
        }

        private val offscreenArrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F85149")
            style = Paint.Style.FILL
        }

        private val pointerDiskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(45, 88, 166, 255)
            style = Paint.Style.FILL
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            if (!hasSnapshot) return

            val screenW = width.toFloat()
            val screenH = height.toFloat()
            val cx = screenW * 0.5f
            val cy = screenH * 0.5f

            // =========================================================================
            // PHASE 1: 60 FPS TABLE POINTER PLACEMENT
            // =========================================================================
            if (!isPointerPlaced) {
                canvas.drawCircle(cx, cy, 18f, hudCrosshairPaint)
                canvas.drawCircle(cx, cy, 4f, centerOrbCorePaint)

                val hp = snapHitPose ?: return
                val outerR = 0.065f
                val innerR = 0.018f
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
                    canvas.drawLine(basePt.x, basePt.y, tipPt.x, tipPt.y, stemPaint)
                    canvas.drawCircle(basePt.x, basePt.y, 7f, centerOrbCorePaint)
                    canvas.drawCircle(tipPt.x, tipPt.y, 13f, centerOrbRingPaint)
                    canvas.drawCircle(tipPt.x, tipPt.y, 5f, centerOrbCorePaint)
                }
                return
            }

            // =========================================================================
            // PHASE 2: FLOATING 3D ORBITAL DOME & IRON-SIGHT WAYPOINT POINTERS
            // =========================================================================
            val anchorPose = snapAnchorPose ?: return
            val centerOrb = getCenterOrbWorld(anchorPose)
            val markerR = getMarkerRadius()

            val reticleR = 64f
            hudCrosshairPaint.color = if (isAligned) Color.parseColor("#3FB950") else Color.argb(145, 255, 255, 255)
            hudCrosshairPaint.strokeWidth = if (isAligned) 4.5f else 3.0f
            canvas.drawCircle(cx, cy, reticleR, hudCrosshairPaint)
            canvas.drawCircle(cx, cy, 8f, hudCrosshairPaint)

            if (snapDwellProgress > 0.02f) {
                dwellArcRect.set(cx - reticleR - 6f, cy - reticleR - 6f, cx + reticleR + 6f, cy + reticleR + 6f)
                canvas.drawArc(dwellArcRect, -90f, snapDwellProgress * 360f, false, dwellArcPaint)
            }

            // 1. Subtle ground ring + canonical front tick + orbital rings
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

            // Canonical Front (+Z) directional chevron on the ground ring so MagicTouch's rotation is visible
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

            // 3. Center Target Orb right at the middle of the asset
            if (orbPt != null) {
                centerOrbRingPaint.color = if (isAligned) greenColor else Color.parseColor("#58A6FF")
                canvas.drawCircle(orbPt.x, orbPt.y, 18f, centerOrbRingPaint)
                canvas.drawCircle(orbPt.x, orbPt.y, 6.5f, centerOrbCorePaint)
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
