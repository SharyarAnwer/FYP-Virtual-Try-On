package com.shahryar.virtualtryon

import android.graphics.Color
import android.os.SystemClock
import android.util.Log
import android.view.Choreographer
import android.view.Surface
import android.view.TextureView
import com.google.android.filament.Box
import com.google.android.filament.Camera
import com.google.android.filament.ColorGrading
import com.google.android.filament.Engine
import com.google.android.filament.EntityManager
import com.google.android.filament.IndexBuffer
import com.google.android.filament.IndirectLight
import com.google.android.filament.LightManager
import com.google.android.filament.MaterialInstance
import com.google.android.filament.RenderableManager
import com.google.android.filament.Renderer
import com.google.android.filament.Scene
import com.google.android.filament.SurfaceOrientation
import com.google.android.filament.SwapChain
import com.google.android.filament.Texture
import com.google.android.filament.ToneMapper
import com.google.android.filament.VertexBuffer
import com.google.android.filament.View
import com.google.android.filament.Viewport
import com.google.android.filament.android.UiHelper
import com.google.android.filament.gltfio.Gltfio
import com.google.android.filament.gltfio.MaterialProvider
import com.google.android.filament.gltfio.UbershaderProvider
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * The glasses drawn by Filament, Google's free 3D engine, over the camera picture: real materials and the
 * room's light instead of colours worked out per corner.
 *
 * - Metal reflects a room: bright above, dim at eye level, dark below, with a window on the side the face is
 *   lit from and a light panel above. The room is built in code ([buildRoom]) and blurred by the engine for
 *   each degree of polish, so polished metal shows a sharp window and brushed metal a soft glow.
 * - Plastic and acetate frames have their colour under a clear, glossy coat, as a lacquered frame does.
 * - Lenses are glass: tinted as the model says, with the window's reflection on them.
 * - One light from the window gives the sharp highlights; it follows the side the face is lit from, the
 *   room's brightness and a little of its colour, from the camera picture (see [Glasses3D.roomGain]).
 * - Edges are smoothed by the engine (4x multisampling) instead of the Canvas's drawing at double size.
 *
 * Where the glasses sit, which parts are hidden behind the head, the shadow on the face and the lenses'
 * sheen still come from [Glasses3D], so both ways of drawing wear the glasses the same: each frame
 * [show] takes its [Glasses3D.pose] and [Glasses3D.shown].
 *
 * The engine draws into [textureView], a see-through layer over the Canvas drawing (OverlayView). Its
 * camera looks straight at the view without perspective, one unit per view px, like Glasses3D.
 *
 * The materials are the engine's ready-made glTF ones ("ubershaders", from its gltfio library), so no
 * material compiler is needed. If anything fails - the engine cannot start on the phone, or a pair cannot
 * be built - [canDraw] says no and the glasses are drawn on the Canvas as before: nothing is lost.
 *
 * UI thread only.
 */
class GlassesScene(private val textureView: TextureView) : Choreographer.FrameCallback {

    companion object {
        private const val TAG = "VTO"

        /** False: the glasses are drawn by [Glasses3D] on the Canvas alone, as before the 3D engine. */
        const val ENABLED = true

        /** The camera sits this far in front of the view, px, and sees twice as deep. */
        private const val CAMERA_Z = 10_000.0

        // The room the glasses reflect: its side in texels, and how bright its parts are (1: a white wall in
        // the camera picture's light).
        private const val ROOM_SIZE = 32
        private const val ROOM_CEILING = 1.0f
        private const val ROOM_HORIZON = 0.55f
        private const val ROOM_FLOOR = 0.14f
        private const val ROOM_WINDOW = 5f
        private const val ROOM_PANEL = 1.6f
        /** The window's size, as the cosines of the angle where it starts to fade and where it is full. */
        private val WINDOW_EDGE = cos(Math.toRadians(26.0)).toFloat()
        private val WINDOW_FULL = cos(Math.toRadians(16.0)).toFloat()
        private val PANEL_EDGE = cos(Math.toRadians(40.0)).toFloat()
        private val PANEL_FULL = cos(Math.toRadians(24.0)).toFloat()
        /** The room is built again when its light has moved or changed colour, at most this often, ms. */
        private const val ROOM_REBUILD_MS = 1000L

        /** The window's light, which gives the sharp highlights: lux, at an exposure of 1. */
        private const val SUN = 1.2f

        /**
         * How strongly the room lights the glasses. With the window's light, a matt surface facing the camera
         * then shows about its own colour, as in the Canvas drawing.
         */
        private const val ROOM_LIGHT = 0.75f

        // Materials, from the model's polish (roughness: 0 mirror to 1 matt), kept to what real frames are.
        private const val METAL_ROUGH_MIN = 0.12f
        private const val METAL_ROUGH_MAX = 0.45f
        private const val PLASTIC_ROUGH_MIN = 0.3f
        private const val PLASTIC_ROUGH_MAX = 0.7f
        /** Rougher than this, a plastic frame is satin: a thinner clear coat. */
        private const val SATIN = 0.6f
        private const val CLEAR_COAT_ROUGH = 0.08f
        private const val GLASS_ROUGH = 0.04f
        /**
         * A clear lens (alpha below CLEAR_ALPHA, light in colour) is drawn darker and fainter than the model
         * gives it: a light colour laid over the eyes looks milky, and real clear glass is not.
         */
        private const val CLEAR_ALPHA = 0.4f
        private const val CLEAR_DARKEN = 0.3f
        private const val CLEAR_FAINTER = 0.6f

        // What a triangle is made of.
        private const val KIND_METAL = 0
        private const val KIND_PLASTIC = 1
        private const val KIND_SEE_THROUGH = 2       // a frame part that lets light through, as some acetate does
        private const val KIND_GLASS = 3

        /** Index lists per group kept in turn, so one is never changed while the engine may still read it. */
        private const val INDEX_BUFFERS = 3

        private fun linear(c: Int): Float {
            val s = c / 255f
            return if (s <= 0.04045f) s / 12.92f else ((s + 0.055f) / 1.055f).toDouble().pow(2.4).toFloat()
        }

        private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
            val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
            return t * t * (3f - 2f * t)
        }
    }

    /** False once the engine failed to start, or after [destroy]: the glasses are drawn on the Canvas. */
    var usable = ENABLED
        private set

    private var engine: Engine? = null
    private var renderer: Renderer? = null
    private var scene: Scene? = null
    private var view: View? = null
    private var camera: Camera? = null
    private var cameraEntity = 0
    private var colorGrading: ColorGrading? = null
    private var swapChain: SwapChain? = null
    private var uiHelper: UiHelper? = null
    private var materials: UbershaderProvider? = null
    private var room: Texture? = null
    private var indirectLight: IndirectLight? = null
    private var sun = 0

    /** Each pair's mesh, built the first time it is worn; null where it could not be built. */
    private val meshes = HashMap<String, Mesh?>()

    // What to draw at the next frame.
    private var wanted: Mesh? = null
    private var glasses: Glasses3D? = null
    private var changed = false
    private var framePosted = false

    // The room as last built: where its window is, and its colour.
    private val towards = FloatArray(3)
    private val roomBuiltAt = FloatArray(6) { Float.NaN }
    private var roomBuiltMs = 0L

    /**
     * Whether the engine can draw the pair [key] now: started, its picture ready, and the pair built (from
     * [shape], the first time). Starts the engine the first time it is asked.
     */
    fun canDraw(key: String, shape: GlassesShape): Boolean {
        if (!start() || swapChain == null) return false
        if (!meshes.containsKey(key)) {
            meshes[key] = try {
                Mesh(shape)
            } catch (t: Throwable) {
                Log.e(TAG, "Glasses '$key' could not be built for the 3D engine; drawn on the Canvas", t)
                null
            }
        }
        return meshes[key] != null
    }

    /** Draws the pair [key] at the next frame, where [glasses] placed it this frame. Call after [canDraw] said yes. */
    fun show(key: String, glasses: Glasses3D) {
        val mesh = meshes[key] ?: return
        wanted = mesh
        this.glasses = glasses
        changed = true
        postFrame()
    }

    /** Takes the glasses away: the next frame is empty and see-through. */
    fun hide() {
        if (engine == null || (wanted == null && glasses == null)) return
        wanted = null
        glasses = null
        changed = true
        postFrame()
    }

    /** The engine's picture, for a snapshot, or null when nothing is drawn. */
    fun picture(): android.graphics.Bitmap? =
        if (engine != null && wanted != null && textureView.isAvailable) textureView.bitmap else null

    // --- The engine ---------------------------------------------------------------------------------------------

    private fun start(): Boolean {
        if (engine != null) return true
        if (!usable) return false
        try {
            Gltfio.init()                                    // loads Filament too
            val e = Engine.create()
            engine = e
            renderer = e.createRenderer().apply {
                setClearOptions(Renderer.ClearOptions().apply {
                    clear = true
                    clearColor = floatArrayOf(0f, 0f, 0f, 0f)
                })
            }
            val s = e.createScene()
            scene = s
            cameraEntity = EntityManager.get().create()
            val c = e.createCamera(cameraEntity).apply {
                setExposure(1f)
                lookAt(0.0, 0.0, CAMERA_Z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            }
            camera = c
            val grading = ColorGrading.Builder().toneMapper(ToneMapper.PBRNeutralToneMapper()).build(e)
            colorGrading = grading
            view = e.createView().apply {
                setScene(s)
                setCamera(c)
                setBlendMode(View.BlendMode.TRANSLUCENT)
                setMultiSampleAntiAliasingOptions(View.MultiSampleAntiAliasingOptions().apply {
                    enabled = true
                    sampleCount = 4
                })
                setAntiAliasing(View.AntiAliasing.NONE)
                setShadowingEnabled(false)
                setScreenSpaceRefractionEnabled(false)
                setColorGrading(grading)
            }
            materials = UbershaderProvider(e)

            sun = EntityManager.get().create()
            LightManager.Builder(LightManager.Type.DIRECTIONAL)
                .color(1f, 1f, 1f)
                .intensity(SUN)
                .direction(0.4f, -0.7f, -0.6f)
                .castShadows(false)
                .build(e, sun)
            s.addEntity(sun)

            val levels = Integer.numberOfTrailingZeros(ROOM_SIZE) + 1
            room = Texture.Builder()
                .width(ROOM_SIZE)
                .height(ROOM_SIZE)
                .levels(levels)
                .sampler(Texture.Sampler.SAMPLER_CUBEMAP)
                .format(Texture.InternalFormat.R11F_G11F_B10F)
                .build(e)
            towards[0] = -0.398f; towards[1] = 0.6965f; towards[2] = 0.597f
            buildRoom(1f, 1f, 1f)
            indirectLight = IndirectLight.Builder().reflections(room!!).intensity(ROOM_LIGHT).build(e)
                .also { s.indirectLight = it }

            uiHelper = UiHelper(UiHelper.ContextErrorPolicy.DONT_CHECK).apply {
                isOpaque = false
                renderCallback = surfaceCallback
                attachTo(textureView)
            }
            // Shown once this frame is drawn (it may be asked from inside a draw).
            textureView.post { if (engine != null) textureView.visibility = android.view.View.VISIBLE }
            Log.i(TAG, "3D engine started for the glasses")
            return true
        } catch (t: Throwable) {
            Log.e(TAG, "The 3D engine could not start; the glasses are drawn on the Canvas", t)
            destroy()
            return false
        }
    }

    private val surfaceCallback = object : UiHelper.RendererCallback {
        override fun onNativeWindowChanged(surface: Surface) {
            val e = engine ?: return
            swapChain?.let { e.destroySwapChain(it) }
            swapChain = e.createSwapChain(surface, uiHelper!!.swapChainFlags)
            postFrame()
        }

        override fun onDetachedFromSurface() {
            val e = engine ?: return
            swapChain?.let {
                e.destroySwapChain(it)
                e.flushAndWait()                             // the surface goes once this returns
            }
            swapChain = null
        }

        override fun onResized(width: Int, height: Int) {
            view?.setViewport(Viewport(0, 0, width, height))
            // One unit per px, x right and y up: the view's px with y turned over, as Glasses3D.pose gives them.
            camera?.setProjection(Camera.Projection.ORTHO, 0.0, width.toDouble(), -height.toDouble(), 0.0,
                1.0, 2 * CAMERA_Z)
            postFrame()
        }
    }

    private fun postFrame() {
        if (framePosted || engine == null) return
        framePosted = true
        Choreographer.getInstance().postFrameCallback(this)
    }

    override fun doFrame(frameTimeNanos: Long) {
        framePosted = false
        val e = engine ?: return
        val r = renderer ?: return
        val sc = swapChain ?: return
        if (uiHelper?.isReadyToRender != true) return
        if (changed) {
            changed = false
            try {
                update(e)
            } catch (t: Throwable) {
                // Not expected; rather than draw wrongly, stop using the engine: the Canvas takes over.
                Log.e(TAG, "3D glasses could not be updated; drawn on the Canvas from now on", t)
                destroy()
                return
            }
        }
        if (r.beginFrame(sc, frameTimeNanos)) {
            r.render(view!!)
            r.endFrame()
        } else {
            changed = true                                   // frame skipped: try again at the next
            postFrame()
        }
    }

    /** Puts the wanted pair in the scene where its [Glasses3D] placed it, its hidden parts left out, in the room's light. */
    private fun update(e: Engine) {
        val s = scene!!
        val mesh = wanted
        val g = glasses
        for (m in meshes.values) if (m != null && m !== mesh) m.leave(s)
        if (mesh == null || g == null || !g.fitted) {
            mesh?.leave(s)
            return
        }
        val tm = e.transformManager
        tm.setTransform(tm.getInstance(mesh.root), g.pose)
        mesh.update(e, s, g.shown)

        // The room's light.
        g.towardsLight(towards)
        val gain = g.roomGain
        val lm = e.lightManager
        val li = lm.getInstance(sun)
        lm.setDirection(li, -towards[0], -towards[1], -towards[2])
        lm.setColor(li, g.roomTintR, g.roomTintG, g.roomTintB)
        lm.setIntensity(li, SUN * gain)
        indirectLight?.intensity = ROOM_LIGHT * gain
        val now = SystemClock.uptimeMillis()
        if (now - roomBuiltMs >= ROOM_REBUILD_MS && (roomBuiltAt[0].isNaN() ||
                abs(towards[0] - roomBuiltAt[0]) > 0.1f || abs(towards[1] - roomBuiltAt[1]) > 0.1f ||
                abs(g.roomTintR - roomBuiltAt[3]) > 0.04f || abs(g.roomTintG - roomBuiltAt[4]) > 0.04f ||
                abs(g.roomTintB - roomBuiltAt[5]) > 0.04f)) {
            buildRoom(g.roomTintR, g.roomTintG, g.roomTintB)
        }
    }

    /**
     * Builds the room the glasses reflect, coloured ([r], [g], [b]), with its window [towards] the light, and
     * has the engine blur it for each degree of polish. The cube's faces in OpenGL's order and layout: +x, -x,
     * +y, -y, +z, -z, each row from the top. Directions are the engine's world: x right, y up, z towards the
     * camera, so the room in front of the face is +z.
     */
    private fun buildRoom(r: Float, g: Float, b: Float) {
        val e = engine ?: return
        val tex = room ?: return
        val n = ROOM_SIZE
        val faceBytes = n * n * 3 * 4
        val data = ByteBuffer.allocateDirect(faceBytes * 6).order(ByteOrder.nativeOrder())
        var wx = towards[0]; var wy = towards[1]; var wz = towards[2]
        val wl = sqrt(wx * wx + wy * wy + wz * wz)
        wx /= wl; wy /= wl; wz /= wl
        // A light panel on the ceiling, a little in front.
        val pl = sqrt(1f + 0.3f * 0.3f)
        val px = 0f; val py = 1f / pl; val pz = 0.3f / pl
        for (face in 0 until 6) {
            for (y in 0 until n) {
                for (x in 0 until n) {
                    val cx = (x + 0.5f) / n * 2f - 1f
                    val cy = 1f - (y + 0.5f) / n * 2f
                    var dx: Float; var dy: Float; var dz: Float
                    when (face) {
                        0 -> { dx = 1f; dy = cy; dz = -cx }
                        1 -> { dx = -1f; dy = cy; dz = cx }
                        2 -> { dx = cx; dy = 1f; dz = -cy }
                        3 -> { dx = cx; dy = -1f; dz = cy }
                        4 -> { dx = cx; dy = cy; dz = 1f }
                        else -> { dx = -cx; dy = cy; dz = -1f }
                    }
                    val dl = sqrt(dx * dx + dy * dy + dz * dz)
                    dx /= dl; dy /= dl; dz /= dl
                    val base = if (dy >= 0f) ROOM_HORIZON + (ROOM_CEILING - ROOM_HORIZON) * smoothstep(0f, 1f, dy)
                        else ROOM_HORIZON + (ROOM_FLOOR - ROOM_HORIZON) * smoothstep(0f, 1f, -dy)
                    val window = ROOM_WINDOW * smoothstep(WINDOW_EDGE, WINDOW_FULL, dx * wx + dy * wy + dz * wz)
                    val panel = ROOM_PANEL * smoothstep(PANEL_EDGE, PANEL_FULL, dx * px + dy * py + dz * pz)
                    val v = base + window + panel
                    data.putFloat(v * r)
                    data.putFloat(v * g)
                    data.putFloat(v * b)
                }
            }
        }
        data.flip()
        val offsets = IntArray(6) { it * faceBytes }
        tex.generatePrefilterMipmap(e, Texture.PixelBufferDescriptor(data, Texture.Format.RGB, Texture.Type.FLOAT),
            offsets, Texture.PrefilterOptions().apply { mirror = false })
        roomBuiltAt[0] = towards[0]; roomBuiltAt[1] = towards[1]; roomBuiltAt[2] = towards[2]
        roomBuiltAt[3] = r; roomBuiltAt[4] = g; roomBuiltAt[5] = b
        roomBuiltMs = SystemClock.uptimeMillis()
    }

    /** Stops the engine and lets everything go; the glasses are drawn on the Canvas from then on. */
    fun destroy() {
        usable = false
        Choreographer.getInstance().removeFrameCallback(this)
        framePosted = false
        val e = engine
        if (e == null) {
            uiHelper?.detach()
            return
        }
        try {
            uiHelper?.detach()                               // lets the swap chain go (onDetachedFromSurface)
            swapChain?.let { e.destroySwapChain(it) }
            swapChain = null
            for (m in meshes.values) m?.destroy(e)
            meshes.clear()
            wanted = null
            glasses = null
            materials?.let {
                it.destroyMaterials()
                it.destroy()
            }
            indirectLight?.let { e.destroyIndirectLight(it) }
            room?.let { e.destroyTexture(it) }
            if (sun != 0) {
                e.destroyEntity(sun)
                EntityManager.get().destroy(sun)
            }
            if (cameraEntity != 0) {
                e.destroyCameraComponent(cameraEntity)
                EntityManager.get().destroy(cameraEntity)
            }
            view?.let { e.destroyView(it) }
            scene?.let { e.destroyScene(it) }
            colorGrading?.let { e.destroyColorGrading(it) }
            renderer?.let { e.destroyRenderer(it) }
            e.destroy()
        } catch (t: Throwable) {
            Log.w(TAG, "3D engine: not everything was let go", t)
        }
        engine = null
        textureView.post { textureView.visibility = android.view.View.GONE }
    }

    // --- A pair of glasses as the engine's meshes ----------------------------------------------------------------

    /**
     * One part of a pair: its triangles of one material, as a mesh the engine draws. [tris] are the
     * [GlassesShape]'s triangle numbers, in the order their corners are in the vertex buffer from [firstVertex].
     */
    private class Group(
        val entity: Int,
        val tris: IntArray,
        val firstVertex: Int,
        val indices: IndexBuffer,
        val material: MaterialInstance,
    ) {
        val lists = Array(INDEX_BUFFERS) { ByteBuffer.allocateDirect(tris.size * 12).order(ByteOrder.nativeOrder()) }
        var next = 0
        var inScene = false
    }

    /**
     * A pair of glasses built for the engine from its [GlassesShape]: the corners in one vertex buffer
     * (position, normal as the engine wants it, colour), the triangles split by material into [Group]s, all
     * under one [root] that [update] moves onto the face. Which triangles are drawn is set every frame, so
     * the parts Glasses3D hides stay hidden.
     */
    private inner class Mesh(shape: GlassesShape) {
        val root: Int
        private val vertices: VertexBuffer
        private val groups = ArrayList<Group>()

        init {
            val e = engine!!
            val provider = materials!!
            val n = shape.triangles
            require(n > 0) { "no triangles" }

            // The triangles by material: what each is made of, and its polish to a tenth.
            val byKey = LinkedHashMap<Int, MutableList<Int>>()
            for (t in 0 until n) {
                val kind = when {
                    shape.lens[t] -> KIND_GLASS
                    (0 until 3).any { Color.alpha(shape.colours[t * 3 + it]) < 250 } -> KIND_SEE_THROUGH
                    shape.metallic[t] >= 0.5f -> KIND_METAL
                    else -> KIND_PLASTIC
                }
                val key = kind * 100 + (shape.roughness[t].coerceIn(0f, 1f) * 10f).roundToInt()
                byKey.getOrPut(key) { ArrayList() }.add(t)
            }

            // The corners, group by group.
            val count = n * 3
            val positions = floatBuffer(count * 3)
            val normals = floatBuffer(count * 3)
            val colours = floatBuffer(count * 4)
            var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE; var minZ = Float.MAX_VALUE
            var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE
            val p = shape.positions
            val nm = shape.normals
            val order = ArrayList<IntArray>()
            for (tris in byKey.values) {
                order += tris.toIntArray()
                for (t in tris) {
                    for (c in 0 until 3) {
                        val v = t * 3 + c
                        val x = p[v * 3]; val y = p[v * 3 + 1]; val z = p[v * 3 + 2]
                        positions.put(x).put(y).put(z)
                        minX = minOf(minX, x); minY = minOf(minY, y); minZ = minOf(minZ, z)
                        maxX = maxOf(maxX, x); maxY = maxOf(maxY, y); maxZ = maxOf(maxZ, z)
                        var nx = nm[v * 3]; var ny = nm[v * 3 + 1]; var nz = nm[v * 3 + 2]
                        val l = sqrt(nx * nx + ny * ny + nz * nz)
                        if (l < 1e-6f) {
                            nx = 0f; ny = 0f; nz = -1f           // facing forward, out of the lenses' front
                        } else {
                            nx /= l; ny /= l; nz /= l
                        }
                        normals.put(nx).put(ny).put(nz)
                        val argb = shape.colours[v]
                        var r = linear(Color.red(argb))
                        var g = linear(Color.green(argb))
                        var b = linear(Color.blue(argb))
                        var a = Color.alpha(argb) / 255f
                        if (shape.lens[t] && a < CLEAR_ALPHA && 0.2126f * r + 0.7152f * g + 0.0722f * b > 0.2f) {
                            r *= CLEAR_DARKEN; g *= CLEAR_DARKEN; b *= CLEAR_DARKEN
                            a *= CLEAR_FAINTER
                        }
                        colours.put(r).put(g).put(b).put(a)
                    }
                }
            }
            positions.flip(); normals.flip(); colours.flip()
            val tangents = floatBuffer(count * 4)
            val orientation = SurfaceOrientation.Builder().vertexCount(count).normals(normals).build()
            orientation.getQuatsAsFloat(tangents)
            orientation.destroy()
            tangents.rewind()
            val uvs = floatBuffer(count * 2)                  // unused by these materials, but they need them
            uvs.position(count * 2); uvs.flip()

            vertices = VertexBuffer.Builder()
                .bufferCount(5)
                .vertexCount(count)
                .attribute(VertexBuffer.VertexAttribute.POSITION, 0, VertexBuffer.AttributeType.FLOAT3, 0, 12)
                .attribute(VertexBuffer.VertexAttribute.TANGENTS, 1, VertexBuffer.AttributeType.FLOAT4, 0, 16)
                .attribute(VertexBuffer.VertexAttribute.COLOR, 2, VertexBuffer.AttributeType.FLOAT4, 0, 16)
                .attribute(VertexBuffer.VertexAttribute.UV0, 3, VertexBuffer.AttributeType.FLOAT2, 0, 8)
                .attribute(VertexBuffer.VertexAttribute.UV1, 4, VertexBuffer.AttributeType.FLOAT2, 0, 8)
                .build(e)
            vertices.setBufferAt(e, 0, positions)
            vertices.setBufferAt(e, 1, tangents)
            vertices.setBufferAt(e, 2, colours)
            vertices.setBufferAt(e, 3, uvs)
            vertices.setBufferAt(e, 4, floatBuffer(count * 2).also { it.position(count * 2); it.flip() })

            val box = Box((minX + maxX) / 2f, (minY + maxY) / 2f, (minZ + maxZ) / 2f,
                (maxX - minX) / 2f + 1f, (maxY - minY) / 2f + 1f, (maxZ - minZ) / 2f + 1f)
            val tm = e.transformManager
            root = EntityManager.get().create()
            tm.create(root)
            val rootInstance = tm.getInstance(root)
            val identity = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
            var first = 0
            for ((k, key) in byKey.keys.withIndex()) {
                val tris = order[k]
                val kind = key / 100
                val rough = (key % 100) / 10f
                val material = material(provider, kind, rough)
                val indices = IndexBuffer.Builder()
                    .indexCount(tris.size * 3)
                    .bufferType(IndexBuffer.Builder.IndexType.UINT)
                    .build(e)
                val entity = EntityManager.get().create()
                val group = Group(entity, tris, first, indices, material)
                // Every triangle to start with; update() sets those drawn each frame.
                val all = group.lists[0]
                for (i in tris.indices) {
                    val v = first + i * 3
                    all.putInt(v).putInt(v + 1).putInt(v + 2)
                }
                all.flip()
                indices.setBuffer(e, all)
                group.next = 1
                RenderableManager.Builder(1)
                    .boundingBox(box)
                    .geometry(0, RenderableManager.PrimitiveType.TRIANGLES, vertices, indices, 0, tris.size * 3)
                    .material(0, material)
                    .culling(false)
                    .castShadows(false)
                    .receiveShadows(false)
                    .build(e, entity)
                tm.create(entity, rootInstance, identity)
                groups += group
                first += tris.size * 3
            }
            Log.i(TAG, "3D glasses built: $n triangles in ${groups.size} materials")
        }

        /** Draws only the triangles [shown], adding to [scene] the groups with any and taking out the rest. */
        fun update(e: Engine, scene: Scene, shown: BooleanArray) {
            val rm = e.renderableManager
            for (g in groups) {
                val list = g.lists[g.next]
                g.next = (g.next + 1) % INDEX_BUFFERS
                list.clear()
                var count = 0
                for ((i, t) in g.tris.withIndex()) {
                    if (!shown[t]) continue
                    val v = g.firstVertex + i * 3
                    list.putInt(v).putInt(v + 1).putInt(v + 2)
                    count += 3
                }
                if (count == 0) {
                    if (g.inScene) {
                        scene.removeEntity(g.entity)
                        g.inScene = false
                    }
                    continue
                }
                list.flip()
                g.indices.setBuffer(e, list)
                rm.setGeometryAt(rm.getInstance(g.entity), 0, RenderableManager.PrimitiveType.TRIANGLES, vertices,
                    g.indices, 0, count)
                if (!g.inScene) {
                    scene.addEntity(g.entity)
                    g.inScene = true
                }
            }
        }

        /** Takes the pair out of [scene]. */
        fun leave(scene: Scene) {
            for (g in groups) {
                if (g.inScene) {
                    scene.removeEntity(g.entity)
                    g.inScene = false
                }
            }
        }

        fun destroy(e: Engine) {
            for (g in groups) {
                e.destroyEntity(g.entity)
                EntityManager.get().destroy(g.entity)
                e.destroyIndexBuffer(g.indices)
                e.destroyMaterialInstance(g.material)
            }
            groups.clear()
            e.destroyEntity(root)
            EntityManager.get().destroy(root)
            e.destroyVertexBuffer(vertices)
        }
    }

    /**
     * A ready-made glTF material for [kind] with polish [rough]: polished metal; plastic under a clear coat
     * (thinner on a satin finish); a see-through plastic the same, blended; glass, blended and smooth. The
     * corners' colours are the model's, and both sides of a surface are drawn and lit.
     */
    private fun material(provider: UbershaderProvider, kind: Int, rough: Float): MaterialInstance {
        val blended = kind == KIND_GLASS || kind == KIND_SEE_THROUGH
        val key = MaterialProvider.MaterialKey().apply {
            doubleSided = true
            hasVertexColors = true
            alphaMode = if (blended) 2 else 0                 // glTF's BLEND, or OPAQUE
            hasClearCoat = kind == KIND_PLASTIC || kind == KIND_SEE_THROUGH
        }
        val uvmap = IntArray(8)
        key.constrainMaterial(uvmap)
        val mi = provider.createMaterialInstance(key, uvmap, "glasses", null)
            ?: throw IllegalStateException("no ready-made material for kind $kind")
        val m = mi.material
        fun set(name: String, x: Float) {
            if (m.hasParameter(name)) mi.setParameter(name, x)
        }
        if (m.hasParameter("baseColorFactor")) mi.setParameter("baseColorFactor", 1f, 1f, 1f, 1f)
        when (kind) {
            KIND_METAL -> {
                set("metallicFactor", 1f)
                set("roughnessFactor", rough.coerceIn(METAL_ROUGH_MIN, METAL_ROUGH_MAX))
            }
            KIND_PLASTIC, KIND_SEE_THROUGH -> {
                set("metallicFactor", 0f)
                set("roughnessFactor", rough.coerceIn(PLASTIC_ROUGH_MIN, PLASTIC_ROUGH_MAX))
                set("clearCoatFactor", if (rough < SATIN) 1f else 0.5f)
                set("clearCoatRoughnessFactor", CLEAR_COAT_ROUGH)
            }
            else -> {
                set("metallicFactor", 0f)
                set("roughnessFactor", GLASS_ROUGH)
            }
        }
        return mi
    }

    private fun floatBuffer(floats: Int): FloatBuffer =
        ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
}
