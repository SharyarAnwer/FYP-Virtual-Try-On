import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.shahryar.virtualtryon"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.shahryar.virtualtryon"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // The Photo Try-On engine's address, read from local.properties (kept out of git, as it holds the
        // engine's key). The app starts with it; the profile screen can still change it.
        val localProps = Properties().apply {
            val file = rootProject.file("local.properties")
            if (file.exists()) file.inputStream().use { stream -> load(stream) }
        }
        buildConfigField("String", "PHOTO_TRYON_ENGINE", "\"${localProps.getProperty("photoTryOnEngine", "")}\"")
        // The Video Try-On engine: a separate Modal app with its own address (same key), also from local.properties.
        buildConfigField("String", "VIDEO_TRYON_ENGINE", "\"${localProps.getProperty("videoTryOnEngine", "")}\"")
        // The full-outfit video engine (FLUX.2 key frames + Wan2.1-VACE: top, bottom and shoes), on Shahryar's Modal
        // account. When set, Video Try-On uses it; left empty, it uses VIDEO_TRYON_ENGINE (MagicTryOn) as before.
        buildConfigField("String", "OUTFIT_VIDEO_ENGINE", "\"${localProps.getProperty("outfitVideoEngine", "")}\"")
        // The "Your own clothes" engine: another separate Modal app (same key), also from local.properties.
        buildConfigField("String", "OWN_CLOTHES_ENGINE", "\"${localProps.getProperty("ownClothesEngine", "")}\"")

        // A build for phones only (gradlew assembleDebug -PphoneOnly): leaves out the PC emulators' (x86) native
        // code, a third of the APK, so the APK stays small enough to share. Normal builds keep every kind.
        if (project.hasProperty("phoneOnly")) {
            ndk {
                abiFilters += listOf("arm64-v8a", "armeabi-v7a")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    buildFeatures {
        viewBinding = true
        buildConfig = true
    }

    androidResources {
        // MediaPipe memory-maps the model straight out of the APK, which only works if
        // the packager leaves it uncompressed.
        noCompress.add("task")
        noCompress.add("tflite")
    }
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)

    // CameraX — live preview plus the analysis stream that pose detection will run on (M1).
    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)
    // Video Try-On: recording the 10-second video.
    implementation(libs.androidx.camera.video)

    // MediaPipe Tasks — pose landmark detection (M1).
    implementation(libs.mediapipe.tasks.vision)

    // Filament, Google's free 3D engine: the glasses drawn with real metal, plastic and glass materials and the
    // room's light. gltfio only for its ready-made ("ubershader") materials, so no material compiler is needed.
    implementation(libs.filament.android)
    implementation(libs.filament.gltfio)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}