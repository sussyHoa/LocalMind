# Keep JNI class, native methods, and callback interface (reflected by localmind_jni.cpp)
-keep class com.localmind.app.inference.LlamaCppEngine { *; }
-keep interface com.localmind.app.inference.LlamaCppEngine$TokenCallback { *; }
-keep class * implements com.localmind.app.inference.LlamaCppEngine$TokenCallback { *; }

# WorkManager worker instantiated reflectively
-keep class com.localmind.app.data.download.ModelDownloadWorker { *; }

# Room database & entities
-keep class com.localmind.app.data.db.** { *; }

# PDFBox Android uses reflection for fonts & resources
-keep class com.tom_roush.pdfbox.** { *; }
-dontwarn com.gemalto.jp2.**
-dontwarn org.bouncycastle.**
-dontwarn java.awt.**
-dontwarn javax.imageio.**
-dontwarn org.apache.commons.**
