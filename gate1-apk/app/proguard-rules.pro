# Keep ONNX Runtime classes reachable via JNI
-keep class ai.onnxruntime.** { *; }
-keep class com.microsoft.onnxruntime.** { *; }

# kotlinx.serialization
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt

-keep,includedescriptorclasses class ai.yenpus.gate1.**$$serializer { *; }
-keepclassmembers class ai.yenpus.gate1.** {
    *** Companion;
}
-keepclasseswithmembers class ai.yenpus.gate1.** {
    kotlinx.serialization.KSerializer serializer(...);
}
