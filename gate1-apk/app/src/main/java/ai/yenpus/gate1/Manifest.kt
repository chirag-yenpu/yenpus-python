package ai.yenpus.gate1

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Kotlin data model matching the manifest.json produced by
 * PayloadGenerator.generate_gate1_v2_artifacts() on the SDK side.
 *
 * Any schema change in Python should be mirrored here.
 */
@Serializable
data class GateManifest(
    @SerialName("spec_version") val specVersion: String,
    @SerialName("set_id") val setId: String,
    val generator: Generator,
    @SerialName("lora_fragment") val loraFragment: FragmentInfo,
    @SerialName("a_weight") val aWeight: TensorInfo,
    @SerialName("b_weight") val bWeight: TensorInfo,
    @SerialName("activation_input") val activationInput: TensorInfo,
    @SerialName("upstream_grad") val upstreamGrad: TensorInfo,
    @SerialName("reference_gradient") val referenceGradient: TensorInfo,
    val tolerance: Tolerance
)

@Serializable
data class Generator(
    val type: String,
    val seed: Int? = null,
    @SerialName("created_at_iso") val createdAt: String? = null
)

@Serializable
data class FragmentInfo(
    val file: String,
    @SerialName("in_features") val inFeatures: Int,
    @SerialName("out_features") val outFeatures: Int,
    val rank: Int,
    val alpha: Float,
    val scale: Float,
    val quantized: Boolean,
    @SerialName("sha256_prefix") val sha256Prefix: String? = null
)

@Serializable
data class TensorInfo(
    val file: String,
    val dtype: String,
    @SerialName("byte_order") val byteOrder: String,
    val shape: List<Int>,
    @SerialName("size_bytes") val sizeBytes: Long,
    @SerialName("target_tensor") val targetTensor: String? = null,
    @SerialName("sha256_prefix") val sha256Prefix: String? = null
) {
    /** Total number of float32 elements in this tensor. */
    val numel: Int
        get() = shape.fold(1) { acc, d -> acc * d }
}

@Serializable
data class Tolerance(
    @SerialName("cosine_similarity_min") val cosineSimilarityMin: Float = 0.999f,
    @SerialName("max_abs_error") val maxAbsError: Float = 1e-3f
)

object ManifestParser {
    private val json = Json { ignoreUnknownKeys = true; isLenient = true }

    fun parse(text: String): GateManifest = json.decodeFromString(GateManifest.serializer(), text)
}
