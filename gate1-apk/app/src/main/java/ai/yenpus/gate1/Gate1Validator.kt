package ai.yenpus.gate1

import android.util.Log
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.security.MessageDigest

/**
 * The end-to-end Gate 1 validation pipeline.
 *
 * Steps:
 *   1. Parse manifest
 *   2. Read all 5 binary tensor files (A, B, activation, upstream_grad, reference)
 *   3. Forward pass (Kotlin math)
 *   4. Backward pass (Kotlin math) → computed dL/dB
 *   5. Cosine similarity vs reference_gradient
 *   6. Build Gate1Result
 */
@Serializable
data class Gate1Metrics(
    val cosine_similarity: Float,
    val max_abs_error: Float,
    val forward_time_ms: Float,
    val backward_time_ms: Float,
    val total_time_ms: Float
)

@Serializable
data class Gate1Result(
    val job_id: String,
    val device_id: String,
    val device_model: String,
    val android_version: String,
    val passed: Boolean,
    val metrics: Gate1Metrics,
    val gradient_hash_sha256: String,
    val notes: String? = null
)

class Gate1Validator(
    private val payloadDir: File,
    private val deviceId: String,
    private val deviceModel: String,
    private val androidVersion: String,
    private val logger: (String) -> Unit = { Log.d("Gate1", it) }
) {

    /** The full pipeline. Returns the result you should upload to Hub. */
    fun validate(jobId: String): Gate1Result {
        val totalStart = System.nanoTime()

        // 1. Parse manifest
        val manifestFile = File(payloadDir, "manifest.json")
        val manifest = ManifestParser.parse(manifestFile.readText())
        logger("Manifest set_id=${manifest.setId} spec=${manifest.specVersion}")
        logger("Fragment: in=${manifest.loraFragment.inFeatures} out=${manifest.loraFragment.outFeatures} rank=${manifest.loraFragment.rank} α=${manifest.loraFragment.alpha}")

        // 2. Read tensors
        val aWeight = BinTensorReader.read(File(payloadDir, "a_weight.bin"), manifest.aWeight.numel)
        val bWeight = BinTensorReader.read(File(payloadDir, "b_weight.bin"), manifest.bWeight.numel)
        val activation = BinTensorReader.read(File(payloadDir, "activation_input.bin"), manifest.activationInput.numel)
        val upstream = BinTensorReader.read(File(payloadDir, "upstream_grad.bin"), manifest.upstreamGrad.numel)
        val reference = BinTensorReader.read(File(payloadDir, "reference_gradient.bin"), manifest.referenceGradient.numel)

        logger(BinTensorReader.statsSummary("A", aWeight))
        logger(BinTensorReader.statsSummary("B", bWeight))
        logger(BinTensorReader.statsSummary("x", activation))
        logger(BinTensorReader.statsSummary("upstream", upstream))
        logger(BinTensorReader.statsSummary("reference", reference))

        // Shape math
        val bs = manifest.activationInput.shape[0] * manifest.activationInput.shape[1]
        val inFeat = manifest.loraFragment.inFeatures
        val rank = manifest.loraFragment.rank
        val outFeat = manifest.loraFragment.outFeatures
        val scale = manifest.loraFragment.scale

        // 3. Forward
        val fwdStart = System.nanoTime()
        val (intermediate, _output) = LoRAMath.forward(
            x = activation, aWeight = aWeight, bWeight = bWeight,
            bs = bs, inFeat = inFeat, rank = rank, outFeat = outFeat,
            scale = scale
        )
        val fwdMs = (System.nanoTime() - fwdStart) / 1_000_000f
        logger("Forward: ${fwdMs} ms")

        // 4. Backward → dL/dB
        val bwdStart = System.nanoTime()
        val computedDB = LoRAMath.backwardDB(
            intermediate = intermediate,
            upstream = upstream,
            bs = bs, rank = rank, outFeat = outFeat,
            scale = scale
        )
        val bwdMs = (System.nanoTime() - bwdStart) / 1_000_000f
        logger("Backward: ${bwdMs} ms")

        // 5. Compare
        logger(BinTensorReader.statsSummary("dB computed", computedDB))
        val cosine = LoRAMath.cosineSimilarity(computedDB, reference)
        val maxErr = LoRAMath.maxAbsError(computedDB, reference)
        logger("cosine=%.6f max_abs_err=%.6e".format(cosine, maxErr))

        val passed = cosine >= manifest.tolerance.cosineSimilarityMin
        val totalMs = (System.nanoTime() - totalStart) / 1_000_000f

        // 6. Hash for reproducibility check
        val gradHash = sha256Hex(computedDB)

        return Gate1Result(
            job_id = jobId,
            device_id = deviceId,
            device_model = deviceModel,
            android_version = androidVersion,
            passed = passed,
            metrics = Gate1Metrics(
                cosine_similarity = cosine,
                max_abs_error = maxErr,
                forward_time_ms = fwdMs,
                backward_time_ms = bwdMs,
                total_time_ms = totalMs
            ),
            gradient_hash_sha256 = gradHash,
            notes = null
        )
    }

    /** Serialize a result to JSON for upload. */
    fun toJson(result: Gate1Result): String {
        return json.encodeToString(Gate1Result.serializer(), result)
    }

    private fun sha256Hex(arr: FloatArray): String {
        val bytes = java.nio.ByteBuffer.allocate(arr.size * 4)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (v in arr) bytes.putFloat(v)
        val digest = MessageDigest.getInstance("SHA-256")
        return digest.digest(bytes.array()).joinToString("") { "%02x".format(it) }
    }

    companion object {
        private val json = Json { prettyPrint = false; ignoreUnknownKeys = true }
    }
}
