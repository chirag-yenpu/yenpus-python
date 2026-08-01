package ai.yenpus.gate1

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer

/**
 * Optional cross-check: run the LoRA fragment through ONNX Runtime on-device.
 * Compare its output against our pure Kotlin forward() — they should agree
 * within float precision.
 *
 * The manual math in LoRAMath is authoritative for Gate 1. ORT here is used
 * as an independent second opinion.
 */
class OnnxForwardRunner(private val onnxFile: File) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        onnxFile.absolutePath,
        OrtSession.SessionOptions()
    )

    /**
     * Run the fragment on an input tensor of shape [bs, in_features].
     * Returns a flat FloatArray of shape [bs, out_features].
     */
    fun run(input: FloatArray, bs: Int, inFeat: Int): FloatArray {
        val shape = longArrayOf(bs.toLong(), inFeat.toLong())
        val buffer = FloatBuffer.wrap(input)
        OnnxTensor.createTensor(env, buffer, shape).use { onnxIn ->
            val inputName = session.inputNames.iterator().next()
            session.run(mapOf(inputName to onnxIn)).use { results ->
                @Suppress("UNCHECKED_CAST")
                val out = results[0].value as Array<FloatArray>
                val flat = FloatArray(out.size * out[0].size)
                var idx = 0
                for (row in out) {
                    for (v in row) flat[idx++] = v
                }
                return flat
            }
        }
    }

    override fun close() {
        session.close()
    }
}
