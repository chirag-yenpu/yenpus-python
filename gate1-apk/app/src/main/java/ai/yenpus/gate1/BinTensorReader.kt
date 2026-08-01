package ai.yenpus.gate1

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Reads raw little-endian float32 tensor files (.bin) into FloatArrays.
 *
 * These files are produced by the Python side using:
 *     tensor.astype("<f4").tofile(path)
 *
 * The Kotlin side must match: little-endian, float32, row-major.
 */
object BinTensorReader {

    /**
     * Read a .bin file as a flat FloatArray.
     * Caller is responsible for reshaping into the intended shape.
     */
    fun read(file: File, expectedNumel: Int? = null): FloatArray {
        val bytes = file.readBytes()
        require(bytes.size % 4 == 0) {
            "File ${file.name} has ${bytes.size} bytes — not divisible by 4 (float32 misaligned)"
        }
        val floats = FloatArray(bytes.size / 4)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        buf.get(floats)

        expectedNumel?.let {
            require(floats.size == it) {
                "File ${file.name}: expected $it floats, got ${floats.size}"
            }
        }
        return floats
    }

    /**
     * Sanity check — compute a stable checksum of a tensor for comparison
     * with Python autograd output during debugging.
     */
    fun statsSummary(name: String, arr: FloatArray): String {
        if (arr.isEmpty()) return "$name: empty"
        var sum = 0.0
        var sumSq = 0.0
        var min = arr[0]
        var max = arr[0]
        for (v in arr) {
            sum += v
            sumSq += v.toDouble() * v.toDouble()
            if (v < min) min = v
            if (v > max) max = v
        }
        val mean = sum / arr.size
        val std = kotlin.math.sqrt((sumSq / arr.size) - mean * mean).toFloat()
        return "$name: n=${arr.size} mean=%.4f std=%.4f min=%.4f max=%.4f"
            .format(mean, std, min, max)
    }
}
