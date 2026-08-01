package ai.yenpus.gate1

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * JVM unit tests — do NOT require a device.
 * Run with:  ./gradlew :app:test
 */
class LoRAMathTest {

    @Test
    fun matmulProducesCorrectValues() {
        // A = [[1, 2, 3], [4, 5, 6]]  (2×3)
        // B = [[1, 2], [3, 4], [5, 6]] (3×2)
        // Expected C = [[22, 28], [49, 64]]
        val a = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        val b = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        val c = LoRAMath.matmul(a, b, m = 2, k = 3, n = 2)
        assertEquals(22f, c[0], 1e-6f)
        assertEquals(28f, c[1], 1e-6f)
        assertEquals(49f, c[2], 1e-6f)
        assertEquals(64f, c[3], 1e-6f)
    }

    @Test
    fun matmulTransposeAProducesCorrectValues() {
        // Aᵀ × B where A shape is [k=2, m=3], B shape is [k=2, n=2]
        // A stored row-major = [[a00, a01, a02], [a10, a11, a12]]
        // Result[i,j] = sum_p A[p, i] * B[p, j]
        val a = floatArrayOf(
            1f, 2f, 3f,     // row 0
            4f, 5f, 6f      // row 1
        )
        val b = floatArrayOf(
            1f, 2f,          // row 0
            3f, 4f           // row 1
        )
        val out = LoRAMath.matmulTransposeA(a, b, m = 3, k = 2, n = 2)
        // out[0,0] = A[0,0]*B[0,0] + A[1,0]*B[1,0] = 1*1 + 4*3 = 13
        // out[0,1] = A[0,0]*B[0,1] + A[1,0]*B[1,1] = 1*2 + 4*4 = 18
        // out[1,0] = 2*1 + 5*3 = 17
        // out[2,1] = 3*2 + 6*4 = 30
        assertEquals(13f, out[0], 1e-6f)
        assertEquals(18f, out[1], 1e-6f)
        assertEquals(17f, out[2], 1e-6f)
        assertEquals(30f, out[5], 1e-6f)
    }

    @Test
    fun cosineSimilarityIdenticalVectors() {
        val v = floatArrayOf(1f, 2f, 3f, 4f, 5f)
        assertEquals(1f, LoRAMath.cosineSimilarity(v, v), 1e-6f)
    }

    @Test
    fun cosineSimilarityOrthogonalVectors() {
        val a = floatArrayOf(1f, 0f)
        val b = floatArrayOf(0f, 1f)
        assertEquals(0f, LoRAMath.cosineSimilarity(a, b), 1e-6f)
    }

    @Test
    fun forwardMatchesExpectedShapes() {
        val bs = 4; val inFeat = 6; val rank = 2; val outFeat = 3
        val x = FloatArray(bs * inFeat) { it * 0.01f }
        val a = FloatArray(inFeat * rank) { (it + 1) * 0.01f }
        val b = FloatArray(rank * outFeat) { (it + 1) * 0.02f }
        val (intermediate, output) = LoRAMath.forward(
            x, a, b, bs = bs, inFeat = inFeat, rank = rank, outFeat = outFeat, scale = 2.0f
        )
        assertEquals(bs * rank, intermediate.size)
        assertEquals(bs * outFeat, output.size)
    }

    @Test
    fun backwardDBShapeIsRankByOutFeat() {
        val bs = 128; val rank = 8; val outFeat = 768
        val intermediate = FloatArray(bs * rank) { 0.1f }
        val upstream = FloatArray(bs * outFeat) { 0.05f }
        val dB = LoRAMath.backwardDB(
            intermediate, upstream,
            bs = bs, rank = rank, outFeat = outFeat, scale = 2.0f
        )
        assertEquals(rank * outFeat, dB.size)
    }

    @Test
    fun fullPipelineMathIsSelfConsistent() {
        // Small end-to-end sanity check — no reference file needed.
        // We do the full LoRA math with random-ish inputs and verify:
        //   1. shapes are correct
        //   2. gradient is non-degenerate (not all zeros)
        //   3. output values are finite
        val bs = 16; val inFeat = 32; val rank = 4; val outFeat = 24
        val scale = 2.0f

        val x = FloatArray(bs * inFeat) { (it % 7 - 3) * 0.1f }
        val a = FloatArray(inFeat * rank) { (it % 5 - 2) * 0.03f }
        val b = FloatArray(rank * outFeat) { (it % 3 - 1) * 0.04f }
        val upstream = FloatArray(bs * outFeat) { 0.05f }

        val (intermediate, output) = LoRAMath.forward(x, a, b, bs, inFeat, rank, outFeat, scale)
        val dB = LoRAMath.backwardDB(intermediate, upstream, bs, rank, outFeat, scale)

        assertTrue("output all finite", output.all { it.isFinite() })
        assertTrue("dB all finite", dB.all { it.isFinite() })
        assertTrue("dB not all zeros", dB.any { abs(it) > 1e-6f })
    }
}
