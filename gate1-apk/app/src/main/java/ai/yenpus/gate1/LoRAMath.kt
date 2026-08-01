package ai.yenpus.gate1

/**
 * Pure Kotlin LoRA math — forward + backward passes for a single fragment.
 *
 * Shapes:
 *   activation  x    : [B*S, in]        (flattened from [B, S, in])
 *   a_weight    A    : [in, rank]
 *   b_weight    B    : [rank, out]
 *   upstream_grad U  : [B*S, out]       (dL/doutput arriving from downstream)
 *   scale       α/r  : Float
 *
 * Forward:
 *   intermediate = x @ A                → [B*S, rank]
 *   output       = intermediate @ B * scale  → [B*S, out]
 *
 * Backward (needed for Gate 1 — compute dL/dB):
 *   dL/dB = intermediate.T @ U * scale   → [rank, out]
 *
 * No autograd framework — everything is explicit matrix multiplication on
 * FloatArray. This is the code Gate 1 validates against the Python reference.
 */
object LoRAMath {

    /**
     * Matrix multiplication C = A × B (row-major, no transpose).
     *
     * A: [m × k], B: [k × n], out: [m × n]
     * All arrays are row-major, flattened.
     */
    fun matmul(
        a: FloatArray, b: FloatArray,
        m: Int, k: Int, n: Int
    ): FloatArray {
        val c = FloatArray(m * n)
        // Naive triple loop. For LoRA rank=8 sizes this is fast enough.
        for (i in 0 until m) {
            val aRow = i * k
            val cRow = i * n
            for (j in 0 until n) {
                var acc = 0f
                for (p in 0 until k) {
                    acc += a[aRow + p] * b[p * n + j]
                }
                c[cRow + j] = acc
            }
        }
        return c
    }

    /**
     * Matrix multiplication with A transposed: C = Aᵀ × B.
     *
     * A: [k × m] stored row-major (we treat it as [m × k] transposed),
     * B: [k × n], out: [m × n]
     *
     * i.e. C[i, j] = sum over p of A[p, i] × B[p, j]
     */
    fun matmulTransposeA(
        a: FloatArray, b: FloatArray,
        m: Int, k: Int, n: Int
    ): FloatArray {
        val c = FloatArray(m * n)
        for (i in 0 until m) {
            val cRow = i * n
            for (j in 0 until n) {
                var acc = 0f
                for (p in 0 until k) {
                    acc += a[p * m + i] * b[p * n + j]
                }
                c[cRow + j] = acc
            }
        }
        return c
    }

    /**
     * Full forward pass through the LoRA fragment.
     * Returns Pair(intermediate, output) — intermediate needed for backward.
     */
    fun forward(
        x: FloatArray,          // [bs, inFeat]
        aWeight: FloatArray,    // [inFeat, rank]
        bWeight: FloatArray,    // [rank, outFeat]
        bs: Int, inFeat: Int, rank: Int, outFeat: Int,
        scale: Float
    ): Pair<FloatArray, FloatArray> {
        val intermediate = matmul(x, aWeight, bs, inFeat, rank)      // [bs, rank]
        val output = matmul(intermediate, bWeight, bs, rank, outFeat) // [bs, outFeat]
        for (i in output.indices) output[i] *= scale
        return intermediate to output
    }

    /**
     * Backward: compute dL/dB given intermediate and upstream gradient.
     *
     *   dL/dB = intermediate.T @ upstream * scale
     *
     * intermediate: [bs, rank]  →  transposed to [rank, bs]
     * upstream:     [bs, outFeat]
     * result:       [rank, outFeat]
     */
    fun backwardDB(
        intermediate: FloatArray, // [bs, rank]
        upstream: FloatArray,     // [bs, outFeat]
        bs: Int, rank: Int, outFeat: Int,
        scale: Float
    ): FloatArray {
        // matmulTransposeA treats `intermediate` as if we're computing:
        //   for i in rank: for j in outFeat: sum over p in bs of intermediate[p, i] * upstream[p, j]
        val dB = matmulTransposeA(intermediate, upstream, rank, bs, outFeat)
        for (i in dB.indices) dB[i] *= scale
        return dB
    }

    /**
     * Cosine similarity between two FloatArrays.
     * Returns 1.0 when identical, 0.0 when orthogonal, -1.0 when opposite.
     */
    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "cosine size mismatch: ${a.size} vs ${b.size}" }
        var dot = 0.0
        var aNorm = 0.0
        var bNorm = 0.0
        for (i in a.indices) {
            dot += a[i].toDouble() * b[i].toDouble()
            aNorm += a[i].toDouble() * a[i].toDouble()
            bNorm += b[i].toDouble() * b[i].toDouble()
        }
        if (aNorm < 1e-12 || bNorm < 1e-12) return 0f
        return (dot / (kotlin.math.sqrt(aNorm) * kotlin.math.sqrt(bNorm))).toFloat()
    }

    fun maxAbsError(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size)
        var m = 0f
        for (i in a.indices) {
            val d = kotlin.math.abs(a[i] - b[i])
            if (d > m) m = d
        }
        return m
    }
}
