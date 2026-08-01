package ai.yenpus.gate1

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * HTTP client that talks to the YenPUs Hub.
 *
 * For Gate 1 POC:
 *   - No auth
 *   - Cleartext HTTP allowed (see network_security_config.xml)
 *   - Long timeouts to accommodate large payload downloads
 */
class HubClient(private val baseUrl: String) {

    private val http: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    private fun url(path: String): String {
        val trimmed = baseUrl.trimEnd('/')
        val p = if (path.startsWith("/")) path else "/$path"
        return "$trimmed$p"
    }

    /**
     * Health check — quick verification that Hub is reachable.
     * Returns the body string on success, throws otherwise.
     */
    suspend fun health(): String = withContext(Dispatchers.IO) {
        val req = Request.Builder().url(url("/health")).get().build()
        http.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw RuntimeException("Health check failed: HTTP ${resp.code}")
            resp.body?.string() ?: ""
        }
    }

    /**
     * Download all 7 Gate 1 payload files into localDir.
     * Returns the local File for each expected filename.
     */
    suspend fun downloadPayload(
        jobId: String,
        localDir: File,
        onProgress: (String) -> Unit = {}
    ): Map<String, File> = withContext(Dispatchers.IO) {
        localDir.mkdirs()
        val filenames = listOf(
            "manifest.json",
            "lora_fragment.onnx",
            "a_weight.bin",
            "b_weight.bin",
            "activation_input.bin",
            "upstream_grad.bin",
            "reference_gradient.bin"
        )
        val out = mutableMapOf<String, File>()
        for ((i, filename) in filenames.withIndex()) {
            onProgress("Downloading ${i + 1}/${filenames.size}: $filename")
            val req = Request.Builder()
                .url(url("/payloads/$jobId/$filename"))
                .get()
                .build()
            val local = File(localDir, filename)
            http.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    throw RuntimeException("Download $filename failed: HTTP ${resp.code}")
                }
                resp.body?.byteStream()?.use { stream ->
                    local.outputStream().use { fout -> stream.copyTo(fout) }
                }
            }
            out[filename] = local
        }
        out
    }

    /**
     * Upload a Gate 1 validation result JSON to the Hub.
     */
    suspend fun submitResult(resultJson: String): String = withContext(Dispatchers.IO) {
        val body = resultJson.toRequestBody("application/json".toMediaType())
        val req = Request.Builder()
            .url(url("/gate1/results"))
            .post(body)
            .build()
        http.newCall(req).execute().use { resp ->
            val text = resp.body?.string() ?: ""
            if (!resp.isSuccessful) {
                throw RuntimeException("Result upload failed: HTTP ${resp.code} — $text")
            }
            text
        }
    }
}
