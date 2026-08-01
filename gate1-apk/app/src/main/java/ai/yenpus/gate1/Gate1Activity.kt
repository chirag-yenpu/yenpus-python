package ai.yenpus.gate1

import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

class Gate1Activity : AppCompatActivity() {

    private lateinit var hubUrlInput: EditText
    private lateinit var jobIdInput: EditText
    private lateinit var runButton: Button
    private lateinit var statusText: TextView
    private lateinit var resultText: TextView
    private lateinit var logText: TextView

    private val deviceId: String by lazy {
        // Stable per-app-install id (device model + install UUID)
        val prefs = getSharedPreferences("gate1", MODE_PRIVATE)
        val existing = prefs.getString("device_id", null)
        if (existing != null) existing else {
            val fresh = "${Build.MODEL.replace(' ', '-')}-${UUID.randomUUID().toString().take(8)}"
            prefs.edit().putString("device_id", fresh).apply()
            fresh
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_gate1)

        hubUrlInput = findViewById(R.id.hubUrlInput)
        jobIdInput = findViewById(R.id.jobIdInput)
        runButton = findViewById(R.id.runButton)
        statusText = findViewById(R.id.statusText)
        resultText = findViewById(R.id.resultText)
        logText = findViewById(R.id.logText)

        runButton.setOnClickListener { runGate1() }
    }

    private fun runGate1() {
        val hubUrl = hubUrlInput.text.toString().trim()
        val jobId = jobIdInput.text.toString().trim()

        if (hubUrl.isEmpty() || jobId.isEmpty()) {
            setStatus("Enter Hub URL and Job ID first.", R.color.fail_red)
            return
        }

        runButton.isEnabled = false
        resultText.text = ""
        logText.text = ""
        setStatus("Starting…", R.color.running_yellow)

        val logs = StringBuilder()
        val logger: (String) -> Unit = { line ->
            logs.append(line).append("\n")
            runOnUiThread { logText.text = logs.toString() }
        }

        lifecycleScope.launch {
            try {
                val hub = HubClient(hubUrl)

                setStatus("Pinging Hub…", R.color.running_yellow)
                logger("Hub URL: $hubUrl")
                logger("Health: ${hub.health()}")

                setStatus("Downloading payload…", R.color.running_yellow)
                val payloadDir = File(filesDir, "payloads/$jobId").apply { mkdirs() }
                hub.downloadPayload(jobId, payloadDir) { msg ->
                    setStatus(msg, R.color.running_yellow)
                    logger(msg)
                }

                setStatus("Validating on device…", R.color.running_yellow)
                val validator = Gate1Validator(
                    payloadDir = payloadDir,
                    deviceId = deviceId,
                    deviceModel = Build.MODEL,
                    androidVersion = Build.VERSION.RELEASE,
                    logger = logger
                )

                val result = withContext(Dispatchers.Default) { validator.validate(jobId) }
                val resultJson = validator.toJson(result)

                setStatus("Uploading result…", R.color.running_yellow)
                logger("POST /gate1/results")
                logger("body: $resultJson")
                val serverAck = hub.submitResult(resultJson)
                logger("Server ack: $serverAck")

                displayResult(result)

            } catch (e: Exception) {
                setStatus("ERROR: ${e.message}", R.color.fail_red)
                logger("Exception: ${e.stackTraceToString()}")
            } finally {
                runOnUiThread { runButton.isEnabled = true }
            }
        }
    }

    private fun displayResult(r: Gate1Result) {
        val statusColor = if (r.passed) R.color.pass_green else R.color.fail_red
        val statusLabel = if (r.passed) "PASS ✓" else "FAIL ✗"
        setStatus("Gate 1: $statusLabel", statusColor)

        val body = buildString {
            appendLine("device        : ${r.device_model} (Android ${r.android_version})")
            appendLine("device_id     : ${r.device_id}")
            appendLine("job_id        : ${r.job_id}")
            appendLine("passed        : ${r.passed}")
            appendLine("cosine        : %.6f".format(r.metrics.cosine_similarity))
            appendLine("max_abs_err   : %.6e".format(r.metrics.max_abs_error))
            appendLine("forward       : %.2f ms".format(r.metrics.forward_time_ms))
            appendLine("backward      : %.2f ms".format(r.metrics.backward_time_ms))
            appendLine("total         : %.2f ms".format(r.metrics.total_time_ms))
            appendLine("gradient hash : ${r.gradient_hash_sha256.take(24)}…")
        }
        runOnUiThread { resultText.text = body }
    }

    private fun setStatus(text: String, colorRes: Int) {
        runOnUiThread {
            statusText.text = text
            statusText.setTextColor(ContextCompat.getColor(this, colorRes))
        }
    }
}
