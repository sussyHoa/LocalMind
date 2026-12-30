package com.localmind.app.ui.models

import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfile
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.core.MemoryDecision
import com.localmind.app.core.MemoryGuard
import com.localmind.app.data.ModelCatalogItem
import com.localmind.app.inference.BenchmarkReport
import com.localmind.app.inference.LlmEngine
import java.io.File
import kotlinx.collections.immutable.ImmutableList
import kotlinx.collections.immutable.persistentListOf
import kotlinx.collections.immutable.toImmutableList
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import org.json.JSONObject

sealed class ModelDownloadState {
    data object Idle : ModelDownloadState()
    data class Downloading(
        val progressPct: Int,
        val downloadedBytes: Long,
        val totalBytes: Long,
        val speedMbps: Double
    ) : ModelDownloadState()
    data object Verifying : ModelDownloadState()
    data class Failed(val error: String) : ModelDownloadState()
}

data class ModelsBenchmarkUiState(
    val profile: HardwareProfile,
    val catalog: ImmutableList<ModelCatalogItem> = persistentListOf(),
    val installedFiles: Map<String, Long> = emptyMap(),
    val downloads: Map<String, ModelDownloadState> = emptyMap(),
    val activeModelId: String? = null,
    val activeModelShaVerified: Boolean = false,
    val isLoadingModel: Boolean = false,
    val selectedThreads: Int = 4,
    val selectedCtx: Int = 4096,
    val loadedThreads: Int = 4,
    val loadedCtx: Int = 4096,
    val showTechMetrics: Boolean = false,
    val pendingCustomModel: Pair<File, String>? = null,
    val lastBenchmark: BenchmarkReport? = null,
    val isBenchmarking: Boolean = false,
    val statusMessage: String? = null
)

class ModelsBenchmarkViewModel(
    private val initialProfile: HardwareProfile,
    catalogItems: List<ModelCatalogItem>,
    private val engine: LlmEngine,
    private val availRamProvider: () -> Long = { 4L * 1024L * 1024L * 1024L }
) {
    private val _uiState = MutableStateFlow(
        ModelsBenchmarkUiState(
            profile = initialProfile,
            catalog = catalogItems.toImmutableList(),
            selectedThreads = initialProfile.recommendedThreads,
            selectedCtx = initialProfile.defaultContextLength,
            loadedThreads = initialProfile.recommendedThreads,
            loadedCtx = initialProfile.defaultContextLength
        )
    )
    val uiState: StateFlow<ModelsBenchmarkUiState> = _uiState.asStateFlow()

    fun setSimulatedTier(tier: DeviceTier?) {
        val next = HardwareProfiler.classify(
            totalRamBytes = initialProfile.totalRamBytes,
            supportedAbis = initialProfile.supportedAbis,
            bigCores = initialProfile.bigCores,
            simulatedTierOverride = tier
        )
        _uiState.update {
            it.copy(
                profile = next,
                selectedThreads = next.recommendedThreads,
                selectedCtx = next.defaultContextLength,
                statusMessage = if (tier == null) "Đã về chế độ nhận diện thật (${next.detectedTier.labelVi})."
                else "Đang giả lập ${next.activeTier.labelVi}."
            )
        }
    }

    fun setThreads(threads: Int) {
        _uiState.update { it.copy(selectedThreads = threads.coerceIn(1, 8)) }
    }

    fun setContextLength(ctx: Int) {
        _uiState.update { it.copy(selectedCtx = ctx) }
    }

    fun setShowTechMetrics(show: Boolean) {
        _uiState.update { it.copy(showTechMetrics = show) }
    }

    fun setPendingCustomModel(pair: Pair<File, String>?) {
        _uiState.update { it.copy(pendingCustomModel = pair) }
    }

    fun setLoadingModel(loading: Boolean) {
        _uiState.update { it.copy(isLoadingModel = loading) }
    }

    fun setStatusMessage(msg: String?) {
        _uiState.update { it.copy(statusMessage = msg) }
    }

    fun refreshInstalledFiles(modelsDir: File) {
        val found = modelsDir.listFiles()
            ?.filter { it.isFile && it.extension.equals("gguf", ignoreCase = true) && it.length() > 0L }
            ?.associate { it.nameWithoutExtension to it.length() }
            ?: emptyMap()
        _uiState.update { it.copy(installedFiles = found) }
    }

    fun updateDownloadState(modelId: String, state: ModelDownloadState) {
        _uiState.update { current ->
            val next = current.downloads.toMutableMap()
            if (state is ModelDownloadState.Idle) {
                next.remove(modelId)
            } else {
                next[modelId] = state
            }
            current.copy(downloads = next)
        }
    }

    fun deleteInstalledModel(modelId: String, modelsDir: File, onUnloaded: () -> Unit = {}) {
        val wasActive = _uiState.value.activeModelId == modelId
        if (wasActive) {
            engine.unloadModel()
            _uiState.update { it.copy(activeModelId = null, activeModelShaVerified = false) }
            onUnloaded()
        }
        File(modelsDir, "$modelId.gguf").delete()
        File(modelsDir, "$modelId.gguf.part").delete()
        refreshInstalledFiles(modelsDir)
        _uiState.update {
            it.copy(statusMessage = "Đã xóa gói AI khỏi máy.")
        }
    }

    fun activateLocalModel(modelId: String, filePath: String, fileSizeBytes: Long, shaVerified: Boolean): Boolean {
        if (_uiState.value.isLoadingModel) return false
        val requestedCtx = _uiState.value.selectedCtx
        val requestedThreads = _uiState.value.selectedThreads
        val decision = MemoryGuard.evaluateLoad(
            fileSizeBytes = fileSizeBytes,
            availRamBytes = availRamProvider(),
            requestedCtx = requestedCtx
        )
        return when (decision) {
            is MemoryDecision.SuggestLighterTier -> {
                _uiState.update { it.copy(statusMessage = "${decision.reason} Hãy chọn gói nhẹ hơn (LocalMind Gọn nhẹ 378 MB).") }
                false
            }
            is MemoryDecision.Allowed -> {
                _uiState.update { it.copy(isLoadingModel = true) }
                val ok = try {
                    engine.loadModel(filePath, nCtx = decision.nCtx, nThreads = requestedThreads)
                } finally {
                    _uiState.update { it.copy(isLoadingModel = false) }
                }
                _uiState.update {
                    it.copy(
                        activeModelId = if (ok) modelId else it.activeModelId,
                        activeModelShaVerified = ok && shaVerified,
                        selectedCtx = if (ok) decision.nCtx else it.selectedCtx,
                        loadedCtx = if (ok) decision.nCtx else it.loadedCtx,
                        loadedThreads = if (ok) requestedThreads else it.loadedThreads,
                        statusMessage = if (ok) "Trợ lý AI đã sẵn sàng dùng offline."
                        else "Không thể khởi động file model."
                    )
                }
                ok
            }
        }
    }

    fun reloadActiveModel(modelsDir: File, onActivated: (String, Boolean) -> Unit = { _, _ -> }): Boolean {
        val activeId = _uiState.value.activeModelId ?: return false
        val file = File(modelsDir, "$activeId.gguf")
        if (!file.exists()) {
            _uiState.update { it.copy(statusMessage = "Không tìm thấy file model trên máy.") }
            return false
        }
        val shaVerified = _uiState.value.activeModelShaVerified
        val ok = activateLocalModel(activeId, file.absolutePath, file.length(), shaVerified)
        if (ok) {
            val label = _uiState.value.catalog.firstOrNull { it.modelId == activeId }?.displayName ?: activeId
            onActivated(label, true)
        }
        return ok
    }

    fun runBenchmark(isChatGenerating: Boolean = false): BenchmarkReport? {
        if (isChatGenerating) {
            _uiState.update { it.copy(statusMessage = "Hãy chờ AI trả lời xong trước khi đo hiệu năng.") }
            return null
        }
        if (!engine.isLoaded) {
            _uiState.update { it.copy(statusMessage = "Chưa nạp model để benchmark.") }
            return null
        }
        _uiState.update { it.copy(isBenchmarking = true) }
        val report = engine.runBenchmark()
        _uiState.update {
            it.copy(
                isBenchmarking = false,
                lastBenchmark = report,
                statusMessage = report?.let { r -> "Benchmark: %.1f tok/s | TTFT %d ms | %.0f MB RAM".format(r.generationTps, r.ttftMs, r.peakRssMb) }
            )
        }
        return report
    }

    fun exportBenchmarkJson(): String? {
        val r = _uiState.value.lastBenchmark ?: return null
        return JSONObject()
            .put("model_path", r.modelPath)
            .put("tier", _uiState.value.profile.activeTier.tierNumber)
            .put("n_ctx", r.nCtx)
            .put("n_threads", r.nThreads)
            .put("ttft_ms", r.ttftMs)
            .put("prompt_eval_tps", r.promptEvalTps)
            .put("generation_tps", r.generationTps)
            .put("peak_rss_mb", r.peakRssMb)
            .toString(2)
    }

    fun handleTrimMemory(
        level: Int,
        releaseEmbedder: () -> Unit,
        unloadLlm: () -> Unit,
        onLlmUnloaded: () -> Unit = {}
    ) {
        releaseEmbedder()
        if (level == 15 || level == 80) {
            unloadLlm()
            onLlmUnloaded()
            _uiState.update {
                it.copy(
                    activeModelId = null,
                    activeModelShaVerified = false,
                    statusMessage = "Hệ thống thiếu RAM — đã tạm giải phóng trợ lý AI."
                )
            }
        }
    }
}
