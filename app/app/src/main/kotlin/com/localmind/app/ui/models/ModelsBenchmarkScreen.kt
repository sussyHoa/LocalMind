package com.localmind.app.ui.models

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material.icons.outlined.Verified
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.localmind.app.BuildConfig
import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.data.ModelCatalogItem
import java.util.Locale

private const val BASE_COMPARISON_MODEL_ID = "localmind-qwen3-1.7b-rag-v2-q4km"

internal fun formatDownloadProgress(
    progressPct: Int,
    downloadedBytes: Long,
    totalBytes: Long,
    speedMbps: Double
): String {
    val dlMb = downloadedBytes / (1024.0 * 1024.0)
    val totalMb = totalBytes / (1024.0 * 1024.0)
    return String.format(
        Locale.US,
        "Đang tải: %d%% (%.0f / %.0f MB · %.1f MB/s)",
        progressPct,
        dlMb,
        totalMb,
        speedMbps
    )
}

private fun formatModelSize(bytes: Long): String {
    val mb = bytes / (1024.0 * 1024.0)
    return if (mb >= 1024.0) "%.2f GB".format(mb / 1024.0) else "%.0f MB".format(mb)
}

@Composable
fun ModelsBenchmarkScreen(
    state: ModelsBenchmarkUiState,
    onSelectSimulatedTier: (DeviceTier?) -> Unit,
    onImportGgufClick: () -> Unit,
    onDownloadClick: (String) -> Unit,
    onCancelDownloadClick: (String) -> Unit,
    onActivateInstalledClick: (String) -> Unit,
    onDeleteInstalledClick: (String) -> Unit,
    onThreadsChange: (Int) -> Unit,
    onCtxChange: (Int) -> Unit,
    onRunBenchmark: () -> Unit,
    onToggleShowTechMetrics: (Boolean) -> Unit = {},
    onReloadActiveModel: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    var advancedExpanded by rememberSaveable { mutableStateOf(false) }
    var pendingDeleteModel by remember { mutableStateOf<Pair<String, String>?>(null) }

    val primaryCatalog = remember(state.catalog) {
        state.catalog.filterNot { it.modelId == BASE_COMPARISON_MODEL_ID }
    }
    val comparisonCatalog = remember(state.catalog) {
        state.catalog.filter { it.modelId == BASE_COMPARISON_MODEL_ID }
    }
    val catalogIds = remember(state.catalog) {
        state.catalog.map { it.modelId }.toSet()
    }
    val customInstalled = remember(state.installedFiles, catalogIds) {
        state.installedFiles.filterKeys { it !in catalogIds }.toList()
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
        contentPadding = PaddingValues(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "header") {
            Column {
                Text("Trợ lý AI offline", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
                Text(
                    text = "Tải 1 lần, dùng mãi mãi không cần Internet",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        state.statusMessage?.let { msg ->
            item(key = "status") {
                Surface(color = MaterialTheme.colorScheme.surfaceVariant, shape = RoundedCornerShape(10.dp), modifier = Modifier.fillMaxWidth()) {
                    Text(msg, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(12.dp))
                }
            }
        }

        items(primaryCatalog, key = { it.modelId }) { item ->
            CatalogModelCard(
                item = item,
                isActive = state.activeModelId == item.modelId,
                activeShaVerified = state.activeModelShaVerified,
                isInstalled = state.installedFiles.containsKey(item.modelId),
                isLoadingModel = state.isLoadingModel,
                downloadState = state.downloads[item.modelId] ?: ModelDownloadState.Idle,
                onDownloadClick = { onDownloadClick(item.modelId) },
                onCancelDownloadClick = { onCancelDownloadClick(item.modelId) },
                onActivateClick = { onActivateInstalledClick(item.modelId) },
                onRequestDelete = { pendingDeleteModel = item.modelId to item.displayName }
            )
        }

        // Show custom imported .gguf models so they are never invisible
        items(customInstalled, key = { "custom-${it.first}" }) { (modelId, sizeBytes) ->
            val isActive = state.activeModelId == modelId
            val sizeLabel = formatModelSize(sizeBytes)
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text(modelId, style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = "Model tùy chỉnh · $sizeLabel",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Spacer(Modifier.height(10.dp))
                    if (isActive) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text("Đang kích hoạt ✓", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                            OutlinedButton(
                                onClick = { pendingDeleteModel = modelId to modelId },
                                modifier = Modifier.height(40.dp)
                            ) { Text("Xóa") }
                        }
                    } else {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(
                                onClick = { onActivateInstalledClick(modelId) },
                                enabled = !state.isLoadingModel,
                                modifier = Modifier.height(44.dp)
                            ) {
                                Text(if (state.isLoadingModel) "Đang nạp..." else "Dùng ngay")
                            }
                            OutlinedButton(
                                onClick = { pendingDeleteModel = modelId to modelId },
                                modifier = Modifier.height(44.dp)
                            ) { Text("Xóa") }
                        }
                    }
                }
            }
        }

        // Collapsible Advanced / Developer section (closed by default)
        item(key = "advanced") {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { advancedExpanded = !advancedExpanded }
                            .padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text("Cài đặt nâng cao", style = MaterialTheme.typography.titleMedium)
                        Icon(
                            imageVector = if (advancedExpanded) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                            contentDescription = null
                        )
                    }
                    AnimatedVisibility(visible = advancedExpanded) {
                        Column(verticalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.padding(top = 10.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text("Hiện thông số hiệu năng (tok/s, RAM)", style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                                Switch(
                                    checked = state.showTechMetrics,
                                    onCheckedChange = onToggleShowTechMetrics
                                )
                            }

                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                                OutlinedButton(onClick = onImportGgufClick, modifier = Modifier.weight(1f).height(46.dp)) {
                                    Icon(Icons.Outlined.UploadFile, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("Import .gguf")
                                }
                                OutlinedButton(
                                    onClick = onRunBenchmark,
                                    enabled = state.activeModelId != null && !state.isBenchmarking,
                                    modifier = Modifier.weight(1f).height(46.dp)
                                ) {
                                    Icon(Icons.Outlined.Speed, contentDescription = null, modifier = Modifier.size(18.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text(if (state.isBenchmarking) "Đang đo..." else "Benchmark")
                                }
                            }

                            Column {
                                Text("Số luồng CPU: ${state.selectedThreads}", style = MaterialTheme.typography.bodyMedium)
                                Slider(
                                    value = state.selectedThreads.toFloat(),
                                    onValueChange = { onThreadsChange(it.toInt()) },
                                    valueRange = 1f..8f,
                                    steps = 6
                                )
                                Text("Độ dài ngữ cảnh (n_ctx): ${state.selectedCtx}", style = MaterialTheme.typography.bodyMedium)
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    listOf(2048, 4096, 8192).forEach { ctx ->
                                        FilterChip(
                                            selected = state.selectedCtx == ctx,
                                            onClick = { onCtxChange(ctx) },
                                            label = { Text("$ctx") }
                                        )
                                    }
                                }
                                if (state.activeModelId != null && (state.selectedThreads != state.loadedThreads || state.selectedCtx != state.loadedCtx)) {
                                    Spacer(Modifier.height(8.dp))
                                    Button(
                                        onClick = onReloadActiveModel,
                                        enabled = !state.isLoadingModel,
                                        modifier = Modifier.fillMaxWidth()
                                    ) {
                                        Text(if (state.isLoadingModel) "Đang nạp lại..." else "Áp dụng & nạp lại")
                                    }
                                }
                                state.lastBenchmark?.let { r ->
                                    Spacer(Modifier.height(8.dp))
                                    Text(
                                        text = "Kết quả: %.1f tok/s | Prompt %.1f tok/s | TTFT %d ms | %.0f MB RSS".format(
                                            r.generationTps, r.promptEvalTps, r.ttftMs, r.peakRssMb
                                        ),
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.tertiary
                                    )
                                }
                            }

                            comparisonCatalog.forEach { item ->
                                CatalogModelCard(
                                    item = item,
                                    isActive = state.activeModelId == item.modelId,
                                    activeShaVerified = state.activeModelShaVerified,
                                    isInstalled = state.installedFiles.containsKey(item.modelId),
                                    isLoadingModel = state.isLoadingModel,
                                    downloadState = state.downloads[item.modelId] ?: ModelDownloadState.Idle,
                                    onDownloadClick = { onDownloadClick(item.modelId) },
                                    onCancelDownloadClick = { onCancelDownloadClick(item.modelId) },
                                    onActivateClick = { onActivateInstalledClick(item.modelId) },
                                    onRequestDelete = { pendingDeleteModel = item.modelId to item.displayName }
                                )
                            }

                            Text(
                                text = "Thiết bị: RAM %.1f GB · %d nhân · %s · v%s".format(
                                    HardwareProfiler.bytesToGb(state.profile.totalRamBytes),
                                    state.profile.bigCores,
                                    state.profile.supportedAbis.firstOrNull() ?: "unknown",
                                    BuildConfig.VERSION_NAME
                                ),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )

                            if (BuildConfig.DEBUG) {
                                Column {
                                    Text("Giả lập phân khúc (chỉ bản Debug):", style = MaterialTheme.typography.labelSmall)
                                    Row(
                                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        FilterChip(selected = !state.profile.isSimulated, onClick = { onSelectSimulatedTier(null) }, label = { Text("Thật") })
                                        FilterChip(selected = state.profile.activeTier == DeviceTier.ENTRY_4GB && state.profile.isSimulated, onClick = { onSelectSimulatedTier(DeviceTier.ENTRY_4GB) }, label = { Text("4 GB") })
                                        FilterChip(selected = state.profile.activeTier == DeviceTier.MAINSTREAM_8GB && state.profile.isSimulated, onClick = { onSelectSimulatedTier(DeviceTier.MAINSTREAM_8GB) }, label = { Text("8 GB") })
                                        FilterChip(selected = state.profile.activeTier == DeviceTier.FLAGSHIP_12GB_PLUS && state.profile.isSimulated, onClick = { onSelectSimulatedTier(DeviceTier.FLAGSHIP_12GB_PLUS) }, label = { Text("16 GB") })
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pendingDeleteModel?.let { (modelId, name) ->
        AlertDialog(
            onDismissRequest = { pendingDeleteModel = null },
            title = { Text("Xóa model khỏi máy?") },
            text = { Text("File “$name” sẽ bị xóa để giải phóng bộ nhớ. Bạn có thể tải lại bất cứ lúc nào.") },
            confirmButton = {
                Button(onClick = {
                    pendingDeleteModel = null
                    onDeleteInstalledClick(modelId)
                }) { Text("Xóa") }
            },
            dismissButton = {
                TextButton(onClick = { pendingDeleteModel = null }) { Text("Hủy") }
            }
        )
    }
}

@Composable
private fun CatalogModelCard(
    item: ModelCatalogItem,
    isActive: Boolean,
    activeShaVerified: Boolean,
    isInstalled: Boolean,
    isLoadingModel: Boolean,
    downloadState: ModelDownloadState,
    onDownloadClick: () -> Unit,
    onCancelDownloadClick: () -> Unit,
    onActivateClick: () -> Unit,
    onRequestDelete: () -> Unit
) {
    val sizeLabel = formatModelSize(item.sizeBytes)
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(item.displayName, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                if (isActive && activeShaVerified) {
                    Icon(Icons.Outlined.Verified, contentDescription = "Đã xác thực an toàn", tint = MaterialTheme.colorScheme.tertiary)
                }
            }
            Text(
                text = "$sizeLabel · RAM tối thiểu %.0f GB".format(item.minRamMb / 1024.0),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            if (item.notes.isNotBlank()) {
                Spacer(Modifier.height(4.dp))
                Text(item.notes, style = MaterialTheme.typography.bodyMedium)
            }
            Spacer(Modifier.height(10.dp))

            when {
                isActive -> {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            "Đang sử dụng ✓",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary
                        )
                        OutlinedButton(onClick = onRequestDelete, modifier = Modifier.height(40.dp)) {
                            Text("Xóa")
                        }
                    }
                }
                downloadState is ModelDownloadState.Downloading -> {
                    LinearProgressIndicator(
                        progress = { (downloadState.progressPct / 100f).coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(6.dp))
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = formatDownloadProgress(
                                progressPct = downloadState.progressPct,
                                downloadedBytes = downloadState.downloadedBytes,
                                totalBytes = if (downloadState.totalBytes > 0) downloadState.totalBytes else item.sizeBytes,
                                speedMbps = downloadState.speedMbps
                            ),
                            style = MaterialTheme.typography.labelSmall,
                            modifier = Modifier.weight(1f)
                        )
                        Spacer(Modifier.width(8.dp))
                        OutlinedButton(onClick = onCancelDownloadClick, modifier = Modifier.height(40.dp)) {
                            Text("Hủy tải")
                        }
                    }
                }
                downloadState is ModelDownloadState.Verifying -> {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Spacer(Modifier.height(6.dp))
                    Text("Đang kiểm tra file...", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.primary)
                }
                isInstalled -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            onClick = onActivateClick,
                            enabled = !isLoadingModel,
                            modifier = Modifier.height(44.dp)
                        ) {
                            Text(if (isLoadingModel) "Đang nạp..." else "Dùng ngay")
                        }
                        OutlinedButton(onClick = onRequestDelete, modifier = Modifier.height(44.dp)) {
                            Text("Xóa")
                        }
                    }
                }
                else -> {
                    if (downloadState is ModelDownloadState.Failed) {
                        Text(
                            text = "Lỗi tải: ${downloadState.error}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error
                        )
                        Spacer(Modifier.height(6.dp))
                    }
                    Button(onClick = onDownloadClick, modifier = Modifier.height(44.dp)) {
                        Text(
                            if (downloadState is ModelDownloadState.Failed) "Tải lại ($sizeLabel)"
                            else "Tải xuống ($sizeLabel)"
                        )
                    }
                }
            }
        }
    }
}
