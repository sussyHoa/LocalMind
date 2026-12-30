package com.localmind.app.ui.models

import androidx.compose.foundation.background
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
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material.icons.outlined.Verified
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.localmind.app.BuildConfig
import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfiler
import java.util.Locale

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
    modifier: Modifier = Modifier
) {
    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
        contentPadding = PaddingValues(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item(key = "hardware") {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Outlined.Memory, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(8.dp))
                        Text("Thiết bị & Phân khúc AI · v${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.titleMedium)
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "RAM: %.1f GB | Nhân lớn: %d | ABI: %s".format(
                            HardwareProfiler.bytesToGb(state.profile.totalRamBytes),
                            state.profile.bigCores,
                            state.profile.supportedAbis.firstOrNull() ?: "unknown"
                        ),
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Text(
                        text = "Phân khúc đang áp dụng: ${state.profile.activeTier.labelVi}" +
                            if (state.profile.isSimulated) " (Giả lập)" else " (Tự động)",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.tertiary
                    )
                    Spacer(Modifier.height(8.dp))
                    Text("Giả lập cấu hình (Dev Tier Simulator):", style = MaterialTheme.typography.labelSmall)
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

        item(key = "actions") {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                Button(onClick = onImportGgufClick, modifier = Modifier.weight(1f).height(48.dp)) {
                    Icon(Icons.Outlined.UploadFile, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Import .gguf")
                }
                OutlinedButton(
                    onClick = onRunBenchmark,
                    enabled = state.activeModelId != null && !state.isBenchmarking,
                    modifier = Modifier.weight(1f).height(48.dp)
                ) {
                    Icon(Icons.Outlined.Speed, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(if (state.isBenchmarking) "Đang đo..." else "Benchmark")
                }
            }
        }

        state.statusMessage?.let { msg ->
            item(key = "status") {
                Surface(color = MaterialTheme.colorScheme.surfaceVariant, shape = RoundedCornerShape(10.dp), modifier = Modifier.fillMaxWidth()) {
                    Text(msg, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(12.dp))
                }
            }
        }

        item(key = "perf") {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Text("Cài đặt hiệu năng", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(6.dp))
                    Text("Số luồng CPU: ${state.selectedThreads}", style = MaterialTheme.typography.bodyMedium)
                    Slider(
                        value = state.selectedThreads.toFloat(),
                        onValueChange = { onThreadsChange(it.toInt()) },
                        valueRange = 1f..8f,
                        steps = 6
                    )
                    Text("Ngữ cảnh (n_ctx): ${state.selectedCtx}", style = MaterialTheme.typography.bodyMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(2048, 4096, 8192).forEach { ctx ->
                            FilterChip(
                                selected = state.selectedCtx == ctx,
                                onClick = { onCtxChange(ctx) },
                                label = { Text("$ctx") }
                            )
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
            }
        }

        items(state.catalog, key = { it.modelId }) { item ->
            val isActive = state.activeModelId == item.modelId
            val isInstalled = state.installedFiles.containsKey(item.modelId)
            val downloadState = state.downloads[item.modelId] ?: ModelDownloadState.Idle
            val sizeLabel = formatModelSize(item.sizeBytes)

            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(item.displayName, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                        if (isActive && state.activeModelShaVerified) {
                            Icon(Icons.Outlined.Verified, contentDescription = "SHA-256 đã xác thực", tint = MaterialTheme.colorScheme.tertiary)
                        }
                    }
                    Text(
                        text = "${item.quantization} · $sizeLabel · Tối thiểu %.1f GB RAM".format(
                            item.minRamMb / 1024.0
                        ),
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
                                    "Đang kích hoạt ✓",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = MaterialTheme.colorScheme.primary
                                )
                                OutlinedButton(
                                    onClick = { onDeleteInstalledClick(item.modelId) },
                                    modifier = Modifier.height(40.dp)
                                ) {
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
                                OutlinedButton(
                                    onClick = { onCancelDownloadClick(item.modelId) },
                                    modifier = Modifier.height(40.dp)
                                ) {
                                    Text("Hủy tải")
                                }
                            }
                        }
                        isInstalled -> {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    onClick = { onActivateInstalledClick(item.modelId) },
                                    modifier = Modifier.height(44.dp)
                                ) {
                                    Text("Dùng ngay")
                                }
                                OutlinedButton(
                                    onClick = { onDeleteInstalledClick(item.modelId) },
                                    modifier = Modifier.height(44.dp)
                                ) {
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
                            Button(
                                onClick = { onDownloadClick(item.modelId) },
                                modifier = Modifier.height(44.dp)
                            ) {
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
    }
}
