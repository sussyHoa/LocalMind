package com.localmind.app.ui.chat

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.localmind.app.ui.models.ModelDownloadState
import com.localmind.app.ui.models.formatDownloadProgress
import kotlinx.coroutines.delay

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    state: ChatUiState,
    showTechMetrics: Boolean = false,
    defaultModelDownloadState: ModelDownloadState = ModelDownloadState.Idle,
    hasInstalledModels: Boolean = false,
    isLoadingModel: Boolean = false,
    onQuickDownloadDefault: () -> Unit = {},
    onCancelQuickDownload: () -> Unit = {},
    onGoToModelsTab: () -> Unit = {},
    onClearDocumentFocus: () -> Unit = {},
    onSend: (String) -> Unit,
    onStop: () -> Unit,
    onLanguageChange: (String) -> Unit,
    onToggleThinking: () -> Unit,
    onToggleRag: () -> Unit,
    onQuickAction: (String) -> Unit,
    onSelectCitation: (ChatCitation?) -> Unit,
    onClearChat: () -> Unit,
    onDismissError: () -> Unit,
    modifier: Modifier = Modifier
) {
    var input by rememberSaveable { mutableStateOf("") }
    var showClearDialog by rememberSaveable { mutableStateOf(false) }
    var showLangMenu by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()

    // Scroll only when a new message is added — let users scroll up freely while streaming
    LaunchedEffect(state.messages.size) {
        if (state.messages.isNotEmpty()) {
            listState.animateScrollToItem(state.messages.lastIndex)
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .imePadding()
    ) {
        // Clean header bar
        Surface(
            color = MaterialTheme.colorScheme.surface,
            tonalElevation = 1.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = state.activeModelLabel,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = if (showTechMetrics) {
                            "%.1f tok/s | TTFT %d ms | %.0f MB RAM".format(
                                state.lastTps,
                                state.lastTtftMs,
                                state.ramUsageMb
                            )
                        } else if (state.isModelLoaded) {
                            "Sẵn sàng · Hoạt động 100% offline"
                        } else if (isLoadingModel) {
                            "Đang khởi động trợ lý AI..."
                        } else {
                            "Chưa tải gói AI"
                        },
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (state.messages.isNotEmpty()) {
                    IconButton(onClick = { showClearDialog = true }, modifier = Modifier.size(48.dp)) {
                        Icon(
                            imageVector = Icons.Outlined.DeleteOutline,
                            contentDescription = "Xóa hội thoại"
                        )
                    }
                }
            }
        }

        // Plain-Vietnamese toggle chips
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 12.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            val langLabel = when (state.language) {
                "en" -> "English"
                "auto" -> "Tự động"
                else -> "Tiếng Việt"
            }
            Box {
                FilterChip(
                    selected = true,
                    onClick = { showLangMenu = true },
                    label = { Text(langLabel) }
                )
                DropdownMenu(expanded = showLangMenu, onDismissRequest = { showLangMenu = false }) {
                    DropdownMenuItem(
                        text = { Text("Tiếng Việt") },
                        onClick = { showLangMenu = false; onLanguageChange("vi") }
                    )
                    DropdownMenuItem(
                        text = { Text("English") },
                        onClick = { showLangMenu = false; onLanguageChange("en") }
                    )
                    DropdownMenuItem(
                        text = { Text("Tự động nhận diện") },
                        onClick = { showLangMenu = false; onLanguageChange("auto") }
                    )
                }
            }
            FilterChip(
                selected = state.ragEnabled,
                onClick = onToggleRag,
                label = { Text(if (state.ragEnabled) "Dùng tài liệu" else "Chat thường") },
                leadingIcon = {
                    Icon(Icons.Outlined.Description, contentDescription = null, modifier = Modifier.size(16.dp))
                }
            )
            FilterChip(
                selected = state.thinkingEnabled,
                onClick = onToggleThinking,
                label = { Text("Suy nghĩ kỹ") },
                leadingIcon = {
                    Icon(Icons.Outlined.AutoAwesome, contentDescription = null, modifier = Modifier.size(16.dp))
                }
            )
            state.focusedDocumentTitle?.let { docTitle ->
                AssistChip(
                    onClick = onClearDocumentFocus,
                    label = {
                        Text(
                            text = docTitle,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    },
                    trailingIcon = {
                        Icon(Icons.Outlined.Close, contentDescription = "Bỏ chọn tài liệu", modifier = Modifier.size(16.dp))
                    }
                )
            }
        }

        // Error banner
        state.errorBanner?.let { err ->
            Surface(
                color = MaterialTheme.colorScheme.errorContainer,
                shape = RoundedCornerShape(10.dp),
                onClick = onDismissError,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 4.dp)
            ) {
                Text(
                    text = err,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    modifier = Modifier.padding(10.dp)
                )
            }
        }

        // Messages list / First-run onboarding
        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (state.messages.isEmpty()) {
                item(key = "welcome") {
                    if (!state.isModelLoaded) {
                        FirstRunOnboardingCard(
                            downloadState = defaultModelDownloadState,
                            hasInstalledModels = hasInstalledModels,
                            isLoadingModel = isLoadingModel,
                            onQuickDownloadDefault = onQuickDownloadDefault,
                            onCancelQuickDownload = onCancelQuickDownload,
                            onGoToModelsTab = onGoToModelsTab
                        )
                    } else {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 28.dp, horizontal = 8.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = "LocalMind Offline",
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.primary
                            )
                            Spacer(Modifier.height(6.dp))
                            Text(
                                text = "Hỏi đáp ghi chú & PDF riêng tư 100% trên máy",
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Spacer(Modifier.height(16.dp))
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                modifier = Modifier.horizontalScroll(rememberScrollState())
                            ) {
                                AssistChip(onClick = { onQuickAction("summarize") }, label = { Text("Tóm tắt") })
                                AssistChip(onClick = { onQuickAction("key_points") }, label = { Text("Ý chính") })
                                AssistChip(onClick = { onQuickAction("quiz") }, label = { Text("Ôn tập") })
                            }
                        }
                    }
                }
            } else {
                items(state.messages, key = { it.id }) { msg ->
                    ChatBubble(
                        msg = msg,
                        showTechMetrics = showTechMetrics,
                        onSelectCitation = onSelectCitation
                    )
                }
            }
        }

        // Input bar
        Surface(
            color = MaterialTheme.colorScheme.surface,
            tonalElevation = 2.dp,
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                verticalAlignment = Alignment.Bottom
            ) {
                OutlinedTextField(
                    value = input,
                    onValueChange = { input = it },
                    placeholder = {
                        Text(
                            if (state.isModelLoaded) "Nhập câu hỏi..."
                            else "Tải gói AI phía trên để bắt đầu"
                        )
                    },
                    modifier = Modifier.weight(1f),
                    maxLines = 4,
                    shape = RoundedCornerShape(16.dp)
                )
                Spacer(Modifier.width(8.dp))
                if (state.isGenerating) {
                    IconButton(
                        onClick = onStop,
                        modifier = Modifier
                            .size(52.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .background(MaterialTheme.colorScheme.error)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Stop,
                            contentDescription = "Dừng sinh chữ",
                            tint = MaterialTheme.colorScheme.onError
                        )
                    }
                } else {
                    IconButton(
                        onClick = {
                            if (input.isNotBlank()) {
                                val text = input
                                input = ""
                                onSend(text)
                            }
                        },
                        enabled = input.isNotBlank(),
                        modifier = Modifier
                            .size(52.dp)
                            .clip(RoundedCornerShape(14.dp))
                            .background(
                                if (input.isNotBlank()) MaterialTheme.colorScheme.primary
                                else MaterialTheme.colorScheme.surfaceVariant
                            )
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Outlined.Send,
                            contentDescription = "Gửi",
                            tint = if (input.isNotBlank()) MaterialTheme.colorScheme.onPrimary
                            else MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }
        }
    }

    if (showClearDialog) {
        AlertDialog(
            onDismissRequest = { showClearDialog = false },
            title = { Text("Xóa cuộc trò chuyện?") },
            text = { Text("Toàn bộ tin nhắn trong cuộc trò chuyện này sẽ bị xóa khỏi máy.") },
            confirmButton = {
                Button(onClick = {
                    showClearDialog = false
                    onClearChat()
                }) { Text("Xóa") }
            },
            dismissButton = {
                TextButton(onClick = { showClearDialog = false }) { Text("Hủy") }
            }
        )
    }

    state.selectedCitation?.let { citation ->
        ModalBottomSheet(onDismissRequest = { onSelectCitation(null) }) {
            Column(modifier = Modifier.padding(horizontal = 20.dp, vertical = 12.dp)) {
                Text(
                    text = "Nguồn #${citation.index} — ${citation.sourceName}",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                val meta = listOfNotNull(
                    citation.pageNumber?.let { "Trang $it" },
                    citation.headingPath
                ).joinToString(" · ")
                if (meta.isNotEmpty()) {
                    Text(
                        text = meta,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                Spacer(Modifier.height(10.dp))
                Text(
                    text = citation.excerpt,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurface
                )
                Spacer(Modifier.height(24.dp))
            }
        }
    }
}

@Composable
private fun FirstRunOnboardingCard(
    downloadState: ModelDownloadState,
    hasInstalledModels: Boolean,
    isLoadingModel: Boolean,
    onQuickDownloadDefault: () -> Unit,
    onCancelQuickDownload: () -> Unit,
    onGoToModelsTab: () -> Unit
) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 4.dp, vertical = 16.dp),
        shape = RoundedCornerShape(18.dp)
    ) {
        Column(modifier = Modifier.padding(18.dp)) {
            Text(
                text = "Chào mừng đến với LocalMind",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.primary
            )
            Spacer(Modifier.height(8.dp))
            when {
                downloadState is ModelDownloadState.Downloading -> {
                    Text(
                        text = "Đang tải gói AI gọn nhẹ về máy để dùng offline...",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(
                        progress = { (downloadState.progressPct / 100f).coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = formatDownloadProgress(
                            progressPct = downloadState.progressPct,
                            downloadedBytes = downloadState.downloadedBytes,
                            totalBytes = if (downloadState.totalBytes > 0) downloadState.totalBytes else 396710656L,
                            speedMbps = downloadState.speedMbps
                        ),
                        style = MaterialTheme.typography.labelMedium
                    )
                    Spacer(Modifier.height(10.dp))
                    OutlinedButton(onClick = onCancelQuickDownload) {
                        Text("Hủy tải")
                    }
                }
                downloadState is ModelDownloadState.Verifying -> {
                    Text(
                        text = "Đã tải xong — đang kiểm tra an toàn file...",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    Spacer(Modifier.height(6.dp))
                    Text("Đang kiểm tra file...", style = MaterialTheme.typography.labelMedium)
                }
                isLoadingModel -> {
                    Text(
                        text = "Đang khởi động trợ lý AI...",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
                hasInstalledModels -> {
                    Text(
                        text = "Bạn đã có gói AI trên máy. Mở mục Trợ lý AI để chọn dùng ngay.",
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Spacer(Modifier.height(14.dp))
                    Button(onClick = onGoToModelsTab, modifier = Modifier.fillMaxWidth().height(48.dp)) {
                        Text("Mở mục Trợ lý AI")
                    }
                }
                else -> {
                    Text(
                        text = "Cần tải gói AI gọn nhẹ (378 MB) một lần duy nhất. Tải xong bạn có thể bật chế độ máy bay và dùng offline mãi mãi.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    if (downloadState is ModelDownloadState.Failed) {
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = "Lỗi tải: ${downloadState.error}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.error
                        )
                    }
                    Spacer(Modifier.height(14.dp))
                    Button(
                        onClick = onQuickDownloadDefault,
                        modifier = Modifier.fillMaxWidth().height(48.dp)
                    ) {
                        Icon(Icons.Outlined.Download, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(8.dp))
                        Text("Tải ngay gói gọn nhẹ (378 MB)")
                    }
                    Spacer(Modifier.height(4.dp))
                    TextButton(onClick = onGoToModelsTab, modifier = Modifier.align(Alignment.CenterHorizontally)) {
                        Text("Chọn gói khác (máy RAM lớn)")
                    }
                }
            }
        }
    }
}

@Composable
private fun ChatBubble(
    msg: ChatMessageUi,
    showTechMetrics: Boolean,
    onSelectCitation: (ChatCitation) -> Unit
) {
    var expandThink by remember(msg.id) { mutableStateOf(false) }
    var copied by remember(msg.id) { mutableStateOf(false) }
    val clipboard = LocalClipboardManager.current

    LaunchedEffect(copied) {
        if (copied) {
            delay(1500L)
            copied = false
        }
    }

    Box(
        modifier = Modifier.fillMaxWidth(),
        contentAlignment = if (msg.isUser) Alignment.CenterEnd else Alignment.CenterStart
    ) {
        Surface(
            color = if (msg.isUser) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surface,
            shape = RoundedCornerShape(16.dp),
            tonalElevation = if (msg.isUser) 0.dp else 1.dp,
            modifier = Modifier.widthIn(max = 320.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                if (!msg.isUser && !msg.thinkingText.isNullOrBlank()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { expandThink = !expandThink }
                            .padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = if (expandThink) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp),
                            tint = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Quá trình suy luận",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    AnimatedVisibility(visible = expandThink) {
                        Text(
                            text = msg.thinkingText,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(bottom = 8.dp)
                        )
                    }
                }

                if (msg.isUser) {
                    Text(
                        text = msg.visibleText,
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onPrimary
                    )
                } else {
                    SelectionContainer {
                        Text(
                            text = msg.visibleText.ifEmpty { "Đang suy nghĩ..." },
                            style = MaterialTheme.typography.bodyLarge,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }

                if (msg.citations.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        msg.citations.forEach { citation ->
                            AssistChip(
                                onClick = { onSelectCitation(citation) },
                                label = {
                                    Text(
                                        text = "Nguồn #${citation.index}" +
                                            (citation.pageNumber?.let { " · tr.$it" } ?: ""),
                                        style = MaterialTheme.typography.labelSmall
                                    )
                                }
                            )
                        }
                    }
                }

                if (!msg.isUser && msg.visibleText.isNotBlank()) {
                    Spacer(Modifier.height(4.dp))
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        val tail = buildString {
                            if (showTechMetrics && msg.generationTps != null) {
                                append("%.1f tok/s".format(msg.generationTps))
                            }
                            if (msg.wasCancelled) {
                                if (isNotEmpty()) append(" · ")
                                append("Đã dừng")
                            }
                        }
                        Text(
                            text = tail,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .clickable {
                                    clipboard.setText(AnnotatedString(msg.visibleText))
                                    copied = true
                                }
                                .padding(horizontal = 6.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy,
                                contentDescription = "Sao chép",
                                modifier = Modifier.size(14.dp),
                                tint = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Spacer(Modifier.width(4.dp))
                            Text(
                                text = if (copied) "Đã chép" else "Sao chép",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }
        }
    }
}
