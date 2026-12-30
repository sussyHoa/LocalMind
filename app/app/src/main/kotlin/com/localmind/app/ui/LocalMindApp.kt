package com.localmind.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.localmind.app.core.DeviceTier
import com.localmind.app.ui.chat.ChatScreen
import com.localmind.app.ui.chat.ChatViewModel
import com.localmind.app.ui.knowledge.KnowledgeItemUi
import com.localmind.app.ui.knowledge.KnowledgeScreen
import com.localmind.app.ui.knowledge.KnowledgeViewModel
import com.localmind.app.ui.models.ModelDownloadState
import com.localmind.app.ui.models.ModelsBenchmarkScreen
import com.localmind.app.ui.models.ModelsBenchmarkViewModel

@Composable
fun LocalMindApp(
    isSupportedDevice: Boolean,
    chatViewModel: ChatViewModel,
    knowledgeViewModel: KnowledgeViewModel,
    modelsViewModel: ModelsBenchmarkViewModel,
    onCreateNote: (String, String) -> Unit,
    onUpdateNote: (String, String, String) -> Unit = { _, _, _ -> },
    onDeleteKnowledgeItem: (String) -> Unit = {},
    onLoadDocumentPreview: suspend (KnowledgeItemUi) -> String = { it.rawContent },
    onImportDocument: () -> Unit,
    onImportGguf: () -> Unit,
    onDownloadModel: (String) -> Unit,
    onCancelDownload: (String) -> Unit,
    onActivateInstalledModel: (String) -> Unit,
    onDeleteInstalledModel: (String) -> Unit,
    onToggleShowTechMetrics: (Boolean) -> Unit = {},
    onReloadActiveModel: () -> Unit = {},
    onRunBenchmark: () -> Unit
) {
    if (!isSupportedDevice) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(32.dp),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text("Thiết bị chưa được hỗ trợ", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.height(10.dp))
            Text(
                "LocalMind yêu cầu điện thoại Android 64-bit (arm64-v8a) để chạy AI cục bộ an toàn.",
                style = MaterialTheme.typography.bodyMedium
            )
        }
        return
    }

    var tab by rememberSaveable { mutableIntStateOf(0) }
    val chatState by chatViewModel.uiState.collectAsState()
    val knowledgeState by knowledgeViewModel.uiState.collectAsState()
    val modelsState by modelsViewModel.uiState.collectAsState()
    val defaultModelId = DeviceTier.ENTRY_4GB.defaultModelId

    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = tab == 0,
                    onClick = { tab = 0 },
                    icon = { Icon(Icons.Outlined.ChatBubbleOutline, contentDescription = null) },
                    label = { Text("Trò chuyện") }
                )
                NavigationBarItem(
                    selected = tab == 1,
                    onClick = { tab = 1 },
                    icon = { Icon(Icons.Outlined.FolderOpen, contentDescription = null) },
                    label = { Text("Kho tri thức") }
                )
                NavigationBarItem(
                    selected = tab == 2,
                    onClick = { tab = 2 },
                    icon = { Icon(Icons.Outlined.Memory, contentDescription = null) },
                    label = { Text("Trợ lý AI") }
                )
            }
        }
    ) { innerPadding ->
        val mod = Modifier.padding(innerPadding)
        when (tab) {
            0 -> ChatScreen(
                state = chatState,
                showTechMetrics = modelsState.showTechMetrics,
                defaultModelDownloadState = modelsState.downloads[defaultModelId] ?: ModelDownloadState.Idle,
                hasInstalledModels = modelsState.installedFiles.isNotEmpty(),
                isLoadingModel = modelsState.isLoadingModel,
                onQuickDownloadDefault = { onDownloadModel(defaultModelId) },
                onCancelQuickDownload = { onCancelDownload(defaultModelId) },
                onGoToModelsTab = { tab = 2 },
                onClearDocumentFocus = chatViewModel::clearDocumentFocus,
                onSend = chatViewModel::sendMessage,
                onStop = chatViewModel::stopGeneration,
                onLanguageChange = chatViewModel::setLanguage,
                onToggleThinking = chatViewModel::toggleThinking,
                onToggleRag = chatViewModel::toggleRag,
                onQuickAction = chatViewModel::sendQuickAction,
                onSelectCitation = chatViewModel::selectCitation,
                onClearChat = chatViewModel::clearChat,
                onDismissError = chatViewModel::clearError,
                modifier = mod
            )
            1 -> KnowledgeScreen(
                state = knowledgeState,
                filteredItems = knowledgeViewModel.filteredItems(),
                onSearchChange = knowledgeViewModel::updateSearch,
                onCreateNote = onCreateNote,
                onUpdateNote = onUpdateNote,
                onDeleteItem = onDeleteKnowledgeItem,
                onAskAboutItem = { item ->
                    chatViewModel.focusDocument(item.documentId, item.title)
                    tab = 0
                },
                onLoadPreview = onLoadDocumentPreview,
                onImportFileClick = onImportDocument,
                onDismissStatus = knowledgeViewModel::dismissStatus,
                modifier = mod
            )
            else -> ModelsBenchmarkScreen(
                state = modelsState,
                onSelectSimulatedTier = modelsViewModel::setSimulatedTier,
                onImportGgufClick = onImportGguf,
                onDownloadClick = onDownloadModel,
                onCancelDownloadClick = onCancelDownload,
                onActivateInstalledClick = onActivateInstalledModel,
                onDeleteInstalledClick = onDeleteInstalledModel,
                onThreadsChange = modelsViewModel::setThreads,
                onCtxChange = modelsViewModel::setContextLength,
                onRunBenchmark = onRunBenchmark,
                onToggleShowTechMetrics = onToggleShowTechMetrics,
                onReloadActiveModel = onReloadActiveModel,
                modifier = mod
            )
        }
    }
}
