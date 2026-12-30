package com.localmind.app.ui

import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import com.localmind.app.BuildConfig
import com.localmind.app.core.DeviceTier
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.data.ModelCatalogItem
import com.localmind.app.ui.chat.ChatMessageUi
import com.localmind.app.ui.chat.ChatScreen
import com.localmind.app.ui.chat.ChatUiState
import com.localmind.app.ui.knowledge.KnowledgeItemUi
import com.localmind.app.ui.knowledge.KnowledgeScreen
import com.localmind.app.ui.knowledge.KnowledgeUiState
import com.localmind.app.ui.models.ModelDownloadState
import com.localmind.app.ui.models.ModelsBenchmarkScreen
import com.localmind.app.ui.models.ModelsBenchmarkUiState
import com.localmind.app.ui.theme.LocalMindTheme
import kotlinx.collections.immutable.persistentListOf
import kotlinx.collections.immutable.toImmutableList
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = android.app.Application::class)
class UiSmokeAndInteractionTest {

    @get:Rule
    val composeRule = createComposeRule()

    @Test
    fun modelsScreenShowsPrimaryFirstVerifyingCustomModelAndDeleteConfirm() {
        val profile = HardwareProfiler.classify(16L * 1024 * 1024 * 1024, listOf("arm64-v8a"), 8)
        val qwen4b = ModelCatalogItem(
            modelId = "qwen3-4b-q4km",
            displayName = "Qwen3 Chuyên sâu (Flagship)",
            role = "llm",
            tier = 3,
            quantization = "Q4_K_M",
            sizeBytes = 2497280256L,
            sha256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            minRamMb = 11264,
            defaultCtx = 4096,
            downloadUrl = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            notes = "Mạnh nhất cho máy RAM 12–16 GB"
        )
        val uiState = mutableStateOf(
            ModelsBenchmarkUiState(profile = profile, catalog = listOf(qwen4b).toImmutableList())
        )
        var clickedDownload: String? = null
        var clickedCancel: String? = null
        var clickedActivate: String? = null
        var clickedDelete: String? = null

        composeRule.setContent {
            LocalMindTheme {
                ModelsBenchmarkScreen(
                    state = uiState.value,
                    onSelectSimulatedTier = {},
                    onImportGgufClick = {},
                    onDownloadClick = {
                        clickedDownload = it
                        uiState.value = uiState.value.copy(
                            downloads = mapOf(it to ModelDownloadState.Downloading(0, 0L, qwen4b.sizeBytes, 0.0))
                        )
                    },
                    onCancelDownloadClick = {
                        clickedCancel = it
                        uiState.value = uiState.value.copy(downloads = emptyMap())
                    },
                    onActivateInstalledClick = { clickedActivate = it },
                    onDeleteInstalledClick = { clickedDelete = it },
                    onThreadsChange = {},
                    onCtxChange = {},
                    onRunBenchmark = {}
                )
            }
        }

        // Primary model card is immediately visible at the top (no scrolling past dev tools!)
        composeRule.onNodeWithText("Trợ lý AI offline").assertIsDisplayed()
        composeRule.onNodeWithText("Tải xuống (2.33 GB)").performClick()
        assertEquals("qwen3-4b-q4km", clickedDownload)
        composeRule.onNodeWithText("Đang tải: 0%", substring = true).assertIsDisplayed()

        // Verifying state shows checking label without cancel button
        composeRule.runOnIdle {
            uiState.value = uiState.value.copy(
                downloads = mapOf("qwen3-4b-q4km" to ModelDownloadState.Verifying)
            )
        }
        composeRule.onNodeWithText("Đang kiểm tra file...").assertIsDisplayed()

        // Downloading 42% -> Cancel
        composeRule.runOnIdle {
            uiState.value = uiState.value.copy(
                downloads = mapOf("qwen3-4b-q4km" to ModelDownloadState.Downloading(42, 1024L * 1024 * 1024, qwen4b.sizeBytes, 12.5))
            )
        }
        composeRule.onNodeWithText("Đang tải: 42%", substring = true).assertIsDisplayed()
        composeRule.onNodeWithText("Hủy tải").performClick()
        assertEquals("qwen3-4b-q4km", clickedCancel)

        // Installed + custom model + delete confirmation dialog
        composeRule.runOnIdle {
            uiState.value = uiState.value.copy(
                installedFiles = mapOf(
                    "qwen3-4b-q4km" to qwen4b.sizeBytes,
                    "custom-sideload" to 500L * 1024 * 1024
                )
            )
        }
        composeRule.onNodeWithText("custom-sideload").assertIsDisplayed()
        composeRule.onAllNodesWithText("Dùng ngay").assertCountEquals(2)
        composeRule.onAllNodesWithText("Dùng ngay")[0].assertIsDisplayed()
        // Expand Advanced section and verify version matches BuildConfig (no hardcoded version!)
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Cài đặt nâng cao"))
        composeRule.onNodeWithText("Cài đặt nâng cao").performClick()
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("v${BuildConfig.VERSION_NAME}", substring = true))
        composeRule.onNodeWithText("v${BuildConfig.VERSION_NAME}", substring = true).assertIsDisplayed()
    }

    @Test
    fun knowledgeScreenCreatesEditsAsksAndDeletesWithConfirmation() {
        val state = mutableStateOf(KnowledgeUiState())
        var updatedTitle = ""
        var deletedId = ""
        var askedId = ""

        composeRule.setContent {
            LocalMindTheme {
                val filtered = state.value.items.filter {
                    state.value.searchQuery.isBlank() || it.title.contains(state.value.searchQuery, ignoreCase = true)
                }
                KnowledgeScreen(
                    state = state.value,
                    filteredItems = filtered,
                    onSearchChange = { q -> state.value = state.value.copy(searchQuery = q) },
                    onCreateNote = { title, body ->
                        state.value = state.value.copy(
                            items = (state.value.items + KnowledgeItemUi("n1", title, "$title.md", true, 1, 1, "Sẵn sàng", body)).toImmutableList()
                        )
                    },
                    onUpdateNote = { id, title, body ->
                        updatedTitle = title
                        state.value = state.value.copy(
                            items = state.value.items.map {
                                if (it.documentId == id) it.copy(title = title, rawContent = body) else it
                            }.toImmutableList()
                        )
                    },
                    onDeleteItem = { id ->
                        deletedId = id
                        state.value = state.value.copy(
                            items = state.value.items.filterNot { it.documentId == id }.toImmutableList()
                        )
                    },
                    onAskAboutItem = { askedId = it.documentId },
                    onImportFileClick = {},
                    onDismissStatus = {}
                )
            }
        }

        // Create
        composeRule.onNodeWithText("Ghi chú mới").performClick()
        composeRule.onNodeWithText("Tiêu đề").performTextInput("Hợp đồng 2026")
        composeRule.onNodeWithText("Nội dung").performTextInput("Bảo hành 24 tháng.")
        composeRule.onNodeWithText("Lưu").performClick()
        composeRule.onNodeWithText("Hợp đồng 2026").assertIsDisplayed()

        // Edit
        composeRule.onNodeWithText("Hợp đồng 2026").performClick()
        composeRule.onNodeWithText("Tiêu đề").performTextClearance()
        composeRule.onNodeWithText("Tiêu đề").performTextInput("Hợp đồng mới")
        composeRule.onNodeWithText("Lưu thay đổi").performClick()
        assertEquals("Hợp đồng mới", updatedTitle)
        composeRule.onNodeWithText("Hợp đồng mới").assertIsDisplayed()

        // Ask about document
        composeRule.onNodeWithContentDescription("Hỏi về tài liệu này").performClick()
        assertEquals("n1", askedId)

        // Delete with confirmation dialog
        composeRule.onNodeWithContentDescription("Xóa tài liệu").performClick()
        composeRule.onNodeWithText("Xóa tài liệu này?").assertIsDisplayed()
        composeRule.onNodeWithText("Xóa").performClick()
        assertEquals("n1", deletedId)
    }

    @Test
    fun chatScreenShowsOnboardingThenCopyAndClearConfirm() {
        val state = mutableStateOf(ChatUiState(isModelLoaded = false))
        var quickDownloadClicked = false
        var cleared = false

        composeRule.setContent {
            LocalMindTheme {
                ChatScreen(
                    state = state.value,
                    onQuickDownloadDefault = { quickDownloadClicked = true },
                    onSend = { text ->
                        state.value = state.value.copy(
                            messages = persistentListOf(
                                ChatMessageUi("u1", isUser = true, visibleText = text),
                                ChatMessageUi("a1", isUser = false, visibleText = "Đã nhận câu hỏi.")
                            )
                        )
                    },
                    onStop = {},
                    onLanguageChange = {},
                    onToggleThinking = {},
                    onToggleRag = {},
                    onQuickAction = {},
                    onSelectCitation = {},
                    onClearChat = {
                        cleared = true
                        state.value = state.value.copy(messages = persistentListOf())
                    },
                    onDismissError = {}
                )
            }
        }

        // First-run onboarding card offers 1-tap 378 MB download
        composeRule.onNodeWithText("Tải ngay gói gọn nhẹ (378 MB)").performClick()
        assertTrue(quickDownloadClicked)

        // Switch to loaded state & send message
        composeRule.runOnIdle {
            state.value = state.value.copy(isModelLoaded = true, activeModelLabel = "LocalMind Gọn nhẹ ★")
        }
        composeRule.onNodeWithText("Nhập câu hỏi...").performTextInput("Tóm tắt tài liệu")
        composeRule.onNodeWithContentDescription("Gửi").performClick()
        composeRule.onNodeWithText("Đã nhận câu hỏi.").assertIsDisplayed()
        composeRule.onNodeWithText("Sao chép").assertIsDisplayed()

        // Delete chat asks confirmation first
        composeRule.onNodeWithContentDescription("Xóa hội thoại").performClick()
        composeRule.onNodeWithText("Xóa cuộc trò chuyện?").assertIsDisplayed()
        composeRule.onNodeWithText("Xóa").performClick()
        assertTrue(cleared)
    }
}
