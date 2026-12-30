package com.localmind.app.ui

import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.compose.ui.test.performTextInput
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
    fun modelsScreenDownloadFlowAndTierChipsDoNotCrash() {
        val profile = HardwareProfiler.classify(16L * 1024 * 1024 * 1024, listOf("arm64-v8a"), 8)
        val qwen4b = ModelCatalogItem(
            modelId = "qwen3-4b-q4km",
            displayName = "Qwen3-4B (Flagship 12–16 GB+)",
            role = "llm",
            tier = 3,
            quantization = "Q4_K_M",
            sizeBytes = 2497280256L,
            sha256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            minRamMb = 11264,
            defaultCtx = 4096,
            downloadUrl = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
            notes = "Test flagship model"
        )
        val uiState = mutableStateOf(
            ModelsBenchmarkUiState(profile = profile, catalog = listOf(qwen4b).toImmutableList())
        )
        var clickedDownload: String? = null
        var clickedCancel: String? = null
        var clickedActivate: String? = null
        var clickedDelete: String? = null
        var selectedTier: DeviceTier? = null

        composeRule.setContent {
            LocalMindTheme {
                ModelsBenchmarkScreen(
                    state = uiState.value,
                    onSelectSimulatedTier = { selectedTier = it },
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

        // Verify visible version label & Dev Tier Simulator chips
        composeRule.onNodeWithText("Thiết bị & Phân khúc AI · v1.0.3").assertIsDisplayed()
        composeRule.onNodeWithText("4 GB").performClick()
        assertEquals(DeviceTier.ENTRY_4GB, selectedTier)

        // Click Download on the 2.33 GB model -> transition to 0% Downloading (catches format crash!)
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Tải xuống (2.33 GB)"))
        composeRule.onNodeWithText("Tải xuống (2.33 GB)").performClick()
        assertEquals("qwen3-4b-q4km", clickedDownload)
        composeRule.onNodeWithText("Đang tải: 0%", substring = true).assertIsDisplayed()

        // Advance progress to 42% and verify formatting + Cancel button
        composeRule.runOnIdle {
            uiState.value = uiState.value.copy(
                downloads = mapOf("qwen3-4b-q4km" to ModelDownloadState.Downloading(42, 1024L * 1024 * 1024, qwen4b.sizeBytes, 12.5))
            )
        }
        composeRule.onNodeWithText("Đang tải: 42%", substring = true).assertIsDisplayed()
        composeRule.onNodeWithText("Hủy tải").performClick()
        assertEquals("qwen3-4b-q4km", clickedCancel)

        // Switch to installed state and verify Activate & Delete buttons
        composeRule.runOnIdle {
            uiState.value = uiState.value.copy(installedFiles = mapOf("qwen3-4b-q4km" to qwen4b.sizeBytes))
        }
        composeRule.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Dùng ngay"))
        composeRule.onNodeWithText("Dùng ngay").performClick()
        assertEquals("qwen3-4b-q4km", clickedActivate)
        composeRule.onNodeWithText("Xóa").performClick()
        assertEquals("qwen3-4b-q4km", clickedDelete)
    }

    @Test
    fun knowledgeScreenCreatesAndFiltersNotes() {
        val state = mutableStateOf(KnowledgeUiState())
        var savedTitle = ""
        var savedBody = ""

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
                        savedTitle = title
                        savedBody = body
                        state.value = state.value.copy(
                            items = (state.value.items + KnowledgeItemUi("n1", title, "$title.md", true, 1, 1, "Đã lập chỉ mục")).toImmutableList()
                        )
                    },
                    onImportFileClick = {},
                    onDismissStatus = {}
                )
            }
        }

        composeRule.onNodeWithText("Ghi chú mới").performClick()
        composeRule.onNodeWithText("Tiêu đề").performTextInput("Hợp đồng 2026")
        composeRule.onNodeWithText("Nội dung").performTextInput("Bảo hành 24 tháng.")
        composeRule.onNodeWithText("Lưu").performClick()

        assertEquals("Hợp đồng 2026", savedTitle)
        assertEquals("Bảo hành 24 tháng.", savedBody)
        composeRule.onNodeWithText("Hợp đồng 2026").assertIsDisplayed()
    }

    @Test
    fun chatScreenTogglesAndSendsMessageWithoutCrash() {
        val state = mutableStateOf(
            ChatUiState(activeModelLabel = "LocalMind-1.7B v2", isModelLoaded = true)
        )
        var toggledThinking = false
        var toggledRag = false
        var sentText = ""

        composeRule.setContent {
            LocalMindTheme {
                ChatScreen(
                    state = state.value,
                    onSend = { text ->
                        sentText = text
                        state.value = state.value.copy(
                            messages = persistentListOf(
                                ChatMessageUi("u1", isUser = true, visibleText = text),
                                ChatMessageUi("a1", isUser = false, visibleText = "Đã nhận câu hỏi.", generationTps = 18.2)
                            )
                        )
                    },
                    onStop = {},
                    onLanguageChange = {},
                    onToggleThinking = { toggledThinking = true },
                    onToggleRag = { toggledRag = true },
                    onQuickAction = {},
                    onSelectCitation = {},
                    onClearChat = {},
                    onDismissError = {}
                )
            }
        }

        composeRule.onNodeWithText("Thinking").performClick()
        composeRule.onNodeWithText("RAG: Bật").performClick()
        assertTrue(toggledThinking)
        assertTrue(toggledRag)

        composeRule.onNodeWithText("Nhập câu hỏi offline...").performTextInput("Tóm tắt tài liệu")
        composeRule.onNodeWithContentDescription("Gửi").performClick()

        assertEquals("Tóm tắt tài liệu", sentText)
        composeRule.onNodeWithText("Đã nhận câu hỏi.").assertIsDisplayed()
    }
}
