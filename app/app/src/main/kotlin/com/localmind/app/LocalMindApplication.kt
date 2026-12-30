package com.localmind.app

import android.app.ActivityManager
import android.app.Application
import android.content.ComponentCallbacks2
import android.content.SharedPreferences
import android.os.Build
import androidx.work.WorkManager
import com.localmind.app.core.CrashLogger
import com.localmind.app.core.HardwareProfiler
import com.localmind.app.core.ProcessMemoryReader
import com.localmind.app.data.ModelCatalogRepository
import com.localmind.app.data.db.ChatMessageEntity
import com.localmind.app.data.db.ChunkEntity
import com.localmind.app.data.db.DocumentEntity
import com.localmind.app.data.db.LocalMindDatabase
import com.localmind.app.data.download.ModelDownloadManager
import com.localmind.app.domain.ChunkingConfig
import com.localmind.app.domain.DocumentChunk
import com.localmind.app.domain.DocumentChunker
import com.localmind.app.domain.FtsQuerySanitizer
import com.localmind.app.domain.HybridRagRetriever
import com.localmind.app.domain.IndexedChunk
import com.localmind.app.domain.PromptBuilder
import com.localmind.app.domain.PromptTemplates
import com.localmind.app.domain.RagScope
import com.localmind.app.inference.LlamaCppEngine
import com.localmind.app.inference.LlmEngine
import com.localmind.app.inference.OnnxMultilingualE5Embedder
import com.localmind.app.ui.chat.ChatCitationCodec
import com.localmind.app.ui.chat.ChatMessageUi
import com.localmind.app.ui.chat.ChatViewModel
import com.localmind.app.ui.knowledge.KnowledgeItemUi
import com.localmind.app.ui.knowledge.KnowledgeViewModel
import com.localmind.app.ui.models.ModelsBenchmarkViewModel
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import java.io.File
import kotlinx.collections.immutable.toImmutableList
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.json.JSONObject

class LocalMindApplication : Application(), ComponentCallbacks2 {
    private val coroutineErrorHandler = CoroutineExceptionHandler { _, throwable ->
        runCatching {
            if (::modelsViewModel.isInitialized) {
                modelsViewModel.setStatusMessage("Lỗi nền: ${throwable.message ?: throwable.javaClass.simpleName}")
            }
        }
    }
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate + coroutineErrorHandler)

    val downloadManager = ModelDownloadManager()
    lateinit var prefs: SharedPreferences
        private set

    lateinit var database: LocalMindDatabase
        private set
    lateinit var llmEngine: LlmEngine
        private set
    lateinit var embedder: OnnxMultilingualE5Embedder
        private set
    lateinit var catalogRepo: ModelCatalogRepository
        private set
    lateinit var chunker: DocumentChunker
        private set
    lateinit var promptBuilder: PromptBuilder
        private set
    lateinit var chatViewModel: ChatViewModel
        private set
    lateinit var knowledgeViewModel: KnowledgeViewModel
        private set
    lateinit var modelsViewModel: ModelsBenchmarkViewModel
        private set

    fun saveLastActiveModelId(modelId: String?) {
        prefs.edit().apply {
            if (modelId.isNullOrBlank()) remove(KEY_LAST_MODEL_ID) else putString(KEY_LAST_MODEL_ID, modelId)
        }.apply()
    }

    fun getLastActiveModelId(): String? = prefs.getString(KEY_LAST_MODEL_ID, null)

    fun saveShowTechMetrics(show: Boolean) {
        prefs.edit().putBoolean(KEY_SHOW_TECH_METRICS, show).apply()
    }

    override fun onCreate() {
        super.onCreate()
        CrashLogger.install(filesDir)
        prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        PDFBoxResourceLoader.init(applicationContext)
        database = LocalMindDatabase.getInstance(this)
        embedder = OnnxMultilingualE5Embedder()
        llmEngine = LlamaCppEngine()

        val chunkJson = assets.open("shared/chunking-config.json").bufferedReader(Charsets.UTF_8).readText()
        val promptJson = assets.open("shared/prompt-templates.json").bufferedReader(Charsets.UTF_8).readText()
        val manifestJson = assets.open("model-manifest.json").bufferedReader(Charsets.UTF_8).readText()

        chunker = DocumentChunker(ChunkingConfig.fromJson(JSONObject(chunkJson)))
        promptBuilder = PromptBuilder(PromptTemplates.fromJson(JSONObject(promptJson)))
        catalogRepo = ModelCatalogRepository.fromJsonString(manifestJson)

        val am = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)
        val profile = HardwareProfiler.classify(
            totalRamBytes = memInfo.totalMem,
            supportedAbis = Build.SUPPORTED_ABIS.toList(),
            bigCores = Runtime.getRuntime().availableProcessors()
        )
        val retriever = HybridRagRetriever()

        chatViewModel = ChatViewModel(
            engine = llmEngine,
            promptBuilder = promptBuilder,
            scope = appScope,
            ramProvider = { ProcessMemoryReader.readProcessRssMb() },
            retrieveChunks = { query, ragScope ->
                val docsById = database.documentDao().getAll().associateBy { it.documentId }
                fun toDomainChunk(e: ChunkEntity) = DocumentChunk(
                    e.chunkId, e.documentId, e.sourceName, e.chunkIndex,
                    e.contentRaw, e.contentNormalized, e.pageNumber, e.headingPath
                )

                // Stage 1: Strict FTS AND match
                val strictQuery = FtsQuerySanitizer.sanitize(query)
                var ftsHits = if (strictQuery.isNotEmpty()) {
                    runCatching { database.chunkDao().searchFts(strictQuery, limit = 30) }
                        .getOrDefault(emptyList())
                        .map(::toDomainChunk)
                } else emptyList()

                // Stage 2: Broad accent-stripped OR match ignoring conversational meta words
                if (ftsHits.isEmpty()) {
                    val broadQuery = FtsQuerySanitizer.sanitizeOrQuery(query)
                    if (broadQuery.isNotEmpty()) {
                        ftsHits = runCatching { database.chunkDao().searchFts(broadQuery, limit = 30) }
                            .getOrDefault(emptyList())
                            .map(::toDomainChunk)
                    }
                }

                // Stage 3: Only pull recent/scoped chunks when user focused a doc OR clearly asked about documents
                val isScoped = ragScope is RagScope.SelectedDocs
                if (ftsHits.isEmpty() && docsById.isNotEmpty() && (isScoped || FtsQuerySanitizer.isDocumentMetaQuery(query))) {
                    ftsHits = if (ragScope is RagScope.SelectedDocs && ragScope.documentIds.isNotEmpty()) {
                        val collected = mutableListOf<ChunkEntity>()
                        for (docId in ragScope.documentIds) {
                            collected.addAll(
                                runCatching { database.chunkDao().getByDocumentId(docId, limit = 8) }
                                    .getOrDefault(emptyList())
                            )
                        }
                        collected.map(::toDomainChunk)
                    } else {
                        runCatching { database.chunkDao().getRecentChunks(limit = 8) }
                            .getOrDefault(emptyList())
                            .map(::toDomainChunk)
                    }
                }

                val scopedCandidates = ftsHits.map { ch ->
                    IndexedChunk(
                        chunk = ch,
                        isNote = docsById[ch.documentId]?.isNote == true,
                        embedding = null
                    )
                }
                val loadedCtx = modelsViewModel.uiState.value.loadedCtx
                val activeTier = modelsViewModel.uiState.value.profile.activeTier
                retriever.fuseAndSelect(
                    ftsRanked = ftsHits,
                    vectorRanked = emptyList(),
                    allCandidates = scopedCandidates,
                    tier = activeTier,
                    scope = ragScope,
                    maxContextChars = (loadedCtx * 1.4).toInt()
                )
            },
            hasDocuments = { database.documentDao().getAll().isNotEmpty() },
            onPersistMessage = { msg, createdAtMs ->
                database.chatDao().upsert(
                    ChatMessageEntity(
                        messageId = msg.id,
                        role = if (msg.isUser) "user" else "assistant",
                        rawText = msg.visibleText,
                        thinkingText = msg.thinkingText,
                        citationsJson = ChatCitationCodec.encode(msg.citations),
                        createdAtMs = createdAtMs,
                        generationTps = msg.generationTps ?: 0.0,
                        ttftMs = msg.ttftMs ?: 0L
                    )
                )
            },
            onClearPersistedMessages = { database.chatDao().clearAll() }
        )

        knowledgeViewModel = KnowledgeViewModel(
            chunker = chunker,
            onPersistIndexed = { item, chunks, rawBody ->
                database.documentDao().upsert(
                    DocumentEntity(
                        documentId = item.documentId,
                        title = item.title,
                        sourceName = item.sourceName,
                        mimeType = if (item.isNote) "text/markdown" else "application/pdf",
                        isNote = item.isNote,
                        rawContent = rawBody,
                        pageCount = item.pageCount,
                        chunkCount = chunks.size,
                        status = item.status
                    )
                )
                database.chunkDao().deleteByDocumentId(item.documentId)
                database.chunkDao().insertAll(
                    chunks.map { ch ->
                        ChunkEntity(
                            chunkId = ch.chunkId,
                            documentId = ch.documentId,
                            sourceName = ch.sourceName,
                            chunkIndex = ch.chunkIndex,
                            contentRaw = ch.contentRaw,
                            contentNormalized = ch.contentNormalized,
                            pageNumber = ch.pageNumber,
                            headingPath = ch.headingPath
                        )
                    }
                )
            },
            onDeletePersisted = { docId ->
                database.chunkDao().deleteByDocumentId(docId)
                database.documentDao().deleteById(docId)
            }
        )

        modelsViewModel = ModelsBenchmarkViewModel(
            initialProfile = profile,
            catalogItems = catalogRepo.allModels(),
            engine = llmEngine,
            availRamProvider = {
                val mi = ActivityManager.MemoryInfo()
                am.getMemoryInfo(mi)
                mi.availMem
            }
        )
        modelsViewModel.setShowTechMetrics(prefs.getBoolean(KEY_SHOW_TECH_METRICS, false))
        chatViewModel.setMaxContextCharsProvider {
            (modelsViewModel.uiState.value.loadedCtx * 1.4).toInt()
        }

        appScope.launch(Dispatchers.IO) {
            runCatching { WorkManager.getInstance(this@LocalMindApplication).cancelAllWork() }

            // Restore documents
            val savedDocs = database.documentDao().getAll().map {
                KnowledgeItemUi(
                    documentId = it.documentId,
                    title = it.title,
                    sourceName = it.sourceName,
                    isNote = it.isNote,
                    pageCount = it.pageCount,
                    chunkCount = it.chunkCount,
                    status = if (it.status == "Đã lập chỉ mục") "Sẵn sàng" else it.status,
                    rawContent = it.rawContent
                )
            }
            knowledgeViewModel.setItems(savedDocs)

            // Restore chat history
            val savedChats = runCatching { database.chatDao().getAll() }.getOrDefault(emptyList()).map { e ->
                ChatMessageUi(
                    id = e.messageId,
                    isUser = e.role == "user",
                    visibleText = e.rawText,
                    thinkingText = e.thinkingText,
                    citations = ChatCitationCodec.decode(e.citationsJson).toImmutableList(),
                    generationTps = if (e.generationTps > 0.0) e.generationTps else null,
                    ttftMs = if (e.ttftMs > 0L) e.ttftMs else null
                )
            }
            chatViewModel.restoreMessages(savedChats)

            // Scan installed models & auto-reload last active model (or sole installed model)
            val modelsDir = File(filesDir, "models").apply { mkdirs() }
            modelsViewModel.refreshInstalledFiles(modelsDir)
            val installed = modelsViewModel.uiState.value.installedFiles
            val lastId = getLastActiveModelId()
            val candidateId = when {
                lastId != null && installed.containsKey(lastId) -> lastId
                installed.size == 1 -> installed.keys.first()
                else -> null
            }
            if (candidateId != null && !llmEngine.isLoaded) {
                val file = File(modelsDir, "$candidateId.gguf")
                if (file.exists()) {
                    val item = catalogRepo.allModels().firstOrNull { it.modelId == candidateId }
                    val ok = modelsViewModel.activateLocalModel(
                        modelId = candidateId,
                        filePath = file.absolutePath,
                        fileSizeBytes = file.length(),
                        shaVerified = item != null && !item.hasPlaceholderSha
                    )
                    if (ok) {
                        chatViewModel.setActiveModel(item?.displayName ?: candidateId, true)
                    }
                }
            }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        modelsViewModel.handleTrimMemory(
            level = level,
            releaseEmbedder = { embedder.close() },
            unloadLlm = { llmEngine.unloadModel() },
            onLlmUnloaded = { chatViewModel.setActiveModel("Đã tạm giải phóng RAM", false) }
        )
    }

    companion object {
        private const val PREFS_NAME = "localmind_prefs"
        private const val KEY_LAST_MODEL_ID = "last_active_model_id"
        private const val KEY_SHOW_TECH_METRICS = "show_tech_metrics"
    }
}
