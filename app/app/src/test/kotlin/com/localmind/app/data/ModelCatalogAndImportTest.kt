package com.localmind.app.data

import com.localmind.app.core.CrashLogger
import com.localmind.app.core.DeviceTier
import com.localmind.app.data.download.ImportResult
import com.localmind.app.data.download.LocalGgufImporter
import com.localmind.app.data.download.ModelDownloadManager
import com.localmind.app.data.download.RangeResumeHelper
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelCatalogAndImportTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    @Test
    fun catalogRecommendsCleanQwen3ModelsAndAllEntriesHaveValidHttpsAndSha256() {
        val manifestFile = File("src/main/assets/model-manifest.json")
        val repo = ModelCatalogRepository.fromJsonString(manifestFile.readText(Charsets.UTF_8))

        val recEntry = repo.recommendedFor(DeviceTier.ENTRY_4GB)
        assertEquals("qwen3-0.6b-q4km", recEntry?.modelId)
        assertEquals(
            "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
            recEntry?.sha256
        )

        val recMain = repo.recommendedFor(DeviceTier.MAINSTREAM_8GB)
        assertEquals("qwen3-1.7b-base-q4km", recMain?.modelId)
        assertEquals(
            "30f819b405205f277210341110958b38038ac3bcae6391e802eabcd9406d26dd",
            recMain?.sha256
        )
        assertEquals("qwen3-1.7b-base-q4km", repo.findBySha256(recMain!!.sha256)?.modelId)
        assertEquals("qwen3-4b-q4km", repo.recommendedFor(DeviceTier.FLAGSHIP_12GB_PLUS)?.modelId)

        assertEquals(4, repo.allModels().size)
        repo.allModels().forEach { item ->
            assertTrue("${item.modelId} must not be local-only", !item.isLocalOnly)
            assertTrue("${item.modelId} must not use placeholder sha", !item.hasPlaceholderSha)
            assertTrue("${item.modelId} must use https", item.downloadUrl.startsWith("https://"))
            assertEquals("${item.modelId} sha256 length", 64, item.sha256.length)
        }
    }

    @Test
    fun rangeResumeHelperHandlesFreshAndPartialDownloads() {
        assertNull(RangeResumeHelper.buildRangeHeader(0L))
        assertEquals("bytes=1024-", RangeResumeHelper.buildRangeHeader(1024L))
        assertTrue(RangeResumeHelper.resolveAppendMode(206, 1024L))
    }

    @Test
    fun localGgufImporterClassifiesVerifiedCustomAndQuarantinesMismatch() {
        val payload = "gguf-model-data".toByteArray()
        val sha = MessageDigest.getInstance("SHA-256").digest(payload).joinToString("") { "%02x".format(it) }
        val knownItem = ModelCatalogItem(
            modelId = "localmind-test",
            displayName = "Test",
            role = "llm",
            tier = 2,
            quantization = "Q4_K_M",
            sizeBytes = payload.size.toLong(),
            sha256 = sha,
            minRamMb = 6144,
            defaultCtx = 4096,
            downloadUrl = "local://usb-import"
        )
        val importer = LocalGgufImporter(ModelCatalogRepository(listOf(knownItem)))

        val okFile = tempDir.newFile("ok.gguf").apply { writeBytes(payload) }
        assertTrue(importer.verifyImportedFile(okFile) is ImportResult.Verified)

        val customFile = tempDir.newFile("custom.gguf").apply { writeBytes("other-weights".toByteArray()) }
        assertTrue(importer.verifyImportedFile(customFile) is ImportResult.UnverifiedCustom)

        val badFile = tempDir.newFile("bad.gguf").apply { writeBytes("corrupt".toByteArray()) }
        assertTrue(importer.verifyImportedFile(badFile, expectedSha256 = sha) is ImportResult.Failed)
        assertTrue(!badFile.exists())
    }

    @Test
    fun ggufHeaderValidationAndFilenameSanitizationProtectSideload() {
        val good = tempDir.newFile("valid.gguf").apply { writeBytes("GGUF\u0003\u0000\u0000\u0000rest".toByteArray()) }
        val notGguf = tempDir.newFile("fake.gguf").apply { writeBytes("NOTG\u0000\u0000\u0000\u0000".toByteArray()) }
        assertTrue(com.localmind.app.data.download.LocalGgufImporter.hasGgufMagic(good))
        assertTrue(!com.localmind.app.data.download.LocalGgufImporter.hasGgufMagic(notGguf))
        assertEquals("model.gguf", com.localmind.app.data.download.LocalGgufImporter.sanitizeFileName("../../evil/model.gguf"))
    }

    @Test
    fun crashLoggerConsumesSavedTraceAndDownloadManagerRejectsInvalidInputsSafely() {
        val filesDir = tempDir.newFolder("files")
        File(filesDir, "last_crash.txt").writeText("java.lang.RuntimeException: boom", Charsets.UTF_8)
        val captured = CrashLogger.consumeLastCrash(filesDir)
        assertTrue(captured?.contains("boom") == true)
        assertNull(CrashLogger.consumeLastCrash(filesDir))

        val manager = ModelDownloadManager()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val latch = CountDownLatch(1)
        var reportedError: String? = null
        val badItem = ModelCatalogItem(
            modelId = "bad-model",
            displayName = "Bad",
            role = "llm",
            tier = 1,
            quantization = "Q4_K_M",
            sizeBytes = 1024L,
            sha256 = "0".repeat(64),
            minRamMb = 3584,
            defaultCtx = 2048,
            downloadUrl = "https://example.com/bad.gguf"
        )
        manager.startDownload(
            scope = scope,
            item = badItem,
            modelsDir = tempDir.newFolder("dl"),
            onProgress = { _, _, _, _ -> },
            onSuccess = { latch.countDown() },
            onError = { err ->
                reportedError = err
                latch.countDown()
            }
        )
        assertTrue("Expected onError callback", latch.await(5, TimeUnit.SECONDS))
        assertTrue("Expected SHA error message, got: $reportedError", reportedError?.contains("SHA-256") == true)
        scope.cancel()
    }
}
