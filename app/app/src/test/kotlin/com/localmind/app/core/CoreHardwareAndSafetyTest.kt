package com.localmind.app.core

import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class CoreHardwareAndSafetyTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    @Test
    fun classifyMapsRamToThreeTiersAndDetects32Bit() {
        val gb = 1024L * 1024L * 1024L
        val entry = HardwareProfiler.classify(totalRamBytes = 4L * gb, supportedAbis = listOf("arm64-v8a"), bigCores = 4)
        assertEquals(DeviceTier.ENTRY_4GB, entry.activeTier)
        assertTrue(entry.isSupported)
        assertEquals(2048, entry.defaultContextLength)
        assertFalse(entry.enableHybridEmbedding)

        val main = HardwareProfiler.classify(totalRamBytes = 8L * gb, supportedAbis = listOf("arm64-v8a"), bigCores = 6)
        assertEquals(DeviceTier.MAINSTREAM_8GB, main.activeTier)
        assertEquals(4096, main.defaultContextLength)
        assertTrue(main.enableHybridEmbedding)
        assertFalse(main.keepEmbedderResident)

        val flag = HardwareProfiler.classify(totalRamBytes = 16L * gb, supportedAbis = listOf("arm64-v8a"), bigCores = 8)
        assertEquals(DeviceTier.FLAGSHIP_12GB_PLUS, flag.activeTier)
        assertTrue(flag.keepEmbedderResident)

        val arm32 = HardwareProfiler.classify(totalRamBytes = 4L * gb, supportedAbis = listOf("armeabi-v7a"), bigCores = 4)
        assertFalse(arm32.isSupported)
    }

    @Test
    fun developerTierSimulatorOverridesActiveTierWithoutChangingPhysicalRam() {
        val gb = 1024L * 1024L * 1024L
        val simulated = HardwareProfiler.classify(
            totalRamBytes = 16L * gb,
            supportedAbis = listOf("arm64-v8a"),
            bigCores = 8,
            simulatedTierOverride = DeviceTier.ENTRY_4GB
        )
        assertEquals(DeviceTier.FLAGSHIP_12GB_PLUS, simulated.detectedTier)
        assertEquals(DeviceTier.ENTRY_4GB, simulated.activeTier)
        assertEquals(2048, simulated.defaultContextLength)
    }

    @Test
    fun memoryGuardStepsDownContextOrBlocksUnsafeLoad() {
        val mb = 1024L * 1024L
        val fileSize = 1056L * mb // LocalMind-1.7B v2 Q4_K_M

        val ok = MemoryGuard.evaluateLoad(fileSizeBytes = fileSize, availRamBytes = 2500L * mb, requestedCtx = 4096)
        assertEquals(MemoryDecision.Allowed(4096), ok)

        val stepped = MemoryGuard.evaluateLoad(fileSizeBytes = fileSize, availRamBytes = 1750L * mb, requestedCtx = 4096)
        assertTrue(stepped is MemoryDecision.Allowed && stepped.nCtx <= 2048)

        val blocked = MemoryGuard.evaluateLoad(fileSizeBytes = fileSize, availRamBytes = 900L * mb, requestedCtx = 4096)
        assertTrue(blocked is MemoryDecision.SuggestLighterTier)
    }

    @Test
    fun sha256VerifierStreamsAndQuarantinesCorruptedFile() {
        val payload = "LocalMind-GGUF-test-payload".repeat(2000).toByteArray()
        val expected = MessageDigest.getInstance("SHA-256").digest(payload)
            .joinToString("") { "%02x".format(it) }

        val goodFile: File = tempDir.newFile("good.gguf.part")
        goodFile.writeBytes(payload)
        assertEquals(expected, Sha256Verifier.computeFileSha256(goodFile))
        assertTrue(Sha256Verifier.verifyOrQuarantine(goodFile, expected))
        assertTrue(goodFile.exists())

        val badFile: File = tempDir.newFile("bad.gguf.part")
        badFile.writeBytes(payload + byteArrayOf(0x01))
        assertFalse(Sha256Verifier.verifyOrQuarantine(badFile, expected))
        assertFalse("Corrupted .part file must be deleted", badFile.exists())
    }
}
