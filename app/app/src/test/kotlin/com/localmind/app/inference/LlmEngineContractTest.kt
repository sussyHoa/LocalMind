package com.localmind.app.inference

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LlmEngineContractTest {

    @Test
    fun fakeEngineStreamsTokensAndReportsTelemetry() = runTest {
        val engine = FakeLlmEngine(
            tokens = listOf("Thời ", "hạn ", "24 ", "tháng [Nguồn #1].")
        )
        assertTrue(engine.loadModel("/tmp/fake.gguf", nCtx = 4096, nThreads = 4))
        val events = engine.generateStream("prompt").toList()
        val text = events.filterIsInstance<GenerationEvent.Token>().joinToString("") { it.text }
        assertEquals("Thời hạn 24 tháng [Nguồn #1].", text)
        val done = events.last() as GenerationEvent.Done
        assertTrue(done.metrics.generationTps > 0.0)
        assertEquals(4, done.metrics.generatedTokens)
    }

    @Test
    fun fakeEngineCancelsWithinOneTokenAndAllowsNextPrompt() = runTest {
        val engine = FakeLlmEngine(
            tokens = (1..20).map { "tok$it " }
        )
        engine.loadModel("/tmp/fake.gguf", nCtx = 2048, nThreads = 4)
        val collected = mutableListOf<GenerationEvent>()
        engine.generateStream("long prompt").collect { event ->
            collected.add(event)
            if (event is GenerationEvent.Token && collected.count { it is GenerationEvent.Token } == 2) {
                engine.cancelGeneration()
            }
        }
        val tokens = collected.filterIsInstance<GenerationEvent.Token>()
        assertTrue("Expected cancellation <= 3 tokens, got ${tokens.size}", tokens.size <= 3)
        assertTrue(collected.last() is GenerationEvent.Cancelled)

        // Engine remains usable immediately for next turn
        val next = engine.generateStream("next prompt").toList()
        assertTrue(next.last() is GenerationEvent.Done)
    }
}
