package com.localmind.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test

class ScaffoldSmokeTest {
    @Test
    fun sharedContractsAreSyncedIntoTestResources() {
        val chunkStream = javaClass.classLoader?.getResourceAsStream("chunking-config.json")
        assertNotNull("chunking-config.json must be accessible on test classpath", chunkStream)
        val chunkJson = JSONObject(chunkStream!!.bufferedReader(Charsets.UTF_8).readText())
        assertEquals(1000, chunkJson.getInt("chunk_size_chars"))
        assertEquals(160, chunkJson.getInt("chunk_overlap_chars"))

        val promptStream = javaClass.classLoader?.getResourceAsStream("prompt-templates.json")
        assertNotNull("prompt-templates.json must be accessible on test classpath", promptStream)
        val promptJson = JSONObject(promptStream!!.bufferedReader(Charsets.UTF_8).readText())
        assertEquals("/no_think", promptJson.getJSONObject("think_control").getString("off"))
    }
}
