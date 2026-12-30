package com.localmind.app.data

import com.localmind.app.core.DeviceTier
import org.json.JSONObject

data class ModelCatalogItem(
    val modelId: String,
    val displayName: String,
    val role: String,
    val tier: Int?,
    val quantization: String,
    val sizeBytes: Long,
    val sha256: String,
    val minRamMb: Int,
    val defaultCtx: Int,
    val downloadUrl: String,
    val notes: String = ""
) {
    val isLocalOnly: Boolean get() = downloadUrl.startsWith("local://")
    val hasPlaceholderSha: Boolean get() = sha256.startsWith("0".repeat(32))
}

class ModelCatalogRepository(private val items: List<ModelCatalogItem>) {

    fun allModels(): List<ModelCatalogItem> = items

    fun llms(): List<ModelCatalogItem> = items.filter { it.role == "llm" }

    fun recommendedFor(tier: DeviceTier): ModelCatalogItem? {
        return items.firstOrNull { it.modelId == tier.defaultModelId }
            ?: items.firstOrNull { it.role == "llm" && it.tier == tier.tierNumber }
    }

    fun findBySha256(sha256: String): ModelCatalogItem? {
        return items.firstOrNull { it.sha256.equals(sha256.trim(), ignoreCase = true) }
    }

    companion object {
        fun fromJsonString(rawJson: String): ModelCatalogRepository {
            val root = JSONObject(rawJson)
            val arr = root.getJSONArray("models")
            val parsed = (0 until arr.length()).map { i ->
                val o = arr.getJSONObject(i)
                ModelCatalogItem(
                    modelId = o.getString("model_id"),
                    displayName = o.optString("display_name", o.getString("model_id")),
                    role = o.getString("role"),
                    tier = if (o.isNull("tier")) null else o.getInt("tier"),
                    quantization = o.getString("quantization"),
                    sizeBytes = o.getLong("size_bytes"),
                    sha256 = o.getString("sha256"),
                    minRamMb = o.getInt("min_ram_mb"),
                    defaultCtx = o.getInt("default_ctx"),
                    downloadUrl = o.getString("download_url"),
                    notes = o.optString("notes", "")
                )
            }
            return ModelCatalogRepository(parsed)
        }
    }
}
