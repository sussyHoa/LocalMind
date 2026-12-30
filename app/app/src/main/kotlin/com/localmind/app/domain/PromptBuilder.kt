package com.localmind.app.domain

import org.json.JSONObject

data class ChatPromptMessage(val role: String, val content: String)

data class PromptTemplates(
    val ragSystem: Map<String, String>,
    val ragUserTemplate: Map<String, String>,
    val sourceHeaderTemplate: Map<String, String>,
    val pageLabel: Map<String, String>,
    val thinkOn: String,
    val thinkOff: String
) {
    companion object {
        fun fromJson(json: JSONObject): PromptTemplates {
            fun JSONObject.toStringMap(): Map<String, String> =
                keys().asSequence().associateWith { getString(it) }

            val think = json.getJSONObject("think_control")
            return PromptTemplates(
                ragSystem = json.getJSONObject("rag_system").toStringMap(),
                ragUserTemplate = json.getJSONObject("rag_user_template").toStringMap(),
                sourceHeaderTemplate = json.getJSONObject("source_header_template").toStringMap(),
                pageLabel = json.getJSONObject("page_label").toStringMap(),
                thinkOn = think.getString("on"),
                thinkOff = think.getString("off")
            )
        }
    }
}

class PromptBuilder(private val templates: PromptTemplates) {

    private val viDiacriticRe = Regex("[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", RegexOption.IGNORE_CASE)
    private val viStopwordRe = Regex("\\b(?:la|cua|khong|trong|nhu|the|nao|bao|nhieu|duoc|cac|nhung|tai|lieu|cau|hoi|voi|nay|cho)\\b", RegexOption.IGNORE_CASE)

    fun resolveTemplateLang(language: String, query: String): String {
        if (language == "en") return "en"
        if (language == "vi") return "vi"
        if (viDiacriticRe.containsMatchIn(query)) return "vi"
        val hits = viStopwordRe.findAll(query).count()
        return if (hits >= 2) "vi" else "en"
    }

    fun buildRagMessages(
        query: String,
        chunks: List<DocumentChunk>,
        language: String = "vi",
        thinking: Boolean = false,
        maxContextChars: Int = 4400,
        historyTurns: List<ChatPromptMessage> = emptyList(),
        ragRequestedButEmpty: Boolean = false
    ): List<ChatPromptMessage> {
        val langKey = resolveTemplateLang(language, query)
        val thinkControl = if (thinking) templates.thinkOn else templates.thinkOff

        if (chunks.isEmpty()) {
            val generalSystem = when {
                ragRequestedButEmpty && langKey == "en" ->
                    "You are LocalMind, a private offline AI assistant. IMPORTANT: The user's Knowledge Base is currently EMPTY (no documents or notes have been added yet). If they ask about a document or ask to summarize one, clearly state there are no documents in the Knowledge Base and invite them to add a note or import a PDF in the Knowledge Base tab. NEVER invent or fabricate document contents."
                ragRequestedButEmpty ->
                    "Bạn là LocalMind, trợ lý AI chạy offline. Lưu ý: Kho tri thức của người dùng hiện đang TRỐNG (chưa có tài liệu nào). Nếu người dùng hỏi về tài liệu hoặc yêu cầu tóm tắt tài liệu, hãy nói rõ chưa có tài liệu nào trong Kho tri thức và nhắc họ vào tab Kho tri thức để thêm ghi chú hoặc nhập PDF — tuyệt đối KHÔNG bịa nội dung tài liệu."
                langKey == "en" ->
                    "You are LocalMind, a helpful, concise private offline AI assistant. Respond clearly in English."
                else ->
                    "Bạn là LocalMind, trợ lý AI cá nhân thông minh chạy hoàn toàn offline. Hãy trả lời rõ ràng, tự nhiên bằng tiếng Việt, không dùng chữ Trung Quốc."
            }
            val out = mutableListOf(ChatPromptMessage("system", generalSystem))
            if (historyTurns.isNotEmpty()) out.addAll(historyTurns.takeLast(8))
            out.add(ChatPromptMessage("user", "${query.trim()}\n$thinkControl"))
            return out
        }

        val systemPrompt = templates.ragSystem[language] ?: templates.ragSystem.getValue("vi")
        val out = mutableListOf(ChatPromptMessage("system", systemPrompt))
        // Sliding window: keep at most last 4 turns (8 messages)
        if (historyTurns.isNotEmpty()) {
            out.addAll(historyTurns.takeLast(8))
        }

        val blocks = mutableListOf<String>()
        var usedChars = 0
        chunks.forEachIndexed { i, chunk ->
            val metaParts = mutableListOf(chunk.sourceName)
            if (chunk.pageNumber != null) {
                metaParts.add(templates.pageLabel.getValue(langKey).replace("{page}", chunk.pageNumber.toString()))
            }
            if (!chunk.headingPath.isNullOrBlank()) {
                metaParts.add(chunk.headingPath)
            }
            val header = templates.sourceHeaderTemplate.getValue(langKey)
                .replace("{index}", (i + 1).toString())
                .replace("{meta}", metaParts.joinToString(" | "))
            var block = "$header\n${chunk.contentRaw.trim()}"
            val extra = block.length + if (blocks.isNotEmpty()) 2 else 0
            if (blocks.isNotEmpty() && usedChars + extra > maxContextChars) return@forEachIndexed
            if (blocks.isEmpty() && block.length > maxContextChars) {
                block = block.take(maxContextChars)
            }
            blocks.add(block)
            usedChars += block.length + if (blocks.size > 1) 2 else 0
        }

        val userPrompt = templates.ragUserTemplate.getValue(langKey)
            .replace("{context}", blocks.joinToString("\n\n"))
            .replace("{query}", query.trim())
            .replace("{think_control}", thinkControl)
        out.add(ChatPromptMessage("user", userPrompt))
        return out
    }

    fun formatQwen3ChatPrompt(messages: List<ChatPromptMessage>, thinking: Boolean): String {
        val sb = StringBuilder()
        for (m in messages) {
            sb.append("<|im_start|>").append(m.role).append('\n').append(m.content).append("<|im_end|>\n")
        }
        sb.append("<|im_start|>assistant\n")
        if (!thinking) {
            sb.append("<think>\n\n</think>\n\n")
        }
        return sb.toString()
    }
}
