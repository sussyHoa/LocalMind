package com.localmind.app.domain

import java.text.Normalizer

object FtsQuerySanitizer {
    private val NON_WORD_RE = Regex("[^\\p{L}\\p{N}+]+")
    private val HAS_ALNUM_RE = Regex("[\\p{L}\\p{N}]")
    private val RESERVED_OPS = setOf("AND", "OR", "NOT", "NEAR")
    private val META_STOPWORDS = setOf(
        "tai", "lieu", "tom", "tat", "y", "chinh", "noi", "dung",
        "hay", "cho", "toi", "biet", "ve", "trong", "cua", "la",
        "gi", "ten", "vua", "nay", "nao", "voi", "cac", "nhung",
        "duoc", "co", "khong", "muc", "phan", "bay", "gio", "oi",
        "minh", "ban", "het", "vay", "sao", "the", "that", "this",
        "from", "please", "summarize", "summary", "document", "documents",
        "about", "what", "name", "file", "key", "points", "main",
        "with", "for", "and", "are", "you", "can", "tell", "me"
    )

    /** Convert arbitrary user text into safe FTS quoted-term AND query (never throws SQLiteException). */
    fun sanitize(rawQuery: String): String {
        val normalized = Normalizer.normalize(rawQuery, Normalizer.Form.NFC)
        val cleaned = normalized.replace('"', ' ').trim()
        if (cleaned.isEmpty()) return ""
        val tokens = cleaned.split(NON_WORD_RE)
            .map { it.trim() }
            .filter {
                it.isNotEmpty() &&
                    HAS_ALNUM_RE.containsMatchIn(it) &&
                    !RESERVED_OPS.contains(it.uppercase())
            }
        return tokens.joinToString(" ") { "\"$it\"" }
    }

    private val DOC_META_PHRASES = listOf(
        "tai lieu", "tom tat", "y chinh", "ghi chu", "pdf", "file",
        "trang", "noi dung", "chuong", "ten gi", "on tap",
        "summarize", "summary", "document", "note", "key points", "quiz"
    )

    /** True when the user clearly asks about their notes/documents (vs casual chat like "xin chào" or "2+2"). */
    fun isDocumentMetaQuery(rawQuery: String): Boolean {
        val norm = VietnameseNormalizer.normalize(rawQuery)
        if (norm.isBlank()) return false
        return DOC_META_PHRASES.any { phrase ->
            Regex("(^|[^\\p{L}\\p{N}])${Regex.escape(phrase)}([^\\p{L}\\p{N}]|$)").containsMatchIn(norm)
        }
    }

    /** Broad accent-stripped OR query ignoring conversational/meta words (e.g. "tóm tắt ý chính trong tài liệu"). */
    fun sanitizeOrQuery(rawQuery: String): String {
        val asciiLower = VietnameseNormalizer.normalize(rawQuery)
        if (asciiLower.isBlank()) return ""
        val tokens = asciiLower.split(NON_WORD_RE)
            .map { it.trim() }
            .filter {
                it.length >= 2 &&
                    HAS_ALNUM_RE.containsMatchIn(it) &&
                    !RESERVED_OPS.contains(it.uppercase()) &&
                    !META_STOPWORDS.contains(it)
            }
            .distinct()
            .take(10)
        return tokens.joinToString(" OR ") { "\"$it\"" }
    }
}
