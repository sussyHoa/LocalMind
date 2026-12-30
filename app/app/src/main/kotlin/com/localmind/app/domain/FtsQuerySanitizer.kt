package com.localmind.app.domain

object FtsQuerySanitizer {
    private val NON_WORD_RE = Regex("[^\\p{L}\\p{N}+]+")
    private val RESERVED_OPS = setOf("AND", "OR", "NOT", "NEAR")

    /** Convert arbitrary user text into safe FTS5 quoted-term query (never throws SQLiteException). */
    fun sanitize(rawQuery: String): String {
        val cleaned = rawQuery.replace('"', ' ').trim()
        if (cleaned.isEmpty()) return ""
        val tokens = cleaned.split(NON_WORD_RE)
            .map { it.trim() }
            .filter { it.isNotEmpty() && !RESERVED_OPS.contains(it.uppercase()) }
        return tokens.joinToString(" ") { "\"$it\"" }
    }
}
