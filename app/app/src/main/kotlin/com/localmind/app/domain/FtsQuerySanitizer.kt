package com.localmind.app.domain

import java.text.Normalizer

object FtsQuerySanitizer {
    private val NON_WORD_RE = Regex("[^\\p{L}\\p{N}+]+")
    private val HAS_ALNUM_RE = Regex("[\\p{L}\\p{N}]")
    private val RESERVED_OPS = setOf("AND", "OR", "NOT", "NEAR")

    /** Convert arbitrary user text into safe FTS quoted-term query (never throws SQLiteException). */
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
}
