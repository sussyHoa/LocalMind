package com.localmind.app.domain

import java.text.Normalizer

object VietnameseNormalizer {
    private val COMBINING_MARKS_RE = Regex("\\p{InCombiningDiacriticalMarks}+")
    private val WHITESPACE_RE = Regex("\\s+")

    /** Matches ml/src/localmind_ml/text_processing.py normalize_vietnamese identically. */
    fun normalize(text: String): String {
        val replaced = text.replace('đ', 'd').replace('Đ', 'D')
        val decomposed = Normalizer.normalize(replaced, Normalizer.Form.NFD)
        val stripped = COMBINING_MARKS_RE.replace(decomposed, "")
        return WHITESPACE_RE.replace(stripped.lowercase(), " ").trim()
    }
}
