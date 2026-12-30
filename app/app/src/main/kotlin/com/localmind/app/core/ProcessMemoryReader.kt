package com.localmind.app.core

import java.io.File

object ProcessMemoryReader {
    private val VM_RSS_RE = Regex("""VmRSS:\s+(\d+)\s+kB""")

    /** Read current process RSS in megabytes from /proc/self/status (returns 0.0 on JVM desktop tests). */
    fun readProcessRssMb(): Double {
        return try {
            val status = File("/proc/self/status")
            if (!status.exists()) return 0.0
            val text = status.readText()
            val kb = VM_RSS_RE.find(text)?.groupValues?.get(1)?.toLongOrNull() ?: return 0.0
            kb / 1024.0
        } catch (_: Exception) {
            0.0
        }
    }
}
