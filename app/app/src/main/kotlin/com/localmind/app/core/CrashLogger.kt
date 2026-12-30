package com.localmind.app.core

import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Captures the last uncaught exception to app-private storage so on-device crashes can be diagnosed immediately. */
object CrashLogger {
    private const val CRASH_FILE = "last_crash.txt"

    @Volatile
    private var installed = false

    fun install(filesDir: File) {
        if (installed) return
        installed = true
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            runCatching {
                val sw = StringWriter()
                throwable.printStackTrace(PrintWriter(sw))
                val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
                val report = "[$ts] Thread: ${thread.name}\n${sw}".take(4000)
                filesDir.mkdirs()
                File(filesDir, CRASH_FILE).writeText(report, Charsets.UTF_8)
            }
            previous?.uncaughtException(thread, throwable)
        }
    }

    fun consumeLastCrash(filesDir: File): String? {
        val file = File(filesDir, CRASH_FILE)
        if (!file.exists()) return null
        return runCatching {
            val text = file.readText(Charsets.UTF_8).trim()
            file.delete()
            text.ifBlank { null }
        }.getOrNull()
    }
}
