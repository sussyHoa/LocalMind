package com.localmind.app.data.download

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters

/**
 * Legacy no-op worker kept only so any persisted v1.0.0/v1.0.1 WorkManager rows drain cleanly
 * without invoking SystemForegroundService on ColorOS/Android 15+. Downloads now run via
 * [ModelDownloadManager].
 */
class ModelDownloadWorker(
    context: Context,
    params: WorkerParameters
) : CoroutineWorker(context, params) {
    override suspend fun doWork(): Result = Result.success()
}
