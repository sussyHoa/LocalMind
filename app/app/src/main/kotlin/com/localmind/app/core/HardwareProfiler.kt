package com.localmind.app.core

enum class DeviceTier(
    val tierNumber: Int,
    val labelVi: String,
    val labelEn: String,
    val defaultModelId: String,
    val defaultContextLength: Int,
    val peakRssBudgetMb: Int,
    val enableHybridEmbedding: Boolean,
    val keepEmbedderResident: Boolean,
    val maxThreads: Int
) {
    ENTRY_4GB(
        tierNumber = 1,
        labelVi = "Phổ thông (RAM < 6 GB)",
        labelEn = "Entry (RAM < 6 GB)",
        defaultModelId = "localmind-qwen3-0.6b-rag-v1-q4km",
        defaultContextLength = 2048,
        peakRssBudgetMb = 1100,
        enableHybridEmbedding = false,
        keepEmbedderResident = false,
        maxThreads = 4
    ),
    MAINSTREAM_8GB(
        tierNumber = 2,
        labelVi = "Tầm trung (RAM 6–11 GB)",
        labelEn = "Mainstream (RAM 6–11 GB)",
        defaultModelId = "localmind-qwen3-1.7b-rag-v2-q4km",
        defaultContextLength = 4096,
        peakRssBudgetMb = 2200,
        enableHybridEmbedding = true,
        keepEmbedderResident = false,
        maxThreads = 6
    ),
    FLAGSHIP_12GB_PLUS(
        tierNumber = 3,
        labelVi = "Flagship (RAM 12 GB+)",
        labelEn = "Flagship (RAM 12 GB+)",
        defaultModelId = "qwen3-4b-q4km",
        defaultContextLength = 4096,
        peakRssBudgetMb = 4500,
        enableHybridEmbedding = true,
        keepEmbedderResident = true,
        maxThreads = 8
    )
}

data class HardwareProfile(
    val totalRamBytes: Long,
    val supportedAbis: List<String>,
    val bigCores: Int,
    val isSupported: Boolean,
    val detectedTier: DeviceTier,
    val activeTier: DeviceTier,
    val isSimulated: Boolean,
    val defaultContextLength: Int,
    val enableHybridEmbedding: Boolean,
    val keepEmbedderResident: Boolean,
    val recommendedThreads: Int
)

object HardwareProfiler {
    private const val SIX_GB = 6L * 1024L * 1024L * 1024L
    private const val TWELVE_GB = 12L * 1024L * 1024L * 1024L
    // Allow slight OS-reserved deduction (e.g., 5.6 GB usable on a 6 GB handset, 11.4 GB on a 12 GB handset)
    private const val MAINSTREAM_THRESHOLD = (5.4 * 1024 * 1024 * 1024).toLong()
    private const val FLAGSHIP_THRESHOLD = (11.0 * 1024 * 1024 * 1024).toLong()

    fun classify(
        totalRamBytes: Long,
        supportedAbis: List<String>,
        bigCores: Int,
        simulatedTierOverride: DeviceTier? = null
    ): HardwareProfile {
        val isArm64 = supportedAbis.any { it.equals("arm64-v8a", ignoreCase = true) }
        val detected = when {
            totalRamBytes >= FLAGSHIP_THRESHOLD -> DeviceTier.FLAGSHIP_12GB_PLUS
            totalRamBytes >= MAINSTREAM_THRESHOLD -> DeviceTier.MAINSTREAM_8GB
            else -> DeviceTier.ENTRY_4GB
        }
        val active = simulatedTierOverride ?: detected
        val threads = minOf(active.maxThreads, maxOf(2, bigCores))
        return HardwareProfile(
            totalRamBytes = totalRamBytes,
            supportedAbis = supportedAbis,
            bigCores = maxOf(1, bigCores),
            isSupported = isArm64,
            detectedTier = detected,
            activeTier = active,
            isSimulated = simulatedTierOverride != null,
            defaultContextLength = active.defaultContextLength,
            enableHybridEmbedding = active.enableHybridEmbedding,
            keepEmbedderResident = active.keepEmbedderResident,
            recommendedThreads = threads
        )
    }

    fun bytesToGb(bytes: Long): Double = bytes / (1024.0 * 1024.0 * 1024.0)
    fun tierThresholds(): Pair<Long, Long> = Pair(SIX_GB, TWELVE_GB)
}
