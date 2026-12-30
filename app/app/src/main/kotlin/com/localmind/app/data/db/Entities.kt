package com.localmind.app.data.db

import androidx.room.Entity
import androidx.room.Fts4
import androidx.room.PrimaryKey

@Entity(tableName = "documents")
data class DocumentEntity(
    @PrimaryKey val documentId: String,
    val title: String,
    val sourceName: String,
    val mimeType: String,
    val isNote: Boolean,
    val rawContent: String = "",
    val pageCount: Int = 1,
    val chunkCount: Int = 0,
    val status: String = "INDEXED",
    val updatedAtMs: Long = System.currentTimeMillis()
)

@Entity(tableName = "chunks")
data class ChunkEntity(
    @PrimaryKey val chunkId: String,
    val documentId: String,
    val sourceName: String,
    val chunkIndex: Int,
    val contentRaw: String,
    val contentNormalized: String,
    val pageNumber: Int? = null,
    val headingPath: String? = null,
    val embeddingBlob: ByteArray? = null
)

@Entity(tableName = "chunks_fts")
@Fts4(contentEntity = ChunkEntity::class)
data class ChunkFtsEntity(
    val contentRaw: String,
    val contentNormalized: String
)

@Entity(tableName = "chat_messages")
data class ChatMessageEntity(
    @PrimaryKey val messageId: String,
    val role: String,
    val rawText: String,
    val thinkingText: String? = null,
    val citationsJson: String = "[]",
    val createdAtMs: Long = System.currentTimeMillis(),
    val generationTps: Double = 0.0,
    val ttftMs: Long = 0L
)
