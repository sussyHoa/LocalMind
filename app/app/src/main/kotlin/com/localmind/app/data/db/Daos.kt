package com.localmind.app.data.db

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface DocumentDao {
    @Query("SELECT * FROM documents ORDER BY updatedAtMs DESC")
    fun observeAll(): Flow<List<DocumentEntity>>

    @Query("SELECT * FROM documents ORDER BY updatedAtMs DESC")
    suspend fun getAll(): List<DocumentEntity>

    @Query("SELECT * FROM documents WHERE documentId = :id LIMIT 1")
    suspend fun getById(id: String): DocumentEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(document: DocumentEntity)

    @Query("DELETE FROM documents WHERE documentId = :id")
    suspend fun deleteById(id: String)
}

@Dao
interface ChunkDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertAll(chunks: List<ChunkEntity>)

    @Query("DELETE FROM chunks WHERE documentId = :documentId")
    suspend fun deleteByDocumentId(documentId: String)

    @Query("SELECT * FROM chunks")
    suspend fun getAll(): List<ChunkEntity>

    @Query(
        """
        SELECT chunks.* FROM chunks
        JOIN chunks_fts ON chunks.rowid = chunks_fts.docid
        WHERE chunks_fts MATCH :ftsQuery
        LIMIT :limit
        """
    )
    suspend fun searchFts(ftsQuery: String, limit: Int = 15): List<ChunkEntity>

    @Query(
        """
        SELECT chunks.* FROM chunks
        INNER JOIN documents ON chunks.documentId = documents.documentId
        ORDER BY documents.updatedAtMs DESC, chunks.chunkIndex ASC
        LIMIT :limit
        """
    )
    suspend fun getRecentChunks(limit: Int = 8): List<ChunkEntity>

    @Query("SELECT * FROM chunks WHERE documentId = :documentId ORDER BY chunkIndex ASC LIMIT :limit")
    suspend fun getByDocumentId(documentId: String, limit: Int = 8): List<ChunkEntity>
}

@Dao
interface ChatDao {
    @Query("SELECT * FROM chat_messages ORDER BY createdAtMs ASC")
    fun observeMessages(): Flow<List<ChatMessageEntity>>

    @Query("SELECT * FROM chat_messages ORDER BY createdAtMs ASC")
    suspend fun getAll(): List<ChatMessageEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(message: ChatMessageEntity)

    @Query("DELETE FROM chat_messages")
    suspend fun clearAll()
}
