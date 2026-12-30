package com.localmind.app.data.db

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import io.requery.android.database.sqlite.RequerySQLiteOpenHelperFactory

@Database(
    entities = [DocumentEntity::class, ChunkEntity::class, ChunkFtsEntity::class, ChatMessageEntity::class],
    version = 1,
    exportSchema = false
)
abstract class LocalMindDatabase : RoomDatabase() {
    abstract fun documentDao(): DocumentDao
    abstract fun chunkDao(): ChunkDao
    abstract fun chatDao(): ChatDao

    companion object {
        @Volatile
        private var instance: LocalMindDatabase? = null

        fun getInstance(context: Context): LocalMindDatabase {
            return instance ?: synchronized(this) {
                instance ?: Room.databaseBuilder(
                    context.applicationContext,
                    LocalMindDatabase::class.java,
                    "localmind.db"
                )
                    // Bundled SQLite with FTS4/FTS5 guaranteed across API 26+ OEM ROMs
                    .openHelperFactory(RequerySQLiteOpenHelperFactory())
                    .fallbackToDestructiveMigration()
                    .build()
                    .also { instance = it }
            }
        }
    }
}
