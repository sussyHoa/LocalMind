package com.localmind.app.ui.knowledge

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.QuestionAnswer
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.UploadFile
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

@Composable
fun KnowledgeScreen(
    state: KnowledgeUiState,
    filteredItems: List<KnowledgeItemUi>,
    onSearchChange: (String) -> Unit,
    onCreateNote: (String, String) -> Unit,
    onUpdateNote: (String, String, String) -> Unit = { _, _, _ -> },
    onDeleteItem: (String) -> Unit = {},
    onAskAboutItem: (KnowledgeItemUi) -> Unit = {},
    onLoadPreview: suspend (KnowledgeItemUi) -> String = { it.rawContent },
    onImportFileClick: () -> Unit,
    onDismissStatus: () -> Unit,
    modifier: Modifier = Modifier
) {
    var showNoteDialog by rememberSaveable { mutableStateOf(false) }
    var newTitle by rememberSaveable { mutableStateOf("") }
    var newBody by rememberSaveable { mutableStateOf("") }
    var viewingItem by remember { mutableStateOf<KnowledgeItemUi?>(null) }
    var pendingDeleteItem by remember { mutableStateOf<KnowledgeItemUi?>(null) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .padding(horizontal = 14.dp, vertical = 12.dp)
    ) {
        Text("Kho tri thức", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(10.dp))

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            Button(
                onClick = { showNoteDialog = true },
                modifier = Modifier.weight(1f).height(48.dp)
            ) {
                Icon(Icons.Outlined.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Ghi chú mới")
            }
            OutlinedButton(
                onClick = onImportFileClick,
                modifier = Modifier.weight(1f).height(48.dp)
            ) {
                Icon(Icons.Outlined.UploadFile, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Nhập tài liệu")
            }
        }

        Spacer(Modifier.height(10.dp))
        OutlinedTextField(
            value = state.searchQuery,
            onValueChange = onSearchChange,
            placeholder = { Text("Tìm trong ghi chú & tài liệu...") },
            leadingIcon = { Icon(Icons.Outlined.Search, contentDescription = null) },
            singleLine = true,
            shape = RoundedCornerShape(14.dp),
            modifier = Modifier.fillMaxWidth()
        )

        if (state.isIndexing) {
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Spacer(Modifier.height(4.dp))
            Text(
                text = "Đang đọc và chuẩn bị tài liệu...",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.primary
            )
        }

        state.statusMessage?.let { msg ->
            Spacer(Modifier.height(8.dp))
            Surface(
                color = MaterialTheme.colorScheme.surfaceVariant,
                shape = RoundedCornerShape(10.dp),
                onClick = onDismissStatus,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(msg, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(10.dp))
            }
        }

        Spacer(Modifier.height(10.dp))
        LazyColumn(
            contentPadding = PaddingValues(bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            modifier = Modifier.weight(1f)
        ) {
            if (filteredItems.isEmpty()) {
                item(key = "empty") {
                    Text(
                        text = "Chưa có tài liệu nào. Tạo ghi chú mới hoặc nhập file PDF, TXT, Markdown (.md) để hỏi đáp offline.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(16.dp)
                    )
                }
            } else {
                items(filteredItems, key = { it.documentId }) { item ->
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { viewingItem = item }
                    ) {
                        Row(
                            modifier = Modifier.padding(start = 14.dp, top = 12.dp, bottom = 12.dp, end = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (item.isNote) Icons.Outlined.EditNote else Icons.Outlined.Description,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(28.dp)
                            )
                            Spacer(Modifier.width(12.dp))
                            Column(modifier = Modifier.weight(1f)) {
                                Text(item.title, style = MaterialTheme.typography.titleMedium)
                                Text(
                                    text = if (item.isNote) "Ghi chú · Sẵn sàng"
                                    else "${item.sourceName} · ${item.pageCount} trang · Sẵn sàng",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            IconButton(onClick = { onAskAboutItem(item) }) {
                                Icon(
                                    imageVector = Icons.Outlined.QuestionAnswer,
                                    contentDescription = "Hỏi về tài liệu này",
                                    tint = MaterialTheme.colorScheme.primary
                                )
                            }
                            IconButton(onClick = { pendingDeleteItem = item }) {
                                Icon(
                                    imageVector = Icons.Outlined.DeleteOutline,
                                    contentDescription = "Xóa tài liệu",
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    if (showNoteDialog) {
        AlertDialog(
            onDismissRequest = { showNoteDialog = false },
            title = { Text("Ghi chú mới") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = newTitle,
                        onValueChange = { newTitle = it },
                        label = { Text("Tiêu đề") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth()
                    )
                    OutlinedTextField(
                        value = newBody,
                        onValueChange = { newBody = it },
                        label = { Text("Nội dung") },
                        minLines = 5,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            },
            confirmButton = {
                Button(
                    onClick = {
                        val t = newTitle
                        val b = newBody
                        newTitle = ""
                        newBody = ""
                        showNoteDialog = false
                        onCreateNote(t, b)
                    },
                    enabled = newBody.isNotBlank()
                ) { Text("Lưu") }
            },
            dismissButton = {
                TextButton(onClick = { showNoteDialog = false }) { Text("Hủy") }
            }
        )
    }

    viewingItem?.let { item ->
        var editTitle by remember(item.documentId) { mutableStateOf(item.title) }
        var editBody by remember(item.documentId) { mutableStateOf(item.rawContent) }
        var previewText by remember(item.documentId) { mutableStateOf(item.rawContent) }

        LaunchedEffect(item.documentId) {
            if (!item.isNote && previewText.isBlank()) {
                previewText = onLoadPreview(item)
            }
        }

        AlertDialog(
            onDismissRequest = { viewingItem = null },
            title = { Text(if (item.isNote) "Xem & sửa ghi chú" else item.title) },
            text = {
                if (item.isNote) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(
                            value = editTitle,
                            onValueChange = { editTitle = it },
                            label = { Text("Tiêu đề") },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth()
                        )
                        OutlinedTextField(
                            value = editBody,
                            onValueChange = { editBody = it },
                            label = { Text("Nội dung") },
                            minLines = 5,
                            modifier = Modifier.fillMaxWidth()
                        )
                    }
                } else {
                    Text(
                        text = previewText.ifBlank { "Không có bản xem trước cho tài liệu này." },
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier
                            .heightIn(max = 320.dp)
                            .verticalScroll(rememberScrollState())
                    )
                }
            },
            confirmButton = {
                if (item.isNote) {
                    Button(
                        onClick = {
                            viewingItem = null
                            onUpdateNote(item.documentId, editTitle, editBody)
                        },
                        enabled = editBody.isNotBlank()
                    ) { Text("Lưu thay đổi") }
                } else {
                    Button(onClick = {
                        viewingItem = null
                        onAskAboutItem(item)
                    }) { Text("Hỏi tài liệu này") }
                }
            },
            dismissButton = {
                TextButton(onClick = { viewingItem = null }) { Text("Đóng") }
            }
        )
    }

    pendingDeleteItem?.let { item ->
        AlertDialog(
            onDismissRequest = { pendingDeleteItem = null },
            title = { Text("Xóa tài liệu này?") },
            text = { Text("“${item.title}” sẽ bị xóa khỏi Kho tri thức trên máy.") },
            confirmButton = {
                Button(onClick = {
                    pendingDeleteItem = null
                    onDeleteItem(item.documentId)
                }) { Text("Xóa") }
            },
            dismissButton = {
                TextButton(onClick = { pendingDeleteItem = null }) { Text("Hủy") }
            }
        )
    }
}
