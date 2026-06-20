document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const documentsList = document.getElementById('documents-list');
    const resetDbBtn = document.getElementById('reset-db-btn');
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadProgressContainer = document.getElementById('upload-progress-container');
    const progressFilename = document.getElementById('progress-filename');
    const progressPercentage = document.getElementById('progress-percentage');
    const progressBar = document.getElementById('progress-bar');
    const progressStatus = document.getElementById('progress-status');
    const queryTextarea = document.getElementById('query-textarea');
    const sendQueryBtn = document.getElementById('send-query-btn');
    const tagQueries = document.querySelectorAll('.tag-query');
    const processingTime = document.getElementById('processing-time');
    const secondsSpan = document.getElementById('seconds');
    const resultsSkeleton = document.getElementById('results-skeleton');
    const resultsEmpty = document.getElementById('results-empty');
    const resultsOutput = document.getElementById('results-output');
    const toast = document.getElementById('toast');
    const toastIcon = document.getElementById('toast-icon');
    const toastMessage = document.getElementById('toast-message');

    let isProcessingQuery = false;
    let queryTimer = null;

    // Toast Notification helper
    function showToast(message, type = 'info') {
        toastMessage.textContent = message;
        toast.className = `toast ${type}`;
        
        if (type === 'success') {
            toastIcon.className = 'fa-solid fa-circle-check';
        } else if (type === 'error') {
            toastIcon.className = 'fa-solid fa-circle-xmark';
        } else {
            toastIcon.className = 'fa-solid fa-circle-info';
        }
        
        toast.style.display = 'flex';
        
        // Simple fade-out timer
        setTimeout(() => {
            toast.style.display = 'none';
        }, 4000);
    }

    // Load Ingested Documents
    async function loadDocuments() {
        try {
            const response = await fetch('/documents');
            if (!response.ok) throw new Error('Failed to fetch documents');
            const data = await response.json();
            
            if (data.documents && data.documents.length > 0) {
                documentsList.innerHTML = '';
                data.documents.forEach(doc => {
                    const docItem = document.createElement('div');
                    docItem.className = 'doc-item';
                    docItem.innerHTML = `
                        <i class="fa-solid fa-file-contract"></i>
                        <div class="doc-info">
                            <div class="doc-name" title="${escapeHtml(doc.source_file)}">${escapeHtml(doc.source_file)}</div>
                            <div class="doc-id">ID: ${escapeHtml(doc.document_id)}</div>
                        </div>
                    `;
                    documentsList.appendChild(docItem);
                });
            } else {
                documentsList.innerHTML = `
                    <div class="empty-state-sidebar">
                        <i class="fa-solid fa-database"></i>
                        <p>No contracts ingested yet</p>
                    </div>
                `;
            }
        } catch (error) {
            console.error('Error fetching documents:', error);
            showToast('Error loading documents list', 'error');
        }
    }

    // Escape HTML helper
    function escapeHtml(text) {
        if (!text) return '';
        return text
            .toString()
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    // Initial Load
    loadDocuments();

    // Reset Database Action
    resetDbBtn.addEventListener('click', async () => {
        if (!confirm('Are you sure you want to delete all ingested contracts? This will wipe the PostgreSQL tables and clean the Qdrant vector store.')) {
            return;
        }

        try {
            resetDbBtn.disabled = true;
            resetDbBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Resetting...';
            showToast('Resetting databases...', 'info');

            const response = await fetch('/reset', { method: 'POST' });
            const data = await response.json();

            if (response.ok && data.status === 'success') {
                showToast('Database wiped successfully!', 'success');
                // Reset UI state
                loadDocuments();
                resultsOutput.innerHTML = '';
                resultsOutput.style.display = 'none';
                processingTime.style.display = 'none';
                resultsEmpty.style.display = 'flex';
            } else {
                throw new Error(data.detail || 'Reset failed');
            }
        } catch (error) {
            console.error('Reset error:', error);
            showToast(`Reset failed: ${error.message}`, 'error');
        } finally {
            resetDbBtn.disabled = false;
            resetDbBtn.innerHTML = '<i class="fa-solid fa-trash-can"></i> Reset Database';
        }
    });

    // Drag and Drop Logic
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileUpload(fileInput.files);
        }
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files);
        }
    });

    // Upload Files Sequentially
    async function handleFileUpload(files) {
        // Filter out non-PDF files
        const pdfFiles = Array.from(files).filter(file => file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf'));
        
        if (pdfFiles.length === 0) {
            showToast('Please select valid PDF documents.', 'error');
            return;
        }

        uploadProgressContainer.style.display = 'block';

        for (let i = 0; i < pdfFiles.length; i++) {
            const file = pdfFiles[i];
            progressFilename.textContent = file.name;
            progressPercentage.textContent = '0%';
            progressBar.style.width = '0%';
            progressStatus.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Uploading to server...';

            const formData = new FormData();
            formData.append('file', file);

            try {
                // Simulate upload percentage progression
                let fakeProgress = 0;
                const interval = setInterval(() => {
                    if (fakeProgress < 85) {
                        fakeProgress += Math.floor(Math.random() * 10) + 5;
                        if (fakeProgress > 85) fakeProgress = 85;
                        progressPercentage.textContent = `${fakeProgress}%`;
                        progressBar.style.width = `${fakeProgress}%`;
                        if (fakeProgress > 30) {
                            progressStatus.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Parsing layout with Docling...';
                        }
                        if (fakeProgress > 60) {
                            progressStatus.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Segmenting parent/child chunks & building embeddings...';
                        }
                    }
                }, 800);

                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                
                clearInterval(interval);
                const data = await response.json();

                if (response.ok && data.status === 'success') {
                    progressPercentage.textContent = '100%';
                    progressBar.style.width = '100%';
                    progressStatus.innerHTML = '<i class="fa-solid fa-circle-check"></i> Complete!';
                    showToast(`Successfully ingested ${file.name}`, 'success');
                    await loadDocuments();
                } else {
                    throw new Error(data.detail || 'Ingestion failed');
                }
            } catch (error) {
                console.error('Upload error:', error);
                showToast(`Failed to ingest ${file.name}: ${error.message}`, 'error');
                progressStatus.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> Error: ${escapeHtml(error.message)}`;
                progressBar.style.background = 'var(--gradient-danger)';
            }

            // Small delay between multiple files or before closing panel
            await new Promise(resolve => setTimeout(resolve, 1500));
        }

        uploadProgressContainer.style.display = 'none';
        progressBar.style.background = 'var(--gradient-cosmic)';
        fileInput.value = ''; // Reset input
    }

    // Query Execution
    async function executeQuery(queryText) {
        if (!queryText.trim() || isProcessingQuery) return;

        try {
            isProcessingQuery = true;
            sendQueryBtn.disabled = true;
            queryTextarea.disabled = true;
            sendQueryBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';

            // Show skeleton loader and hide text/empty states
            resultsEmpty.style.display = 'none';
            resultsOutput.style.display = 'none';
            resultsSkeleton.style.display = 'block';
            
            // Timer setup
            let elapsedSeconds = 0.0;
            secondsSpan.textContent = '0.0';
            processingTime.style.display = 'inline-block';
            
            queryTimer = setInterval(() => {
                elapsedSeconds += 0.1;
                secondsSpan.textContent = elapsedSeconds.toFixed(1);
            }, 100);

            const response = await fetch('/query', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ query: queryText })
            });

            clearInterval(queryTimer);
            const data = await response.json();

            if (response.ok) {
                resultsSkeleton.style.display = 'none';
                resultsOutput.innerHTML = formatMarkdown(data.answer);
                resultsOutput.style.display = 'block';
                secondsSpan.textContent = data.processing_time.toFixed(1);
                showToast('Query answered successfully!', 'success');
            } else {
                throw new Error(data.detail || 'Query failed');
            }
        } catch (error) {
            console.error('Query execution error:', error);
            showToast(`Query failed: ${error.message}`, 'error');
            
            resultsSkeleton.style.display = 'none';
            resultsOutput.innerHTML = `
                <div style="color: var(--color-danger); padding: 20px; border: 1px dashed rgba(239, 68, 68, 0.3); border-radius: 8px; background: rgba(239, 68, 68, 0.05);">
                    <h3><i class="fa-solid fa-circle-exclamation"></i> Execution Error</h3>
                    <p>${escapeHtml(error.message)}</p>
                </div>
            `;
            resultsOutput.style.display = 'block';
        } finally {
            isProcessingQuery = false;
            sendQueryBtn.disabled = false;
            queryTextarea.disabled = false;
            sendQueryBtn.innerHTML = '<i class="fa-solid fa-paper-plane"></i>';
        }
    }

    // Query Submission Handlers
    sendQueryBtn.addEventListener('click', () => {
        executeQuery(queryTextarea.value);
    });

    queryTextarea.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            executeQuery(queryTextarea.value);
        }
    });

    // Tag Queries Quick Fill
    tagQueries.forEach(tag => {
        tag.addEventListener('click', () => {
            const query = tag.textContent;
            queryTextarea.value = query;
            executeQuery(query);
        });
    });

    // Super Simple Markdown to HTML Renderer
    function formatMarkdown(markdown) {
        if (!markdown) return '<p>No answer synthesized.</p>';

        let html = markdown;

        // Escape some characters first (but preserve HTML-like entities if any, standard RAG only produces plaintext)
        html = escapeHtml(html);

        // Preprocess table structures
        // Check if there is a table and render it properly.
        // Markdown table regex match: line starting with | containing multiple | and newlines
        // Match table rows
        const tableRegex = /((?:\|[^\n]+\|\r?\n)+)/g;
        html = html.replace(tableRegex, (match) => {
            const lines = match.trim().split(/\r?\n/);
            if (lines.length < 2) return match;
            
            // Parse headers
            const headers = lines[0].split('|').map(x => x.trim()).filter((x, idx, arr) => idx > 0 && idx < arr.length - 1);
            
            // Check if second line is a separator line e.g. |---|---|
            const isSeparator = lines[1].includes('-') && lines[1].split('|').every(part => !part.trim() || part.trim().match(/^-+$/));
            
            let startIndex = 1;
            if (isSeparator) {
                startIndex = 2;
            }

            let tableHtml = '<table><thead><tr>';
            headers.forEach(h => {
                tableHtml += `<th>${h}</th>`;
            });
            tableHtml += '</tr></thead><tbody>';

            for (let i = startIndex; i < lines.length; i++) {
                const cells = lines[i].split('|').map(x => x.trim()).filter((x, idx, arr) => idx > 0 && idx < arr.length - 1);
                if (cells.length === 0) continue;
                tableHtml += '<tr>';
                cells.forEach(c => {
                    tableHtml += `<td>${c}</td>`;
                });
                tableHtml += '</tr>';
            }
            tableHtml += '</tbody></table>';
            return tableHtml;
        });

        // Bold formatting: **text** or __text__
        html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        html = html.replace(/__(.*?)__/g, '<strong>$1</strong>');

        // Italic formatting: *text* or _text_
        html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');
        html = html.replace(/_(.*?)_/g, '<em>$1</em>');

        // Inline code: `code`
        html = html.replace(/`(.*?)`/g, '<code>$1</code>');

        // Blockquotes: lines starting with >
        html = html.replace(/^\s*&gt;\s+(.*?)$/gm, '<blockquote>$1</blockquote>');

        // Headers
        html = html.replace(/^### (.*?)$/gm, '<h3>$1</h3>');
        html = html.replace(/^## (.*?)$/gm, '<h2>$1</h2>');
        html = html.replace(/^# (.*?)$/gm, '<h1>$1</h1>');

        // Lists (unordered lists starting with -, *, or +)
        // Group consecutive lines starting with - or * into a <ul>
        html = html.replace(/(?:^\s*[-*+]\s+(.*?)\r?\n?)+/gm, (match) => {
            const listItems = match.trim().split(/\r?\n/).map(line => {
                const content = line.replace(/^\s*[-*+]\s+/, '');
                return `<li>${content}</li>`;
            }).join('');
            return `<ul>${listItems}</ul>`;
        });

        // Timelines or ordered lists: lines starting with numbers
        html = html.replace(/(?:^\s*\d+\.\s+(.*?)\r?\n?)+/gm, (match) => {
            const listItems = match.trim().split(/\r?\n/).map(line => {
                const content = line.replace(/^\s*\d+\.\s+/, '');
                return `<li>${content}</li>`;
            }).join('');
            return `<ol>${listItems}</ol>`;
        });

        // Paragraph breaks
        // Replace double newlines with paragraphs, except around structures like table, blockquote, lists, headers
        const blocks = html.split(/\n{2,}/);
        const processedBlocks = blocks.map(block => {
            const trimmed = block.trim();
            if (!trimmed) return '';
            // If block already contains HTML structure tags, don't wrap it in paragraph tags
            if (trimmed.startsWith('<h') || trimmed.startsWith('<table') || trimmed.startsWith('<ul') || trimmed.startsWith('<ol') || trimmed.startsWith('<blockquote') || trimmed.startsWith('<div')) {
                return trimmed;
            }
            return `<p>${trimmed.replace(/\n/g, '<br>')}</p>`;
        });

        return processedBlocks.join('\n');
    }
});
