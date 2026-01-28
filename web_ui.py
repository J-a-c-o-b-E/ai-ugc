#!/usr/bin/env python3
"""
Web UI for AI UGC Generator
Simple Flask app for managing characters and processing videos
"""

from flask import Flask, render_template_string, request, jsonify, send_from_directory
import os
import sys
import threading
import json
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))
from ugc_generator import (
    UGCGenerator, Character, Config, 
    save_character, load_character, list_characters
)

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Job tracking
jobs = {}
job_lock = threading.Lock()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI UGC Generator</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .loader { border-top-color: #3498db; animation: spin 1s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body class="bg-gray-900 text-white min-h-screen">
    <div class="container mx-auto px-4 py-8 max-w-4xl">
        
        <!-- Header -->
        <div class="text-center mb-8">
            <h1 class="text-4xl font-bold bg-gradient-to-r from-purple-400 to-pink-500 bg-clip-text text-transparent">
                AI UGC Generator
            </h1>
            <p class="text-gray-400 mt-2">Transform TikTok videos with AI characters</p>
        </div>
        
        <!-- API Keys Section -->
        <div class="bg-gray-800 rounded-lg p-6 mb-6">
            <h2 class="text-xl font-semibold mb-4">🔑 API Configuration</h2>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Gemini API Key</label>
                    <input type="password" id="gemini_key" placeholder="Enter Gemini key"
                           class="w-full bg-gray-700 rounded px-3 py-2 text-sm">
                </div>
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Kling API Key</label>
                    <input type="password" id="kling_key" placeholder="Enter Kling key"
                           class="w-full bg-gray-700 rounded px-3 py-2 text-sm">
                </div>
                <div>
                    <label class="block text-sm text-gray-400 mb-1">Kling API Secret</label>
                    <input type="password" id="kling_secret" placeholder="Enter Kling secret"
                           class="w-full bg-gray-700 rounded px-3 py-2 text-sm">
                </div>
            </div>
        </div>
        
        <!-- Characters Section -->
        <div class="bg-gray-800 rounded-lg p-6 mb-6">
            <h2 class="text-xl font-semibold mb-4">👤 Characters</h2>
            
            <!-- Create Character -->
            <div class="mb-4">
                <div class="flex gap-2 mb-2">
                    <input type="text" id="char_name" placeholder="Character name"
                           class="flex-1 bg-gray-700 rounded px-3 py-2">
                    <button onclick="createCharacter()" 
                            class="bg-purple-600 hover:bg-purple-700 px-4 py-2 rounded font-medium">
                        Create
                    </button>
                </div>
                <textarea id="char_description" rows="4" placeholder="Character description...

Example:
mid-20s woman
calm, poised demeanor
soft neutral gaze with a subtle closed-lip hint of a smile
deep espresso-black hair
long, straight, sleek hair..."
                          class="w-full bg-gray-700 rounded px-3 py-2 text-sm"></textarea>
            </div>
            
            <!-- Character List -->
            <div id="character_list" class="flex flex-wrap gap-2">
                <!-- Characters loaded here -->
            </div>
        </div>
        
        <!-- Process Video Section -->
        <div class="bg-gray-800 rounded-lg p-6 mb-6">
            <h2 class="text-xl font-semibold mb-4">🎬 Process Video</h2>
            
            <div class="mb-4">
                <label class="block text-sm text-gray-400 mb-1">TikTok URL</label>
                <input type="text" id="tiktok_url" placeholder="https://www.tiktok.com/@user/video/123..."
                       class="w-full bg-gray-700 rounded px-3 py-2">
            </div>
            
            <div class="mb-4">
                <label class="block text-sm text-gray-400 mb-1">Select Character</label>
                <select id="selected_character" class="w-full bg-gray-700 rounded px-3 py-2">
                    <option value="">-- Select a character --</option>
                </select>
            </div>
            
            <button onclick="processVideo()" id="process_btn"
                    class="w-full bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 py-3 rounded-lg font-semibold text-lg">
                🚀 Generate UGC Videos
            </button>
        </div>
        
        <!-- Progress Section -->
        <div id="progress_section" class="hidden bg-gray-800 rounded-lg p-6 mb-6">
            <h2 class="text-xl font-semibold mb-4">⏳ Processing</h2>
            <div class="flex items-center gap-4 mb-4">
                <div class="loader w-8 h-8 border-4 border-gray-600 rounded-full"></div>
                <span id="progress_status">Starting...</span>
            </div>
            <div id="progress_log" class="bg-gray-900 rounded p-4 font-mono text-sm max-h-64 overflow-y-auto">
            </div>
        </div>
        
        <!-- Results Section -->
        <div id="results_section" class="hidden bg-gray-800 rounded-lg p-6">
            <h2 class="text-xl font-semibold mb-4">✅ Results</h2>
            <div id="results_content"></div>
        </div>
        
    </div>
    
    <script>
        let selectedCharacter = null;
        
        // Load characters on page load
        document.addEventListener('DOMContentLoaded', loadCharacters);
        
        async function loadCharacters() {
            const resp = await fetch('/api/characters');
            const data = await resp.json();
            
            const list = document.getElementById('character_list');
            const select = document.getElementById('selected_character');
            
            list.innerHTML = '';
            select.innerHTML = '<option value="">-- Select a character --</option>';
            
            data.characters.forEach(name => {
                // Add to list
                const btn = document.createElement('button');
                btn.className = 'px-3 py-1 bg-gray-700 hover:bg-gray-600 rounded text-sm';
                btn.textContent = name;
                btn.onclick = () => showCharacter(name);
                list.appendChild(btn);
                
                // Add to select
                const opt = document.createElement('option');
                opt.value = name;
                opt.textContent = name;
                select.appendChild(opt);
            });
        }
        
        async function showCharacter(name) {
            const resp = await fetch(`/api/characters/${name}`);
            const data = await resp.json();
            
            document.getElementById('char_name').value = data.name;
            document.getElementById('char_description').value = data.description;
        }
        
        async function createCharacter() {
            const name = document.getElementById('char_name').value.trim();
            const description = document.getElementById('char_description').value.trim();
            
            if (!name || !description) {
                alert('Please enter both name and description');
                return;
            }
            
            const resp = await fetch('/api/characters', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({name, description})
            });
            
            if (resp.ok) {
                loadCharacters();
                document.getElementById('char_name').value = '';
                document.getElementById('char_description').value = '';
            }
        }
        
        async function processVideo() {
            const url = document.getElementById('tiktok_url').value.trim();
            const character = document.getElementById('selected_character').value;
            const geminiKey = document.getElementById('gemini_key').value.trim();
            const klingKey = document.getElementById('kling_key').value.trim();
            const klingSecret = document.getElementById('kling_secret').value.trim();
            
            if (!url) {
                alert('Please enter a TikTok URL');
                return;
            }
            if (!character) {
                alert('Please select a character');
                return;
            }
            
            // Show progress
            document.getElementById('progress_section').classList.remove('hidden');
            document.getElementById('results_section').classList.add('hidden');
            document.getElementById('progress_log').innerHTML = '';
            document.getElementById('process_btn').disabled = true;
            
            try {
                const resp = await fetch('/api/process', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        url,
                        character,
                        gemini_key: geminiKey,
                        kling_key: klingKey,
                        kling_secret: klingSecret
                    })
                });
                
                const data = await resp.json();
                
                if (data.job_id) {
                    pollJob(data.job_id);
                } else {
                    addLog('Error: ' + (data.error || 'Unknown error'));
                }
                
            } catch (err) {
                addLog('Error: ' + err.message);
            }
            
            document.getElementById('process_btn').disabled = false;
        }
        
        function addLog(msg) {
            const log = document.getElementById('progress_log');
            const line = document.createElement('div');
            line.textContent = new Date().toLocaleTimeString() + ' - ' + msg;
            log.appendChild(line);
            log.scrollTop = log.scrollHeight;
        }
        
        async function pollJob(jobId) {
            const resp = await fetch(`/api/jobs/${jobId}`);
            const job = await resp.json();
            
            document.getElementById('progress_status').textContent = job.status;
            
            if (job.status === 'completed') {
                showResults(job);
            } else if (job.status === 'failed') {
                addLog('Failed: ' + job.error);
            } else {
                addLog('Status: ' + job.status);
                setTimeout(() => pollJob(jobId), 2000);
            }
        }
        
        function showResults(job) {
            const results = document.getElementById('results_content');
            document.getElementById('results_section').classList.remove('hidden');
            
            let html = `<p class="mb-4">Found ${job.segments_count} UGC segments, generated ${job.videos_count} videos</p>`;
            
            if (job.output_videos && job.output_videos.length > 0) {
                html += '<div class="grid grid-cols-1 md:grid-cols-2 gap-4">';
                job.output_videos.forEach((video, i) => {
                    html += `
                        <div class="bg-gray-900 rounded p-4">
                            <video controls class="w-full rounded mb-2">
                                <source src="/output/${video.split('/').pop()}" type="video/mp4">
                            </video>
                            <a href="/output/${video.split('/').pop()}" download 
                               class="text-purple-400 hover:text-purple-300 text-sm">
                                📥 Download Video ${i+1}
                            </a>
                        </div>
                    `;
                });
                html += '</div>';
            }
            
            results.innerHTML = html;
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/characters', methods=['GET'])
def get_characters():
    return jsonify({'characters': list_characters()})


@app.route('/api/characters/<name>', methods=['GET'])
def get_character(name):
    try:
        char = load_character(name)
        return jsonify({'name': char.name, 'description': char.description})
    except FileNotFoundError:
        return jsonify({'error': 'Character not found'}), 404


@app.route('/api/characters', methods=['POST'])
def create_character_api():
    data = request.json
    char = Character(name=data['name'], description=data['description'])
    save_character(char)
    return jsonify({'success': True})


@app.route('/api/process', methods=['POST'])
def process_video():
    data = request.json
    
    try:
        character = load_character(data['character'])
    except FileNotFoundError:
        return jsonify({'error': 'Character not found'}), 404
    
    # Generate job ID
    import hashlib
    import time
    job_id = hashlib.md5(f"{data['url']}{time.time()}".encode()).hexdigest()[:8]
    
    # Store job
    with job_lock:
        jobs[job_id] = {
            'status': 'starting',
            'segments_count': 0,
            'videos_count': 0,
            'output_videos': [],
            'error': None
        }
    
    # Run in background thread
    def run_job():
        try:
            generator = UGCGenerator(
                gemini_key=data.get('gemini_key') or Config.GEMINI_API_KEY,
                kling_key=data.get('kling_key') or Config.KLING_API_KEY,
                kling_secret=data.get('kling_secret') or Config.KLING_API_SECRET
            )
            
            with job_lock:
                jobs[job_id]['status'] = 'processing'
            
            result = generator.process(data['url'], character)
            
            with job_lock:
                jobs[job_id]['status'] = result.status
                jobs[job_id]['segments_count'] = len(result.segments)
                jobs[job_id]['videos_count'] = len(result.output_videos)
                jobs[job_id]['output_videos'] = result.output_videos
                jobs[job_id]['error'] = result.error
                
        except Exception as e:
            with job_lock:
                jobs[job_id]['status'] = 'failed'
                jobs[job_id]['error'] = str(e)
    
    thread = threading.Thread(target=run_job)
    thread.start()
    
    return jsonify({'job_id': job_id})


@app.route('/api/jobs/<job_id>', methods=['GET'])
def get_job(job_id):
    with job_lock:
        if job_id in jobs:
            return jsonify(jobs[job_id])
    return jsonify({'error': 'Job not found'}), 404


@app.route('/output/<filename>')
def serve_output(filename):
    return send_from_directory(Config.OUTPUT_DIR, filename)


if __name__ == '__main__':
    Config.ensure_dirs()
    print("Starting UGC Generator Web UI...")
    print("Open http://localhost:5000 in your browser")
    app.run(host='0.0.0.0', port=5000, debug=True)
