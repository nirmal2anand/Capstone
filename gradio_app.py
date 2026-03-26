# =============================================================================
# AI Doctor 2.0 — Professional Medical UI with Gradio Blocks
# =============================================================================
# Redesigned UI with dark medical theme, session history, symptom summary,
# multi-modal input, language selector, export, and emergency detection.
# Backend modules (brain, voice_patient, voice_doctor) remain unchanged.
# =============================================================================

import os
import re
import json
import tempfile
from datetime import datetime

import gradio as gr
from groq import Groq

from brain_of_the_doctor import encode_image, analyze_image_with_query
from voice_of_the_patient import transcribe_with_groq
from voice_of_the_doctor import text_to_speech_with_gtts

# =============================================================================
# CONSTANTS
# =============================================================================

LANGUAGE_MAP = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Arabic": "ar",
    "Chinese": "zh-CN",
    "Japanese": "ja",
    "Portuguese": "pt",
    "Russian": "ru",
    "Korean": "ko",
    "Italian": "it",
}

EMERGENCY_KEYWORDS = [
    "emergency", "911", "immediately", "chest pain", "stroke",
    "heart attack", "call an ambulance", "seek immediate",
    "life-threatening", "anaphylaxis", "severe bleeding",
    "unconscious", "not breathing", "seizure",
]

URGENCY_HIGH_KEYWORDS = [
    "emergency", "urgent", "immediately", "critical", "severe",
    "dangerous", "life-threatening", "serious", "alarming",
    "call 911", "hospital", "ER", "ambulance",
]

URGENCY_MEDIUM_KEYWORDS = [
    "monitor", "watch", "follow up", "see a doctor", "consult",
    "observe", "schedule", "appointment", "specialist", "check-up",
    "moderate", "attention",
]

BASE_SYSTEM_PROMPT = """You have to act as a professional doctor, i know you are not but this is for learning purpose. \
What's in this image?. Do you find anything wrong with it medically? \
If you make a differential, suggest some remedies for them. Donot add any numbers or special characters in \
your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person.\
Donot say 'In the image I see' but say 'With what I see, I think you have ....'\
Dont respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, \
Keep your answer concise (max 2 sentences). No preamble, start your answer right away please"""

TEXT_ONLY_SYSTEM_PROMPT = """You have to act as a professional doctor, i know you are not but this is for learning purpose. \
A patient is describing their symptoms to you. Provide a professional medical assessment. \
Suggest possible conditions and remedies. Donot add any numbers or special characters in \
your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person. \
Dont respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, \
Keep your answer concise (max 2 sentences). No preamble, start your answer right away please"""

# =============================================================================
# CUSTOM CSS — Dark Medical Theme
# =============================================================================

CUSTOM_CSS = """
/* ===== IMPORTS ===== */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ===== ROOT VARIABLES ===== */
:root {
    --bg-primary: #060b18;
    --bg-secondary: #0a1628;
    --bg-card: rgba(13, 25, 50, 0.7);
    --bg-card-hover: rgba(16, 32, 65, 0.8);
    --border-color: rgba(0, 212, 255, 0.12);
    --border-glow: rgba(0, 212, 255, 0.3);
    --accent-cyan: #00d4ff;
    --accent-teal: #00b4d8;
    --accent-blue: #4361ee;
    --accent-green: #00f5a0;
    --accent-red: #ff3b5c;
    --accent-orange: #ff8c42;
    --accent-yellow: #ffd60a;
    --text-primary: #e8edf5;
    --text-secondary: #8b95a8;
    --text-muted: #5a6478;
    --glass-bg: rgba(10, 20, 45, 0.65);
    --glass-border: rgba(0, 212, 255, 0.08);
    --shadow-glow: 0 0 30px rgba(0, 212, 255, 0.08);
    --shadow-card: 0 8px 32px rgba(0, 0, 0, 0.3);
    --radius-sm: 8px;
    --radius-md: 14px;
    --radius-lg: 20px;
    --radius-xl: 28px;
}

/* ===== GLOBAL RESET ===== */
body, html {
    background: var(--bg-primary) !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Override Gradio 5.x theme CSS variables at the root */
:root {
    --background-fill-primary: #060b18 !important;
    --background-fill-secondary: #0a1628 !important;
    --block-background-fill: rgba(13, 25, 50, 0.7) !important;
    --body-background-fill: #060b18 !important;
    --color-background-primary: #060b18 !important;
    --color-background-secondary: #0a1628 !important;
    --panel-background-fill: rgba(13, 25, 50, 0.7) !important;
    --input-background-fill: rgba(10, 20, 45, 0.8) !important;
    --block-border-color: rgba(0, 212, 255, 0.12) !important;
    --border-color-primary: rgba(0, 212, 255, 0.12) !important;
    --body-text-color: #e8edf5 !important;
    --block-label-text-color: #8b95a8 !important;
    --block-title-text-color: #e8edf5 !important;
    --input-text-color: #e8edf5 !important;
    --neutral-50: #060b18 !important;
    --neutral-100: #0a1628 !important;
    --neutral-200: #0d2137 !important;
}

.gradio-container {
    background: var(--bg-primary) !important;
    max-width: 1400px !important;
    margin: 0 auto !important;
}

/* ===== SCROLLBAR ===== */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent-cyan); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-teal); }

/* ===== HEADER ===== */
.app-header {
    background: linear-gradient(135deg, rgba(10, 22, 50, 0.95), rgba(6, 11, 24, 0.98));
    border: 1px solid var(--border-color);
    border-radius: var(--radius-lg);
    padding: 20px 32px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    backdrop-filter: blur(20px);
    box-shadow: var(--shadow-glow), var(--shadow-card);
    position: relative;
    overflow: hidden;
}

.app-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
    opacity: 0.6;
}

.header-left {
    display: flex;
    align-items: center;
    gap: 16px;
}

.header-logo {
    font-size: 36px;
    filter: drop-shadow(0 0 12px rgba(0, 212, 255, 0.5));
    animation: pulse-glow 3s ease-in-out infinite;
}

@keyframes pulse-glow {
    0%, 100% { filter: drop-shadow(0 0 8px rgba(0, 212, 255, 0.4)); }
    50% { filter: drop-shadow(0 0 20px rgba(0, 212, 255, 0.8)); }
}

.header-title {
    font-size: 28px;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff, var(--accent-cyan));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
}

.header-subtitle {
    font-size: 12px;
    color: var(--text-secondary);
    font-weight: 400;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 2px;
}

.session-status {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 18px;
    background: rgba(0, 245, 160, 0.08);
    border: 1px solid rgba(0, 245, 160, 0.2);
    border-radius: 50px;
    font-size: 13px;
    color: var(--accent-green);
    font-weight: 500;
}

.status-dot {
    width: 8px;
    height: 8px;
    background: var(--accent-green);
    border-radius: 50%;
    animation: blink 2s ease-in-out infinite;
    box-shadow: 0 0 8px var(--accent-green);
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

/* ===== EMERGENCY BANNER ===== */
.emergency-banner {
    background: linear-gradient(135deg, rgba(255, 59, 92, 0.15), rgba(255, 59, 92, 0.08));
    border: 1px solid rgba(255, 59, 92, 0.4);
    border-radius: var(--radius-md);
    padding: 16px 24px;
    margin-bottom: 16px;
    text-align: center;
    font-weight: 700;
    font-size: 16px;
    color: var(--accent-red);
    animation: emergency-flash 1.5s ease-in-out infinite;
    box-shadow: 0 0 30px rgba(255, 59, 92, 0.15);
}

@keyframes emergency-flash {
    0%, 100% { 
        background: linear-gradient(135deg, rgba(255, 59, 92, 0.15), rgba(255, 59, 92, 0.08));
        border-color: rgba(255, 59, 92, 0.4);
    }
    50% { 
        background: linear-gradient(135deg, rgba(255, 59, 92, 0.3), rgba(255, 59, 92, 0.15));
        border-color: rgba(255, 59, 92, 0.7);
    }
}

/* ===== GLASS PANELS ===== */
.glass-panel {
    background: var(--glass-bg) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--radius-lg) !important;
    backdrop-filter: blur(16px) !important;
    box-shadow: var(--shadow-card) !important;
    padding: 24px !important;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}

.glass-panel:hover {
    border-color: var(--border-glow) !important;
    box-shadow: var(--shadow-glow), var(--shadow-card) !important;
}

.glass-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-color), transparent);
}

.panel-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
    letter-spacing: -0.3px;
}

.panel-title .icon {
    font-size: 20px;
}

/* ===== FORM CONTROLS ===== */
.gradio-container input[type="text"],
.gradio-container textarea,
.gradio-container .wrap {
    background: rgba(10, 20, 45, 0.8) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.3s ease !important;
}

.gradio-container input[type="text"]:focus,
.gradio-container textarea:focus {
    border-color: var(--accent-cyan) !important;
    box-shadow: 0 0 15px rgba(0, 212, 255, 0.1) !important;
    outline: none !important;
}

.gradio-container label, .gradio-container .label-wrap {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}

/* ===== DROPDOWN ===== */
.gradio-container .wrap.svelte-1s0hp2k,
.gradio-container select,
.gradio-container .secondary-wrap {
    background: rgba(10, 20, 45, 0.8) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-sm) !important;
}

/* ===== BUTTONS ===== */
.gradio-container button.primary {
    background: linear-gradient(135deg, var(--accent-cyan), var(--accent-blue)) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 12px 28px !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(0, 212, 255, 0.25) !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
}

.gradio-container button.primary:hover {
    box-shadow: 0 6px 25px rgba(0, 212, 255, 0.4) !important;
    transform: translateY(-1px) !important;
}

.gradio-container button.secondary {
    background: rgba(0, 212, 255, 0.08) !important;
    color: var(--accent-cyan) !important;
    border: 1px solid rgba(0, 212, 255, 0.2) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 10px 22px !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
}

.gradio-container button.secondary:hover {
    background: rgba(0, 212, 255, 0.15) !important;
    border-color: rgba(0, 212, 255, 0.4) !important;
}

/* ===== AUDIO COMPONENT ===== */
.gradio-container audio {
    width: 100% !important;
    border-radius: var(--radius-sm) !important;
    background: rgba(10, 20, 45, 0.6) !important;
}

/* ===== IMAGE UPLOAD ===== */
.gradio-container .image-container,
.gradio-container .upload-container {
    background: rgba(10, 20, 45, 0.5) !important;
    border: 1px dashed var(--border-color) !important;
    border-radius: var(--radius-md) !important;
    transition: all 0.3s ease !important;
}

.gradio-container .image-container:hover,
.gradio-container .upload-container:hover {
    border-color: var(--accent-cyan) !important;
}

/* ===== WAVEFORM VISUALIZER ===== */
.waveform-container {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 4px;
    height: 50px;
    padding: 10px 0;
}

.waveform-bar {
    width: 4px;
    background: linear-gradient(180deg, var(--accent-cyan), var(--accent-blue));
    border-radius: 4px;
    animation: waveform 1.2s ease-in-out infinite;
}

.waveform-bar:nth-child(1) { height: 20px; animation-delay: 0s; }
.waveform-bar:nth-child(2) { height: 35px; animation-delay: 0.1s; }
.waveform-bar:nth-child(3) { height: 25px; animation-delay: 0.2s; }
.waveform-bar:nth-child(4) { height: 40px; animation-delay: 0.3s; }
.waveform-bar:nth-child(5) { height: 30px; animation-delay: 0.4s; }
.waveform-bar:nth-child(6) { height: 45px; animation-delay: 0.15s; }
.waveform-bar:nth-child(7) { height: 22px; animation-delay: 0.25s; }
.waveform-bar:nth-child(8) { height: 38px; animation-delay: 0.35s; }
.waveform-bar:nth-child(9) { height: 28px; animation-delay: 0.05s; }
.waveform-bar:nth-child(10) { height: 35px; animation-delay: 0.45s; }

@keyframes waveform {
    0%, 100% { transform: scaleY(0.4); opacity: 0.5; }
    50% { transform: scaleY(1); opacity: 1; }
}

.waveform-idle .waveform-bar {
    animation: none !important;
    opacity: 0.2;
    transform: scaleY(0.3);
}

/* ===== LOADING SPINNER ===== */
.loading-indicator {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    padding: 20px;
    color: var(--accent-cyan);
    font-weight: 500;
    font-size: 14px;
}

.medical-spinner {
    width: 28px;
    height: 28px;
    border: 3px solid var(--border-color);
    border-top: 3px solid var(--accent-cyan);
    border-radius: 50%;
    animation: spin 1s linear infinite;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

/* ===== SYMPTOM CARD ===== */
.symptom-card {
    background: linear-gradient(135deg, rgba(10, 22, 50, 0.9), rgba(6, 15, 35, 0.95));
    border: 1px solid var(--border-color);
    border-radius: var(--radius-md);
    padding: 20px;
    margin-top: 8px;
    position: relative;
}

.symptom-card::before {
    content: '';
    position: absolute;
    left: 0; top: 12px; bottom: 12px;
    width: 3px;
    border-radius: 3px;
}

.urgency-low::before { background: var(--accent-green); box-shadow: 0 0 10px var(--accent-green); }
.urgency-medium::before { background: var(--accent-yellow); box-shadow: 0 0 10px var(--accent-yellow); }
.urgency-high::before { background: var(--accent-red); box-shadow: 0 0 10px var(--accent-red); }

.symptom-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
}

.symptom-row:last-child { border-bottom: none; }

.symptom-label {
    font-size: 12px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}

.symptom-value {
    font-size: 14px;
    color: var(--text-primary);
    font-weight: 500;
    text-align: right;
    max-width: 65%;
}

/* ===== CHAT HISTORY ===== */
.chat-history {
    max-height: 400px;
    overflow-y: auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
}

.chat-msg {
    max-width: 85%;
    padding: 14px 18px;
    border-radius: var(--radius-md);
    font-size: 14px;
    line-height: 1.6;
    position: relative;
    animation: msg-appear 0.4s ease-out;
}

@keyframes msg-appear {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.chat-msg.patient {
    align-self: flex-start;
    background: linear-gradient(135deg, rgba(0, 180, 216, 0.12), rgba(0, 180, 216, 0.06));
    border: 1px solid rgba(0, 180, 216, 0.2);
    color: var(--text-primary);
    border-bottom-left-radius: 4px;
}

.chat-msg.doctor {
    align-self: flex-end;
    background: linear-gradient(135deg, rgba(67, 97, 238, 0.12), rgba(67, 97, 238, 0.06));
    border: 1px solid rgba(67, 97, 238, 0.2);
    color: var(--text-primary);
    border-bottom-right-radius: 4px;
}

.chat-timestamp {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 6px;
    font-weight: 400;
}

.chat-role {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 4px;
}

.chat-msg.patient .chat-role { color: var(--accent-teal); }
.chat-msg.doctor .chat-role { color: var(--accent-blue); }

/* ===== DISCLAIMER FOOTER ===== */
.disclaimer-footer {
    text-align: center;
    padding: 18px 24px;
    margin-top: 20px;
    background: rgba(10, 20, 45, 0.5);
    border: 1px solid rgba(255, 140, 66, 0.15);
    border-radius: var(--radius-md);
    color: var(--text-muted);
    font-size: 13px;
    line-height: 1.5;
}

.disclaimer-footer .icon {
    color: var(--accent-orange);
    margin-right: 6px;
}

/* ===== RESPONSIVE ===== */
@media (max-width: 768px) {
    .app-header {
        flex-direction: column;
        gap: 12px;
        text-align: center;
        padding: 16px;
    }
    .header-title { font-size: 22px; }
    .chat-msg { max-width: 95%; }
}

/* ===== FILE OUTPUT ===== */
.gradio-container .file-preview {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-sm) !important;
}

/* ===== ACCORDION ===== */
.gradio-container .accordion {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-md) !important;
}

/* ===== TEXTBOX OUTPUT ===== */
.gradio-container .output-textbox textarea {
    background: rgba(10, 20, 45, 0.6) !important;
    color: var(--text-primary) !important;
}

/* ===== HIDE DEFAULT FOOTER ===== */
footer { display: none !important; }

/* ===== BLOCK LABEL ===== */
.gradio-container .block-label {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-secondary) !important;
}

/* ===== DARK OVERRIDES FOR GRADIO COMPONENTS ===== */
.gradio-container .svelte-1ed2p3z,
.gradio-container .block,
.gradio-container .form {
    background: transparent !important;
    border-color: var(--border-color) !important;
}

.gradio-container .tab-nav button {
    background: var(--bg-card) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: var(--radius-sm) var(--radius-sm) 0 0 !important;
}

.gradio-container .tab-nav button.selected {
    background: rgba(0, 212, 255, 0.1) !important;
    color: var(--accent-cyan) !important;
    border-bottom-color: var(--accent-cyan) !important;
}

/* ===== AGGRESSIVE DARK MODE OVERRIDES ===== */
/* Group containers */
.gradio-container .group,
.gradio-container .panel,
.gradio-container .contain,
.gradio-container .gap,
.gradio-container div[class*="group"],
.gradio-container div[class*="panel"],
.gradio-container div[class*="block"] {
    background: transparent !important;
}

/* All text inputs and textareas */
.gradio-container textarea,
.gradio-container input,
.gradio-container .wrap,
.gradio-container .input-text,
.gradio-container .scroll-hide {
    background: rgba(10, 20, 45, 0.8) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-color) !important;
    caret-color: var(--accent-cyan) !important;
}

/* Dropdown and select internals */
.gradio-container ul[role="listbox"],
.gradio-container .dropdown-menu,
.gradio-container div[data-testid="dropdown"],
.gradio-container .options {
    background: var(--bg-secondary) !important;
    border-color: var(--border-color) !important;
    color: var(--text-primary) !important;
}

.gradio-container ul[role="listbox"] li,
.gradio-container .options li {
    color: var(--text-primary) !important;
}

.gradio-container ul[role="listbox"] li:hover,
.gradio-container .options li:hover {
    background: rgba(0, 212, 255, 0.12) !important;
}

/* HTML component backgrounds */
.gradio-container .prose,
.gradio-container .html-container,
.gradio-container .markdown-container,
.gradio-container .prose > *,
.gradio-container .html-container > * {
    background: transparent !important;
    background-color: transparent !important;
    color: var(--text-primary) !important;
}

/* File component */
.gradio-container .file-component,
.gradio-container .file-preview,
.gradio-container div[data-testid="file"] {
    background: var(--bg-card) !important;
    border-color: var(--border-color) !important;
    color: var(--text-primary) !important;
}

/* Audio component internals */
.gradio-container .audio-container,
.gradio-container div[data-testid="audio"],
.gradio-container .waveform-wrapper {
    background: rgba(10, 20, 45, 0.5) !important;
    border-color: var(--border-color) !important;
}

/* Image component */
.gradio-container .image-frame,
.gradio-container div[data-testid="image"] {
    background: rgba(10, 20, 45, 0.5) !important;
    border-color: var(--border-color) !important;
}

/* Icon buttons inside components */
.gradio-container .icon-button,
.gradio-container button.icon {
    color: var(--text-secondary) !important;
}

.gradio-container .icon-button:hover,
.gradio-container button.icon:hover {
    color: var(--accent-cyan) !important;
}

/* Remove any white/light backgrounds on group wrappers */
.gradio-container .gr-group,
.gradio-container .gr-panel,
.gradio-container .gr-box,
.gradio-container .gr-form,
.gradio-container .gr-input,
.gradio-container .gr-padded {
    background: transparent !important;
}

/* Specific Gradio 5.x wrapper divs */
.gradio-container > div,
.gradio-container > div > div {
    background: transparent !important;
}

/* The inner content wrapper */
.gradio-container .main,
.gradio-container .app {
    background: var(--bg-primary) !important;
}

/* Handle the HTML display areas that show session history */
.gradio-container .prose *,
.gradio-container .html-container * {
    color: inherit !important;
}

/* Ensure all component borders are dark */
.gradio-container [class*="svelte-"] {
    border-color: var(--border-color) !important;
}

/* Placeholder text */
.gradio-container ::placeholder {
    color: var(--text-muted) !important;
    opacity: 0.7 !important;
}

/* Loading states */
.gradio-container .generating,
.gradio-container .loading {
    background: rgba(0, 212, 255, 0.05) !important;
    border-color: var(--accent-cyan) !important;
}

/* Progress bar */
.gradio-container .progress-bar {
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-blue)) !important;
}

.gradio-container .eta-bar {
    background: rgba(0, 212, 255, 0.1) !important;
}
"""

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_timestamp():
    """Return current time formatted nicely."""
    return datetime.now().strftime("%I:%M %p")

def get_full_timestamp():
    """Return full date-time for export."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def detect_emergency(text):
    """Check if the doctor's response contains emergency keywords."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in EMERGENCY_KEYWORDS)


def determine_urgency(text):
    """Determine urgency level from doctor's response."""
    text_lower = text.lower()
    if any(kw in text_lower for kw in URGENCY_HIGH_KEYWORDS):
        return "high", "🔴 High"
    if any(kw in text_lower for kw in URGENCY_MEDIUM_KEYWORDS):
        return "medium", "🟡 Medium"
    return "low", "🟢 Low"


def extract_symptom_summary(doctor_response):
    """Extract a structured symptom summary from the doctor's response."""
    urgency_class, urgency_label = determine_urgency(doctor_response)

    # Extract possible condition — take the first sentence as a heuristic
    sentences = re.split(r'[.!?]', doctor_response)
    condition = sentences[0].strip() if sentences else "Assessment provided"
    if len(condition) > 120:
        condition = condition[:117] + "..."

    # Extract recommended action
    action = "Follow up with a healthcare professional"
    action_patterns = [
        r"(?:I recommend|I suggest|you should|I advise|please|consider|try|make sure)(.*?)(?:\.|$)",
        r"(?:recommend|suggest|advise)(.*?)(?:\.|$)",
    ]
    for pattern in action_patterns:
        match = re.search(pattern, doctor_response, re.IGNORECASE)
        if match:
            extracted = match.group(1).strip()
            if len(extracted) > 10:
                action = extracted[:150]
                break

    return {
        "condition": condition,
        "action": action,
        "urgency_class": urgency_class,
        "urgency_label": urgency_label,
    }


def format_symptom_card(summary):
    """Format the symptom summary as an HTML card."""
    return f"""
    <div class="symptom-card urgency-{summary['urgency_class']}">
        <div class="symptom-row">
            <span class="symptom-label">Assessment</span>
            <span class="symptom-value">{summary['condition']}</span>
        </div>
        <div class="symptom-row">
            <span class="symptom-label">Recommended Action</span>
            <span class="symptom-value">{summary['action']}</span>
        </div>
        <div class="symptom-row">
            <span class="symptom-label">Urgency Level</span>
            <span class="symptom-value">{summary['urgency_label']}</span>
        </div>
    </div>
    """


def format_chat_history(history):
    """Render the session history as styled HTML chat bubbles."""
    if not history:
        return """
        <div style="text-align:center; padding:40px; color: var(--text-muted);">
            <div style="font-size:36px; margin-bottom:12px; opacity:0.4;">💬</div>
            <div style="font-size:14px;">No messages yet. Start your consultation above.</div>
        </div>
        """
    html = '<div class="chat-history">'
    for msg in history:
        role_class = "patient" if msg["role"] == "patient" else "doctor"
        role_label = "🧑 Patient" if msg["role"] == "patient" else "🩺 Doctor"
        html += f"""
        <div class="chat-msg {role_class}">
            <div class="chat-role">{role_label}</div>
            <div>{msg['message']}</div>
            <div class="chat-timestamp">{msg['timestamp']}</div>
        </div>
        """
    html += '</div>'
    return html


def format_waveform(active=False):
    """Render the animated waveform visualizer."""
    state_class = "" if active else "waveform-idle"
    bars = "".join('<div class="waveform-bar"></div>' for _ in range(10))
    return f"""
    <div style="text-align:center;">
        <div class="waveform-container {state_class}">
            {bars}
        </div>
        <div style="font-size:12px; color: var(--text-muted); margin-top:4px;">
            {"🔊 Doctor is speaking..." if active else "🔇 Awaiting response"}
        </div>
    </div>
    """


def text_only_query(query, model="meta-llama/llama-4-scout-17b-16e-instruct"):
    """Handle text-only queries without an image using Groq chat."""
    client = Groq()
    messages = [
        {"role": "system", "content": TEXT_ONLY_SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model,
    )
    return chat_completion.choices[0].message.content


def generate_export_report(history, summaries):
    """Generate a .txt consultation report and return the file path."""
    report_lines = [
        "=" * 60,
        "        AI DOCTOR — CONSULTATION REPORT",
        "=" * 60,
        f"  Generated: {get_full_timestamp()}",
        "=" * 60,
        "",
        "DISCLAIMER: This report was generated by an AI assistant",
        "and is NOT a substitute for professional medical advice.",
        "Always consult a licensed physician for medical decisions.",
        "",
        "-" * 60,
        "SESSION TRANSCRIPT",
        "-" * 60,
        "",
    ]

    for msg in history:
        role = "PATIENT" if msg["role"] == "patient" else "DOCTOR"
        report_lines.append(f"[{msg['timestamp']}] {role}:")
        report_lines.append(f"  {msg['message']}")
        report_lines.append("")

    if summaries:
        report_lines.append("-" * 60)
        report_lines.append("SYMPTOM SUMMARIES")
        report_lines.append("-" * 60)
        report_lines.append("")
        for i, s in enumerate(summaries, 1):
            report_lines.append(f"  Assessment #{i}:")
            report_lines.append(f"    Condition : {s['condition']}")
            report_lines.append(f"    Action    : {s['action']}")
            report_lines.append(f"    Urgency   : {s['urgency_label']}")
            report_lines.append("")

    report_lines.extend([
        "-" * 60,
        "END OF REPORT",
        "-" * 60,
    ])

    report_text = "\n".join(report_lines)

    # Save to a temp file
    tmp_file = tempfile.NamedTemporaryFile(
        mode='w', suffix='.txt', prefix='AI_Doctor_Report_',
        delete=False, encoding='utf-8'
    )
    tmp_file.write(report_text)
    tmp_file.close()
    return tmp_file.name


# =============================================================================
# MAIN PROCESSING FUNCTION
# =============================================================================

def process_consultation(audio_filepath, text_input, image_filepath, language, history, summaries):
    """
    Core consultation pipeline:
    1. Get patient input (audio transcription or text)
    2. Query the AI doctor (with or without image)
    3. Generate TTS response
    4. Update session history
    5. Extract symptom summary
    6. Detect emergencies
    """
    history = history or []
    summaries = summaries or []

    # ---- Step 1: Get Patient Input ----
    patient_text = ""
    if audio_filepath:
        try:
            patient_text = transcribe_with_groq(
                GROQ_API_KEY=os.environ.get("GROQ_API_KEY"),
                audio_filepath=audio_filepath,
                stt_model="whisper-large-v3"
            )
        except Exception as e:
            patient_text = f"[Transcription error: {str(e)}]"

    if not patient_text and text_input:
        patient_text = text_input.strip()

    if not patient_text:
        # No input provided
        return (
            "",                                     # patient text display
            "Please provide your symptoms via voice or text.",  # doctor response
            None,                                   # audio
            format_chat_history(history),           # chat history HTML
            "",                                     # symptom card
            gr.update(visible=False),               # emergency banner
            format_waveform(False),                 # waveform
            history,                                # state: history
            summaries,                              # state: summaries
        )

    # ---- Step 2: Build prompt with language instruction ----
    lang_code = LANGUAGE_MAP.get(language, "en")
    lang_instruction = ""
    if language and language != "English":
        lang_instruction = f" Please respond in {language}."

    # ---- Step 3: Get Doctor's Response ----
    try:
        if image_filepath:
            full_query = BASE_SYSTEM_PROMPT + lang_instruction + "\n\nPatient says: " + patient_text
            doctor_response = analyze_image_with_query(
                query=full_query,
                encoded_image=encode_image(image_filepath),
                model="meta-llama/llama-4-scout-17b-16e-instruct"
            )
        else:
            full_query = patient_text + lang_instruction
            doctor_response = text_only_query(full_query)
    except Exception as e:
        doctor_response = f"I apologize, I encountered an issue processing your request. Please try again. (Error: {str(e)})"

    # ---- Step 4: Generate TTS ----
    audio_output = None
    try:
        output_path = os.path.join(tempfile.gettempdir(), "ai_doctor_response.mp3")
        text_to_speech_with_gtts(input_text=doctor_response, output_filepath=output_path)
        audio_output = output_path
    except Exception as e:
        print(f"TTS Error: {e}")

    # ---- Step 5: Update History ----
    timestamp = get_timestamp()
    history.append({"role": "patient", "message": patient_text, "timestamp": timestamp})
    history.append({"role": "doctor", "message": doctor_response, "timestamp": timestamp})

    # ---- Step 6: Symptom Summary ----
    summary = extract_symptom_summary(doctor_response)
    summaries.append(summary)
    symptom_html = format_symptom_card(summary)

    # ---- Step 7: Emergency Detection ----
    is_emergency = detect_emergency(doctor_response)

    # ---- Step 8: Return all UI updates ----
    return (
        patient_text,                               # patient text display
        doctor_response,                            # doctor response
        audio_output,                               # audio player
        format_chat_history(history),               # chat history HTML
        symptom_html,                               # symptom card
        gr.update(visible=is_emergency),            # emergency banner
        format_waveform(True),                      # waveform (active)
        history,                                    # state: history
        summaries,                                  # state: summaries
    )


def clear_session():
    """Reset the entire session."""
    return (
        None,                           # audio input
        "",                             # text input
        None,                           # image input
        "",                             # patient text
        "",                             # doctor response
        None,                           # audio output
        format_chat_history([]),        # chat history
        "",                             # symptom card
        gr.update(visible=False),       # emergency banner
        format_waveform(False),         # waveform
        [],                             # state: history
        [],                             # state: summaries
        None,                           # export file
    )


def export_report(history, summaries):
    """Generate and return the consultation report file."""
    if not history:
        return None
    filepath = generate_export_report(history, summaries)
    return filepath


# =============================================================================
# BUILD THE GRADIO UI
# =============================================================================

with gr.Blocks(
    css=CUSTOM_CSS,
    title="AI Doctor — Intelligent Medical Assistant",
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.cyan,
        secondary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ),
) as app:

    # ---- State ----
    session_history = gr.State([])
    session_summaries = gr.State([])

    # ---- Header ----
    gr.HTML("""
        <div class="app-header">
            <div class="header-left">
                <div class="header-logo">🩺</div>
                <div>
                    <div class="header-title">AI Doctor</div>
                    <div class="header-subtitle">Intelligent Medical Assistant</div>
                </div>
            </div>
            <div class="session-status">
                <div class="status-dot"></div>
                Session Active
            </div>
        </div>
    """)

    # ---- Emergency Banner (hidden by default) ----
    emergency_banner = gr.HTML(
        """<div class="emergency-banner">
            ⚠️ SEEK IMMEDIATE MEDICAL ATTENTION — The AI has detected potentially critical symptoms. Please contact emergency services or visit the nearest hospital immediately.
        </div>""",
        visible=False,
    )

    # ---- Main Two-Column Layout ----
    with gr.Row(equal_height=False):

        # ======= LEFT: Patient Panel =======
        with gr.Column(scale=1):
            gr.HTML("""
                <div class="panel-title">
                    <span class="icon">🧑‍⚕️</span> Patient Input
                </div>
            """)

            with gr.Group(elem_classes="glass-panel"):
                # Voice Input
                audio_input = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label="🎙️ Voice Input — Describe your symptoms",
                )

                # Text Input
                text_input = gr.Textbox(
                    label="⌨️ Or type your symptoms here",
                    placeholder="e.g., I have a persistent headache and slight fever for 3 days...",
                    lines=3,
                )

                # Image Upload
                image_input = gr.Image(
                    type="filepath",
                    label="📷 Upload Medical Image (optional)",
                    height=180,
                )

                # Language Selector
                language_input = gr.Dropdown(
                    choices=list(LANGUAGE_MAP.keys()),
                    value="English",
                    label="🌐 Response Language",
                )

                # Submit Button
                submit_btn = gr.Button(
                    "🔬 Analyze Symptoms",
                    variant="primary",
                    size="lg",
                )

        # ======= RIGHT: Doctor Panel =======
        with gr.Column(scale=1):
            gr.HTML("""
                <div class="panel-title">
                    <span class="icon">🤖</span> Doctor's Assessment
                </div>
            """)

            with gr.Group(elem_classes="glass-panel"):
                # Transcription display
                patient_display = gr.Textbox(
                    label="📝 Patient's Words",
                    interactive=False,
                    lines=2,
                )

                # Doctor response
                doctor_display = gr.Textbox(
                    label="🩺 Doctor's Response",
                    interactive=False,
                    lines=4,
                )

                # Waveform Visualizer
                waveform_display = gr.HTML(
                    value=format_waveform(False),
                    label="Audio Visualizer",
                )

                # Audio output
                audio_output = gr.Audio(
                    label="🔊 Doctor's Voice",
                    type="filepath",
                    interactive=False,
                )

            # Symptom Summary Card
            gr.HTML("""
                <div class="panel-title" style="margin-top: 16px;">
                    <span class="icon">📋</span> Symptom Summary
                </div>
            """)
            symptom_card = gr.HTML(value="", elem_classes="glass-panel")

    # ---- Session History ----
    gr.HTML("""
        <div class="panel-title" style="margin-top: 24px;">
            <span class="icon">💬</span> Session History
        </div>
    """)
    with gr.Group(elem_classes="glass-panel"):
        chat_display = gr.HTML(value=format_chat_history([]))

    # ---- Action Buttons ----
    with gr.Row():
        export_btn = gr.Button("📄 Export Report", variant="secondary", size="sm")
        clear_btn = gr.Button("🗑️ Clear Session", variant="secondary", size="sm")

    export_file = gr.File(label="📥 Download Report", visible=True, interactive=False)

    # ---- Disclaimer Footer ----
    gr.HTML("""
        <div class="disclaimer-footer">
            <span class="icon">⚕️</span>
            <strong>Medical Disclaimer:</strong> This is an AI assistant built for educational purposes and is <u>not</u> a licensed physician.
            The information provided should not be considered as professional medical advice, diagnosis, or treatment.
            Always seek the advice of a qualified healthcare provider with any questions regarding a medical condition.
        </div>
    """)

    # ================================================================
    # EVENT HANDLERS
    # ================================================================

    # Main submit
    submit_btn.click(
        fn=process_consultation,
        inputs=[
            audio_input,
            text_input,
            image_input,
            language_input,
            session_history,
            session_summaries,
        ],
        outputs=[
            patient_display,
            doctor_display,
            audio_output,
            chat_display,
            symptom_card,
            emergency_banner,
            waveform_display,
            session_history,
            session_summaries,
        ],
    )

    # Clear session
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[
            audio_input,
            text_input,
            image_input,
            patient_display,
            doctor_display,
            audio_output,
            chat_display,
            symptom_card,
            emergency_banner,
            waveform_display,
            session_history,
            session_summaries,
            export_file,
        ],
    )

    # Export report
    export_btn.click(
        fn=export_report,
        inputs=[session_history, session_summaries],
        outputs=[export_file],
    )


# =============================================================================
# LAUNCH
# =============================================================================
if __name__ == "__main__":
    app.launch(debug=True)