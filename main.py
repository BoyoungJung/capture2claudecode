"""
Capture2ClaudeCode - 클라우드 배포용 통합 서버
iPhone 캡처 이미지 → LLM 분석 → 개발용 프롬프트 생성
백엔드 + 프론트엔드 + 비밀번호 보호를 하나의 서버로 통합
"""

import base64
import hashlib
import io
import json
import os
import secrets
from datetime import datetime
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import Cookie, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from PIL import Image

load_dotenv()

app = FastAPI(title="Capture2ClaudeCode")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 설정
APP_PASSWORD = os.getenv("APP_PASSWORD", "change-me-now")
SECRET_KEY = os.getenv("SECRET_KEY", secrets.token_hex(32))
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))

# 인메모리 저장소
cache: Dict[str, dict] = {}
latest_result: Optional[dict] = None
valid_tokens: set = set()


# ─── 인증 ───

def check_auth(token: Optional[str]) -> bool:
    return token is not None and token in valid_tokens


@app.post("/api/login")
async def login(request: Request):
    body = await request.json()
    password = body.get("password", "")
    if password == APP_PASSWORD:
        token = secrets.token_hex(32)
        valid_tokens.add(token)
        response = JSONResponse(content={"ok": True})
        response.set_cookie("token", token, httponly=True, samesite="strict", max_age=86400 * 30)
        return response
    raise HTTPException(status_code=401, detail="비밀번호가 틀렸습니다.")


# ─── API ───

@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...), token: Optional[str] = Cookie(None)):
    global latest_result

    if not check_auth(token):
        raise HTTPException(status_code=401, detail="로그인이 필요합니다.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드 가능합니다.")

    image_bytes = await file.read()

    if len(image_bytes) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"파일 크기가 {MAX_IMAGE_SIZE_MB}MB를 초과합니다.")

    img_hash = get_image_hash(image_bytes)
    if img_hash in cache:
        latest_result = cache[img_hash]
        return JSONResponse(content=latest_result)

    result = await call_llm(image_bytes)
    result["image_hash"] = img_hash
    result["timestamp"] = datetime.now().isoformat()

    cache[img_hash] = result
    latest_result = result
    return JSONResponse(content=result)


@app.get("/api/latest")
async def get_latest(token: Optional[str] = Cookie(None)):
    if not check_auth(token):
        raise HTTPException(status_code=401, detail="로그인이 필요합니다.")
    if latest_result is None:
        return JSONResponse(content={"message": "아직 분석된 결과가 없습니다."}, status_code=404)
    return JSONResponse(content=latest_result)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


# ─── iOS 단축어 전용 (헤더 인증) ───

@app.post("/api/shortcut/upload")
async def shortcut_upload(request: Request, file: UploadFile = File(...)):
    """iOS 단축어용 - Authorization 헤더로 인증"""
    global latest_result

    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {APP_PASSWORD}":
        raise HTTPException(status_code=401, detail="인증 실패")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드 가능합니다.")

    image_bytes = await file.read()
    img_hash = get_image_hash(image_bytes)

    if img_hash in cache:
        latest_result = cache[img_hash]
        return JSONResponse(content=latest_result)

    result = await call_llm(image_bytes)
    result["image_hash"] = img_hash
    result["timestamp"] = datetime.now().isoformat()

    cache[img_hash] = result
    latest_result = result
    return JSONResponse(content=result)


# ─── LLM ───

def resize_image(image_bytes: bytes, max_size: int = 1024) -> bytes:
    img = Image.open(io.BytesIO(image_bytes))
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def get_image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()[:16]


async def call_llm(image_bytes: bytes) -> dict:
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        return _dummy_llm_response()

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    resized = resize_image(image_bytes)
    image_part = {
        "mime_type": "image/jpeg",
        "data": base64.b64encode(resized).decode(),
    }

    prompt = """당신은 소프트웨어 개발 전문가이자 AI/LLM 연구자입니다.
아래 이미지는 LLM/AI 관련 캡처 화면입니다. 이미지를 분석하고 다음 JSON 형식으로 응답하세요.
반드시 JSON만 출력하세요. 마크다운 코드블록 없이 순수 JSON만 출력하세요.

{
  "summary": "이미지 속 LLM/AI 관련 내용의 핵심 요약 (한국어, 2~3문장)",
  "prompts": {
    "reproduce": "이 이미지의 내용을 재현하거나 실험하는 코드를 작성하기 위한 상세한 지시 프롬프트 (한국어)",
    "extend": "이 내용을 HRD/교육/조직 분석 등 도메인에 응용하는 확장 실험 프롬프트 (한국어)",
    "refactor": "이 내용의 코드를 구조화/리팩터링/성능 개선하기 위한 프롬프트 (한국어)"
  }
}"""

    response = model.generate_content([prompt, image_part])
    text = response.text.strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "summary": text[:500],
            "prompts": {
                "reproduce": "LLM 응답을 JSON으로 파싱하지 못했습니다.",
                "extend": text,
                "refactor": "JSON 파싱 실패",
            },
        }


def _dummy_llm_response() -> dict:
    return {
        "summary": "[테스트] GEMINI_API_KEY가 설정되지 않았습니다. 환경변수에 API 키를 넣어주세요.",
        "prompts": {
            "reproduce": "[테스트] 재현/실험 프롬프트가 여기에 표시됩니다.",
            "extend": "[테스트] 확장 응용 프롬프트가 여기에 표시됩니다.",
            "refactor": "[테스트] 리팩터링 프롬프트가 여기에 표시됩니다.",
        },
    }


# ─── 프론트엔드 (HTML 내장) ───

FRONTEND_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Cap2Code">
<meta name="theme-color" content="#1a1a2e">
<title>Capture2ClaudeCode</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#1a1a2e;color:#e0e0e0;min-height:100vh;-webkit-tap-highlight-color:transparent}
.app{max-width:640px;margin:0 auto;padding:20px 16px;padding-bottom:env(safe-area-inset-bottom,20px)}
.header{text-align:center;margin-bottom:24px}
.header h1{font-size:1.5rem;color:#e94560;letter-spacing:-0.5px}
.subtitle{font-size:.85rem;color:#888;margin-top:4px}

/* 로그인 */
.login-box{background:#16213e;border-radius:16px;padding:32px 24px;text-align:center;margin-top:40px}
.login-box h2{color:#e94560;margin-bottom:16px;font-size:1.2rem}
.login-box input{width:100%;padding:14px;border:1px solid #444;border-radius:12px;background:#0f3460;color:#e0e0e0;font-size:1rem;text-align:center;margin-bottom:12px}
.login-box input::placeholder{color:#666}
.login-box button{width:100%;padding:14px;border:none;border-radius:12px;background:#e94560;color:#fff;font-size:1rem;font-weight:600;cursor:pointer}
.login-error{color:#e94560;font-size:.85rem;margin-top:8px}

/* 업로드 */
.upload-zone{border:2px dashed #444;border-radius:16px;padding:32px 16px;text-align:center;cursor:pointer;transition:all .2s;background:#16213e;min-height:160px;display:flex;align-items:center;justify-content:center}
.upload-zone.drag-over{border-color:#e94560;background:#1a1a3e}
.upload-icon{font-size:2.5rem;display:block;margin-bottom:8px}
.preview-img{max-width:100%;max-height:300px;border-radius:8px;object-fit:contain}
.upload-btn{width:100%;padding:14px;margin-top:16px;border:none;border-radius:12px;background:#e94560;color:#fff;font-size:1rem;font-weight:600;cursor:pointer;transition:opacity .2s}
.upload-btn:disabled{opacity:.4;cursor:not-allowed}

/* 로딩 */
.loading{text-align:center;padding:24px 0}
.spinner{width:36px;height:36px;border:3px solid #333;border-top-color:#e94560;border-radius:50%;margin:0 auto 12px;animation:spin .8s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}

/* 에러 */
.error-msg{background:#3d1515;border:1px solid #e94560;border-radius:12px;padding:12px 16px;margin-top:16px;font-size:.9rem}

/* 결과 */
.results{margin-top:24px}
.summary-card{background:#16213e;border-radius:16px;padding:20px;margin-bottom:16px}
.summary-card h2{font-size:1.1rem;margin-bottom:10px;color:#e94560}
.summary-card p{line-height:1.6;font-size:.95rem}
.prompt-card{background:#16213e;border-radius:16px;padding:18px;border:1px solid #2a2a4a;margin-bottom:14px}
.prompt-card h3{font-size:1rem;margin-bottom:10px;color:#ccc}
.prompt-text{background:#0f3460;border-radius:10px;padding:14px;font-size:.85rem;line-height:1.6;white-space:pre-wrap;word-break:break-word;color:#d0d0d0;max-height:200px;overflow-y:auto}
.copy-btn{margin-top:10px;padding:8px 20px;border:1px solid #e94560;border-radius:8px;background:transparent;color:#e94560;font-size:.85rem;cursor:pointer}
.copy-btn:active{background:#e94560;color:#fff}
.timestamp{text-align:center;font-size:.75rem;color:#666;margin-top:20px}
</style>
</head>
<body>
<div class="app" id="app">
  <header class="header">
    <h1>Capture2ClaudeCode</h1>
    <p class="subtitle">캡처 → LLM 분석 → 개발 프롬프트</p>
  </header>
  <div id="content"></div>
</div>

<script>
const $ = id => document.getElementById(id);
let loggedIn = false;

// 로그인 체크
async function checkAuth() {
  try {
    const r = await fetch('/api/latest', {credentials:'include'});
    if (r.status !== 401) { loggedIn = true; showMain(); return; }
  } catch(e) {}
  showLogin();
}

function showLogin() {
  $('content').innerHTML = `
    <div class="login-box">
      <h2>🔒 로그인</h2>
      <input type="password" id="pw" placeholder="비밀번호 입력" autocomplete="current-password">
      <button onclick="doLogin()">로그인</button>
      <div class="login-error" id="login-err"></div>
    </div>`;
  $('pw').addEventListener('keydown', e => { if(e.key==='Enter') doLogin(); });
}

async function doLogin() {
  const pw = $('pw').value;
  try {
    const r = await fetch('/api/login', {
      method:'POST', credentials:'include',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({password: pw})
    });
    if (r.ok) { loggedIn = true; showMain(); }
    else { $('login-err').textContent = '비밀번호가 틀렸습니다.'; }
  } catch(e) { $('login-err').textContent = '서버 연결 실패'; }
}

function showMain() {
  $('content').innerHTML = `
    <div class="upload-zone" id="dropzone" onclick="$('file-input').click()">
      <div id="upload-inner">
        <span class="upload-icon">📷</span>
        <p>이미지를 탭하여 선택</p>
      </div>
      <input id="file-input" type="file" accept="image/*" hidden>
    </div>
    <button class="upload-btn" id="upload-btn" disabled onclick="doUpload()">업로드 및 분석</button>
    <div id="status"></div>
    <div id="results"></div>`;

  $('file-input').onchange = e => selectFile(e.target.files[0]);

  const dz = $('dropzone');
  dz.ondragover = e => { e.preventDefault(); dz.classList.add('drag-over'); };
  dz.ondragleave = () => dz.classList.remove('drag-over');
  dz.ondrop = e => { e.preventDefault(); dz.classList.remove('drag-over'); selectFile(e.dataTransfer.files[0]); };

  // 최근 결과 로드
  fetch('/api/latest', {credentials:'include'})
    .then(r => r.ok ? r.json() : null)
    .then(d => { if(d && d.summary) showResult(d); });
}

let selectedFile = null;

function selectFile(f) {
  if (!f || !f.type.startsWith('image/')) return;
  selectedFile = f;
  $('upload-inner').innerHTML = '<img class="preview-img" src="'+URL.createObjectURL(f)+'">';
  $('upload-btn').disabled = false;
  $('results').innerHTML = '';
}

async function doUpload() {
  if (!selectedFile) return;
  $('upload-btn').disabled = true;
  $('status').innerHTML = '<div class="loading"><div class="spinner"></div><p>LLM이 이미지를 분석 중...</p></div>';

  const fd = new FormData();
  fd.append('file', selectedFile);

  try {
    const r = await fetch('/api/upload', {method:'POST', body:fd, credentials:'include'});
    if (r.status === 401) { showLogin(); return; }
    if (!r.ok) { const e = await r.json(); throw new Error(e.detail||'실패'); }
    const data = await r.json();
    $('status').innerHTML = '';
    showResult(data);
  } catch(e) {
    $('status').innerHTML = '<div class="error-msg">⚠️ ' + e.message + '</div>';
    $('upload-btn').disabled = false;
  }
}

function showResult(data) {
  const labels = {reproduce:['🔬','재현/실험 코드'], extend:['🚀','확장 응용 (HRD/교육)'], refactor:['🔧','리팩터링/개선']};
  let html = '<div class="results">';
  html += '<div class="summary-card"><h2>📋 요약</h2><p>'+esc(data.summary)+'</p></div>';
  for (const [k,[icon,title]] of Object.entries(labels)) {
    const txt = data.prompts?.[k] || '—';
    html += `<div class="prompt-card"><h3>${icon} ${title}</h3><pre class="prompt-text">${esc(txt)}</pre><button class="copy-btn" onclick="copyText(this,'${k}')">복사하기</button></div>`;
  }
  if (data.timestamp) html += '<p class="timestamp">분석: '+new Date(data.timestamp).toLocaleString('ko-KR')+'</p>';
  html += '</div>';
  $('results').innerHTML = html;

  window._resultData = data;
}

function copyText(btn, key) {
  const txt = window._resultData?.prompts?.[key] || '';
  navigator.clipboard.writeText(txt).then(() => {
    btn.textContent = '복사됨!';
    setTimeout(() => btn.textContent = '복사하기', 1500);
  }).catch(() => {
    const ta = document.createElement('textarea'); ta.value = txt;
    document.body.appendChild(ta); ta.select(); document.execCommand('copy');
    document.body.removeChild(ta);
    btn.textContent = '복사됨!';
    setTimeout(() => btn.textContent = '복사하기', 1500);
  });
}

function esc(s) { const d=document.createElement('div'); d.textContent=s; return d.innerHTML; }

checkAuth();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return FRONTEND_HTML


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=True)
