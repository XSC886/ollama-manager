"""Ollama Model Manager - 单文件网页管理器"""
import asyncio
import json
import os
import signal
import subprocess
import re
import tempfile
import threading
import time
import webbrowser

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Ollama Model Manager")
OLLAMA_HOST = "http://127.0.0.1:11434"


class CreateModelRequest(BaseModel):
    name: str
    source: str
    parameters: dict = {}
    system_prompt: str = ""


class PullRequest(BaseModel):
    model: str


def ollama_get(endpoint: str):
    try:
        r = requests.get(f"{OLLAMA_HOST}{endpoint}", timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise HTTPException(502, f"Ollama API error: {e}")


# ─── API Routes ───────────────────────────────────────────────

@app.get("/api/models")
def list_models():
    try:
        data = ollama_get("/api/tags")
        models = []
        for m in data.get("models", []):
            models.append({
                "name": m["name"],
                "id": m.get("digest", "")[:12],
                "size": m.get("size", 0),
                "size_human": format_size(m.get("size", 0)),
                "modified": m.get("modified_at", ""),
                "details": m.get("details", {}),
                "family": m.get("details", {}).get("family", "unknown"),
                "parameter_size": m.get("details", {}).get("parameter_size", ""),
                "quantization": m.get("details", {}).get("quantization_level", ""),
            })
        return {"models": models}
    except Exception as e:
        return {"models": [], "error": str(e)}


@app.get("/api/models/{name:path}/info")
def model_info(name: str):
    try:
        result = subprocess.run(["ollama", "show", name, "--modelfile"], capture_output=True, text=True, timeout=30)
        modelfile = result.stdout if result.returncode == 0 else ""
        result_json = subprocess.run(["ollama", "show", name, "--json"], capture_output=True, text=True, timeout=30)
        info = json.loads(result_json.stdout) if result_json.returncode == 0 else {}
        params = {}
        for line in modelfile.split("\n"):
            line = line.strip()
            if line.startswith("PARAMETER"):
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    params[parts[1]] = parts[2]
            elif line.startswith("SYSTEM"):
                params["_system"] = line[len("SYSTEM"):].strip()
        return {"name": name, "modelfile": modelfile, "parameters": params, "info": info}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/models/pull")
async def pull_model(req: PullRequest):
    async def stream_pull():
        try:
            proc = await asyncio.create_subprocess_exec(
                "ollama", "pull", req.model,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            async for line in proc.stdout:
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    pct = None
                    size_info = None
                    m = re.search(r'(\d+)%', text)
                    if m: pct = int(m.group(1))
                    size_match = re.search(r'([\d.]+\s*\w+)\s*/\s*([\d.]+\s*\w+)', text)
                    if size_match: size_info = f"{size_match.group(1)} / {size_match.group(2)}"
                    yield f"data: {json.dumps({'status': text, 'percent': pct, 'size': size_info})}\n\n"
            await proc.wait()
            if proc.returncode == 0:
                yield f"data: {json.dumps({'status': 'done', 'percent': 100})}\n\n"
            else:
                yield f"data: {json.dumps({'status': 'error', 'message': f'Exit code {proc.returncode}'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'status': 'error', 'message': str(e)})}\n\n"
    from fastapi.responses import StreamingResponse
    return StreamingResponse(stream_pull(), media_type="text/event-stream")


@app.post("/api/models/create")
async def create_model(req: CreateModelRequest):
    modelfile_lines = [f"FROM {req.source}"]
    if req.system_prompt:
        modelfile_lines.append(f'SYSTEM """{req.system_prompt}"""')
    for k, v in req.parameters.items():
        modelfile_lines.append(f"PARAMETER {k} {v}")
    modelfile_content = "\n".join(modelfile_lines)

    async def stream_create():
        try:
            yield f"data: {json.dumps({'status': f'使用 Modelfile 创建模型 {req.name}...', 'modelfile': modelfile_content})}\n\n"
            with tempfile.NamedTemporaryFile(mode='w', suffix='.modelfile', delete=False, encoding='utf-8') as f:
                f.write(modelfile_content)
                mf_path = f.name
            proc = await asyncio.create_subprocess_exec(
                "ollama", "create", req.name, "-f", mf_path,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            async for line in proc.stdout:
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    yield f"data: {json.dumps({'status': text})}\n\n"
            await proc.wait()
            os.unlink(mf_path)
            if proc.returncode == 0:
                yield f"data: {json.dumps({'status': 'done', 'name': req.name})}\n\n"
            else:
                yield f"data: {json.dumps({'status': 'error', 'message': f'Exit code {proc.returncode}'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'status': 'error', 'message': str(e)})}\n\n"
    from fastapi.responses import StreamingResponse
    return StreamingResponse(stream_create(), media_type="text/event-stream")


@app.delete("/api/models/{name:path}")
def delete_model(name: str):
    try:
        result = subprocess.run(["ollama", "rm", name], capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            return {"success": True, "message": f"模型 {name} 已删除"}
        else:
            raise HTTPException(400, result.stderr or result.stdout)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/shutdown")
def shutdown():
    def kill():
        time.sleep(0.5)
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=kill, daemon=True).start()
    return {"success": True, "message": "管理器正在关闭..."}


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024: return f"{size_bytes} B"
    if size_bytes < 1024 ** 2: return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 ** 3: return f"{size_bytes / (1024**2):.1f} MB"
    return f"{size_bytes / (1024**3):.1f} GB"


# ─── 嵌入前端页面 ────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Ollama 模型管理器</title>
<style>
  :root{--bg:#0a0e17;--surface:#131926;--surface2:#1a2235;--border:#243049;--text:#e2e8f0;--text2:#8892a8;--accent:#6c8cff;--accent2:#4a6aff;--green:#34d399;--red:#f87171;--orange:#fbbf24;--radius:12px}
  *{margin:0;padding:0;box-sizing:border-box}
  body{font-family:'Segoe UI',system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);min-height:100vh}
  .header{background:var(--surface);border-bottom:1px solid var(--border);padding:20px 32px;display:flex;align-items:center;justify-content:space-between}
  .header h1{font-size:22px;font-weight:700;display:flex;align-items:center;gap:10px}
  .header h1 .icon{font-size:28px}
  .header-actions{display:flex;gap:10px}
  .btn{padding:10px 20px;border:none;border-radius:8px;font-size:14px;font-weight:600;cursor:pointer;transition:all .15s;display:inline-flex;align-items:center;gap:6px}
  .btn-primary{background:var(--accent);color:#fff}
  .btn-primary:hover{background:var(--accent2);transform:translateY(-1px)}
  .btn-danger{background:rgba(248,113,113,.15);color:var(--red);border:1px solid rgba(248,113,113,.3)}
  .btn-danger:hover{background:rgba(248,113,113,.25)}
  .btn-ghost{background:transparent;color:var(--text2);border:1px solid var(--border)}
  .btn-ghost:hover{color:var(--text);border-color:var(--text2)}
  .btn-sm{padding:6px 14px;font-size:13px}
  .btn:disabled{opacity:.5;cursor:not-allowed}
  .container{max-width:1200px;margin:0 auto;padding:28px 32px}
  .models-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px;margin-top:20px}
  .model-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:20px;transition:all .2s;position:relative;overflow:hidden}
  .model-card:hover{border-color:var(--accent);transform:translateY(-2px);box-shadow:0 8px 32px rgba(108,140,255,.08)}
  .model-card .name{font-size:18px;font-weight:700;margin-bottom:8px;word-break:break-all}
  .model-card .meta{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
  .badge{font-size:12px;padding:3px 10px;border-radius:20px;font-weight:600}
  .badge-size{background:rgba(108,140,255,.15);color:var(--accent)}
  .badge-family{background:rgba(52,211,153,.12);color:var(--green)}
  .badge-quant{background:rgba(251,191,36,.12);color:var(--orange)}
  .model-card .actions{display:flex;gap:8px;margin-top:4px}
  .modal-overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.6);backdrop-filter:blur(4px);z-index:100;justify-content:center;align-items:center}
  .modal-overlay.active{display:flex}
  .modal{background:var(--surface);border:1px solid var(--border);border-radius:16px;width:90%;max-width:640px;max-height:85vh;overflow-y:auto;padding:28px}
  .modal h2{font-size:20px;margin-bottom:20px;display:flex;align-items:center;gap:8px}
  .form-group{margin-bottom:16px}
  .form-group label{display:block;font-size:13px;font-weight:600;color:var(--text2);margin-bottom:6px}
  .form-group input,.form-group textarea,.form-group select{width:100%;padding:10px 14px;background:var(--bg);border:1px solid var(--border);border-radius:8px;color:var(--text);font-size:14px;font-family:inherit}
  .form-group input:focus,.form-group textarea:focus,.form-group select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(108,140,255,.15)}
  .form-group textarea{resize:vertical;min-height:80px}
  .form-group .hint{font-size:12px;color:var(--text2);margin-top:4px}
  .form-actions{display:flex;gap:10px;justify-content:flex-end;margin-top:20px}
  .progress-area{margin-top:16px;display:none}
  .progress-area.active{display:block}
  .progress-bar-wrap{background:var(--bg);border-radius:8px;height:24px;overflow:hidden;position:relative;border:1px solid var(--border)}
  .progress-bar{height:100%;background:linear-gradient(90deg,var(--accent),var(--green));border-radius:8px;transition:width .3s;width:0%}
  .progress-text{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.5)}
  .progress-log{margin-top:10px;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:12px;max-height:160px;overflow-y:auto;font-family:'Cascadia Code','Fira Code',monospace;font-size:12px;color:var(--text2);line-height:1.6}
  .progress-log .log-line{margin-bottom:2px}
  .progress-log .log-done{color:var(--green);font-weight:600}
  .progress-log .log-error{color:var(--red);font-weight:600}
  .detail-table{width:100%;border-collapse:collapse}
  .detail-table td{padding:8px 12px;border-bottom:1px solid var(--border);font-size:14px}
  .detail-table td:first-child{color:var(--text2);font-weight:600;width:140px;white-space:nowrap}
  .modelfile-block{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:14px;margin-top:14px;font-family:'Cascadia Code','Fira Code',monospace;font-size:13px;color:var(--text2);white-space:pre-wrap;max-height:300px;overflow-y:auto;line-height:1.5}
  .stats-bar{display:flex;gap:20px;margin-bottom:20px;flex-wrap:wrap}
  .stat-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px 24px;min-width:140px}
  .stat-card .stat-value{font-size:28px;font-weight:800;color:var(--accent)}
  .stat-card .stat-label{font-size:12px;color:var(--text2);margin-top:2px}
  .spinner{display:inline-block;width:16px;height:16px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  .empty-state{text-align:center;padding:60px 20px;color:var(--text2)}
  .empty-state .icon{font-size:48px;margin-bottom:12px}
  .toast-container{position:fixed;top:20px;right:20px;z-index:200;display:flex;flex-direction:column;gap:8px}
  .toast{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:12px 18px;font-size:14px;box-shadow:0 8px 24px rgba(0,0,0,.3);animation:slideIn .3s;max-width:360px}
  .toast-error{border-color:var(--red);color:var(--red)}
  .toast-success{border-color:var(--green);color:var(--green)}
  @keyframes slideIn{from{transform:translateX(100%);opacity:0}to{transform:none;opacity:1}}
  .param-row{display:flex;gap:6px;align-items:center;margin-top:6px}
  .param-row input{flex:1}
  .param-row .btn{padding:6px 10px;flex-shrink:0}
  ::-webkit-scrollbar{width:6px}
  ::-webkit-scrollbar-track{background:transparent}
  ::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
</style>
</head>
<body>

<div class="header">
  <h1><span class="icon">🦙</span> Ollama 模型管理器</h1>
  <div class="header-actions">
    <button class="btn btn-ghost" onclick="loadModels()">🔄 刷新</button>
    <button class="btn btn-primary" onclick="openPullModal()">⬇️ 下载模型</button>
    <button class="btn btn-primary" onclick="openCreateModal()">🔧 创建模型</button>
    <button class="btn btn-danger" onclick="confirmShutdown()">⏻ 关闭管理器</button>
  </div>
</div>

<div class="container">
  <div class="stats-bar" id="statsBar"></div>
  <div class="models-grid" id="modelsGrid"></div>
</div>

<!-- Pull Modal -->
<div class="modal-overlay" id="pullModal">
  <div class="modal">
    <h2>⬇️ 下载模型</h2>
    <div class="form-group">
      <label>模型名称</label>
      <input type="text" id="pullModelName" placeholder="例: qwen3:8b, llama3:8b, gemma2:9b" />
      <div class="hint">输入 Ollama 模型库中的模型名称（含标签）</div>
    </div>
    <div class="progress-area" id="pullProgress">
      <div class="progress-bar-wrap"><div class="progress-bar" id="pullBar"></div><div class="progress-text" id="pullPct">0%</div></div>
      <div class="progress-log" id="pullLog"></div>
    </div>
    <div class="form-actions">
      <button class="btn btn-ghost" onclick="closeModal('pullModal')">取消</button>
      <button class="btn btn-primary" id="pullBtn" onclick="startPull()">开始下载</button>
    </div>
  </div>
</div>

<!-- Create Modal -->
<div class="modal-overlay" id="createModal">
  <div class="modal">
    <h2>🔧 创建自定义模型</h2>
    <div class="form-group">
      <label>新模型名称</label>
      <input type="text" id="createName" placeholder="例: qwen3.6:27b-64k" />
    </div>
    <div class="form-group">
      <label>基础模型</label>
      <select id="createSource"></select>
      <div class="hint">选择已安装的模型作为基础</div>
    </div>
    <div class="form-group">
      <label>上下文窗口大小 (num_ctx)</label>
      <input type="number" id="paramNumCtx" placeholder="例: 65536" value="65536" />
      <div class="hint">设置为 65536 即 64K 上下文</div>
    </div>
    <div class="form-group">
      <label>温度 (temperature)</label>
      <input type="number" id="paramTemp" placeholder="例: 0.7" step="0.1" />
      <div class="hint">留空则使用默认值</div>
    </div>
    <div class="form-group">
      <label>Top-P</label>
      <input type="number" id="paramTopP" placeholder="例: 0.9" step="0.05" />
      <div class="hint">留空则使用默认值</div>
    </div>
    <div class="form-group">
      <label>系统提示词 (可选)</label>
      <textarea id="createSystem" placeholder="自定义系统提示词..."></textarea>
    </div>
    <div class="form-group">
      <label>自定义参数 (高级)</label>
      <div id="customParams"></div>
      <button class="btn btn-ghost btn-sm" onclick="addCustomParam()" style="margin-top:8px">+ 添加参数</button>
    </div>
    <div class="progress-area" id="createProgress">
      <div class="progress-log" id="createLog"></div>
    </div>
    <div class="form-actions">
      <button class="btn btn-ghost" onclick="closeModal('createModal')">取消</button>
      <button class="btn btn-primary" id="createBtn" onclick="startCreate()">创建模型</button>
    </div>
  </div>
</div>

<!-- Detail Modal -->
<div class="modal-overlay" id="detailModal">
  <div class="modal" style="max-width:800px">
    <h2>📋 模型详情</h2>
    <div id="detailContent"></div>
    <div class="form-actions"><button class="btn btn-ghost" onclick="closeModal('detailModal')">关闭</button></div>
  </div>
</div>

<!-- Confirm Modal -->
<div class="modal-overlay" id="confirmModal">
  <div class="modal" style="max-width:420px">
    <h2>⚠️ 确认操作</h2>
    <p id="confirmText" style="margin-bottom:20px;color:var(--text2);line-height:1.6"></p>
    <div class="form-actions">
      <button class="btn btn-ghost" onclick="closeModal('confirmModal')">取消</button>
      <button class="btn btn-danger" id="confirmBtn">确认</button>
    </div>
  </div>
</div>

<div class="toast-container" id="toastContainer"></div>

<script>
const API='';
let models=[];
loadModels();

async function loadModels(){
  try{const res=await fetch(`${API}/api/models`);const data=await res.json();models=data.models||[];renderModels();renderStats()}
  catch(e){showToast('加载模型列表失败: '+e.message,'error')}
}

function renderStats(){
  const total=models.length,totalSize=models.reduce((a,m)=>a+(m.size||0),0),families=[...new Set(models.map(m=>m.family))].filter(f=>f!=='unknown');
  document.getElementById('statsBar').innerHTML=`
    <div class="stat-card"><div class="stat-value">${total}</div><div class="stat-label">已安装模型</div></div>
    <div class="stat-card"><div class="stat-value">${formatBytes(totalSize)}</div><div class="stat-label">总占用空间</div></div>
    <div class="stat-card"><div class="stat-value">${families.length}</div><div class="stat-label">模型家族</div></div>`;
}

function renderModels(){
  const grid=document.getElementById('modelsGrid');
  if(!models.length){grid.innerHTML=`<div class="empty-state" style="grid-column:1/-1"><div class="icon">📦</div><p>暂无已安装模型</p><p style="margin-top:8px;font-size:13px">点击"下载模型"开始吧</p></div>`;return}
  grid.innerHTML=models.map(m=>`
    <div class="model-card">
      <div class="name">${esc(m.name)}</div>
      <div class="meta">
        <span class="badge badge-size">${m.size_human}</span>
        ${m.family!=='unknown'?`<span class="badge badge-family">${esc(m.family)}</span>`:''}
        ${m.parameter_size?`<span class="badge badge-quant">${esc(m.parameter_size)}</span>`:''}
        ${m.quantization?`<span class="badge badge-quant">${esc(m.quantization)}</span>`:''}
      </div>
      <div class="actions">
        <button class="btn btn-ghost btn-sm" onclick="viewDetail('${esc(m.name)}')">📋 详情</button>
        <button class="btn btn-ghost btn-sm" onclick="openCreateFrom('${esc(m.name)}')">🔧 衍生</button>
        <button class="btn btn-danger btn-sm" onclick="confirmDelete('${esc(m.name)}')">🗑️ 删除</button>
      </div>
    </div>`).join('');
}

function openPullModal(){
  document.getElementById('pullModelName').value='';
  document.getElementById('pullProgress').classList.remove('active');
  document.getElementById('pullLog').innerHTML='';
  document.getElementById('pullBar').style.width='0%';
  document.getElementById('pullPct').textContent='0%';
  document.getElementById('pullBtn').disabled=false;
  openModal('pullModal');
}

async function startPull(){
  const model=document.getElementById('pullModelName').value.trim();
  if(!model)return showToast('请输入模型名称','error');
  const btn=document.getElementById('pullBtn');btn.disabled=true;btn.innerHTML='<span class="spinner"></span> 下载中...';
  document.getElementById('pullProgress').classList.add('active');
  const log=document.getElementById('pullLog'),bar=document.getElementById('pullBar'),pct=document.getElementById('pullPct');log.innerHTML='';
  try{
    const res=await fetch(`${API}/api/models/pull`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model})});
    const reader=res.body.getReader(),decoder=new TextDecoder();let buffer='';
    while(true){
      const{done,value}=await reader.read();if(done)break;
      buffer+=decoder.decode(value,{stream:true});const lines=buffer.split('\n');buffer=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data: '))continue;
        try{const d=JSON.parse(line.slice(6));addLog(log,d.status);
          if(d.percent!=null){bar.style.width=d.percent+'%';pct.textContent=d.percent+'%' +(d.size?` (${d.size})`:'')}
          if(d.status==='done'){addLog(log,'✅ 下载完成！','log-done');showToast(`模型 ${model} 下载完成`,'success');loadModels()}
          if(d.status==='error'){addLog(log,'❌ '+d.message,'log-error');showToast('下载失败: '+d.message,'error')}
        }catch{}
      }
    }
  }catch(e){addLog(log,'❌ '+e.message,'log-error');showToast('下载失败','error')}
  btn.disabled=false;btn.innerHTML='开始下载';
}

function openCreateModal(){
  const sel=document.getElementById('createSource');
  sel.innerHTML=models.map(m=>`<option value="${esc(m.name)}">${esc(m.name)} (${m.size_human})</option>`).join('');
  document.getElementById('createName').value='';
  document.getElementById('paramNumCtx').value='65536';
  document.getElementById('paramTemp').value='';
  document.getElementById('paramTopP').value='';
  document.getElementById('createSystem').value='';
  document.getElementById('customParams').innerHTML='';
  document.getElementById('createProgress').classList.remove('active');
  document.getElementById('createLog').innerHTML='';
  document.getElementById('createBtn').disabled=false;
  openModal('createModal');
}

function openCreateFrom(name){openCreateModal();document.getElementById('createSource').value=name;document.getElementById('createName').value=name.split(':')[0]+':custom'}

function addCustomParam(){
  const div=document.getElementById('customParams'),row=document.createElement('div');row.className='param-row';
  row.innerHTML=`<input type="text" placeholder="参数名 (如 repeat_penalty)" class="cp-key"/><input type="text" placeholder="值" class="cp-val"/><button class="btn btn-danger btn-sm" onclick="this.parentElement.remove()">✕</button>`;
  div.appendChild(row);
}

async function startCreate(){
  const name=document.getElementById('createName').value.trim(),source=document.getElementById('createSource').value;
  if(!name)return showToast('请输入新模型名称','error');if(!source)return showToast('请选择基础模型','error');
  const params={};
  const numCtx=document.getElementById('paramNumCtx').value.trim(),temp=document.getElementById('paramTemp').value.trim(),topP=document.getElementById('paramTopP').value.trim();
  if(numCtx)params.num_ctx=numCtx;if(temp)params.temperature=temp;if(topP)params.top_p=topP;
  document.querySelectorAll('.param-row').forEach(row=>{const k=row.querySelector('.cp-key')?.value.trim(),v=row.querySelector('.cp-val')?.value.trim();if(k&&v)params[k]=v});
  const system=document.getElementById('createSystem').value.trim();
  const btn=document.getElementById('createBtn');btn.disabled=true;btn.innerHTML='<span class="spinner"></span> 创建中...';
  document.getElementById('createProgress').classList.add('active');
  const log=document.getElementById('createLog');log.innerHTML='';
  try{
    const res=await fetch(`${API}/api/models/create`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,source,parameters:params,system_prompt:system})});
    const reader=res.body.getReader(),decoder=new TextDecoder();let buffer='';
    while(true){
      const{done,value}=await reader.read();if(done)break;
      buffer+=decoder.decode(value,{stream:true});const lines=buffer.split('\n');buffer=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data: '))continue;
        try{const d=JSON.parse(line.slice(6));
          if(d.modelfile){addLog(log,'📄 Modelfile:','log-done');addLog(log,d.modelfile);addLog(log,'')}
          addLog(log,d.status);
          if(d.status==='done'){addLog(log,'✅ 模型创建完成！','log-done');showToast(`模型 ${name} 创建成功`,'success');loadModels()}
          if(d.status==='error'){addLog(log,'❌ '+d.message,'log-error');showToast('创建失败: '+d.message,'error')}
        }catch{}
      }
    }
  }catch(e){addLog(log,'❌ '+e.message,'log-error');showToast('创建失败','error')}
  btn.disabled=false;btn.innerHTML='创建模型';
}

async function viewDetail(name){
  openModal('detailModal');
  document.getElementById('detailContent').innerHTML='<div style="text-align:center;padding:40px"><span class="spinner"></span><p style="margin-top:10px;color:var(--text2)">加载中...</p></div>';
  try{
    const res=await fetch(`${API}/api/models/${encodeURIComponent(name)}/info`);const data=await res.json();
    const m=models.find(x=>x.name===name)||{};
    let html=`<table class="detail-table">
      <tr><td>名称</td><td><strong>${esc(name)}</strong></td></tr>
      <tr><td>大小</td><td>${m.size_human||'-'}</td></tr>
      <tr><td>模型家族</td><td>${esc(m.family||'-')}</td></tr>
      <tr><td>参数量</td><td>${esc(m.parameter_size||'-')}</td></tr>
      <tr><td>量化级别</td><td>${esc(m.quantization||'-')}</td></tr>`;
    if(data.parameters){for(const[k,v]of Object.entries(data.parameters)){
      if(k==='_system')html+=`<tr><td>System Prompt</td><td><div style="max-height:100px;overflow:auto;white-space:pre-wrap;font-size:13px;color:var(--text2)">${esc(v)}</div></td></tr>`;
      else html+=`<tr><td>${esc(k)}</td><td>${esc(String(v))}</td></tr>`}}
    html+='</table>';
    if(data.modelfile){html+=`<h4 style="margin-top:16px;font-size:14px;color:var(--text2)">📄 Modelfile</h4><div class="modelfile-block">${esc(data.modelfile)}</div>`}
    document.getElementById('detailContent').innerHTML=html;
  }catch(e){document.getElementById('detailContent').innerHTML=`<p style="color:var(--red)">加载失败: ${esc(e.message)}</p>`}
}

function confirmDelete(name){
  document.getElementById('confirmText').innerHTML=`确定要删除模型 <strong>${esc(name)}</strong> 吗？<br>此操作不可撤销。`;
  document.getElementById('confirmBtn').textContent='确认删除';
  document.getElementById('confirmBtn').className='btn btn-danger';
  document.getElementById('confirmBtn').onclick=async()=>{
    try{const res=await fetch(`${API}/api/models/${encodeURIComponent(name)}`,{method:'DELETE'});const data=await res.json();
      if(data.success){showToast(`模型 ${name} 已删除`,'success');closeModal('confirmModal');loadModels()}else showToast('删除失败','error')
    }catch(e){showToast('删除失败: '+e.message,'error')}
  };openModal('confirmModal');
}

function confirmShutdown(){
  document.getElementById('confirmText').innerHTML='确定要关闭 Ollama 模型管理器吗？<br>关闭后需要重新启动才能访问。';
  document.getElementById('confirmBtn').textContent='确认关闭';
  document.getElementById('confirmBtn').className='btn btn-danger';
  document.getElementById('confirmBtn').onclick=async()=>{
    try{await fetch(`${API}/api/shutdown`,{method:'POST'})}catch{}
    document.body.innerHTML=`<div style="display:flex;align-items:center;justify-content:center;height:100vh;flex-direction:column;color:#8892a8"><div style="font-size:48px;margin-bottom:16px">⏻</div><h2>管理器已关闭</h2><p style="margin-top:8px">请重新启动 server.py 以再次访问</p></div>`;
  };openModal('confirmModal');
}

function openModal(id){document.getElementById(id).classList.add('active')}
function closeModal(id){document.getElementById(id).classList.remove('active')}
function addLog(el,text,cls=''){const div=document.createElement('div');div.className='log-line '+cls;div.textContent=text;el.appendChild(div);el.scrollTop=el.scrollHeight}
function esc(s){if(!s)return'';return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;')}
function formatBytes(b){if(!b)return'0 B';if(b<1024)return b+' B';if(b<1048576)return(b/1024).toFixed(1)+' KB';if(b<1073741824)return(b/1048576).toFixed(1)+' MB';return(b/1073741824).toFixed(1)+' GB'}
function showToast(msg,type=''){const c=document.getElementById('toastContainer'),t=document.createElement('div');t.className='toast'+(type?` toast-${type}`:'');t.textContent=msg;c.appendChild(t);setTimeout(()=>t.remove(),4000)}
document.querySelectorAll('.modal-overlay').forEach(el=>{el.addEventListener('click',e=>{if(e.target===el)el.classList.remove('active')})});
</script>
</body>
</html>"""


@app.get("/")
def index():
    return HTMLResponse(HTML_PAGE)


if __name__ == "__main__":
    import uvicorn
    # 自动打开浏览器
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8989")).start()
    print("\nOllama Model Manager starting...")
    print("URL: http://127.0.0.1:8989")
    print("Press Ctrl+C or click the shutdown button to quit.\n")
    uvicorn.run(app, host="127.0.0.1", port=8989, log_level="warning")
