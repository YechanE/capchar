# -*- coding: utf-8 -*-
"""결과를 브라우저에서 넘겨 보는 HTML 한 장 (파일 하나, 인터넷 연결 불필요)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>촉각 초해상 결과 뷰어</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#1d2d40;font:15px/1.6 "Malgun Gothic",sans-serif}
main{max-width:1180px;margin:auto;padding:20px 16px}section{background:#fff;border-radius:14px;padding:18px 22px;margin:14px 0}
h1{font-size:22px;margin:0 0 4px}h3{font-size:14.5px;margin:0 0 4px}.small{font-size:12.5px;color:#677588}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center}.btn{font:inherit;font-size:13px;padding:3px 11px;border-radius:8px;border:1px solid #c3c2b7;background:#fff;cursor:pointer}
input[type=range]{flex:1;min-width:200px}.grids{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:16px;margin-top:10px}
svg{width:100%;height:auto;display:block}canvas{width:100%;height:110px;display:block;cursor:crosshair}
.stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:4px 14px;font-size:13.5px;margin-top:8px}.stats span{display:block;font-size:11.5px;color:#677588}
</style></head><body><main>
<section><h1>촉각 초해상 결과 뷰어</h1><div class="small" id="meta"></div></section>
<section>
<h3>입력 합계 ΣΔC [1000 counts]</h3><canvas id="c1" width="1100" height="110"></canvas>
<h3 style="margin-top:8px">예측 최대 깊이 [µm]</h3><canvas id="c2" width="1100" height="110"></canvas>
<p class="small">그래프를 누르면 그 시각으로 갑니다. 회색 띠 = 자동으로 찾은 공중(비접촉) 구간 — 기준선은 이 구간들로 잡았습니다. 점선 = 0.1 mm: 이보다 얕은 접촉은 헛 접촉일 수 있습니다(특히 뗀 직후).</p>
<div class="bar"><button class="btn" id="play">▶ 재생</button><button class="btn" id="prev">◀</button><button class="btn" id="next">▶</button>
<input type="range" id="sl" min="0" value="0"><span id="tl" class="small"></span></div>
<div class="stats" id="stats"></div>
<div class="grids" id="grids"></div>
<p class="small">격자: 오른쪽 = +u(탁셀 1→4), 위쪽 = +v(탁셀 1→13). 굵은 선 = 탁셀 경계(5.5 mm), 작은 칸 = 2.75 mm. 주황 선 = 예측 접촉(확률 50% 초과) 경계.</p>
</section></main>
<script>
const D = /*DATA*/null;
const SEQ=["#fcfcfb","#cde2fb","#9ec5f4","#6da7ec","#3987e5","#256abf","#184f95","#0d366b"];
function h2r(h){return[1,3,5].map(i=>parseInt(h.substr(i,2),16))}
function ramp(t){t=Math.max(0,Math.min(1,isFinite(t)?t:0));const x=t*7,i=Math.min(Math.floor(x),6),f=x-i,a=h2r(SEQ[i]),b=h2r(SEQ[i+1]);return"rgb("+a.map((v,j)=>Math.round(v+(b[j]-v)*f)).join(",")+")"}
function ink(t){return t>0.5?"#fff":"#0b0b0b"}
function grid(n,vals,vmax,fmt,mask,lab){const G=300,cs=G/n,ox=4,oy=4;let s=`<svg viewBox="0 0 ${G+8} ${G+8}">`;
 for(let k=0;k<n*n;k++){const r=Math.floor(k/n),c=k%n,x=ox+c*cs,y=oy+(n-1-r)*cs,t=vals[k]/vmax;
  s+=`<rect x="${x}" y="${y}" width="${cs}" height="${cs}" fill="${ramp(t)}" stroke="#fff"/>`;
  if(lab)s+=`<text x="${x+4}" y="${y+12}" font-size="10" fill="${ink(t)}" opacity=".75">${lab(k)}</text>`;
  s+=`<text x="${x+cs/2}" y="${y+cs/2}" font-size="${n==8?11:15}" text-anchor="middle" dominant-baseline="central" fill="${vals[k]==0?"#a9a79f":ink(t)}">${fmt(vals[k])}</text>`}
 let p="";for(let i=0;i<=4;i++){const q=ox+i*G/4;p+=`M${q} ${oy}V${oy+G}M${ox} ${oy+i*G/4}H${ox+G}`}s+=`<path d="${p}" stroke="#9a9890" stroke-width="1.4" fill="none"/>`;
 if(mask){let d="";const at=(r,c)=>r>=0&&r<n&&c>=0&&c<n&&mask[r*n+c];for(let r=0;r<n;r++)for(let c=0;c<n;c++){if(!at(r,c))continue;const x=ox+c*cs,y=oy+(n-1-r)*cs;
  if(!at(r+1,c))d+=`M${x} ${y}h${cs}`;if(!at(r-1,c))d+=`M${x} ${y+cs}h${cs}`;if(!at(r,c-1))d+=`M${x} ${y}v${cs}`;if(!at(r,c+1))d+=`M${x+cs} ${y}v${cs}`}
  s+=`<path d="${d}" stroke="#eb6834" stroke-width="3" fill="none"/>`}
 return s+"</svg>"}
const N=D.t.length,sl=document.getElementById("sl");sl.max=N-1;let cur=0,timer=null;
document.getElementById("meta").textContent=D.meta;
const vmaxIn=Math.max(1000,...D.sumdc.map(v=>v*1000)),dmaxAll=Math.max(20,...D.maxd);
function line(id,arr,col){const cv=document.getElementById(id),g=cv.getContext("2d"),W=cv.width,H=cv.height,mx=Math.max(1e-9,...arr),mn=Math.min(0,...arr);
 g.clearRect(0,0,W,H);g.fillStyle="#eceae4";D.air.forEach(([a,b])=>{g.fillRect(a/(N-1)*W,0,Math.max(1,(b-a)/(N-1)*W),H)});
 g.strokeStyle="#c3c2b7";g.beginPath();g.moveTo(0,H-2);g.lineTo(W,H-2);g.stroke();
 g.strokeStyle=col;g.lineWidth=2;g.beginPath();arr.forEach((v,i)=>{const x=i/(N-1)*W,y=H-4-(v-mn)/(mx-mn)*(H-12);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();
 const x=cur/(N-1)*W;g.strokeStyle="#d03b3b";g.lineWidth=1.5;g.beginPath();g.moveTo(x,0);g.lineTo(x,H);g.stroke();
 g.fillStyle="#52514e";g.font="12px sans-serif";g.fillText(mx.toFixed(mx<10?2:0),4,12);
 if(id==="c2"&&mx>100){const y=H-4-(100-mn)/(mx-mn)*(H-12);g.setLineDash([5,4]);g.strokeStyle="#898781";g.lineWidth=1;g.beginPath();g.moveTo(0,y);g.lineTo(W,y);g.stroke();g.setLineDash([]);g.fillText("0.1 mm",W-48,y-3)}}
["c1","c2"].forEach(id=>document.getElementById(id).onclick=e=>{const r=e.target.getBoundingClientRect();show(Math.round((e.clientX-r.left)/r.width*(N-1)))});
function show(i){cur=Math.max(0,Math.min(N-1,i));sl.value=cur;line("c1",D.sumdc,"#2a78d6");line("c2",D.maxd,"#184f95");
 const dc=D.dc[cur],dp=D.depth[cur],ct=D.contact[cur],mask=ct.map(v=>v>50),vmax=Math.max(20,...dp);
 document.getElementById("tl").textContent=`프레임 ${D.idx[cur]} · t = ${D.t[cur].toFixed(3)} s`;
 const n=mask.filter(Boolean).length,rel=n>0&&Math.max(...dp)>=100;
 document.getElementById("stats").innerHTML=[["ΣΔC",(D.sumdc[cur]).toFixed(1)+"k counts"],["최대 깊이",Math.max(...dp)+" µm"],["믿을 만한 접촉 (≥ 0.1 mm)",rel?"예":(n>0?"아니오 (얕은 접촉 — 헛 접촉일 수 있음)":"아니오")],["접촉 칸",n+"칸 ("+(n*7.5625).toFixed(1)+" mm²)"],["중심 (u, v)",D.cen[cur][0]==null?"–":D.cen[cur].map(v=>v.toFixed(2)).join(", ")+" mm"]].map(([a,b])=>`<div><span>${a}</span>${b}</div>`).join("");
 const vin=Math.max(1000,...dc);
 document.getElementById("grids").innerHTML=
  `<div><h3>입력 ΔC [1000 counts]</h3>${grid(4,dc,vin,v=>(v/1000).toFixed(1),null,k=>"T"+(k+1))}</div>`+
  `<div><h3>예측 깊이 [µm]</h3>${grid(8,dp,vmax,v=>v,mask)}</div>`+
  `<div><h3>예측 접촉 확률 [%]</h3>${grid(8,ct,100,v=>v,mask)}</div>`}
sl.oninput=()=>show(+sl.value);document.getElementById("prev").onclick=()=>show(cur-1);document.getElementById("next").onclick=()=>show(cur+1);
document.getElementById("play").onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent="▶ 재생"}else{timer=setInterval(()=>{if(cur>=N-1){clearInterval(timer);timer=null;document.getElementById("play").textContent="▶ 재생";return}show(cur+1)},40);e.target.textContent="❚❚ 멈춤"}};
document.addEventListener("keydown",e=>{if(e.key==="ArrowRight")show(cur+1);if(e.key==="ArrowLeft")show(cur-1)});
show(D.start);
</script></body></html>"""


def write_viewer(path, t, dC, depth, contact, air, meta: str, max_frames: int = 2000):
    """프레임이 많으면 max_frames 개로 고르게 솎아서 HTML 에 넣는다."""
    from .infer import summarize
    N = len(t)
    idx = np.unique(np.linspace(0, N - 1, min(N, max_frames)).round().astype(int)) if N else np.zeros(0, int)
    S = summarize(depth[idx], contact[idx])
    a = np.asarray(air)[idx]
    d = np.diff(np.concatenate([[0], a.astype(np.int8), [0]]))
    runs = [[int(s), int(e)] for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
    sumdc = dC[idx].sum(1) / 1000
    data = dict(meta=meta, idx=idx.tolist(), t=np.round(t[idx] - t[0], 3).tolist(),
                dc=np.round(dC[idx]).astype(int).tolist(), depth=np.round(depth[idx] * 1000).astype(int).reshape(len(idx), -1).tolist(),
                contact=np.round(contact[idx] * 100).astype(int).reshape(len(idx), -1).tolist(),
                sumdc=np.round(sumdc, 2).tolist(), maxd=np.round(S["max_depth_mm"] * 1000).astype(int).tolist(),
                cen=[[None, None] if not np.isfinite(u) else [round(float(u), 2), round(float(v), 2)]
                     for u, v in zip(S["centroid_u_mm"], S["centroid_v_mm"])],
                air=runs, start=int(np.argmax(S["max_depth_mm"])) if len(idx) else 0)
    Path(path).write_text(HTML.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
