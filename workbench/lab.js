'use strict';
const $=id=>document.getElementById(id);
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const btn=(id,label,primary=false)=>'<button id="'+id+'"'+(primary?' class="primary"':'')+'>'+esc(label)+'</button>';
const field=(id,label,val='',type='text')=>'<label>'+esc(label)+'<input id="'+id+'" type="'+type+'" value="'+esc(val)+'"></label>';
const select=(id,label,values)=>'<label>'+esc(label)+'<select id="'+id+'">'+values.map(v=>'<option value="'+esc(v)+'">'+esc(v)+'</option>').join('')+'</select></label>';
const panel=(title,body,full=false)=>'<article class="lab-panel'+(full?' full':'')+'"><h2>'+esc(title)+'</h2>'+body+'</article>';
const metrics=items=>'<div class="metrics">'+items.map(([k,v])=>'<div class="metric"><span>'+esc(k)+'</span><strong>'+esc(v)+'</strong></div>').join('')+'</div>';
const table=(head,rows)=>'<div class="table-wrap"><table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const controls=(...x)=>'<div class="controls">'+x.join('')+'</div>';
const result=(id)=>'<div class="result" id="'+id+'" aria-live="polite"></div>';
const set=(id,html)=>{$(id).innerHTML=html};
const say=s=>{$('status').textContent=s};
const on=(id,fn,event='click')=>$(id).addEventListener(event,fn);
const money=n=>new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR',maximumFractionDigits:2}).format(n);
const download=(name,text,type='text/plain')=>{const u=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
const csv=(name,rows)=>download(name,E.csv(rows),'text/csv;charset=utf-8');
const bar=(label,value,max)=>'<div><small>'+esc(label)+'</small><div class="bar"><span style="width:'+Math.max(0,Math.min(100,value/max*100||0))+'%"></span></div></div>';
const layout=(...x)=>set('workbench','<div class="layout">'+x.join('')+'</div>');
window.workbenches={};
function define(key,repo,title,category,description,note,init){workbenches[key]={repo,title,category,description,note,init}}
function boot(){
const key=new URLSearchParams(location.search).get('project')||document.body.dataset.project||'assets';
const app=workbenches[key];if(!app){$('title').textContent='Project not found';return}
$('title').textContent=app.title;$('category').textContent=app.category;$('intro').textContent=app.description;$('note').textContent=app.note;$('source').href='https://github.com/Smriti2303/'+app.repo;document.title=app.title+' | Smriti Mahajan';
function reset(){say('');app.init(key)}
on('reset',reset);on('theme',()=>{document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'});reset()
}
document.addEventListener('DOMContentLoaded',boot);
