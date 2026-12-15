/* ===================== UTILIDADES ===================== */
const $=s=>document.querySelector(s),MAIN=$("#main");
const fmt=(n,d=2)=>Number.isFinite(n)?n.toLocaleString("es",{maximumFractionDigits:d}):"—";
const css=n=>getComputedStyle(document.documentElement).getPropertyValue("--"+n).trim();
const ST=["Normal","Moderado","Alto","Crítico"],SC=["s0","s1","s2","s3"];
const VARS=["load-1m","cpu_active_cores","mem_util_ratio","sys-thermal"];
const RE_NO=/^(timedelta|timestamp|tiempo_|delta_|bloque|es_)/;
let charts={},RAW=null,cache={},isDemo=false,M=null;

function mk(id,cfg){if(charts[id])charts[id].destroy();Chart.defaults.color=css("mut");Chart.defaults.borderColor=css("line");
  cfg.options=Object.assign({responsive:true,maintainAspectRatio:false,animation:false},cfg.options);charts[id]=new Chart($("#"+id),cfg)}
const kpi=(l,v,s)=>`<div class="card"><div class="kl">${l}</div><div class="kv">${v}</div><div class="mut">${s||""}</div></div>`;
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const fin=a=>a.filter(Number.isFinite);
const STEP=()=>$("#res").value==="30s"?0.5:15;          /* minutos por paso */
const PER=()=>Math.round(1440/STEP());                    /* pasos por día: 96 (15 min) o 2880 (30 s) */
const hr=t=>fmt(t*STEP()/60,1);
const ds=(n,max=1200)=>{const s=Math.max(1,Math.ceil(n/max)),o=[];for(let t=0;t<n;t+=s)o.push(t);return o};
function qn(a,p){const i=(a.length-1)*p,l=Math.floor(i),h=Math.ceil(i);return a[l]+(a[h]-a[l])*(i-l)}   /* igual que pandas (lineal) */
const heat=(v,c)=>`background:color-mix(in srgb,var(--${c}) ${Math.round(Math.abs(v)*90)}%,transparent)`;

/* ===================== DATOS ===================== */
function parseCSV(t){const L=t.trim().split(/\r?\n/),h=L[0].split(",").map(s=>s.trim().replace(/^"|"$/g,""));return{h,r:L.slice(1).map(l=>l.split(","))}}
function col(n){if(!RAW)return null;if(!(n in cache)){const i=RAW.h.indexOf(n);cache[n]=i<0?null:RAW.r.map(r=>{const v=parseFloat(r[i]);return r[i]!==""&&Number.isFinite(v)?v:NaN})}return cache[n]}
const avar=()=>$("#metric").value;

/* ===================== ESTADÍSTICA (estadistica.py / procesos_gaussianos.py) ===================== */
function mom(a){const n=a.length,mu=mean(a),s=[...a].sort((x,y)=>x-y);let m2=0,m3=0,m4=0;
  for(const v of a){const d=v-mu,d2=d*d;m2+=d2;m3+=d2*d;m4+=d2*d2}
  m2/=n;m3/=n;m4/=n;const vr=m2*n/(n-1);
  return{mu,med:qn(s,.5),vr,sd:Math.sqrt(vr),sk:m3/m2**1.5,ku:m4/m2**2-3,m2,n}}          /* sk, ku = scipy (sesgo poblacional) */
function corr(a,b){const x=[],y=[];for(let i=0;i<a.length;i++)if(Number.isFinite(a[i])&&Number.isFinite(b[i])){x.push(a[i]);y.push(b[i])}
  if(x.length<2)return NaN;const mx=mean(x),my=mean(y);let sxy=0,sxx=0,syy=0;
  for(let i=0;i<x.length;i++){const dx=x[i]-mx,dy=y[i]-my;sxy+=dx*dy;sxx+=dx*dx;syy+=dy*dy}return sxy/Math.sqrt(sxx*syy)}
function jb(a){const m=mom(a),J=a.length/6*(m.sk**2+m.ku**2/4);return{J,p:Math.exp(-J/2)}}   /* JB ~ χ²(2) ⇒ p = e^(−JB/2) */
function adf(a){/* Dickey-Fuller simple: Δy_t = α + γ·y_{t−1} + ε_t ; τ = γ / se(γ) */
  const dy=[],yl=[];for(let t=1;t<a.length;t++){dy.push(a[t]-a[t-1]);yl.push(a[t-1])}
  const N=dy.length,mx=mean(yl),my=mean(dy);let sxx=0,sxy=0;
  for(let i=0;i<N;i++){sxx+=(yl[i]-mx)**2;sxy+=(yl[i]-mx)*(dy[i]-my)}
  const g=sxy/sxx,al=my-g*mx;let sse=0;for(let i=0;i<N;i++){const e=dy[i]-al-g*yl[i];sse+=e*e}
  return g/Math.sqrt(sse/(N-2)/sxx)}
function blocks(a,k){const n=a.length,b=Math.floor(n/k),ex=n%k,o=[];let s=0;   /* igual que np.array_split */
  for(let i=0;i<k;i++){const L=b+(i<ex?1:0);o.push(a.slice(s,s+L));s+=L}return o}

/* ===================== DESCOMPOSICIÓN (series_tiempo.py, aditiva clásica) ===================== */
function decompose(f,p){const n=f.length,h=p/2,pre=new Float64Array(n+1);
  for(let t=0;t<n;t++)pre[t+1]=pre[t]+f[t];
  const trend=new Array(n).fill(NaN);                       /* media móvil centrada, pesos 0.5 en extremos */
  for(let t=h;t<n-h;t++)trend[t]=(pre[t+h+1]-pre[t-h]-.5*(f[t-h]+f[t+h]))/p;
  const sum=new Float64Array(p),cnt=new Float64Array(p);
  for(let t=0;t<n;t++)if(Number.isFinite(trend[t])){sum[t%p]+=f[t]-trend[t];cnt[t%p]++}
  const pa=Array.from(sum,(s,i)=>cnt[i]?s/cnt[i]:NaN),pm=mean(fin(pa)),pattern=pa.map(v=>v-pm);
  const seas=new Array(n),resid=new Array(n);
  for(let t=0;t<n;t++){seas[t]=pattern[t%p];resid[t]=Number.isFinite(trend[t])?f[t]-trend[t]-seas[t]:NaN}
  return{orig:f,trend,seas,resid,pattern}}

/* ===================== MARKOV + MONTE CARLO (markov.py, simulacion.py) ===================== */
function compute(){const x=col(avar());if(!x)return;const f=fin(x),n=f.length,m=mom(f),so=[...f].sort((a,b)=>a-b);
  const th=[.5,.85,.95].map(p=>qn(so,p));                   /* umbrales por cuantiles 50/85/95 */
  const st=x.map(v=>Number.isNaN(v)?-1:v<=th[0]?0:v<=th[1]?1:v<=th[2]?2:3);   /* huecos = −1, excluidos */
  const C=[0,1,2,3].map(()=>[0,0,0,0]),cnt=[0,0,0,0];st.forEach(s=>s>=0&&cnt[s]++);
  for(let t=0;t<st.length-1;t++)if(st[t]>=0&&st[t+1]>=0)C[st[t]][st[t+1]]++;
  const P=C.map(r=>{const s=r.reduce((a,b)=>a+b,0)||1;return r.map(v=>v/s)});
  let pi=[.25,.25,.25,.25];for(let k=0;k<3000;k++)pi=pi.map((_,j)=>P.reduce((a,row,i)=>a+pi[i]*row[j],0));
  const mu=m.mu,den=f.reduce((a,v)=>a+(v-mu)**2,0),acf=[];
  for(let k=1;k<=48;k++){let a=0;for(let t=0;t<x.length-k;t++){const u=x[t],w=x[t+k];if(Number.isFinite(u)&&Number.isFinite(w))a+=(u-mu)*(w-mu)}acf.push(a/den)}
  M={x,n,mu,sd:m.sd,sk:m.sk,ku:m.ku,th,P,pi,emp:cnt.map(c=>c/n),acf,miss:(x.length-n)/x.length,N:x.length}}

function drawMC(){if(!M)return;const s0=+$("#s0").value,N=+$("#nsim").value,H=+$("#hor").value,step=STEP(),P=M.P;
  const cum=P.map(r=>{let a=0;return r.map(v=>a+=v)}),first=[],hit=Array(H+1).fill(0);
  for(let k=0;k<N;k++){let s=s0,t=0;while(s!==3&&t<H){const u=Math.random();s=cum[s].findIndex(c=>u<=c);if(s<0)s=3;t++}if(s===3){first.push(t);hit[t]++}}
  let a=0;const mc=hit.map(h=>(a+=h)/N*100);
  let v=[0,0,0,0],ab=0;if(s0===3)ab=1;else v[s0]=1;const ex=[ab*100];
  for(let t=1;t<=H;t++){const w=[0,1,2,3].map(j=>v.slice(0,3).reduce((s,x,i)=>s+x*P[i][j],0));ab+=w[3];w[3]=0;v=w;ex.push(ab*100)}
  const tm=first.length?first.reduce((s,x)=>s+x,0)/first.length*step:NaN;
  $("#r-kpis").innerHTML=kpi("P(crítico) Monte Carlo",fmt(mc[H],1)+" %",N+" trayectorias")+kpi("P(crítico) exacta",fmt(ex[H],1)+" %","cálculo analítico")+kpi("Tiempo al primer crítico",Number.isNaN(tm)?"—":fmt(tm,0)+" min","entre trayectorias que lo alcanzan");
  mk("c-mc",{type:"line",data:{labels:mc.map((_,t)=>fmt(t*step/60,1)),datasets:[{label:"Monte Carlo",data:mc,borderColor:css("acc"),borderWidth:2,pointRadius:0},{label:"Exacta",data:ex,borderColor:css("acc2"),borderDash:[6,4],borderWidth:2,pointRadius:0}]},
    options:{scales:{x:{title:{display:true,text:"horas"},ticks:{maxTicksLimit:10}},y:{min:0,max:100,title:{display:true,text:"P(≥1 crítico) %"}}}}})}

/* ===================== AUDITORÍA (resumen_auditoria_fase1.csv) ===================== */
/* Datos de resumen_auditoria_fase1.csv (generado por modules/auditoria_fase1.py).
   Si regeneras la auditoría, actualiza AUD con las filas nuevas. */
const NM={st:"swap-total",sf:"swap-free",mt:"mem-total",up:"server-up"},FULL=86401;
const AUD=[[1,85749,24,1,5.44,"st mt"],[2,86393,24,2,.07,"st sf mt"],[3,86401,24,0,0,"st mt up"],[4,86397,24,1,.04,"st mt up"],[5,86401,24,0,0,"st sf mt up"],[6,86401,24,0,0,"st sf mt up"],[7,86401,24,0,0,"st mt up"],[8,86397,23,1,.04,"st mt"],[9,86401,24,0,0,"st mt up"],[10,86401,24,0,0,"st sf mt up"],[11,86379,23,2,.17,"st"],[12,86401,24,0,0,"st mt up"],[13,86395,24,1,.06,"st sf mt"],[14,86383,24,1,.16,"st up"],[15,86401,24,0,0,"st mt up"],[16,86401,24,0,0,"st mt up"],[17,86401,23,0,0,"st mt up"],[18,86371,24,2,.21,"st mt"],[19,86383,24,1,.16,"st mt"]];
const cont=AUD.filter(r=>r[3]==0).length,maxR=AUD.reduce((a,r)=>r[4]>a[4]?r:a),tot=AUD.reduce((a,r)=>a+r[1],0),lost=AUD.reduce((a,r)=>a+FULL-r[1],0);
$("#i-cortes").textContent=`${19-cont} de 19 servidores tienen interrupciones; la mayor dura ${fmt(maxR[4])} h (system-${maxR[0]}).`;
function drawAud(){
  $("#a-kpis").innerHTML=kpi("Servidores",19,"30 días cada uno")+kpi("Registros totales",fmt(tot,0),"0 nulos · 0 duplicados")+kpi("Series continuas",`${cont} / 19`,"sin cortes: candidatas ideales")+kpi("Corte máximo",fmt(maxR[4])+" h",`system-${maxR[0]}`)+kpi("Muestras perdidas",fmt(lost,0),fmt(lost/(19*FULL)*100,3)+" % del total");
  $("#a-read").innerHTML=`<li>La regularidad es 100 % en todos: el muestreo es cada 30 s; el problema son las <b>interrupciones puntuales</b>, no el reloj.</li><li>system-1 concentra casi toda la pérdida (${fmt(FULL-85749,0)} muestras). Es el caso de prueba para no imputar.</li><li>Servidores continuos: ${AUD.filter(r=>!r[3]).map(r=>r[0]).join(", ")}.</li><li>Columnas constantes (memoria total, swap, server-up) se eliminan: varianza cero no aporta al modelo.</li>`;
  $("#a-tab").innerHTML="<tr><th>Servidor</th><th>Filas</th><th>Cobertura</th><th>Cortes</th><th>Corte máx. (h)</th><th>Columnas constantes</th><th>Estado</th></tr>"+AUD.map(r=>{const e=r[3]==0?'<span class="b ok">Continuo</span>':r[4]>1?'<span class="b r">Corte largo</span>':'<span class="b w">Cortes menores</span>';
    return `<tr><td>system-${r[0]}</td><td>${fmt(r[1],0)}</td><td>${fmt(r[1]/FULL*100,2)} %</td><td>${r[3]}</td><td>${fmt(r[4])}</td><td>${r[5].split(" ").map(k=>NM[k]).join(", ")}</td><td>${e}</td></tr>`}).join("");
  mk("c-aud",{type:"bar",data:{labels:AUD.map(r=>"S"+r[0]),datasets:[{data:AUD.map(r=>r[4]),backgroundColor:AUD.map(r=>r[3]==0?css("ok"):r[4]>1?css("bad"):css("warn")),borderRadius:4}]},
    options:{plugins:{legend:{display:false},tooltip:{callbacks:{afterLabel:c=>AUD[c.dataIndex][3]+" corte(s)"}}},scales:{y:{title:{display:true,text:"horas"}}}}});
}

/* ===================== SECCIONES QUE DEPENDEN DE LOS DATOS ===================== */
function drawTel(){if(!RAW)return;
  const avg=v=>{const c=col(v);return c&&c.length?mean(fin(c)):NaN};
  $("#t-kpis").innerHTML=kpi("Registros",fmt(RAW.r.length,0),"filas en el CSV")+kpi("Carga media (load-1m)",fmt(avg("load-1m"),3),"promedio de 1 min")+kpi("CPU media (núcleos)",fmt(avg("cpu_active_cores"),2),"núcleos activos")+kpi("Memoria media",fmt(avg("mem_util_ratio"),3),"fracción utilizada")+kpi("Temperatura media",fmt(avg("sys-thermal"),2),"sensor sys-thermal");
  const tm=$("#tmetric").value,x=col(tm);if(!x)return;const idx=ds(x.length);
  mk("c-tel",{type:"line",data:{labels:idx.map(hr),datasets:[{label:tm,data:idx.map(t=>Number.isNaN(x[t])?null:x[t]),borderColor:css("acc"),borderWidth:1.5,pointRadius:0,spanGaps:false}]},
    options:{plugins:{legend:{display:false}},interaction:{mode:"index",intersect:false},scales:{x:{title:{display:true,text:"horas"},ticks:{maxTicksLimit:12}},y:{title:{display:true,text:tm}}}}})}

function drawStats(){if(!RAW)return;
  const ok=VARS.filter(v=>col(v));
  $("#t-mom").innerHTML="<tr><th>Variable</th><th>Media (μ)</th><th>Mediana</th><th>Varianza (σ²)</th><th>Desv. est. (σ)</th><th>Asimetría</th><th>Curtosis (exceso)</th></tr>"+ok.map(v=>{const m=mom(fin(col(v)));return `<tr><td>${v}</td><td>${fmt(m.mu,4)}</td><td>${fmt(m.med,4)}</td><td>${fmt(m.vr,4)}</td><td>${fmt(m.sd,4)}</td><td>${fmt(m.sk,3)}</td><td>${fmt(m.ku,3)}</td></tr>`}).join("");
  const C=ok.map(a=>ok.map(b=>corr(col(a),col(b))));
  $("#t-corr").innerHTML="<tr><th></th>"+ok.map(v=>`<th>${v}</th>`).join("")+"</tr>"+C.map((r,i)=>`<tr><td>${ok[i]}</td>`+r.map(v=>`<td style="${heat(v,"acc")}">${fmt(v,3)}</td>`).join("")+"</tr>").join("");
  const f=fin(col(avar())),B=50;let lo=Infinity,hi=-Infinity;for(const v of f){if(v<lo)lo=v;if(v>hi)hi=v}
  const w=(hi-lo)/B||1,cnts=Array(B).fill(0);for(const v of f)cnts[Math.min(B-1,Math.floor((v-lo)/w))]++;
  mk("c-hist",{type:"bar",data:{labels:cnts.map((_,i)=>fmt(lo+(i+.5)*w,3)),datasets:[{label:"frecuencia",data:cnts,backgroundColor:css("acc2"),borderRadius:2,barPercentage:1,categoryPercentage:1}]},
    options:{plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:avar()}},y:{title:{display:true,text:"observaciones"}}}}});
  mk("c-acf",{type:"bar",data:{labels:M.acf.map((_,k)=>k+1),datasets:[{label:"ρk",data:M.acf,backgroundColor:css("acc"),borderRadius:2}]},
    options:{plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:"rezago k (pasos)"}},y:{min:-1,max:1}}}})}

function drawGauss(){if(!RAW)return;
  const ok=VARS.filter(v=>col(v));
  $("#t-jb").innerHTML="<tr><th>Variable</th><th>Estadístico JB</th><th>p-value</th><th>¿Gaussiana? (α=5%)</th></tr>"+ok.map(v=>{const r=jb(fin(col(v)));return `<tr><td>${v}</td><td>${fmt(r.J,2)}</td><td>${r.p.toExponential(2)}</td><td>${r.p>.05?"Sí":"No"}</td></tr>`}).join("");
  $("#t-adf").innerHTML="<tr><th>Variable</th><th>Estadístico τ</th><th>Valor crítico 5 %</th><th>¿Estacionaria? (α=5%)</th></tr>"+ok.map(v=>{const t=adf(fin(col(v)));return `<tr><td>${v}</td><td>${fmt(t,3)}</td><td>−2.86</td><td>${t<-2.86?"Sí":"No"}</td></tr>`}).join("");
  const f=fin(col(avar())),Bk=blocks(f,5),means=Bk.map(mean),gm=mean(f),vm=mom(means).vr,vs=mom(f).vr,erg=vm<vs/10;
  mk("c-erg",{type:"bar",data:{labels:Bk.map((_,i)=>"Bloque "+(i+1)),datasets:[{label:"media del bloque",data:means,backgroundColor:css("acc"),borderRadius:4},{type:"line",label:"media global",data:Bk.map(()=>gm),borderColor:css("bad"),borderDash:[6,4],pointRadius:0,borderWidth:2}]},
    options:{scales:{y:{title:{display:true,text:avar()}}}}});
  $("#erg-read").innerHTML=`Varianza de las medias de bloque: <b>${fmt(vm,6)}</b>, frente a σ²/10 = <b>${fmt(vs/10,6)}</b>.<br><br>${erg?"<b>Conclusión empírica:</b> fuerte ergodicidad en la media: las medias de los bloques son estables y el promedio temporal representa al proceso.":"<b>Conclusión empírica:</b> posible falta de ergodicidad en la media: las medias de los bloques varían demasiado."}`}

function drawMarkov(){if(!M)return;const th=M.th,P=M.P;
  $("#m-kpis").innerHTML=kpi("Observaciones válidas",fmt(M.n,0),fmt(M.miss*100,1)+" % huecos excluidos")+kpi("Umbral P50",fmt(th[0],3),"Normal / Moderado")+kpi("Umbral P85",fmt(th[1],3),"Moderado / Alto")+kpi("Umbral P95",fmt(th[2],3),"Alto / Crítico")+kpi("Frecuencia de crítico",fmt(M.emp[3]*100,1)+" %","de las observaciones válidas");
  $("#m-umb").innerHTML=[`Normal: ≤ ${fmt(th[0],3)}`,`Moderado: ${fmt(th[0],3)} – ${fmt(th[1],3)}`,`Alto: ${fmt(th[1],3)} – ${fmt(th[2],3)}`,`Crítico: > ${fmt(th[2],3)}`].map((t,i)=>`<li><span class="dot" style="background:${css(SC[i])}"></span>${t}</li>`).join("");
  const idx=ds(M.x.length),line=(v,c)=>({data:idx.map(()=>v),borderColor:css(c),borderDash:[5,4],borderWidth:1,pointRadius:0});
  mk("c-ser",{type:"line",data:{labels:idx.map(hr),datasets:[{label:avar(),data:idx.map(t=>Number.isNaN(M.x[t])?null:M.x[t]),borderColor:css("acc"),borderWidth:1.5,pointRadius:0,spanGaps:false},{label:"P50",...line(th[0],"s1")},{label:"P85",...line(th[1],"s2")},{label:"P95",...line(th[2],"s3")}]},
    options:{interaction:{mode:"index",intersect:false},scales:{x:{title:{display:true,text:"horas"},ticks:{maxTicksLimit:12}}}}});
  $("#m-p").innerHTML="<tr><th>De \\ A</th>"+ST.map(s=>`<th>${s}</th>`).join("")+"<th>Permanencia</th></tr>"+P.map((r,i)=>`<tr><td><span class="dot" style="background:${css(SC[i])}"></span>${ST[i]}</td>`+r.map(v=>`<td style="${heat(v,"acc")}">${fmt(v,3)}</td>`).join("")+`<td>${r[i]<1?fmt(1/(1-r[i]),1)+" pasos ≈ "+fmt(STEP()/(1-r[i]),0)+" min":"—"}</td></tr>`).join("");
  mk("c-pi",{type:"bar",data:{labels:ST,datasets:[{label:"π estacionaria",data:M.pi,backgroundColor:css("acc2"),borderRadius:4},{label:"Frecuencia empírica",data:M.emp,backgroundColor:css("mut"),borderRadius:4}]}})}

function drawSeries(){if(!RAW)return;
  const f=fin(col(avar())),P=PER();if(!f.length)return;
  if(f.length<2*P){$("#s-kpis").innerHTML=kpi("Aviso","Serie demasiado corta",`se necesitan al menos ${2*P} muestras`);return}
  const d=decompose(f,P),vO=mom(f).vr,vT=mom(fin(d.trend)).vr,vS=mom(d.seas).vr,vR=mom(fin(d.resid)).vr;
  $("#s-kpis").innerHTML=kpi("Var(original)",fmt(vO,4),"σ² muestral")+kpi("Var(tendencia)",fmt(vT,4),"media móvil centrada")+kpi("Var(estacionalidad)",fmt(vS,4),`ciclo de ${fmt(P*STEP()/60,0)} h`)+kpi("Var(residuo)",fmt(vR,4),"perturbación aleatoria");
  $("#s-read").innerHTML=`Como fracción de la varianza original (las partes no son exactamente ortogonales): tendencia <b>${fmt(vT/vO*100,1)} %</b>, estacionalidad <b>${fmt(vS/vO*100,1)} %</b>, residuo <b>${fmt(vR/vO*100,1)} %</b>. ${vS>vT*.1?"Hay un componente estacional intradiario fuerte que el modelo debe capturar.":"El componente estacional es pequeño frente a la tendencia."}`;
  const idx=ds(f.length);
  mk("c-dec",{type:"line",data:{labels:idx.map(hr),datasets:[{label:"Original",data:idx.map(t=>d.orig[t]),borderColor:css("mut"),borderWidth:1,pointRadius:0,spanGaps:false},{label:"Tendencia",data:idx.map(t=>Number.isNaN(d.trend[t])?null:d.trend[t]),borderColor:css("s3"),borderWidth:2,pointRadius:0,spanGaps:false}]},
    options:{interaction:{mode:"index",intersect:false},scales:{x:{title:{display:true,text:"horas"},ticks:{maxTicksLimit:12}}}}});
  const pi=ds(d.pattern.length,600);
  mk("c-seas",{type:"line",data:{labels:pi.map(hr),datasets:[{label:"Estacionalidad",data:pi.map(t=>d.pattern[t]),borderColor:css("acc2"),borderWidth:2,pointRadius:0}]},
    options:{plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:"hora del día"},ticks:{maxTicksLimit:12}}}}});
  const ir=ds(f.length);
  mk("c-res",{type:"line",data:{labels:ir.map(hr),datasets:[{label:"Residuo",data:ir.map(t=>Number.isNaN(d.resid[t])?null:d.resid[t]),borderColor:css("acc"),borderWidth:1,pointRadius:0,spanGaps:false}]},
    options:{plugins:{legend:{display:false}},scales:{x:{title:{display:true,text:"horas"},ticks:{maxTicksLimit:10}}}}})}

/* ===================== CARGA DE DATOS ===================== */
function demo(){let s=42;const rnd=()=>(s=(s*1664525+1013904223)>>>0)/4294967296,R=[];let e=0;
  for(let t=0;t<2880;t++){const d=Math.sin(2*Math.PI*(t%96)/96-1.6);e=.85*e+.24*(rnd()+rnd()+rnd()-1.5);const sp=rnd()<.012?rnd()*1.3:0;
    const hole=t>=1200&&t<1221,L=Math.max(.02,.45+.25*d+e+sp),cpu=Math.min(8,Math.max(.1,1+2.5*L)),mem=Math.min(1,Math.max(0,.55+.08*d+.04*e)),th=40+7*L+1.5*rnd();
    R.push(hole?["","","",""]:[L,cpu,mem,th].map(v=>v.toFixed(5)))}
  return{h:VARS,r:R}}
function setRaw(raw,demoFlag,name){RAW=raw;cache={};isDemo=demoFlag;$("#src").textContent=name;
  const ok=raw.h.filter((c,i)=>!RE_NO.test(c)&&raw.r.slice(0,60).some(r=>Number.isFinite(parseFloat(r[i]))&&r[i]!==""));
  for(const id of ["#metric","#tmetric"]){const s=$(id),prev=s.value;s.innerHTML=ok.map(c=>`<option>${c}</option>`).join("");
    s.value=ok.includes(prev)?prev:(ok.includes("load-1m")?"load-1m":ok[0])}
  MAIN.dataset.loaded="1";$("#empty").hidden=true;$("#demo-note").hidden=!demoFlag;renderAll()}
const EMPTY_TXT=`Carga <b>system-N_clean_15min.csv</b> (salida de la Fase 2) o arrastra el archivo aquí.<br>Si abres el proyecto con un servidor local desde su carpeta raíz, se carga solo. Todo se calcula en tu navegador; nada se sube a ningún servidor.`;
function showEmpty(msg){RAW=null;cache={};M=null;MAIN.dataset.loaded="0";const e=$("#empty");e.hidden=false;
  e.innerHTML=(msg?`<div style="margin-bottom:8px"><b>${msg}</b></div>`:"")+EMPTY_TXT;$("#src").textContent="";$("#demo-note").hidden=true}
async function loadServer(){const fn=`${$("#srv").value}_clean_${$("#res").value}.csv`;
  for(const b of ["../data/processed/","data/processed/"]){try{const r=await fetch(b+fn);if(r.ok){const t=await r.text();if(!t.startsWith("<")){setRaw(parseCSV(t),false,fn+" (carga automática)");return}}}catch(_){}}
  showEmpty(`No se pudo leer ${fn} desde data/processed/. Sube el CSV aquí, o abre el proyecto con un servidor local (python -m http.server desde la carpeta raíz).`)}

function renderAll(){if(!RAW)return;compute();drawTel();drawStats();drawGauss();drawMarkov();drawSeries();drawMC()}

/* ===================== EVENTOS ===================== */
$("#file").onchange=e=>{const f=e.target.files[0];f&&f.text().then(t=>setRaw(parseCSV(t),false,f.name))};
$("#demo").onclick=()=>setRaw(demo(),true,"Datos demo (sintéticos)");
$("#metric").onchange=()=>renderAll();
$("#tmetric").onchange=()=>drawTel();
$("#srv").onchange=()=>loadServer();
$("#res").onchange=()=>loadServer();
["s0","nsim","hor"].forEach(id=>$("#"+id).oninput=drawMC);
const dz=$("#empty");dz.ondragover=e=>{e.preventDefault();dz.classList.add("over")};dz.ondragleave=()=>dz.classList.remove("over");
dz.ondrop=e=>{e.preventDefault();dz.classList.remove("over");const f=e.dataTransfer.files[0];f&&f.text().then(t=>setRaw(parseCSV(t),false,f.name))};
$("#theme").onclick=()=>{const r=document.documentElement,cur=r.dataset.theme||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light");
  r.dataset.theme=cur==="dark"?"light":"dark";drawAud();renderAll()};

/* Resaltado de la sección visible en la barra de navegación */
const io=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("on",a.getAttribute("href")==="#"+e.target.id))}),{rootMargin:"-35% 0px -60% 0px"});
document.querySelectorAll("main section").forEach(s=>io.observe(s));

drawAud();
loadServer();
