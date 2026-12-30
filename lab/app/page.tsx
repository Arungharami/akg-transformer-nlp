'use client'
import {useState,useEffect} from 'react'
import {scaleLinear} from 'd3-scale'
import diag from '../../results/pilot/v4/diagnostics.json'
import matched from '../../results/pilot/v4/matched.json'
import study from '../../results/pilot/v4/study.json'

type Score={macro_f1:number,accuracy:number,n:number,escalations?:number,fixed?:number,harmed?:number,both_right?:number,both_wrong?:number}
type Time={mean:number,p95:number,ci95:number[]}
type Row={kind:string,requested:number,achieved:number,changed_inputs:number,policies:Record<string,Score>,calibration:{ece:number},timing?:{methods:Record<string,Time>,gate_ms:number},comparisons?:Record<string,{ci95:number[]}>}
const data:Record<string,Row>=study.conditions
const labels:Record<string,string>={nb:'Naive Bayes',svm:'Character SVM',four:'Four outcomes',ridge:'Ridge',confidence:'Confidence',uncertainty_only:'No lexical features',entropy:'Entropy',margin:'Margin',random:'Random'}
const labs=['Tokenization','Transformer layers','Model comparison','Corruption','Uncertainty','Gain & harm','Hardware','Break-even','Pareto frontier','Deployment']
const pct=(x:number)=> (100*x).toFixed(2)+'%'
const clean=data.clean, base=clean.timing!.methods
function save(name:string,body:string){
 const url=URL.createObjectURL(new Blob([body],{type:name.endsWith('csv')?'text/csv':'application/json'}))
 const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
function slider(label:string,value:number,set:(n:number)=>void,max=100,min=0,step=1){
 return <label>{label} · {value}<input type="range" value={value} min={min} max={max} step={step} onChange={e=>set(Number(e.target.value))}/></label>
}
function bar(name:string,x:number){
 return <div key={name}>{name} <strong className="float-right">{pct(x)}</strong><div className="track"><div style={{width:pct(x)}}/></div></div>
}
function Flow({on}:{on:boolean}){
 return <figure><small>Sequential inference · simulation</small>
 <svg viewBox="0 0 440 238" role="img" aria-label={on?'Escalate to second model':'Accept first model'}>
 <path d="M22 65H418M222 65V182H414" stroke="#466479" fill="none" strokeWidth="2"/>
 <path className="pulse" d={on?'M22 65H222V182H414':'M22 65H418'} fill="none" stroke="#66e8ce" strokeWidth="3"/>
 {['Input','Model A','Gate','Accept','Model B','Revise'].map((s,i)=>{
 const active=i<3||(i===3?!on:on),x=[26,120,222,396,310,396][i],y=i<4?65:182
 return <g key={s}><circle cx={x} cy={y} r={i===2?23:13} stroke={active?'#66e8ce':'#7691aa'} strokeWidth="2" fill={active?'#10665f':'#102c42'}/><text x={x} y={y+42} fill="white" fontSize="15" textAnchor="middle">{s}</text></g>})}</svg>
 <strong>{on?'Invoke model B':'Keep model A'}</strong></figure>
}
export default function Page(){
 const [condition,setCondition]=useState<'clean'|'repeat'|'delete'|'swap'>('repeat')
 const [dark,theme]=useState(false),[lab,L]=useState(3),[key,K]=useState('clean'),[method,M]=useState('four')
 const [gain,G]=useState(18),[harm,H]=useState(4),[cut,C]=useState(5),[budget,B]=useState(4),[step,S]=useState(0),[playing,P]=useState(false)
 const [text,T]=useState('My card was declined'),[example,E]=useState(0),[layer,A]=useState(0),[temp,U]=useState(1)
 const [first,F]=useState(+base.nb.mean.toFixed(3)),[extra,X]=useState(+base.svm.mean.toFixed(3)),[gate,R]=useState(+clean.timing!.gate_ms.toFixed(3)),[rate,Q]=useState(25)
 const [query,J]=useState(''),[sort,Z]=useState('f1'),[min,V]=useState(85),[stress,D]=useState(false)
 const row=data[key],s=row.policies[method],four=row.policies.four, timing=data[stress?'swap30':'clean'].timing!.methods
 const cost=first+gate+extra, on=gain-harm>=cut&&cost<=budget, tokens=text.trim().match(/\b\w\w+\b/g)||[]
 const trace=[tokens.length+' word features in the input sketch','Assume correction '+gain+'% and harm '+harm+'%','Net gain '+(gain-harm)+' points vs minimum '+cut,'Projected escalation '+cost.toFixed(3)+' ms vs '+budget+' ms',first+gate>budget?'Base exceeds budget · abstain':on?'Escalate':gain-harm<cut?'Accept · insufficient gain':'Accept · fallback exceeds budget']
 useEffect(()=>{if(playing){const t=setTimeout(()=>step<4?S(step+1):P(false),850);return ()=>clearTimeout(t)}},[step,playing])
 useEffect(()=>{if(location.pathname.includes('decision-studio'))document.getElementById('studio')?.scrollIntoView()},[])
 const records=Object.entries(data).flatMap(([condition,r])=>Object.entries(r.policies).map(([m,v])=>({condition,model:labels[m],f1:v.macro_f1,accuracy:v.accuracy,calls:v.escalations??null,mean_ms:r.timing?.methods[m]?.mean??null}))).filter(v=>(v.model+' '+v.condition).toLowerCase().includes(query.toLowerCase())).sort((a,b)=>sort==='calls'?(b.calls??-1)-(a.calls??-1):sort==='cost'?(a.mean_ms??Infinity)-(b.mean_ms??Infinity):b.f1-a.f1)
 const layerText=['Map token IDs and position into vectors.','Attention combines context from other positions.','A feed-forward network transforms each position.','Residual connections and normalization stabilize the hidden state.','The classifier projects a pooled representation into intent scores.']
 const pr=1/(1+Math.exp(-2/temp)),sim=first+gate+rate/100*extra
 const choices=Object.keys(timing).filter(k=>data[stress?'swap30':'clean'].policies[k].macro_f1>=min/100&&timing[k].p95<=budget).sort((a,b)=>timing[a].mean-timing[b].mean)
 const scale=scaleLinear().domain([0,Math.max(...Object.values(timing).map(t=>t.mean))]).range([35,310])
 return <main className={dark?'dark':''}>
 <header><a href="/" className="flex gap-2 items-center"><svg style={{width:36}} viewBox="0 0 36 36" aria-hidden="true"><path d="M2 6H34L25 15H18V32L9 23V15Z" fill="#008c82"/><path d="M22 19H32L22 29Z" fill="#246bfd"/></svg><b>TransformerBench AI</b></a>
 <nav><a href="#research">Research</a><a href="#studio">Decision Studio</a><a href="#labs">Live lab</a><a href="#results">Results</a><a href="#status">Publications</a><a href="https://github.com/Arungharami/akg-transformer-nlp">GitHub ↗</a><button onClick={()=>theme(!dark)}>{dark?'Light':'Dark'}</button></nav></header>
 <div className="hero"><section className="grid lg:grid-cols-2 gap-10 items-center"><div><small>TAIF / 04   ·   Intelligence beyond accuracy</small><h1>When Should AI Think Again?</h1><p>Explore when a second model is worth the additional time, and when it changes a correct prediction into a mistake.</p><div className="line"><a className="cta" href="#labs">Explore intelligence lab ↓</a><a href="#results">View research evidence ↗</a></div></div>
 <div><Flow on={on}/><div className="mt-4">{slider('Assumed correction probability (%)',gain,G,100-harm)}</div></div></section></div>
 <section id="research"><small>01 / Measured · BANKING77 · internal pilot</small><h2>Count both sides of a second opinion.</h2>
 <div className="grid md:grid-cols-3 gap-4">{['nb','four','svm'].map(k=><article key={k}><small>{labels[k]}</small><h2>{pct(clean.policies[k].macro_f1)}</h2>Macro F1 · {base[k].mean.toFixed(2)} ms mean</article>)}</div>
 <p>Of {clean.policies.four.escalations} escalations, {clean.policies.four.fixed} fixed errors and {clean.policies.four.harmed} introduced errors. Direct SVM was faster and scored higher. These are classical CPU models. Transformer training is pending.</p></section>
 <section id="stability"><small>Stress test / Router sensitivity</small>
 <h2>How much can one split change?</h2>
 <div className="grid md:grid-cols-2 gap-6"><article>
 <label>Fixed base models · change the input condition<select value={condition} onChange={e=>setCondition(e.target.value as typeof condition)}><option value="clean">Clean</option><option value="repeat">Repeat 30%</option><option value="swap">Swap 30%</option><option value="delete">Delete 30%</option></select></label>
 {diag[condition].map(v=>bar('Split '+v.split_seed+' · '+v.calls+' calls',v.calls/clean.policies.four.n))}
 </article><aside><h3>Same examples, different routing decisions</h3><p>Each bar shows the share of requests sent to the second classifier. Only the allocation of router fitting and tuning examples varied. These are exploratory sensitivity checks.</p>
 <h3>What if both policies got 250 calls?</h3><p>On repeated characters at 30%, the offline top-250 replay gives {pct(matched.repeat30['250'].four.macro_f1)} F1 for four outcomes and {pct(matched.repeat30['250'].confidence.macro_f1)} for confidence. Both policies need the full batch for this comparison.</p>
 <a className="underline" download href="/sensitivity.svg">Download split sensitivity figure (SVG)</a></aside></div></section>
 <section id="studio"><small>02 / Educational simulation</small><h2>AI Decision Studio</h2>
 <p>No prediction service is connected. Text stays in your browser and changes only the word count. You supply the outcome probabilities. Costs start at rounded clean CPU means.</p>
 <div className="grid lg:grid-cols-[1fr_1.5fr_1fr] gap-4"><aside><label>Input sketch<input value={text} onChange={e=>T(e.target.value)}/></label>
 {slider('Correction %',gain,G,100-harm)}{slider('Harm %',harm,H,100-gain)}{slider('Minimum gain (points)',cut,C)}{slider('Latency limit (ms)',budget,B,10,.1,.1)}</aside>
 <div><Flow on={on}/><div className="line mt-4"><button onClick={()=>{S(0);P(true)}}>Run simulation</button><button onClick={()=>P(false)}>Pause</button><button onClick={()=>S(Math.max(0,step-1))}>Back</button><button onClick={()=>S(Math.min(4,step+1))}>Next</button><button onClick={()=>{P(false);S(0)}}>Restart</button></div></div>
 <article aria-live="polite"><small>Step {step+1} / 5</small>{trace.slice(0,step+1).map(t=><p key={t}>{t}</p>)}<button onClick={()=>save('simulation.json',JSON.stringify({mode:'simulation',trace,first,gate,extra}))}>Export trace</button></article></div>
 <p>Model A {first} ms → gate {gate} ms → optional B {extra} ms. Change costs in Break-even. Memory feasibility is unverified.</p></section>
 <section id="labs"><small>03 / Experiment workbench</small><h2>Ten ways to inspect the decision</h2>
 <div className="line mb-6">{labs.map((l,i)=><button key={l} aria-pressed={lab===i} onClick={()=>L(i)}>{i+1} · {l}</button>)}</div>
 <article><h3>{labs[lab]}</h3>
 {lab>=2&&lab<=5&&<label>Recorded condition<select value={key} onChange={e=>K(e.target.value)}>{Object.keys(data).map(k=><option key={k}>{k}</option>)}</select></label>}
 {lab===0&&<><label>Authored example<select onChange={e=>E(+e.target.value)} value={example}>{study.examples.map((e,i)=><option key={i} value={i}>{e.text}</option>)}</select></label>
 <p>Word TF-IDF · {study.examples[example].tokens.length} analyzer tokens. Numbers are training vocabulary indices. Transformer subwords are pending.</p><div className="line">{study.examples[example].tokens.map(([t,id],i)=><code key={i}>{t} [{id??'unknown'}]</code>)}</div></>}
 {lab===1&&<>{slider('Encoder schematic · stage',layer,A,4)}<p>{layerText[layer]}</p></>}
 {lab===2&&<>{Object.keys(labels).map(k=>bar(labels[k],row.policies[k].macro_f1))}<p>Macro F1 at full coverage. Random matches the four-outcome call count.</p></>}
 {lab===3&&<><label>Policy<select value={method} onChange={e=>M(e.target.value)}>{Object.keys(labels).map(k=><option key={k} value={k}>{labels[k]}</option>)}</select></label>
 {bar('Clean F1',clean.policies[method].macro_f1)}{bar('Selected F1',s.macro_f1)}{bar('Calls / inputs',(s.escalations??0)/s.n)}
 <p>{row.changed_inputs} changed inputs · requested {pct(row.requested)}, achieved {pct(row.achieved)} of eligible units. Static policies have zero extra calls. Edits may change intent.</p></>}
 {lab===4&&<>{bar('Observed first-stage ECE',row.calibration.ece)}{slider('Illustrative temperature',temp,U,5,.1,.1)}{bar('Toy confidence for logits [2, 0]',pr)}</>}
 {lab===5&&<>{(['fixed','harmed','both_right','both_wrong'] as const).map(k=>bar(k+' · '+four[k],four[k]!/four.escalations!))}<p>Denominator is {four.escalations} escalations. Net correct change {four.fixed!-four.harmed!}.</p></>}
 {[6,8,9].includes(lab)&&<label>CPU profile<select value={+stress} onChange={e=>D(!!+e.target.value)}><option value="0">Clean</option><option value="1">Swap 30%</option></select></label>}
 {lab===6&&<><p>{study.cpu} · warm batch 1 · GPU pending</p>{Object.entries(timing).map(([k,v])=><p key={k}>{labels[k]} · mean {v.mean.toFixed(3)} ms (approx. 95% CI {v.ci95.map(x=>x.toFixed(3)).join(' – ')}) · p95 {v.p95.toFixed(3)} ms</p>)}</>}
 {lab===7&&<>{slider('First model ms',first,F,5,0,.001)}{slider('Gate ms',gate,R,3,0,.001)}{slider('Second model ms',extra,X,8,.001,.001)}{slider('Escalation %',rate,Q)}
 <p>Simulation · cascade {sim.toFixed(3)} ms vs direct {extra} ms. {first+gate>=extra?'No rate can save mean time.':'Savings require a rate below '+pct((extra-first-gate)/extra)}</p></>}
 {lab===8&&<><p>Mean ms → · Macro F1 ↑ · green indicates no other measured option is faster and at least as accurate.</p>
 <svg style={{maxWidth:510}} viewBox="0 0 430 205">{Object.entries(timing).map(([k,t])=>{
 const scores=data[stress?'swap30':'clean'].policies,f=scores[k].macro_f1,dom=Object.keys(timing).some(j=>timing[j].mean<t.mean&&scores[j].macro_f1>=f)
 return <g key={k} transform={'translate('+scale(t.mean)+','+(180-(f-.65)*630)+')'}><circle r={6} fill={dom?'#cc7a00':'#138a64'}/><text x="10" y="5" fill="currentColor" fontSize="12">{k} {t.mean.toFixed(2)} / {pct(f)}</text></g>})}</svg></>}
 {lab===9&&<>{slider('Minimum F1 (%)',min,V)}{slider('Maximum p95 ms',budget,B,10,.1,.1)}<p>Fastest qualifying measured option · {labels[choices[0]]??'None'}. Verify memory and deployment workload independently.</p></>}
 </article></section>
 <section id="results"><small>04 / Exploratory evidence · seed {study.seed}</small><h2>Inspect every condition</h2>
 <p>Search by policy or edit, for example “repeat30”. Dashes indicate an unmeasured latency or an inapplicable count. The official test remains sealed.</p>
 <div className="line"><input aria-label="Search evidence" value={query} onChange={e=>J(e.target.value)} placeholder="Search evidence"/><select aria-label="Sort" value={sort} onChange={e=>Z(e.target.value)}><option value="f1">Highest F1</option><option value="calls">Most calls</option><option value="cost">Fastest mean</option></select>
 <button onClick={()=>save('records.csv',['condition,model,f1,accuracy,calls,mean_ms',...records.map(v=>Object.values(v).join(','))].join('\n'))}>CSV</button><button onClick={()=>save('records.json',JSON.stringify(records))}>JSON</button></div>
 <div className="overflow-auto max-h-96 mt-4" tabIndex={0}><table><thead><tr>{['Condition','Policy','Macro F1','Accuracy','Extra calls','Mean ms'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>{records.map(v=><tr key={v.condition+v.model}><td>{v.condition}</td><td>{v.model}</td><td>{pct(v.f1)}</td><td>{pct(v.accuracy)}</td><td>{v.calls??'—'}</td><td>{v.mean_ms?.toFixed(3)??'—'}</td></tr>)}</tbody></table>{!records.length&&<p>No matching results.</p>}</div>
 <details><summary>Reproduction and paired intervals</summary><pre>python -m experiments.v4 --input data/raw/banking77-train.csv --output results/local-replication</pre><pre>{JSON.stringify({thresholds:study.thresholds,clean:clean.comparisons,swap30:data.swap30.comparisons},null,2)}</pre></details></section>
 <footer id="status"><small>Research status</small><p>TransformerBench AI research team · authorship under review. Exploratory software and results. No publication or independent validation claimed.</p></footer></main>
}
