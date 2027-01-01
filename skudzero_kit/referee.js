// the friend's engine as referee + player, one JSON request per line on stdin
// usage: node referee.js n1.bin [path to your site's static folder, which has ai/ai-relaxed.wasm and ai/nets/]
const fs=require('fs');const path=require('path');const base=(process.argv[3]||path.join(__dirname,'static'))+'/';const readline=require('readline');
const STEPS=[];for(let dx=-6;dx<=6;dx++)for(let dy=-6;dy<=6;dy++){const m=Math.abs(dx)+Math.abs(dy);if(m>=1&&m<=6)STEPS.push([dx,dy]);}
const AR=[[0,1],[1,1],[1,0],[1,-1],[0,-1],[-1,-1],[-1,0],[-1,1]];const pt=p=>[p%17-8,Math.floor(p/17)-8];
function desc(a){const pl=Math.floor(a/289),[x,y]=pt(a%289);if(pl<84)return `M ${x} ${y} ${x+STEPS[pl][0]} ${y+STEPS[pl][1]}`;if(pl<87)return `A ${pl-76} ${x} ${y}`;if(pl===87)return `X ${x} ${y}`;if(pl<96)return `B ${x} ${y} ${x+AR[pl-88][0]} ${y+AR[pl-88][1]}`;if(pl<104)return `P ${pl-96} ${x} ${y}`;if(pl<110)return `O ${pl-104}`;return pl===110?'S':'Q';}
(async()=>{
 const net=process.argv[2]||'n1.bin';
 const {instance}=await WebAssembly.instantiate(fs.readFileSync(base+'ai/ai-relaxed.wasm'),{env:{exp:Math.exp,log:Math.log,pow:Math.pow,cos:Math.cos,tanh:Math.tanh}});const x=instance.exports;
 const nb=fs.readFileSync(base+'ai/nets/'+net); {const p=x.ai_alloc(nb.length); new Uint8Array(x.memory.buffer,p,nb.length).set(nb); const e=x.ai_load(p,nb.length); x.ai_release(p); if(e) throw new Error('net load '+e);}
 const ints=(q,n)=>Array.from(new Int32Array(x.memory.buffer,q,n));
 const st=()=>{const p=x.ai_alloc(512),n=x.ai_state(p),b=Array.from(new Uint8Array(x.memory.buffer,p,n));x.ai_release(p);return b;};
 const legal=()=>ints(x.ai_actions(),x.ai_legal());
 let acts=[]; const reset=()=>{x.ai_new(8,9,10,11,8,9,10,11);for(const a of acts)if(!x.ai_play(a))throw new Error('replay failed');};
 const info=()=>{const b=st(); let mid=[0,0]; if(b[314]===3){const v=ints(x.ai_actions(),x.ai_view()); mid=[v[0],v[1]];} return {toMove:b[313],phase:['opening','main','bonus','over'][b[314]],turn:b[317]+256*b[318],winner:b[319]?b[319]-2:null,reason:b[320],mid};};
 const out=o=>process.stdout.write(JSON.stringify(o)+'\n');
 const rl=readline.createInterface({input:process.stdin});
 for await (const line of rl){ let m; try{ m=JSON.parse(line); }catch(e){continue;}
  try{
   if(m.cmd==='new'){ acts=[]; reset(); const L=legal(); const a=L.find(a=>desc(a)===`O ${m.op}`); x.ai_play(a); acts.push(a); out({ok:true,...info()}); }
   else if(m.cmd==='legal'){ out({ok:true,legal:legal().map(desc)}); }
   else if(m.cmd==='play'){ const L=legal(); const a=L.find(a=>desc(a)===m.desc); if(a===undefined){out({ok:false,error:'illegal '+m.desc});continue;} x.ai_play(a); acts.push(a); out({ok:true,...info()}); }
   else if(m.cmd==='think'){ reset(); x.ai_style(0); if(!x.ai_begin(m.seed||1)){out({ok:false,error:'nothing to search'});continue;} let done=0,before; const t=Date.now(); do{before=done; done=x.ai_search(m.visits,2);}while(done>before&&done<m.visits); const a=x.ai_choose(); reset(); out({ok:true,desc:desc(a),visits:done,sec:(Date.now()-t)/1000}); }
   else if(m.cmd==='info'){ out({ok:true,...info()}); }
  }catch(e){ out({ok:false,error:String(e)}); }
 }
})();
