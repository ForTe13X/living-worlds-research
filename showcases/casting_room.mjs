// SPDX-License-Identifier: MIT
// One renderer, two registered cameras, no dependency on a local server.
import * as T from 'three';
import {sheetSize,saveStill,expose} from './casting_still.mjs';
import {theatreSet} from './casting_theatre.mjs';
import {lightFibres} from './muse_fibres.mjs';
import {openStage,stageRenderer,unpackModel} from './muse_stage.mjs';
import {studioLighting,studioMaterials} from './muse_turns.mjs';

const $=id=>document.getElementById(id),view=$('stage'),message=$('status');
const cast=JSON.parse($('players').textContent);
const locations={theatre:'theatre',garden:'glasshouse',passage:'passage'};
const venues=Object.fromEntries(Object.keys(locations).map(k=>[k,JSON.parse($(k).textContent)]));
const {clamp,degToRad:rad}=T.MathUtils;
const mark=(button,value)=>button.setAttribute('aria-pressed',String(value));
const el=(kind,text='')=>Object.assign(document.createElement(kind),{textContent:text});
const code=i=>String(i+1).padStart(2,'0');
const sheet=['portrait','figure','tailor',...Object.keys(venues)];
const ruler= Math.max(1.94,...cast.map(r=>(r.height+(r.hat==='fedora'?11:5))/100));
const state={current:0,pin:null,frame:61.5,mode:'portrait',yaw:0,pitch:0,zoom:1,rig:false,clay:false,eyewear:false,lighting:false,hero:false};
const members=[],lights=new Map();
const scenery=new Map();
let speed=1;
let renderer,ready=false,pending=false,loading=false,playing=false,last=0;

function selections(){
  return state.pin===null?[state.current]:[state.pin,state.current];
}
function share(){
  const t=Math.min(144,Math.round(state.frame*4)/4);
  const pin=state.pin===null?'':cast[state.pin].key;
  const cues=state.lighting?['stage']:[];
  for(const flag of ['hero','clay','rig','eyewear'])if(state[flag])cues.push(flag);
  if(document.body.classList.contains('cinema'))cues.push('scope');
  const orbit=[state.yaw,state.pitch,state.zoom].join(',');
  if(orbit!=='0,0,1')cues.push('orbit='+orbit);
  const path=[cast[state.current].key,state.mode,t];
  if(pin||cues.length)path.push(pin,...cues);
  const hash='#'+path.join('/');
  if(hash!==location.hash)history.replaceState(null,'',hash);
}
function route(){
  const [actor,mode,time,reference,...cues]=location.hash.slice(1).split('/');
  state.lighting=cues.includes('stage');
  for(const flag of ['hero','clay','rig','eyewear'])state[flag]=cues.includes(flag);
  const index=name=>cast.findIndex(r=>r.key===name);
  state.current=Math.max(0,index(actor));
  state.pin=index(reference);
  if(state.pin<0||state.pin===state.current)state.pin=null;
  if(mode!==state.mode)scenery.get(state.mode)?.park();
  state.mode=sheet.includes(mode)?mode:'portrait';
  state.frame=clamp(Math.round((Number(time)||61.5)*4)/4,1,144);
  reset();
  const orbit=cues.find(v=>v.startsWith('orbit='))?.slice(6).split(',').map(Number);
  const onSet=!!venues[state.mode];
  if(orbit?.length===3&&orbit.every(Number.isFinite)){
    state.yaw=onSet?clamp(orbit[0],-27,27):orbit[0]%360;
    state.pitch=onSet?clamp(orbit[1],-7,12):clamp(orbit[1],-47,60);
    state.zoom=clamp(orbit[2],.6,2.9);
  }
  cinema(onSet&&cues.includes('scope'));
  choose(state.current);
}

function model(i){return state.hero?cast[i].hero:cast[i];}
function wanted(i,row){return selections().includes(i)&&row===model(i);}

async function* pages(i,row){
  for(let at=1;at<=row.pages;at++){
    if(i<0?row!==venues[state.mode]:!wanted(i,row))throw new Error('Changed selection');
    const script=el('script');
    script.src=(row.index || 'Cards/'+(i+1)+'/')+at+'.js';
    try{
      await new Promise((resolve,reject)=>{
        script.onload=resolve;
        script.onerror=()=>reject(Error(row.index ? 'Keep the cast folders beside Casting.html' : 'Keep the Cards folder beside Casting.html'));
        document.head.appendChild(script);
      });
    }finally{script.remove();}
    const parts=script.blocks;
    delete script.blocks;
    for(let k=0;k<parts.length;k++){
      yield parts[k];
      parts[k]=null;
    }
  }
}

// Follow the direction of travel, leaving the short weight transfers visible.
// Work in metres after each actor's floor scale. Only the root track is read.
function travelling(stage){
  const root=stage.nodes.get('root');
  const track=stage.action.getClip().tracks.find(t=>t.name===root.name+'.position');
  if(!track)throw Error('Missing root translation in walk');
  root.parent.updateWorldMatrix(true,false);
  const curve=track.createInterpolant();
  const line=Array.from({length:144},(_,i)=>{
    const p=new T.Vector3().fromArray(curve.evaluate(i/24));
    p.applyMatrix4(root.parent.matrixWorld);
    p.y=0;
    return p;
  });
  const dolly=line.map((_,i)=>{
    const p=new T.Vector3();
    let total=0;
    for(let k=-16;k<=16;k++){
      const weight=Math.exp(-.5*(k/5.5)**2);
      p.addScaledVector(line[clamp(i+k,0,143)],weight);
      total+=weight;
    }
    return p.divideScalar(total);
  });
  const out=new T.Vector3();
  return t=>{
    const f=clamp(t-1,0,143),i=Math.floor(f);
    return out.lerpVectors(dolly[i],dolly[Math.min(i+1,143)],f-i);
  };
}

// Use the deformed boot geometry, including forefoot flex. A toe joint can
// be several centimetres above the floor while the sole is still planted.
function supports(stage){
  const v=new T.Vector3();
  const shoes=['L','R'].flatMap(side=>['StackedHeel','Outsole'].map(name=>
    stage.parts.find(o=>o.userData.sourcePath.endsWith('/'+name+side))
  ));
  if(!shoes.every(Boolean))throw Error('Cannot find both boots');
  return (label,pads)=>{
    for(const [i,shoe] of shoes.entries()){
      let h=Infinity,mass=0;
      const count=shoe.geometry.attributes.position.count;
      const pad=pads?.[i]?.set(0,0,0);
      // Exact heights for the millimetre readout. Take a sparse pressure
      // centre for the theatre so the contact follows the toe roll.
      const step=label?1:Math.max(1,Math.floor(count/550));
      for(let j=0;j<count;j+=step){
        shoe.getVertexPosition(j,v);
        v.applyMatrix4(shoe.matrixWorld);
        if(v.y<h)h=v.y;
        if(pad){
          const weight=Math.exp(-v.y/.017);
          pad.addScaledVector(v,weight);mass+=weight;
        }
      }
      if(pad){
        pad.divideScalar(mass).sub(stage.model.position);
        pad.y=Math.max(h,0);
      }
      if(!label)continue;
      const stamp=label.children[i];
      stamp.classList.toggle('down',h<=.002);
      stamp.dataset.mm=(h*1000).toFixed(2);
    }
  };
}

function footwork(){
  const marks=el('div');
  marks.className='marks';
  marks.title='Left and right boots · heel and sole within 2 mm of the floor';
  for(const letter of ['heel','sole','heel','sole'])marks.append(el('i',letter));
  return marks;
}

async function load(i,row){
  const source=pages(i,row),detail=state.hero?' · Hero':'';
  const report=text=>{if(wanted(i,row))message.textContent=row.name+detail+' · '+text;};
  report('Opening model…');
  const next=async()=>(await source.next()).value;
  const file=await unpackModel(row.size,next,p=>report(p===100?'Setting the light…':p+'%'));
  const stage=await openStage(view,{renderer,file});
  const groom=lightFibres(stage.parts,renderer);
  const studio=studioLighting(stage,true,true);
  const enamel=studioMaterials(stage.parts);
  const clay=new T.MeshStandardMaterial({color:0xc49674,roughness:.82,side:T.DoubleSide});
  // The rig animates its complexion along with the lip and eye shapes.
  // Clay still needs those positions and normals but has no colour varying.
  clay.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader.replace('#include <morphcolor_vertex>','');
  };
  const contact=stage.scene.children.filter(o=>o.name.startsWith('Contact_'));
  const wardrobe=stage.parts.map(mesh=>({
    mesh,fabric:mesh.material,frame:mesh.userData.sourcePath.includes('/Spectacles/')
  }));
  const smile=stage.shapes.find(o=>'Smile' in o.morphTargetDictionary);
  const value=key=>smile?.morphTargetInfluences[smile.morphTargetDictionary[key]]||0;
  return {row,stage,studio,wardrobe,clay,contact,dolly:travelling(stage),boots:supports(stage),flex(gateHeight){
    groom?.(gateHeight);
    enamel(value('Smile')+value('BlinkSmile')+.5*(value('HalfSmile')+value('BlinkHalf')));
  },wide:new T.OrthographicCamera(),close:new T.PerspectiveCamera(23,1,.012,20)};
}

function retire(i){
  const {stage,wardrobe,clay}=lights.get(i);
  stage.mixer.stopAllAction();
  stage.mixer.uncacheRoot(stage.model);
  const objects=new Set([clay,...wardrobe.map(w=>w.fabric)]);
  stage.scene.traverse(o=>{
    for(const object of [o.geometry,o.skeleton,o.shadow,o.material])if(object)objects.add(object);
  });
  for(const item of objects){
    if(item.isMaterial)for(const v of Object.values(item))if(v?.isTexture)objects.add(v);
    if(item.isTexture)item.image?.close?.();
    item.dispose();
  }
  lights.delete(i);
}

async function openTheatre(mode){
  const venue=venues[mode];
  const source=pages(-1,venue);
  const report=progress=>{
    if(state.mode===mode)message.textContent='Opening the '+locations[mode]+' · '+progress+'%';
  };
  report(0);
  const set=await unpackModel(venue.size,async()=>(await source.next()).value,report);
  return theatreSet(set,mode);
}

// Serial loading bounds both peak decode memory and retained rigs. A rapid
// sequence of new choices skips any intervening players still waiting to load.
async function prepare(){
  if(loading)return;
  loading=true;
  try{
    for(;;){
      const chosen=selections();
      // Retire both mismatched resolutions before decoding the next atlas.
      for(const [k,v] of lights){
        if(v.row!==model(k)||(state.hero&&!chosen.includes(k)))retire(k);
      }
      const i=chosen.find(k=>!lights.has(k));
      if(i===undefined){
        const mode=state.mode;
        if(!venues[mode]||scenery.has(mode))break;
        try{scenery.set(mode,await openTheatre(mode));}
        catch(error){if(state.mode===mode)throw error;}
        continue;
      }
      if(lights.size>=2)retire([...lights.keys()].find(k=>!chosen.includes(k)));
      const row=model(i);
      try{lights.set(i,await load(i,row));}
      catch(error){if(wanted(i,row))throw error;}
    }
    ready=true;
    $('still').disabled=$('still').hasAttribute('aria-busy');
    $('play').disabled=false;
    message.hidden=true;
    view.setAttribute('aria-busy','false');
    labels();
    paint();
  }catch(error){
    console.error(error);
    const house=venues[state.mode]&&!scenery.has(state.mode)&&selections().every(i=>lights.has(i));
    const retry=el('button',house?'Use portrait':state.hero?'Use Stage':'Try again');
    retry.onclick=()=>{
      if(house)state.mode='portrait';
      else state.hero=false;
      message.replaceChildren();choose(state.current);
    };
    message.replaceChildren(el('span',error.message),retry);
    message.hidden=false;
  }finally{loading=false;}
}

function labels(){
  const names=selections().map(i=>{
    const {name,age,height}=cast[i],label=el('div');
    label.append(footwork(),el('b',name),el('small',age+' YEARS  ·  '+Number(height.toFixed(1))+' CM'));
    return label;
  });
  $('labels').replaceChildren(...names);
  $('seam').hidden=names.length===1;
  const active=model(state.current);
  $('download').href=active.download || 'Players/Actor-'+active.key+'.glb';
  $('download').title='Download '+active.name+(state.hero?' · Hero':'')+' · '+Math.round(active.size/1e6)+' MB';
}

function choose(i){
  play(false);
  if(i===state.pin)state.pin=state.current;
  state.current=i;
  const show=selections().some(i=>cast[i].glasses!=='none');
  $('eyewear').hidden=!show;
  if(!show)state.eyewear=false;
  for(const [mode,venue] of Object.entries(venues)){
    const available=venue&&selections().every(k=>venue.cameras[k]);
    $(mode+'View').hidden=!available;
    if(!available&&state.mode===mode)state.mode='portrait';
  }
  if(!venues[state.mode])cinema(false);
  const cards=selections().map(k=>cast[k].hero);
  const detail=$('hero');
  detail.hidden=!cards.every(Boolean);
  detail.disabled=cards.some(row=>row&&row.skinSize>renderer.capabilities.maxTextureSize);
  if(detail.hidden||detail.disabled)state.hero=false;
  detail.title=detail.disabled?'The display cannot load this atlas':
    'Hero detail (H) · '+Math.ceil(cards.reduce((n,row)=>n+(row?.size||0),0)/1e6)+' MB';
  mark(detail,state.hero);
  members.forEach((button,k)=>{
    mark(button,i===k);
    button.classList.toggle('pinned',k===state.pin);
  });
  if(members[i].offsetParent)members[i].scrollIntoView({block:'nearest'});
  $('volume').textContent='Player '+code(i)+' / '+code(cast.length-1);
  $('choose').value=i;
  mark($('pair'),state.pin!==null);
  message.hidden=false;
  view.setAttribute('aria-busy','true');
  $('download').removeAttribute('href');
  $('download').removeAttribute('title');
  $('still').disabled=true;
  $('play').disabled=true;
  ready=false;
  share();prepare();
}
function step(delta){
  choose((state.current+delta+cast.length)%cast.length);
}
function compare(){
  if(cast.length<2)return;
  if(state.pin===null){state.pin=state.current;step(1);}
  else{state.pin=null;choose(state.current);}
}

function pose(player,gateHeight,stamp){
  const {stage,wardrobe,clay,flex}=player;
  const {model,mixer,position,contacts,rig}=stage;
  const action=scenery.get(state.mode)?.paper?.action(stage,stamp)??stage.action;
  if(player.live!==action){
    player.live?.stop();
    player.live=action;
  }
  model.position.set(0,0,0);
  action.reset().play();
  // glTF stores key times as floats. Land exactly on the quarter-frame
  // samples, including the contact at the end of the shot.
  mixer.setTime(Math.fround((state.frame-1)/24));
  model.updateMatrixWorld(true);
  const root=state.mode==='figure'?player.dolly(state.frame):position('root');
  model.position.set(-root.x,0,-root.z);
  model.updateMatrixWorld(true);
  rig.visible=state.rig;
  for(const {mesh,fabric,frame} of wardrobe){
    mesh.visible=!(frame&&state.eyewear);
    mesh.material=state.clay&&!frame?clay:fabric;
  }
  flex(gateHeight);contacts();
}

function camera(player,row,width,height){
  const aspect=width/height;
  const {wide,close,stage:{position,nodes},studio:{heading,head,illuminate}}=player;
  const full=state.mode==='figure',tailor=state.mode==='tailor';
  const focus=full?new T.Vector3(0,ruler/2,0):position(tailor?'spine01':'head');
  const axis=tailor?nodes.get('spine01'):head;
  const yaw=rad(state.yaw)+(full?rad(-61):heading(axis)+rad(tailor?-28:-14));
  const pitch=rad(state.pitch+(full?0:tailor?4:1.75));
  const camera=full?wide:close;
  // In level orthographic elevation the floor plane is edge-on. Lay the
  // contact patches along the measured baseline under each loaded boot.
  for(const patch of player.contact){
    const elevation=full&&pitch===0;
    const spread=Math.abs(Math.sin(patch.rotation.y-yaw));
    patch.rotation.x=elevation?0:-Math.PI/2;
    if(elevation)patch.rotation.y=yaw;
    patch.scale.set(elevation?1+.67*spread:1,elevation?.052:1,1);
  }
  let distance;
  if(full){
    // The same orthographic projection and ground plane for every player.
    const margin=Math.min(.4,140/height);
    const span=Math.max((ruler+.06)/(1-margin),.99/aspect)/state.zoom;
    const offset=Math.min(.055,25/height)*span;
    Object.assign(wide,{left:-span*aspect/2,right:span*aspect/2,top:span/2-offset,bottom:-span/2-offset,near:.1,far:16});
    distance=5;
  }else{
    const scale=row.height/177.97;
    focus.y+=scale*(tailor?-.097:row.hat==='fedora'?.048:.028);
    const span=scale*Math.max(tailor?.815:row.hat==='fedora'?.56:.441,(tailor?.47:.34)/aspect)/state.zoom;
    close.aspect=aspect;
    distance=span/(2*Math.tan(rad(close.fov/2)));
  }
  camera.position.setFromSphericalCoords(distance,Math.PI/2-pitch,yaw).add(focus);
  camera.lookAt(focus);camera.updateProjectionMatrix();
  illuminate(yaw,!full,tailor?'spine01':'head',state.lighting);
  return camera;
}

function measure(player,width,height){
  const scale=$('ticks');
  scale.hidden=state.mode!=='figure'||Math.abs(state.pitch)>.01||width<360;
  if(scale.hidden)return;
  const lens=player.wide;
  const lower=ruler/2+lens.bottom,span=lens.top-lens.bottom;
  const hash=[lower,span,height].join('/');
  if(scale.dataset.projection===hash)return;
  scale.dataset.projection=hash;
  const ticks=[];
  for(let cm=0;cm<=220;cm+=10){
    const y=height*(cm/100-lower)/span;
    if(y<8||y>height-52)continue;
    const major=!(cm%(height>500?50:100));
    const tick=el('span',major?cm+(cm===0?' cm':''):'');
    tick.classList.toggle('minor',!major);
    tick.style.bottom=y+'px';
    ticks.push(tick);
  }
  scale.replaceChildren(...ticks);
}

function clock(){
  const value=String(Math.min(144,Math.round(state.frame*4)/4));
  $('frame').textContent=value.padStart(3+(value.includes('.')?value.split('.')[1].length+1:0),'0');
  $('scrub').value=value;
  $('scrub').style.setProperty('--progress',(state.frame-1)/143*100+'%');
}
async function photograph(){
  const button=$('still');
  if(!ready||button.disabled||!view.clientWidth||!view.clientHeight)return;
  button.disabled=true;
  button.setAttribute('aria-busy','true');
  seek(Math.min(144,Math.round(state.frame*4)/4));
  const names=selections().map(i=>cast[i].key);
  const file=[...names,state.mode,state.hero?'Hero':'Stage',state.frame].join('-');
  try{
    await saveStill(renderer,paint,state.lighting||!!venues[state.mode],file,state.hero);
  }catch{
    if(ready){
      message.textContent='Could not save this frame. Try a smaller window or Stage detail.';
      message.hidden=false;
      const warning=message.textContent;
      setTimeout(()=>{if(ready&&message.textContent===warning)message.hidden=true;},4200);
    }
  }finally{
    button.removeAttribute('aria-busy');
    button.disabled=!ready;
  }
}
function paint(limit=0,offset=null){
  if(!ready)return;
  const venue=venues[state.mode],stage=!!venue,scope=document.body.classList.contains('cinema');
  if(view.dataset.mode!==state.mode)view.dataset.mode=state.mode;
  view.toggleAttribute('data-venue',stage);
  const chosen=selections(),w=view.clientWidth,h=view.clientHeight;
  if(!w||!h)return;
  const stacked=stage&&chosen.length===2&&w/h<(scope?2:1.21);
  view.parentElement.classList.toggle('stacked',stacked);
  const span=stacked?w:w/chosen.length;
  const rise=stacked?h/2:h;
  const width=stage?Math.min(span,2*rise):span;
  const height=stage?Math.min(rise,width/(scope?2:.62)):rise;
  const print=limit?sheetSize(width,height,chosen.length,stacked,limit):null;
  if(print){
    print.offset=offset;
    const canvas=renderer.domElement;
    if(canvas.width!==print.w||canvas.height!==print.h||renderer.getPixelRatio()!==1){
      renderer.setDrawingBufferSize(print.w,print.h,1);
    }
  }else if(view.dataset.dimensions!==w+'x'+h){
    // CSS follows the panel immediately while a slow GPU finishes the last pose.
    renderer.setSize(w,h,false);
    view.dataset.dimensions=w+'x'+h;
  }
  const exposure=state.lighting?T.AgXToneMapping:T.NoToneMapping;
  if(renderer.toneMapping!==exposure){
    renderer.toneMapping=exposure;
    renderer.toneMappingExposure=state.lighting?1.195:.95;
  }
  view.parentElement.classList.toggle('evening',state.lighting||stage);
  if(stage){
    renderer.setScissorTest(false);
    // Clear to transparent even on the first draw after loading a film URL.
    renderer.setClearColor(0,0);
    renderer.clear();
  }
  renderer.setScissorTest(true);
  for(const [slot,i] of chosen.entries()){
    const player=lights.get(i);
    const detail=state.hero?'Hero':'Stage';
    const stamp=venue?.layers?venue.layers[i]+'-'+detail:null;
    pose(player,print?print.y:height*renderer.getPixelRatio(),stamp);
    const marks=$('labels').children[slot].firstElementChild;
    marks.hidden=state.mode!=='figure'||!state.rig;
    if(!marks.hidden)player.boots(marks);
    const left=(stacked?0:slot*span)+(span-width)/2;
    const bottom=stacked?h/2-slot*height:(h-height)/2;
    const gate=print?[stacked?0:slot*print.x,stacked?(1-slot)*print.y:0,print.x,print.y]:[left,bottom,width,height];
    renderer.setViewport(...gate);
    renderer.setScissor(...gate);
    if(stage){
      const route=venue.cameras[i];
      scenery.get(state.mode).rehearse(player,stamp?route[detail]:route,state,width,height,print,stamp,scope);
    }else{
      const lens=camera(player,cast[i],width,height);
      if(offset)expose(lens,print);
      renderer.render(player.stage.scene,lens);
    }
    if(!slot)measure(player,width,height);
  }
  clock();
  for(const id of ['clay','lighting','rig','eyewear'])mark($(id),state[id]);
  view.dataset.detail=state.hero?'Hero':'Stage';
  view.dataset.active=chosen.map(i=>cast[i].key).join('/');
  for(const link of $('framing').children)mark(link,link.dataset.mode===state.mode);
}
function invalidate(){
  if(pending)return;
  pending=true;
  requestAnimationFrame(now=>{
    pending=false;
    if(playing){
      if(last)state.frame=1+((state.frame-1+Math.min(150,now-last)*.024*speed)%144);
      last=now;
      invalidate();
    }
    paint();
  });
}
function play(value){
  playing=value&&ready;last=0;
  $('play').setAttribute('aria-label',playing?'Pause':'Play');
  $('filmPlay').setAttribute('aria-label',playing?'Pause':'Play');
  mark($('filmPlay'),playing);
  mark($('play'),playing);
  if(!playing)share();
  invalidate();
}
function slow(){
  speed=speed===1?.25:1;
  last=0;
  $('rate').textContent=speed===1?'1×':'¼×';
  mark($('rate'),speed!==1);
}
function seek(t){
  state.frame=t;play(false);
}
function skip(step){seek(1+(Math.floor(state.frame)-1+step+144)%144);}
function reset(){
  state.yaw=state.pitch=0;state.zoom=1;invalidate();
}
function toggle(id){
  if($(id).hidden||$(id).disabled)return;
  state[id]=!state[id];
  if(id==='hero'){choose(state.current);return;}
  share();
  invalidate();
}
function resetView(){reset();share();}
let wheelTimer;
function zoom(by){
  state.zoom=+clamp(state.zoom*by,.6,2.9).toFixed(6);
  clearTimeout(wheelTimer);
  wheelTimer=setTimeout(share,140);
  invalidate();
}

function cinema(on){
  document.body.classList.toggle('cinema',on);
  $('cinema').title=on?'Exit film view (Esc)':'Film view · 2:1 (F)';
  $('cinema').setAttribute('aria-label',$('cinema').title);
  mark($('cinema'),on);
  invalidate();
}
function framing(mode){
  if(Object.hasOwn(venues,mode)){
    if($(mode+'View').hidden)return;
    state.lighting=mode==='theatre';
  }else cinema(false);
  if(mode!==state.mode)scenery.get(state.mode)?.park();
  state.mode=mode;
  reset();
  if((venues[mode]&&!scenery.has(mode))||!ready)choose(state.current);
  else share();
}
function start(){
  renderer=stageRenderer(view);
  renderer.setPixelRatio(clamp(devicePixelRatio,1.54,1.9));
  const dye=rgb=>'#'+new T.Color(...rgb).getHexString();
  for(const [i,r] of cast.entries()){
    const button=el('button'),sample=el('i');
    button.className='member';
    sample.style.setProperty('--coat',dye(r.vest));
    sample.style.setProperty('--linen',dye(r.shirt));
    button.append(el('small',code(i)),el('strong',r.name),sample);
    button.onclick=()=>choose(i);
    $('list').append(button);
    members.push(button);
    $('choose').add(new Option(code(i)+'   '+r.name,i));
  }
  $('pair').hidden=cast.length<2;
  $('pair').onclick=compare;
  $('choose').onchange=e=>choose(Number(e.target.value));
  $('still').onclick=photograph;
  $('reset').onclick=resetView;
  for(const id of ['clay','lighting','rig','eyewear','hero'])$(id).onclick=()=>toggle(id);
  $('previous').onclick=()=>skip(-1);
  $('next').onclick=()=>skip(1);
  $('filmPlay').onclick=$('play').onclick=()=>play(!playing);
  $('rate').onclick=slow;
  $('scrub').oninput=e=>seek(Number(e.target.value));
  for(const b of $('framing').children)b.onclick=()=>framing(b.dataset.mode);
  $('cinema').onclick=()=>{cinema(!document.body.classList.contains('cinema'));share();};
  let drag;
  view.onpointerdown=e=>{
    view.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY,state.yaw,state.pitch];
  };
  view.onpointermove=e=>{
    if(!drag||!view.hasPointerCapture(e.pointerId))return;
    // Snap the input before projection. A saved URL must use exactly the
    // lens and angles exposed in the viewport, even on subpixel fibres.
    state.yaw=+(drag[2]-(e.clientX-drag[0])*.45).toFixed(4);
    state.pitch=+clamp(drag[3]+(e.clientY-drag[1])*.31,-47,60).toFixed(4);
    if(venues[state.mode]){
      state.yaw=clamp(state.yaw,-27,27);
      state.pitch=clamp(state.pitch,-7,12);
    }else state.yaw=+(state.yaw%360).toFixed(4);
    invalidate();
  };
  view.onlostpointercapture=()=>{drag=null;share();};
  view.onwheel=e=>{e.preventDefault();zoom(Math.exp(-.001*e.deltaY));};
  view.ondblclick=resetView;
  document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false);});
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.target.matches('select')&&e.key!=='Escape')return;
    if(e.target.matches('input')&&e.key.startsWith('Arrow'))return;
    if(e.key===' '&&e.target.matches('button:focus-visible')&&e.target!==$('cinema'))return;
    switch(e.key.toLowerCase()){
      case 'arrowleft':step(-1);break;
      case 'arrowright':step(1);break;
      case 't':framing(state.mode==='theatre'?'portrait':'theatre');break;
      case 'v':framing(state.mode==='garden'?'portrait':'garden');break;
      case 'b':framing(state.mode==='passage'?'portrait':'passage');break;
      case 'f':if(venues[state.mode])$('cinema').click();break;
      case 'escape':cinema(false);share();break;
      case 'c':compare();break;
      case 'p':if(!e.repeat)photograph();break;
      case 's':slow();break;
      case ' ':play(!playing);break;
      case 'g':toggle('clay');break;
      case 'l':toggle('lighting');break;
      case 'h':toggle('hero');break;
      case 'j':toggle('rig');break;
      case 'e':toggle('eyewear');break;
      case 'r':resetView();break;
      case '+':case '=':zoom(1.1);break;
      case '-':zoom(1/1.1);break;
      case ',':skip(-1);break;
      case '.':skip(1);break;
      default:return;
    }
    e.preventDefault();
  });
  window.addEventListener('hashchange',route);
  new ResizeObserver(invalidate).observe(view);
  route();
}
try{start();}catch(error){
  message.textContent='Open this folder in a browser with WebGL 2 and hardware acceleration.';
  console.error(error);
}
