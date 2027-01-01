// SPDX-License-Identifier: MIT
import * as T from 'three';
import { openStage } from './muse_stage.mjs';
import { openGarden } from './muse_garden.mjs';
import { openMirror } from './muse_mirror.mjs';
import { trackingLens } from './muse_lens.mjs';
import { openStudio } from './muse_doublure.mjs';

const $=id=>document.getElementById(id);
const {names,frames,size:[W,H],take,movie,landings,roles,studio,mirror,table,card,centreOffset=0,silent=false,loop=false,pair=false,evening=false}=JSON.parse($('shot').textContent);
const video=$('film'),still=$('still'),box=$('frameBox'),stage=$('stage');
const clamp=T.MathUtils.clamp,vec=()=>new T.Vector3();
const clip=(n,a,b)=>Number.isInteger(n)&&n>=a&&n<=b;
const source=n=>take+'frames/shot.'+String(n).padStart(4,'0')+'.png';
const q=new URLSearchParams(location.hash.slice(1));
const role=studio&&Object.hasOwn(studio,q.get('role'))?studio[q.get('role')]:null;
const requested=Number(q.get('frame')??role?.cue);
const insert=!!table,company=!!(roles||studio),ensemble=company||!!mirror;
const initial=clip(requested,1,frames.length)?requested:Number($('scrub').value);
const home=box.dataset.mode;
if(still){
  video.src=take+movie;
  still.src=source(initial);
}
video.loop=loop;
$('sound').hidden=$('sound').disabled=silent;
const buttons=Array.from(document.querySelectorAll('nav button'));
const status=$('status');
const problem=message=>{status.textContent=message; status.hidden=false};
const missing='The print is missing. Keep this study beside its Houdini take.';
if(still)still.onerror=()=>problem(missing);

async function start(){
  const world=studio?await openStudio(stage,names,studio,pair,evening):mirror?await openMirror(stage,mirror,centreOffset)
    :roles?await openGarden(stage,names,frames,roles):await openStage(stage,{insert});
  const {renderer,model,scene,rig,nodes,mixer,action,contacts}=world;
  // All four rigs and their lights share the same shadow map while
  // the viewer orbits. Invalidate it at a pose or light change.
  renderer.shadowMap.autoUpdate=false;
  const expose=evening?trackingLens(renderer,world.layers):null;
  let extent='',turnPending=false;
  const marks=ensemble?world.marks:names.map(name=>nodes.get(name));
  if(marks.some(x=>!x))throw Error('The shot and rig name different joints');
  if(insert){
    const holder=model.getObjectByName('Bookmark'),stock=new T.Object3D();
    if(!holder)throw Error('Missing card');
    stock.position.fromArray(card);
    holder.add(stock);
    marks.push(stock);
    names.push('card');
  }
  const shot=new T.PerspectiveCamera();
  shot.matrixAutoUpdate=false;
  const orbit=new T.PerspectiveCamera(26,W/H,.01,50);
  const probe=vec(),center=vec(),canvas=renderer.domElement;
  const rootNode=nodes?.get('root');
  let n=initial,mode=home,running=false,inspect=false;
  let yaw=-62,pitch=1,zoom=1,wipePinned=false;
  let focus=studio?0:mirror?mirror.length/2:names.indexOf(roles?'Nose':insert?'card':'head');
  const joint=$('joint'),follow=$('follow');
  const selected=()=>marks[Number(joint.value)];
  let following=false;
  const free=()=>mode==='orbit'||mode==='outside';
  const inGate=(row,i)=>row.marks[i*3+2]>0&&row.marks[i*3]>=0&&row.marks[i*3]<W&&row.marks[i*3+1]>=0&&row.marks[i*3+1]<H;
  const tracked=insert?'20 joints + card':'104 joints';
  action?.play();

  // Always calculate the error in film pixels. Zoom, orbit and monitor
  // resolution must not change which original pixel a joint projects to.
  function measure(row){
    let maximum=0,count=0;
    for(let i=0;i<marks.length;i++){
      if(ensemble&&!inGate(row,i))continue;
      count++;
      probe.setFromMatrixPosition(marks[i].matrixWorld).project(shot);
      const x=(probe.x+1)*.5*W,y=(1-probe.y)*.5*H;
      maximum=Math.max(maximum,Math.hypot(row.marks[i*3]-x,row.marks[i*3+1]-y));
    }
    if(!Number.isFinite(maximum))throw Error('Invalid projection');
    $('delta').textContent=(ensemble?count+' in frame':tracked)+' · '+maximum.toFixed(4)+' px max';
    $('delta').classList.toggle('alert',maximum>.1);
    stage.dataset.residual=String(maximum);
  }

  function readPoint(){
    const i=Number(joint.value);
    const [x,y,z]=frames[n-1].marks.slice(3*i,3*i+3);
    const label=inGate(frames[n-1],i)
      ? (still?'Film (':'Camera (')+x.toFixed(1)+', '+y.toFixed(1)+') px' : 'Outside frame';
    $('pixel').textContent=company&&!marks[i].visible?'Out of shot':label+' · '+z.toFixed(3)+' m';
    const marker=$('mark');
    const viewport=free()?orbit:shot;
    probe.setFromMatrixPosition(marks[i].matrixWorld).project(viewport);
    marker.toggleAttribute('hidden',!inspect||!marks[i].visible||Math.abs(probe.z)>1||Math.abs(probe.x)>.998||Math.abs(probe.y)>.998);
    marker.firstElementChild.setAttribute('transform','translate('+((probe.x+1)*.5*stage.clientWidth-(stage.clientWidth-box.clientWidth)/2)+','+((1-probe.y)*.5*box.clientHeight)+')');
  }

  function render(){
    if(!extent)return;
    if(company){
      for(const option of joint.options)option.disabled=!marks[Number(option.value)].userData.draw;
      if(!selected()?.userData.draw)joint.value=String(focus);
    }
    const framing=ensemble?world.viewFrom(shot,mode,following?selected():null):null;
    if(free()){
      // Follow actual skinned geometry in world space. The film camera and
      // all film-space measurements remain tied to the exposed USD sample.
      const target=following?vec().setFromMatrixPosition(selected().matrixWorld)
        :framing?.target||(insert?vec().set(-.12,.828,.085):vec().set(0,.923,0));
      const distance=following?closeDistance():framing?.distance||(insert?1.09:4.84);
      const safe=following||mirror&&mode==='orbit'?Math.max(1,.816*stage.clientWidth/box.clientWidth):1;
      orbit.position.setFromSphericalCoords(distance*safe/zoom,T.MathUtils.degToRad(90-pitch),T.MathUtils.degToRad(yaw)).add(target);
      orbit.lookAt(target);
      orbit.updateMatrixWorld();
    }
    readPoint();
    // The point overlay and free inspection always stay in sharp focus.
    if(mode==='film')return;
    if(expose&&!free()&&!inspect)expose(scene,shot,frames[n-1]);
    else renderer.render(scene,free()?orbit:shot);
  }

  function pose(frame){
    n=frame;
    renderer.shadowMap.needsUpdate=true;
    const row=frames[n-1];
    if(ensemble){
      const last=focus;
      focus=world.pose(row,n);
      if(!following&&last!==focus&&(!mirror||!inspect))joint.value=String(focus);
      if(company&&mode==='orbit'&&(following ? !selected().visible : last!==focus)){
        joint.value=String(focus);
        resetOrbit();
      }
    }else{
      // Move the camera and rig together to keep the lights on the actor.
      model.position.set(0,0,0);
      mixer.setTime((n-1+centreOffset)/24);
      model.updateMatrixWorld(true);
      if(insert)center.fromArray(table);
      else center.setFromMatrixPosition(rootNode.matrixWorld);
      model.position.set(-center.x,0,-center.z);
      model.updateMatrixWorld(true);
    }
    shot.matrix.fromArray(row.camera);
    shot.matrix.elements[12]-=center.x;
    shot.matrix.elements[14]-=center.z;
    shot.projectionMatrix.fromArray(row.projection);
    shot.projectionMatrixInverse.copy(shot.projectionMatrix).invert();
    shot.updateMatrixWorld(true);
    if(!insert&&!ensemble)contacts();
    if(!wipePinned&&mode==='split')mix();
    measure(row);
    render();
    lensInfo(row);
    $('frame').textContent=String(n).padStart(3,'0');
    $('scrub').value=n;
    $('scrub').style.setProperty('--pos',((n-1)/(frames.length-1)*100)+'%');
    for(const step of $('landings').children)step.classList.toggle('now',Number(step.dataset.frame)===n);
    $('prev').disabled=n===1;
    $('next').disabled=n===frames.length;
    stage.dataset.frame=String(n);
    hint();
  }

  function lensInfo(row){
    const rack=free()&&row.separation!=null?'Index pads '+row.separation.toFixed(2)+' mm apart':'Focus '+row.focus.toFixed(2)+' m';
    $('lens').textContent=row.mm.toFixed(1)+' mm   ·   ƒ/'+row.stop.toFixed(1)+'   ·   '+rack;
  }

  function hint(){
    const note={
      camera:'USD camera · F follows a point'+(silent?'':' · M toggles sound'),
      film:'Original film · Left and right arrows step a frame',
      outside:evening?'Under the arcade · Drag to look around':studio?'Studio floor · Drag to look around the set':mirror?'Visitor and answer · The dotted line marks the glass':'The dotted line follows the card past the camera · Drag to turn',
      split:ensemble?'Drag between the finished frame and its 3D set':insert?'Drag to compare the fingertip contact':'Film on the left · Drag to reveal the 3D figure',
      blend:'Move the slider to check alignment',
      orbit:evening?'Isolated figure · Drag to turn · Scroll to zoom':mirror?'The dotted line marks the glass · Drag to turn':'Drag to turn · Scroll to zoom · Double-click to reset',
    };
    const solo=studio&&following&&selected().userData.head;
    $('hint').textContent=solo?selected().userData.role+' solo · Drag to turn · Orbit 3D for the full shot':following?'Following in 3D · Drag to turn · Scroll to zoom':mode==='split'&&!insert&&!ensemble&&n<20?'She enters from the right.':note[mode];
  }
  function mix(){
    // Start at the actor, even on a narrow crop. Leave the divider
    // exactly where the viewer puts it after the first manual move.
    if(!wipePinned&&mode==='split'){
      const x=frames[n-1].marks[3*focus]/W;
      const at=.5+(x-.5)*stage.clientWidth/box.clientWidth;
      $('wipe').value=Math.round(1000*clamp(at,.28,.68));
    }
    const pct=mode==='blend'?Number($('blend').value):Number($('wipe').value)/10;
    box.style.setProperty('--mix',pct+'%');
    stage.style.setProperty('--edge',((stage.clientWidth-box.clientWidth)*.5+pct*.01*box.clientWidth)+'px');
  }
  // Camera distances in metres for the fixed 26° field of view.
  function closeDistance(){
    if(roles)return selected().userData.card ? .34 : .56;
    if(studio&&world.atBench())return .64;
    if(studio&&selected().userData.head){
      const part=selected().userData.mesh;
      return part==='Curl00' ? .79 : part ? .54 : pair?1.07:1.18;
    }
    const name=names[Number(joint.value)];
    if(insert||/Index pad|Ring|Garnet|finger|metacarpal/.test(name))return .43;
    if(/iris/.test(name))return .54;
    if(/ankle|foot|toe|sole/.test(name))return .94;
    return /wrist/i.test(name) ? .72 : 1.02;
  }
  function resetOrbit(key=mode){
    if(studio){
      const desk=world.atBench(),wide=key==='outside';
      const point=selected().userData;
      const angle=following&&(point.head||desk)?studio[point.role]?.orbit:null;
      if(evening){
        yaw=angle??(wide?-67:-14);pitch=wide?7:following?1:4;zoom=1;
        return;
      }
      yaw=angle??(desk?-130:wide?-39:8);pitch=desk?36:wide?15:4;zoom=1;
      return;
    }
    if(mirror){
      yaw=key==='outside'?-69:-87;pitch=key==='outside'?6:5;zoom=1;
      if(following){
        const name=names[Number(joint.value)],answer=name.startsWith('Answer');
        if(name.includes('iris'))yaw=answer?-155:-25;
        else if(name.includes('Index pad'))yaw=answer?-99:-81;
        else if(name.includes('Ring'))yaw=answer?-114:-66;
        else pitch=10;
      }
      return;
    }
    if(roles){
      const wide=key==='outside';
      yaw=wide?-54:world.atBench()?-12:31;
      pitch=wide?22:world.atBench()?59:3;
      zoom=1;return;
    }
    const m=frames[n-1].camera;
    yaw=Math.atan2(m[12]-center.x,m[14]-center.z)*180/Math.PI;
    zoom=1;pitch=insert?27:following?10:1;
  }
  function select(key,track=false){
    const changed=mode!==key||following!==track;
    following=track;
    follow.setAttribute('aria-pressed',String(track));
    if(changed&&(key==='orbit'||key==='outside'))resetOrbit(key);
    mode=key;
    box.dataset.mode=mode;
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.mode===mode));
    $('wipe').hidden=$('divider').hidden=mode!=='split';
    $('opacity').hidden=mode!=='blend';
    mix();hint();lensInfo(frames[n-1]);render();
  }
  function size(){
    const w=stage.clientWidth,h=stage.clientHeight;
    const key=[w,h,box.clientWidth].join('/');
    if(w&&h&&extent!==key){
      extent=key;
      renderer.setDrawingBufferSize(w,h,clamp(2000/w,1.12,2.4));
      mix();render();
    }
  }
  const labels={root:'Pelvis',head:'Head','wrist.L':'Left wrist','wrist.R':'Right wrist','foot.L':'Left ankle','foot.R':'Right ankle'};
  if(insert){
    labels.card='Card centre';
    for(const [i,name] of ['Thumb','Index','Middle','Ring','Little'].entries()){
      for(let j=1;j<=3;j++)labels['finger'+(i+1)+'-'+j+'.R']=name+' · '+['base','middle','distal'][j-1];
      labels['metacarpal'+i+'.R']=name+' · palm';
    }
  }
  for(const k of new Set([...Object.keys(labels),...names])){
    const index=names.indexOf(k);
    if(index>=0)$('joint').add(new Option(labels[k]||k,index));
  }
  $('joint').value=String(focus);
  function showRig(on){
    rig.visible=inspect=on;
    $('showRig').setAttribute('aria-pressed',String(on));
    if(on&&mode==='film')select('blend');else render();
  }
  rig.visible=false;
  $('showRig').onclick=()=>showRig(!inspect);
  $('framing').onclick=e=>{
    const crop=box.toggleAttribute('data-crop');
    e.currentTarget.textContent=crop?'Full width':'Closer';
    size();
  };
  follow.disabled=false;
  follow.onclick=()=>select('orbit',!following);
  joint.onchange=()=>{
    if(following){resetOrbit();hint();render();}
    else showRig(true);
  };
  $('blend').oninput=mix;
  $('wipe').oninput=()=>{wipePinned=true;mix()};
  $('wipe').ondblclick=()=>{wipePinned=false;mix()};
  for(const b of buttons)b.onclick=()=>select(b.dataset.mode);

  // Follow presented frames during playback. On release use the exact
  // numbered PNG. A callback from an earlier seek can never move the pose.
  let revision=0,callback;
  for(const {frame,side,label} of landings){
    const tick=document.createElement('button');
    tick.dataset.frame=frame;
    tick.title=(label||(side==='L'?'Left':'Right')+' footfall')+' · frame '+frame;
    tick.setAttribute('aria-label',tick.title);
    tick.style.left=100*(frame-1)/(frames.length-1)+'%';
    tick.onclick=()=>hold(frame);
    $('landings').appendChild(tick);
  }
  $('sound').onclick=()=>{
    video.muted=!video.muted;
    $('sound').setAttribute('aria-pressed',String(!video.muted));
    $('sound').setAttribute('aria-label',video.muted?'Enable sound':'Mute');
    $('sound').title=video.muted?'Enable sound (M)':'Mute (M)';
  };
  function transport(on){
    running=on;
    $('play').setAttribute('aria-label',on?'Pause':'Play');
    $('play').title=on?'Pause (Space)':'Play (Space)';
    $('play').querySelector('path').setAttribute('d',on?'M6 4H10V20H6ZM14 4H18V20H14Z':'M7 3 21 12 7 21Z');
  }
  function hold(frame){
    ++revision;
    if(callback!==undefined){
      if(video.requestVideoFrameCallback)video.cancelVideoFrameCallback(callback);
      else cancelAnimationFrame(callback);
    }
    callback=undefined;
    transport(false);
    video.pause();
    pose(clamp(frame,1,frames.length));
    if(still){
      const file=source(n);
      if(still.getAttribute('src')!==file)still.src=file;
      still.hidden=false;
    }
  }
  function play(){
    if(running)return hold(n);
    if(n===frames.length)hold(1);
    const token=++revision;
    transport(true);
    // A film follows presented video frames. A pre-render layout uses the
    // mixed WAV itself as the clock. Both return to exact poses on pause.
    function present(_,data){
      if(token!==revision)return;
      const index=data?Math.round(24*data.mediaTime):Math.floor(24*video.currentTime);
      const frame=clamp(index+1,1,frames.length);
      if(frame!==n)pose(frame);
      if(still)still.hidden=true;
      schedule();
    }
    function schedule(){
      callback=video.requestVideoFrameCallback
        ?video.requestVideoFrameCallback(present):requestAnimationFrame(present);
    }
    schedule();
    video.currentTime=Math.ceil((n-1)*1000/24)/1000;
    video.play().catch(()=>{
      if(token===revision){hold(n);problem('Playback unavailable. Use the frame slider.');}
    });
  }
  video.onpause=()=>{if(running&&video.paused)hold(video.ended?frames.length:n)};
  video.onended=()=>{if(running)hold(frames.length)};
  $('play').onclick=play;
  $('prev').onclick=()=>hold(n-1);
  $('next').onclick=()=>hold(n+1);
  $('scrub').oninput=e=>hold(Number(e.target.value));
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches('select,input'))return;
    switch(e.key){
      case ' ':if(e.target.matches('button'))return;play();break;
      case 'ArrowLeft':hold(e.shiftKey?[...landings].reverse().find(x=>x.frame<n)?.frame??1:n-1);break;
      case 'ArrowRight':hold(e.shiftKey?landings.find(x=>x.frame>n)?.frame??frames.length:n+1);break;
      case 'Home':hold(1);break;
      case 'End':hold(frames.length);break;
      case 'j':showRig(!inspect);break;
      case 'm':if(!e.repeat)$('sound').click();break;
      case 'f':if(!e.repeat)follow.click();break;
      case 'Escape':if(running)hold(n);select(home);break;
      default:return;
    }
    e.preventDefault();
  });
  document.addEventListener('visibilitychange',()=>{if(running&&document.hidden)hold(n)});
  let drag=null;
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,yaw,pitch};
  };
  canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=()=>{drag=null};
  function turn(){
    if(turnPending)return;
    turnPending=true;
    requestAnimationFrame(()=>{turnPending=false;render()});
  }
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw=drag.yaw-(e.clientX-drag.x)*.37;
    pitch=clamp(drag.pitch+(e.clientY-drag.y)*.23,insert?2:-60,insert?87:70);
    turn();
  };
  canvas.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-.001*e.deltaY),.5,ensemble?4.7:insert?3.8:2.2);turn()};
  canvas.ondblclick=()=>{resetOrbit();render()};
  function study(part){
    joint.value=String(part.first+(part.part==='Insert'?1:0));
    // Moving directly between two close-ups also needs a fresh angle.
    if(following)resetOrbit('orbit');
    select('orbit',true);
  }
  if(studio){
    const menu=$('study');
    for(const [name,part] of Object.entries(studio)){
      if(clip(part.cue,1,frames.length))menu.add(new Option(name,name));
    }
    menu.hidden=menu.options.length<2;
    menu.onchange=()=>{
      const part=studio[menu.value];
      if(!part)return;
      menu.selectedIndex=0;
      hold(part.cue);
      study(part);
    };
  }
  pose(initial);
  const entry=q.get('mode');
  if(role&&!entry&&frames[initial-1].active.includes(q.get('role')))study(role);
  else select(buttons.some(b=>b.dataset.mode===entry)?entry:home);
  size();
  const layout=new ResizeObserver(size);
  layout.observe(box);layout.observe(stage);
  if(still?.complete&&!still.naturalWidth)problem(missing);
  else status.hidden=true;
  $('play').disabled=false;
  stage.dataset.ready='yes';
}
start().catch(error=>{
  problem('Cannot open the 3D study. Use a browser with WebGL 2.');
  console.error(error);
});
