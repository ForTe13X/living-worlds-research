// SPDX-License-Identifier: MIT
import * as T from 'three';
import { openStage } from './muse_stage.mjs';
import { studioMaterials, studioTurns } from './muse_turns.mjs';

const $=id=>document.getElementById(id);
const view=$('stage'), status=$('status');
const clamp=T.MathUtils.clamp, rad=T.MathUtils.degToRad;
const vec=(...a)=>new T.Vector3(...a);
const press=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
const state={frame:61.5,style:'Fedora',playing:false,bound:false,rig:false,preset:'full',tieFit:'Fitted',yaw:-66,pitch:0,zoom:1};
const turns=studioTurns();
const overrides=new Map();
const clock=()=>state.orbit?state.angle:state.frame;
const sliders=['smile','blink','gaze','tilt','brow','air'];
const presets={
  full:{span:2.46,yaw:-66,pitch:0},
  portrait:{span:.502,yaw:-17,pitch:0},
  back:{span:1.09,yaw:153,pitch:6},
  tie:{span:.252,yaw:-62,pitch:4},
  ring:{span:.249,yaw:-115,pitch:-9},
  shoes:{span:.762,yaw:57,pitch:15},
};

async function start(){
  const camera=new T.PerspectiveCamera(26,1,.015,32);
  const {scene,renderer,model,nodes,parts,shapes,rig,mixer,action,position,contacts}=await openStage(view,{progress:turns?percent=>{
    status.textContent=percent<100?'Unpacking the sculpt · '+percent+'%':'Lighting the studio…';
  }:null});
  const enamel=turns?studioMaterials(parts):null;
  const knot=parts.find(o=>o.userData.tieFit==='Fitted'&&o.userData.sourcePath.endsWith('/FourInHand'));
  $('raised').hidden=document.querySelector('[data-preset=tie]').hidden=!knot;
  if(turns){
    renderer.shadowMap.type=renderer.extensions.has('EXT_color_buffer_float') ? T.VSMShadowMap : T.PCFShadowMap;
    const bounce=scene.children.find(o=>o.isHemisphereLight);
    if(bounce)bounce.intensity=1.02;
  }
  // Keep the bounced studio lights in camera space for a portrait.
  // Film registration and the other camera positions use world space.
  const lights=scene.children.filter(o=>o.isDirectionalLight).map(l=>[l,l.position.clone()]);
  const upAxis=vec(0,1,0);
  const centre=vec(0,.94,0);
  const key=lights.find(([lamp])=>lamp.castShadow)?.[0];
  function studioLight(yaw,face){
    // The 2K shadow map normally covers a whole figure. In close-up give
    // those samples to the lashes, the enamel and the edge of the hat.
    const pivot=face?position(!state.orbit&&state.preset==='tie'?'spine01':'head'):centre;
    if(turns){
      const intensities=face?[2.06,.76,.43,3.14,1.08]:[1.94,.82,.47,3.28,1.16];
      lights.forEach(([lamp],i)=>{lamp.intensity=intensities[i]??lamp.intensity;});
    }
    for(const [lamp,home] of lights){
      lamp.target.position.copy(pivot);
      lamp.position.copy(home).sub(centre).applyAxisAngle(upAxis,yaw).add(pivot);
    }
    if(key){
      const soft=renderer.shadowMap.type===T.VSMShadowMap;
      key.shadow.intensity=face ? .74 : .65;
      key.shadow.radius=soft ? (face ? 16 : 11) : 3.5;
      key.shadow.blurSamples=11;
      const span=face ? .34 : 1.64;
      Object.assign(key.shadow.camera,{left:-span,right:span,top:span,bottom:-span});
      key.shadow.camera.updateProjectionMatrix();
      key.shadow.bias=face?-.000053:-.00023;
      key.shadow.normalBias=face ? .0003 : .00142;
    }
  }
  // Frame the face relative to the performing head. Its bind orientation
  // includes the bone's own axes, so remove them before measuring yaw.
  const head=nodes.get('head'), neck=new T.Matrix4();
  const skin=parts.find(p=>p.skeleton?.bones.includes(head)).skeleton;
  function heading(bone){
    const bind=skin.boneInverses[skin.bones.indexOf(bone)];
    const forward=vec(0,0,1).transformDirection(neck.multiplyMatrices(bone.matrixWorld,bind));
    return Math.atan2(forward.x,forward.z);
  }
  const weight=key=>{
    const o=shapes.find(g=>Object.hasOwn(g.morphTargetDictionary,key));
    return o?o.morphTargetInfluences[o.morphTargetDictionary[key]]:0;
  };
  const setWeight=(key,value)=>{
    for(const o of shapes){
      const idx=o.morphTargetDictionary[key];
      if(idx!==undefined)o.morphTargetInfluences[idx]=value;
    }
  };
  function face(){
    const b=weight('Blink')+weight('BlinkSmile')+weight('BlinkHalf');
    const s=weight('Smile')+weight('BlinkSmile')+.5*(weight('HalfSmile')+weight('BlinkHalf'));
    const values={
      smile:overrides.get('smile')??s,
      blink:overrides.get('blink')??b,
      gaze:overrides.get('gaze')??(weight('LookRight')-weight('LookLeft')),
      tilt:overrides.get('tilt')??(weight('LookUp')-weight('LookDown')),
      air:overrides.get('air')??weight('Breeze'),
      brow:overrides.get('brow')??weight('LiftBrow'),
    };
    if(enamel)enamel(values.smile);
    const half=1-Math.abs(values.smile*2-1),full=values.smile-.5*half;
    const k=values.blink;
    // An animated shirt and tie have separate wind keys. Keep their phase
    // offset until the user actually directs a new gust.
    if(overrides.has('air')){
      const lift=Math.max(0,values.air),d=Math.abs(2*lift-1);
      const billow=1-d-Math.max(0,.17-d)**2/.34;
      setWeight('TakeAir',billow);
      setWeight('InFlight',lift-.5*billow);
    }
    if(overrides.has('smile')){
      const t=clamp((.405-values.smile)/(.405-.161),0,1);
      setWeight('LipPressure',2*values.smile*t*t*(3-2*t));
    }
    for(const [key,v] of Object.entries({
      Smile:full*(1-k),HalfSmile:half*(1-k),Blink:(1-half-full)*k,
      BlinkSmile:full*k,BlinkHalf:half*k,LookRight:Math.max(values.gaze,0),LookLeft:Math.max(-values.gaze,0),LiftBrow:values.brow,
      LookUp:Math.max(values.tilt,0),LookDown:Math.max(-values.tilt,0),Breeze:values.air
    }))setWeight(key,v);
    for(const name of sliders){
      $(name).value=Math.round(values[name]*100);
      const degrees=name==='gaze'?21:name==='tilt'?(values.tilt>0?9:10):0;
      $(name+'-v').textContent=degrees?Math.round(values[name]*degrees)+'°':Math.round(values[name]*100)+'%';
    }
  }

  // These guides are readings of the second painted study in its own
  // 1024 by 1536 pixel space. Keep the same orthographic scale on both
  // axes. The scale is independent of orbit, resize and the overlay.
  const paperCamera=new T.OrthographicCamera(-1,1,1,-1,.01,32);
  const review={open:false,step:false,superimpose:false,guides:false};
  const standing={
    column:474,cx:237,root:238,frame:1,yaw:0,ground:1464,scale:1420/1.813206,
    marks:{Crown:44,Eyes:150,Chin:242,Shoulders:350,Waist:542,Hip:745,Fingers:895,Sole:1464}
  };
  const stride={
    column:740,cx:716,root:689,frame:61.5,yaw:-72,ground:1453,scale:1416/1.822,
    marks:{Hat:37,Eyes:160,Chin:252,Knot:355,Waist:558,Hip:758,Sole:1453}
  };
  const paper=()=>review.step?stride:standing;
  const main=view.parentElement;
  let saved;
  function poseStudy(step){
    const sheet=step?stride:standing;
    review.step=step;
    $('reference').classList.toggle('stride',step);
    press('stride',step);press('standing',!step);
    bind(false);dress(step);select('full');
    Object.assign(state,{rig:false,frame:sheet.frame,yaw:sheet.yaw,pitch:0});
    $('modelLabel').textContent='Houdini · '+String(sheet.frame).padStart(3,'0');
    $('guides').replaceChildren(...Object.entries(sheet.marks).map(([label,y])=>{
      const mark=document.createElement('i');
      mark.style.top=y*100/1536+'%';
      mark.dataset.point=label+' '+y;
      return mark;
    }));
    reframeStudy();
    redraw();
  }
  function opacity(){
    const v=$('fade').value;
    $('fade-v').textContent=v+'%';
    view.style.opacity=review.superimpose?v/100:1;
  }
  function reframeStudy(){
    if(!review.open)return;
    const sheet=paper(),w=main.clientWidth,h=main.clientHeight;
    const over=review.superimpose;
    $('fadeBox').hidden=!over;
    $('labels').hidden=over;
    $('guides').hidden=!review.guides;
    press('rule',review.guides);press('overlay',over);
    const top=$('reviewHeader').offsetHeight+6;
    const base=$('compareTools').offsetHeight+6;
    const room=Math.max(1,h-top-base-(over?0:24));
    const gap=over?0:Math.min(w*.046,42);
    const fit=Math.min(room/1536,(w*.965-gap)/(sheet.column*(over?1:2)));
    const height=1536*fit,width=sheet.column*fit;
    const left=(w-(over?width:2*width+gap))/2;
    const right=left+(over?0:width+gap);
    const y=top+(room-height)/2;
    const setBox=(el,x,wide)=>Object.assign(el.style,{
      left:x+'px',top:y+'px',width:wide+'px',height:height+'px'
    });
    setBox($('reference'),left,width);
    setBox($('guides'),left,right-left+width);
    setBox(view,right,width);
    $('paperLabel').style.left=(left+width/2)+'px';
    $('modelLabel').style.left=(right+width/2)+'px';
    $('labels').style.bottom=(h-y-height-20)+'px';
    $('study').style.left=(width/2-sheet.cx*fit)+'px';
    opacity();
    sizing();
    $('review').dataset.size=[w,h].join('x');
  }
  function compare(on){
    if(!on&&!review.open)return;
    if(on){
      saved={pose:{...state},values:Array.from(overrides)};
      setPlaying(false);showControls(false);
    }
    review.open=on;
    main.classList.toggle('comparing',on);
    $('reference').hidden=$('review').hidden=!on;
    if(on){
      poseStudy(state.style==='Fedora');
      $('exit').focus({preventScroll:true});
    }else{
      view.removeAttribute('style');
      const p=saved.pose;
      select(p.preset);bind(p.bound);dress(p.style==='Fedora');
      Object.assign(state,p,{playing:false});
      if(p.orbit){match(true);state.zoom=p.zoom;}
      press('rig',p.rig);
      for(const [k,v] of saved.values)overrides.set(k,v);
      if(p.playing)setPlaying(true);
      sizing();redraw();$('compare').focus({preventScroll:true});
    }
  }
  function matchProjection(){
    const sheet=paper();
    const height=1536/sheet.scale/state.zoom, width=sheet.column/sheet.scale/state.zoom;
    const x=(sheet.cx-sheet.root)/sheet.scale;
    const focus=vec(x*Math.cos(rad(sheet.yaw)),(sheet.ground-768)/sheet.scale,-x*Math.sin(rad(sheet.yaw)));
    Object.assign(paperCamera,{left:-width/2,right:width/2,top:height/2,bottom:-height/2});
    paperCamera.position.setFromSphericalCoords(5,Math.PI/2-rad(state.pitch),rad(state.yaw)).add(focus);
    paperCamera.lookAt(focus);
    paperCamera.updateProjectionMatrix();
    return paperCamera;
  }
  if($('study')){
    $('compare').hidden=false;
    $('compare').disabled=false;
    $('compare').onclick=()=>compare(true);
    $('exit').onclick=()=>compare(false);
    $('standing').onclick=()=>poseStudy(false);
    $('stride').onclick=()=>poseStudy(true);
    $('rule').onclick=()=>{review.guides=!review.guides;reframeStudy();};
    $('overlay').onclick=()=>{review.superimpose=!review.superimpose;reframeStudy();};
    $('fade').oninput=opacity;
    window.addEventListener('resize',reframeStudy);
    new ResizeObserver(reframeStudy).observe($('compareTools'));
  }

  let framePending=false;
  const natural=shapes.map(o=>o.morphTargetInfluences.slice());
  function paint(){
    framePending=false;
    if(state.orbit)state.frame=turns.lens(state.style).pose;
    model.position.set(0,0,0);
    // Restore the unmodified animation before applying the live controls.
    // A mixer may skip unchanged tracks when a slider is released.
    shapes.forEach((o,i)=>{o.morphTargetInfluences.splice(0,natural[i].length,...natural[i]);});
    if(state.bound){
      action.stop();
    }else{
      action.reset().play();
      mixer.setTime((state.frame-1)/24);
    }
    shapes.forEach((o,i)=>{natural[i]=o.morphTargetInfluences.slice();});
    face();
    model.updateMatrixWorld(true);
    const root=position("root");
    model.position.set(-root.x,0,-root.z);
    model.updateMatrixWorld(true);
    rig.visible=state.rig;
    for(const piece of parts){
      const alt=!!piece.userData.alternative, path=piece.userData.sourcePath;
      const fit=piece.userData.tieFit;
      if(fit&&fit!==state.tieFit){piece.visible=false;continue;}
      piece.visible=alt?state.style==='Loose':(state.style==='Fedora'||!/^\/Muse\/(Fedora|Hair|Necktie)\//.test(path));
    }
    contacts();
    const heads=position("head"),feet=position("foot.L").lerp(position("foot.R"),.5);
    const targets={full:vec(0,.92,0),portrait:heads.add(vec(0,.029,0)),back:position("spine03").add(vec(0,.099,0)),ring:position("finger4-1.R").lerp(position("finger4-2.R"),.25),shoes:vec(feet.x,.18,feet.z+.043)};
    if(state.preset==='tie'){
      // Track a fixed point on the fitted knot in both views. Moving
      // the camera with the raised mesh would cancel part of the change.
      targets.tie=knot.getVertexPosition(0,vec()).applyMatrix4(knot.matrixWorld);
      targets.tie.y+=.021;
    }
    const target=targets[state.preset];
    const wide=view.clientWidth>680;
    const preset=presets[state.preset];
    let span=preset.span;
    if(state.bound&&state.preset==='full')span=Math.max(span,1.61/camera.aspect);
    if(!wide)span*=Math.max(1.22,(state.preset==='full' ? .65 : 1.04)/camera.aspect);
    if(state.preset==='portrait'&&wide)span*=Math.max(1,1.42/camera.aspect);
    span/=state.zoom;
    const distance=span/(2*Math.tan(rad(camera.fov/2)));
    let azimuth=rad(state.yaw);
    if(state.preset==='portrait')azimuth+=heading(head);
    if(state.preset==='tie')azimuth+=heading(nodes.get('spine01'));
    camera.position.setFromSphericalCoords(distance,Math.PI/2-rad(state.pitch),azimuth).add(target);
    camera.lookAt(target);
    camera.setViewOffset(camera.aspect,1,0,wide?(state.preset==='full'?.042:.005):.039,camera.aspect,1);
    camera.updateProjectionMatrix();
    const time=clock();
    $('frame').textContent=String(Math.floor(time)).padStart(3,'0')+(time%1?String(time%1).slice(1):'');
    $('scrub').value=time;
    $('scrub').style.setProperty('--amount',((time-1)/143*100)+'%');
    const active=state.orbit?turns.align(state,camera.aspect):review.open?matchProjection():camera;
    const close=state.orbit?state.style==='Loose':['portrait','tie'].includes(state.preset)&&!review.open;
    main.classList.toggle('detail',!state.orbit&&!review.open&&(state.preset!=='full'||state.zoom>1.18));
    const direction=vec(0,0,1).applyQuaternion(active.quaternion);
    const lightYaw=state.orbit?Math.atan2(direction.x,direction.z):close?azimuth:0;
    if(turns)studioLight(lightYaw,close);
    else for(const [lamp,home] of lights)lamp.position.copy(home).applyAxisAngle(upAxis,lightYaw);
    renderer.render(scene,active);
    if(state.orbit)view.dataset.angle=String(state.angle);
    else delete view.dataset.angle;
    view.dataset.frame=String(state.frame);
  }

  function redraw(){
    if(!framePending){
      framePending=true;
      requestAnimationFrame(paint);
    }
  }
  const sizing=()=>{
    const w=view.clientWidth,h=view.clientHeight;
    if(!w||!h)return;
    if(state.orbit){
      const printHeight=Math.min(h,w/.8);
      Object.assign($('gate').style,{height:printHeight+'px',width:.8*printHeight+'px'});
    }
    const scale=review.open?clamp(devicePixelRatio,1.85,2.5)
      :turns?Math.min(2.25,Math.sqrt(6000000/(w*h)),Math.max(1.85,devicePixelRatio))
      :clamp(devicePixelRatio,1.13,1.85);
    if(scale!==renderer.getPixelRatio())renderer.setPixelRatio(scale);
    renderer.setSize(w,h,false);
    camera.aspect=w/h;
    redraw();
  };
  new ResizeObserver(sizing).observe(view);
  let playStart=0;
  const run=now=>{
    if(!state.playing)return;
    const t=clamp((now-playStart)*.024+1,1,144);
    if(state.orbit)state.angle=Math.floor(t);
    else state.frame=t;
    redraw();
    if(clock()===144)setPlaying(false);
    else requestAnimationFrame(run);
  };
  function setPlaying(on){
    if(on){
      if(clock()>=144){
        if(state.orbit)state.angle=1;
        else state.frame=1;
      }
      bind(false);
      overrides.clear();
      playStart=performance.now()-(clock()-1)/.024;
    }
    state.playing=on;
    $('play').firstElementChild.firstElementChild.setAttribute('d',on?'M5 3H10V21H5ZM14 3H19V21H14Z':'M7 3L21 12L7 21Z');
    $('play').setAttribute('aria-label',(on?'Pause ':'Play ')+(state.orbit?'rotation':'walk'));
    if(on)requestAnimationFrame(run);
  }
  function bind(on){
    if(on)setPlaying(false);
    state.bound=on;press('rest',on);press('walk',!on&&!state.orbit);
    overrides.clear();
    redraw();
  }
  function match(on){
    if(!turns)return;
    setPlaying(false);
    state.orbit=on;state.zoom=1;
    if(on)bind(false);
    press('orbit',on);press('walk',!state.bound&&!on);
    for(const b of document.querySelectorAll('[data-preset]'))b.setAttribute('aria-pressed',!on&&b.dataset.preset===state.preset);
    $('scrub').step=on?'1':'.25';
    $('scrub').setAttribute('aria-label',on?'Exposure in the studio turn':'Pose in the six-second walk');
    $('play').setAttribute('aria-label',on?'Play rotation':'Play walk');
    main.classList.toggle('orbiting',on);
    $('gate').hidden=!on;
    sizing();
  }
  function select(name){
    if(state.orbit)match(false);
    Object.assign(state,{preset:name,zoom:1,yaw:presets[name].yaw,pitch:presets[name].pitch});
    for(const b of document.querySelectorAll('[data-preset]'))b.setAttribute('aria-pressed',String(b.dataset.preset===name));
    redraw();
  }
  function dress(hat){
    state.style=hat?'Fedora':'Loose';
    press('hat',hat);press('loose',!hat);
    redraw();
  }
  function tieFit(raised){
    state.tieFit=raised?'Raised':'Fitted';
    press('raised',raised);
    if(knot)view.dataset.tieFit=state.tieFit;
  }
  function restart(){
    tieFit(false);
    setPlaying(false);bind(false);dress(true);select('full');
    state.rig=false;press('rig',false);state.frame=61.5;
    redraw();
  }
  function showControls(show){
    $('studio').parentElement.classList.toggle('open',show);
    $('studio').setAttribute('aria-expanded',String(show));
  }
  function scrub(f){
    setPlaying(false);bind(false);
    if(state.orbit)state.angle=clamp(Math.round(f),1,144);
    else state.frame=clamp(f,1,144);
    redraw();
  }
  for(const el of document.querySelectorAll('[data-preset]')){
    el.onclick=()=>{select(el.dataset.preset);showControls(false);};
  }
  $('studio').onclick=()=>showControls($('studio').getAttribute('aria-expanded')!=='true');
  $('scrub').oninput=()=>scrub(Number($('scrub').value));
  tieFit(false);
  $('raised').onclick=()=>{tieFit(state.tieFit!=='Raised');redraw();};
  $('hat').onclick=()=>dress(true);
  $('loose').onclick=()=>dress(false);
  $('rest').onclick=()=>{if(state.orbit)match(false);bind(true);};
  $('walk').onclick=()=>{if(state.orbit)match(false);bind(false);};
  if(turns){
    const initial=turns.start();
    state.angle=initial.angle;
    $('orbit').hidden=false;
    $('orbit').onclick=()=>{match(true);showControls(false);};
    $('rest').textContent='Rest';
    dress(initial.hat);
    match(true);
  }
  $('reset').onclick=restart;
  $('rig').onclick=()=>{state.rig=!state.rig; press('rig',state.rig);redraw();};
  $('play').onclick=()=>setPlaying(!state.playing);
  for(const name of sliders){
    $(name).oninput=e=>{
      setPlaying(false);
      overrides.set(name,Number(e.target.value)/100);
      redraw();
    };
  }
  document.onkeydown=e=>{
    if(review.open&&e.key==='Escape'){compare(false);e.preventDefault();return;}
    if(review.open&&[' ','.',','].includes(e.key))return;
    if(e.target.matches?.('input,button')||e.altKey||e.ctrlKey||e.metaKey)return;
    const move=e.shiftKey?1:6;
    if(state.orbit&&['ArrowLeft','ArrowRight','ArrowDown','ArrowUp',',','.'].includes(e.key)){
      e.preventDefault();
      const delta=['ArrowLeft','ArrowDown',','].includes(e.key)?-1:1;
      scrub(1+(state.angle+143+delta)%144);
      return;
    }
    switch(e.key){
      case ' ':setPlaying(!state.playing);break;
      case 'Escape':showControls(false);restart();break;
      case 'ArrowLeft':state.yaw-=move;break;
      case 'ArrowRight':state.yaw+=move;break;
      case 'ArrowUp':state.pitch=clamp(state.pitch+move,-67,79);break;
      case 'ArrowDown':state.pitch=clamp(state.pitch-move,-67,79);break;
      case ',':scrub(state.frame-1);break;
      case '.':scrub(state.frame+1);break;
      default:return;
    }
    e.preventDefault();redraw();
  };
  let drag=null;
  view.onpointerdown=e=>{
    view.setPointerCapture(e.pointerId);
    if(state.orbit)setPlaying(false);
    drag={x:e.clientX,y:e.clientY,yaw:state.yaw,pitch:state.pitch,angle:state.angle};
    showControls(false);
  };
  view.onpointerup=view.onpointercancel=view.onlostpointercapture=()=>{drag=null;};
  view.onpointermove=e=>{
    if(!drag)return;
    if(state.orbit){
      const angle=drag.angle-1-Math.round((e.clientX-drag.x)*144/Math.max(360,view.clientWidth*.8));
      state.angle=1+((angle%144)+144)%144;
      redraw();return;
    }
    state.yaw=drag.yaw-(e.clientX-drag.x)*.32;
    state.pitch=clamp(drag.pitch+(e.clientY-drag.y)*.23,-67,79);
    redraw();
  };
  view.addEventListener('wheel',e=>{
    e.preventDefault();state.zoom=clamp(state.zoom*Math.exp(-e.deltaY*.0011),.51,2.3);redraw();
  },{passive:false});
  view.ondblclick=()=>state.orbit?match(true):review.open?poseStudy(review.step):select(state.preset);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)setPlaying(false);});
  sizing();
  paint();
  status.hidden=true;
  $('play').disabled=false;
  view.dataset.joints=nodes.size;
  view.dataset.ready='yes';
}
start().catch(error=>{
  status.textContent='This fitting room needs a recent browser with WebGL 2. The USD and GLB files open directly in a 3D application.';
  status.hidden=false;
  console.error(error);
});
