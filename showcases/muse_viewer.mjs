// SPDX-License-Identifier: MIT
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const $=id=>document.getElementById(id);
const view=$('stage'), status=$('status');
const clamp=T.MathUtils.clamp, rad=T.MathUtils.degToRad;
const vec=(...a)=>new T.Vector3(...a);
const press=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
const state={frame:61.5,style:'Fedora',playing:false,bound:false,rig:false,preset:'full',yaw:-66,pitch:0,zoom:1};
const overrides=new Map();
const sliders=['smile','blink','gaze','tilt','brow','air'];
const presets={
  full:{span:2.46,yaw:-66,pitch:0},
  portrait:{span:.502,yaw:-17,pitch:0},
  back:{span:1.09,yaw:153,pitch:6},
  ring:{span:.249,yaw:-115,pitch:-9},
  shoes:{span:.762,yaw:57,pitch:15},
};

async function readModel(){
  const el=$('model');
  const contents=el.textContent.trim();
  const parts=[];
  for(let i=0;i<contents.length;i+=32768){
    const s=atob(contents.slice(i,i+32768));
    const a=new Uint8Array(s.length);
    for(let j=0;j<s.length;j++)a[j]=s.charCodeAt(j);
    parts.push(a);
  }
  el.remove();
  const zipped=new Blob(parts).stream();
  const raw=await new Response(zipped.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return new GLTFLoader().parseAsync(raw,'');
}

function illumination(world){
  const lamp=(pos,color,intensity)=>{
    const light=new T.DirectionalLight(color,intensity);
    light.position.copy(pos);
    light.target.position.set(0,.94,0);
    world.add(light,light.target);
    return light;
  };
  world.add(new T.HemisphereLight(0xf6eeea,0xe8cfaf,1.12));
  const key=lamp(vec(-2.21,3.88,3.85),0xfff4e5,1.54);
  lamp(vec(3.6,2.47,1.93),0xe8f1ff,.67);
  lamp(vec(-2.65,1.62,.45),0xe1edff,.66);
  lamp(vec(-1.33,3.44,-3.03),0xffc385,4.55);
  lamp(vec(1.93,2.8,-3.12),0xffe5bb,1.76);
  key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-1.57,right:1.57,bottom:-1.64,top:1.64,near:1.8,far:10});
  key.shadow.mapSize.set(2048,2048);
  key.shadow.bias=-.00023;
  key.shadow.normalBias=.00142;
  key.shadow.radius=2;
  const receiver=new T.Mesh(new T.PlaneGeometry(16,16), new T.ShadowMaterial({color:0x442a19,opacity:.20}));
  receiver.rotation.x=-Math.PI/2;receiver.receiveShadow=true;receiver.position.y=-.001;
  world.add(receiver);
  const pad=document.createElement('canvas');pad.width=pad.height=128;
  const g=pad.getContext('2d'),r=g.createRadialGradient(64,64,0,64,64,64);
  r.addColorStop(0,'rgba(33,15,4,0.65)');r.addColorStop(.42,'rgba(33,15,4,0.37)');r.addColorStop(1,'rgba(33,15,4,0)');
  g.fillStyle=r;g.fillRect(0,0,128,128);
  const texture=new T.CanvasTexture(pad);texture.colorSpace=T.SRGBColorSpace;
  return ['L','R'].map(side=>{
    const material=new T.MeshBasicMaterial({map:texture,transparent:true,depthWrite:false});
    const shadow=new T.Mesh(new T.PlaneGeometry(.26,.49),material);
    shadow.rotation.order='YXZ';
    shadow.rotation.x=-Math.PI/2;
    shadow.name='Contact_'+side;
    world.add(shadow);
    return shadow;
  });
}

async function start(){
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(26,1,.015,32);
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:'high-performance'});
  view.appendChild(renderer.domElement);
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.toneMapping=T.NoToneMapping;
  renderer.toneMappingExposure=.95;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  renderer.setPixelRatio(clamp(devicePixelRatio,1.13,1.85));
  const floor=illumination(scene);
  const file=await readModel();
  const model=file.scene;
  scene.add(model);
  if(file.animations.length!==1)throw new Error("Can't find the walk");
  const nodes=new Map(), parts=[], shapes=[];
  model.traverse(o=>{
    if(o.isBone)nodes.set(o.userData.sourceJoint,o);
    if(!o.isMesh)return;
    parts.push(o);
    o.frustumCulled=false;
    o.castShadow=o.receiveShadow=true;
    const m=o.material;
    if(m.name==='Chestnut'){m.roughness=.66;m.specularIntensity=.21;}
    if(m.name.startsWith('Skin')){m.roughness=.73;m.color.setRGB(.97,1.,1.06);}
    if(m.name==='Enamel'){m.roughness=.61;m.color.setRGB(.99,.967,.962);}
    if(m.name==='Cornea'){m.roughness=.137;m.color.setRGB(1.12,1.11,1.08);}
    if(m.name.startsWith('Linen'))m.color.setRGB(.88,.814,.71);
    if(m.name.startsWith('Tweed'))m.color.setRGB(1.18,1.16,1.095);
    if(m.name==='Oxblood'){m.color.setRGB(.65,.67,.68);m.roughness=.46;}
    if(m.name==='Felt')m.roughness=.85;
    if(m.map){m.map.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());}
    if(o.morphTargetDictionary)shapes.push(o);
  });
  const rig=new T.SkeletonHelper(model);
  rig.material.depthTest=false;
  rig.material.transparent=true;
  rig.renderOrder=20;
  scene.add(rig);
  if(nodes.size!==104) throw new Error('Joint map incomplete');
  // Frame the face relative to the performing head. Its bind orientation
  // includes the bone's own axes, so remove them before measuring yaw.
  const head=nodes.get('head'), neck=new T.Matrix4();
  const skin=parts.find(p=>p.skeleton?.bones.includes(head)).skeleton;
  const bindInverse=skin.boneInverses[skin.bones.indexOf(head)];
  const mixer=new T.AnimationMixer(model);
  const action=mixer.clipAction(file.animations[0]);
  action.setLoop(T.LoopOnce,1);
  action.clampWhenFinished=true;
  const position=name=>nodes.get(name).getWorldPosition(vec());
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
    const half=1-Math.abs(values.smile*2-1),full=values.smile-.5*half;
    const k=values.blink,wind=Math.max(0,values.air),billow=1-Math.abs(2*wind-1);
    for(const [key,v] of Object.entries({
      Smile:full*(1-k),HalfSmile:half*(1-k),Blink:(1-half-full)*k,
      BlinkSmile:full*k,BlinkHalf:half*k,LookRight:Math.max(values.gaze,0),LookLeft:Math.max(-values.gaze,0),LiftBrow:values.brow,
      LookUp:Math.max(values.tilt,0),LookDown:Math.max(-values.tilt,0),Breeze:values.air,
      TakeAir:billow,InFlight:wind-.5*billow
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
      piece.visible=alt?state.style==='Loose':(state.style==='Fedora'||!/^\/Muse\/(Fedora|Hair|Necktie)\//.test(path));
    }
    for(const [i,code] of ['L','R'].entries()){
      const boot=position('foot.'+code),toe=position('toe2-1.'+code);
      const v=toe.clone().sub(boot);
      floor[i].position.copy(boot).lerp(toe,.42);
      floor[i].position.y=.0002;
      floor[i].material.opacity=clamp((.144-boot.y)/.072,0,1);
      floor[i].rotation.y=Math.atan2(v.x,v.z);
    }
    const heads=position("head"),feet=position("foot.L").lerp(position("foot.R"),.5);
    const targets={full:vec(0,.92,0),portrait:heads.add(vec(0,.029,0)),back:position("spine03").add(vec(0,.099,0)),ring:position("finger4-1.R").lerp(position("finger4-2.R"),.25),shoes:vec(feet.x,.18,feet.z+.043)};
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
    if(state.preset==='portrait'){
      const forward=vec(0,0,1).transformDirection(neck.multiplyMatrices(head.matrixWorld,bindInverse));
      azimuth+=Math.atan2(forward.x,forward.z);
    }
    camera.position.setFromSphericalCoords(distance,Math.PI/2-rad(state.pitch),azimuth).add(target);
    camera.lookAt(target);
    camera.setViewOffset(camera.aspect,1,0,wide?(state.preset==='full'?.042:.005):.039,camera.aspect,1);
    camera.updateProjectionMatrix();
    $('frame').textContent=String(Math.floor(state.frame)).padStart(3,'0')+(state.frame%1?String(state.frame%1).slice(1):'');
    $('scrub').value=state.frame;
    $('scrub').style.setProperty('--amount',((state.frame-1)/143*100)+'%');
    renderer.render(scene,review.open?matchProjection():camera);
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
    const scale=review.open?clamp(devicePixelRatio,1.85,2.5):clamp(devicePixelRatio,1.13,1.85);
    if(scale!==renderer.getPixelRatio())renderer.setPixelRatio(scale);
    renderer.setSize(w,h,false);
    camera.aspect=w/h;
    redraw();
  };
  new ResizeObserver(sizing).observe(view);
  let playStart=0;
  const run=now=>{
    if(!state.playing)return;
    state.frame=clamp((now-playStart)*.024+1,1,144);
    redraw();
    if(state.frame===144)setPlaying(false);
    else requestAnimationFrame(run);
  };
  function setPlaying(on){
    if(on){
      if(state.frame>=144)state.frame=1;
      bind(false);
      overrides.clear();
      playStart=performance.now()-(state.frame-1)/.024;
    }
    state.playing=on;
    $('play').firstElementChild.firstElementChild.setAttribute('d',on?'M5 3H10V21H5ZM14 3H19V21H14Z':'M7 3L21 12L7 21Z');
    $('play').setAttribute('aria-label',on?'Pause walk':'Play walk');
    if(on)requestAnimationFrame(run);
  }
  function bind(on){
    if(on)setPlaying(false);
    state.bound=on;press('rest',on);press('walk',!on);
    overrides.clear();
    redraw();
  }
  function select(name){
    Object.assign(state,{preset:name,zoom:1,yaw:presets[name].yaw,pitch:presets[name].pitch});
    for(const b of document.querySelectorAll('[data-preset]'))b.setAttribute('aria-pressed',String(b.dataset.preset===name));
    redraw();
  }
  function dress(hat){
    state.style=hat?'Fedora':'Loose';
    press('hat',hat);press('loose',!hat);
    redraw();
  }
  function restart(){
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
    state.frame=clamp(f,1,144);
    redraw();
  }
  for(const el of document.querySelectorAll('[data-preset]')){
    el.onclick=()=>{select(el.dataset.preset);showControls(false);};
  }
  $('studio').onclick=()=>showControls($('studio').getAttribute('aria-expanded')!=='true');
  $('scrub').oninput=()=>scrub(Number($('scrub').value));
  $('hat').onclick=()=>dress(true);
  $('loose').onclick=()=>dress(false);
  $('rest').onclick=()=>bind(true);
  $('walk').onclick=()=>bind(false);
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
    drag={x:e.clientX,y:e.clientY,yaw:state.yaw,pitch:state.pitch};
    showControls(false);
  };
  view.onpointerup=view.onpointercancel=view.onlostpointercapture=()=>{drag=null;};
  view.onpointermove=e=>{
    if(!drag)return;
    state.yaw=drag.yaw-(e.clientX-drag.x)*.32;
    state.pitch=clamp(drag.pitch+(e.clientY-drag.y)*.23,-67,79);
    redraw();
  };
  view.addEventListener('wheel',e=>{
    e.preventDefault();state.zoom=clamp(state.zoom*Math.exp(-e.deltaY*.0011),.51,2.3);redraw();
  },{passive:false});
  view.ondblclick=()=>review.open?poseStudy(review.step):select(state.preset);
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
