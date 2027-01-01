// SPDX-License-Identifier: MIT
// The fitting and the filmed take use the same rig, material response and stage.
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const clamp=T.MathUtils.clamp, vec=(...a)=>new T.Vector3(...a);

function unpack(text){
  if(Uint8Array.fromBase64)return Uint8Array.fromBase64(text);
  const s=atob(text),data=new Uint8Array(s.length);
  for(let i=0;i<s.length;i++)data[i]=s.charCodeAt(i);
  return data;
}

export async function unpackModel(size,block,progress){
  const raw=new Uint8Array(size);
  const zipped=new ReadableStream({
    async pull(controller){
      const text=await block();
      if(text==null){controller.close();return;}
      controller.enqueue(unpack(text));
    }
  });
  // Both the fitting room and the rehearsal declare the original GLB size.
  // Inflate one block at a time into the buffer that goes to GLTFLoader.
  const reader=zipped.pipeThrough(new DecompressionStream('gzip')).getReader();
  let offset=0,next=0;
  for(;;){
    const {done,value}=await reader.read();
    if(done)break;
    raw.set(value,offset);
    offset+=value.length;
    if(progress&&offset>=next){
      progress(Math.floor(offset/raw.byteLength*100));
      next=offset+raw.byteLength/32;
    }
  }
  if(offset!==raw.byteLength)throw Error('Incomplete 3D model');
  if(progress)progress(100);
  return new GLTFLoader().parseAsync(raw.buffer,'');
}

export async function readModel(id='model',progress=null){
  const el=document.getElementById(id),blocks=el.content;
  el.remove();
  return unpackModel(Number(el.dataset.size),()=>{
    const block=blocks.firstElementChild;
    if(!block)return null;
    block.remove();
    return block.textContent;
  },progress);
}

function illumination(world,insert=false){
  const lamp=(pos,color,intensity)=>{
    const light=new T.DirectionalLight(color,intensity);
    light.position.copy(pos);
    light.target.position.set(0,.94,0);
    world.add(light,light.target);
    return light;
  };
  if(insert){
    // Fit separate light passes against the hand, paper and café table
    // through the filmed camera. Preserve the raking sun in the orbit.
    const rgb=(r,g,b)=>new T.Color(r,g,b);
    world.add(new T.HemisphereLight(rgb(.35,.14,.07),rgb(1.19,.92,.76),1));
    const bounce=(x,y,z,tint)=>{
      const light=lamp(vec(x,y,z),tint,1);
      light.target.position.y=.768;
      return light;
    };
    const sun=bounce(3.82,4.25,-4.268,rgb(2.08,1.52,.85));
    bounce(-1.52,4.48,4.182,rgb(1.46,1.15,1.00));
    bounce(-.42,2.74,-4.928,rgb(1.21,.83,.60));
    bounce(-2,1.9,.33,rgb(.34,.52,.56));
    sun.castShadow=true;
    Object.assign(sun.shadow.camera,{left:-.57,right:.57,bottom:-.60,top:.60,near:.1,far:9.5});
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.mapSize.set(2048,2048);
    sun.shadow.bias=-0.00013;
    sun.shadow.normalBias=0.00054;
    sun.shadow.radius=0.78;
    return [];
  }
  world.add(new T.HemisphereLight(new T.Color(.99,.875,.80),new T.Color(.79,.638,.53),1.297));
  const key=lamp(vec(-2.91,3.12,4.39),0xfff4e5,1.66);
  lamp(vec(3.48,3.85,2.47),0xe8f1ff,.81);
  lamp(vec(-2.65,1.62,.45),0xe1edff,.49);
  lamp(vec(-2.22,3.94,-2.6),0xffc385,4.14);
  lamp(vec(1.93,2.8,-3.12),0xffe5bb,1.2);
  key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-1.57,right:1.57,bottom:-1.64,top:1.64,near:1.8,far:10});
  key.shadow.mapSize.set(2048,2048);
  key.shadow.bias=-.00023;
  key.shadow.normalBias=.00142;
  key.shadow.radius=2;
  const receiver=new T.Mesh(new T.PlaneGeometry(16,16), new T.ShadowMaterial({color:0x442a19,opacity:.20}));
  receiver.rotation.x=-Math.PI/2;receiver.receiveShadow=true;receiver.position.y=-.001;
  world.add(receiver);
  return footShadows(world);
}

export function footShadows(world){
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

export function placeShadows(floor,position){
  for(const [i,code] of ['L','R'].entries()){
    const boot=position('foot.'+code),toe=position('toe2-1.'+code);
    const v=toe.clone().sub(boot);
    floor[i].position.copy(boot).lerp(toe,.42);
    floor[i].position.y=.0002;
    floor[i].material.opacity=clamp((.144-boot.y)/.072,0,1);
    floor[i].rotation.y=Math.atan2(v.x,v.z);
  }
}

export function overlay(scene,n){
  const buffer=new T.BufferAttribute(new Float32Array(n*3),3);
  const rig=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({
    color:0xffe3aa,size:6,sizeAttenuation:false,depthTest:false,depthWrite:false
  }));
  rig.geometry.setAttribute('position',buffer);
  rig.renderOrder=50;
  rig.frustumCulled=false;
  scene.add(rig);
  return rig;
}

export function stageRenderer(view){
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:'high-performance'});
  view.appendChild(renderer.domElement);
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.toneMapping=T.NoToneMapping;
  renderer.toneMappingExposure=.95;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  renderer.setPixelRatio(clamp(devicePixelRatio,1.13,1.85));
  return renderer;
}

export async function openStage(view,{insert=false,progress=null,studio=false,renderer=stageRenderer(view),file=null}={}){
  const scene=new T.Scene();
  const floor=studio?null:illumination(scene,insert);
  file??=await readModel('model',progress);
  const model=file.scene;
  scene.add(model);
  if(!studio&&file.animations.length!==1)throw new Error("Can't find the performance");
  const nodes=new Map(), parts=[], shapes=[], dressed=new Set();
  const maxAnisotropy=renderer.capabilities.getMaxAnisotropy();
  model.traverse(o=>{
    if(o.isBone)nodes.set(o.userData.sourceJoint,o);
    if(!o.isMesh)return;
    parts.push(o);
    o.frustumCulled=false;
    o.castShadow=o.receiveShadow=true;
    if(o.morphTargetDictionary)shapes.push(o);
    const m=o.material;
    if(m.name==='CrownGlass'){
      o.castShadow=false;o.receiveShadow=false;
      m.depthWrite=false;m.side=T.FrontSide;
    }
    if(dressed.has(m))return;
    dressed.add(m);
    if(m.name.startsWith('Chestnut')){
      m.roughness=.71;m.specularIntensity=.26;m.color.setRGB(1.14,1.20,1.26);
    }
    if(m.name.startsWith('Skin')){
      m.roughness=.73;
      m.color.setRGB(.836,.887,.947);
      // Let a little of the dyed albedo through the shadow terminator.
      // The real skin shader scatters light in Karma, glTF has no SSS.
      if(m.name==='Skin_Mask'&&m.map){
        m.emissiveMap=m.map;m.emissive.setRGB(.186,.158,.142);
        m.color.setRGB(.786,.833,.848);
      }
    }
    if(m.name==='Mucosa')m.color.setRGB(.33,.31,.30);
    if(m.name==='Enamel'){m.roughness=.61;m.color.setRGB(.996,.97,.969);}
    if(m.name.startsWith('Cornea')){m.roughness=.137;m.color.setRGB(1.22,1.15,1.13);}
    if(m.name.startsWith('Linen'))m.color.setRGB(.88,.814,.71);
    if(m.name.startsWith('Tweed'))m.color.setRGB(1.18,1.16,1.095);
    if(m.name==='Oxblood'){m.color.setRGB(.65,.67,.68);m.roughness=.46;}
    if(m.name.startsWith('Felt'))m.roughness=.80;
    if(insert){
      if(m.name==='Linen')m.color.setRGB(.49,.41,.39);
      if(m.name==='Skin')m.color.setRGB(1.0,1.06,1.19);
      if(m.name==='Marble'){m.roughness=.49;m.color.setRGB(1.,1.035,1.08);}
      if(m.name==='Bindings')m.color.setRGB(1.15,1.85,2.14);
      if(m.name==='Brass'||m.name==='LeafGold'){m.metalness=.5;m.color.setRGB(1.18,1.09,1.39);}
      if(m.name==='Card')m.color.setRGB(.99,.99,1.015);
      if(m.name==='Faience'||m.name==='Saucer')m.color.setRGB(1.205,1.15,1.035);
      if(m.name==='Coffee'){m.color.setRGB(2.32,2.84,3.7);m.roughness=.28;}
    }
    if(m.map)m.map.anisotropy=Math.min(m.name==='Skin_Mask'?6:4,maxAnisotropy);
  });
  if(studio)return {model,scene,renderer,clips:file.animations};
  const rig=new T.SkeletonHelper(insert?nodes.get('wrist.R'):model);
  rig.material.depthTest=false;
  rig.material.transparent=true;
  rig.renderOrder=20;
  scene.add(rig);
  if(nodes.size!==104) throw new Error('Joint map incomplete');
  const mixer=new T.AnimationMixer(model);
  const action=mixer.clipAction(file.animations[0]);
  action.setLoop(T.LoopOnce,1);
  action.clampWhenFinished=true;
  const position=name=>nodes.get(name).getWorldPosition(vec());
  const contacts=()=>placeShadows(floor,position);
  return {scene,renderer,model,nodes,parts,shapes,rig,mixer,action,position,contacts};
}
