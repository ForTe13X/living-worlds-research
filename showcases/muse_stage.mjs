// SPDX-License-Identifier: MIT
// The fitting and the filmed take use the same rig, material response and stage.
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const clamp=T.MathUtils.clamp, vec=(...a)=>new T.Vector3(...a);

async function readModel(){
  const el=document.getElementById('model');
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

export async function openStage(view){
  const scene=new T.Scene();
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
  const mixer=new T.AnimationMixer(model);
  const action=mixer.clipAction(file.animations[0]);
  action.setLoop(T.LoopOnce,1);
  action.clampWhenFinished=true;
  const position=name=>nodes.get(name).getWorldPosition(vec());
  function contacts(){
    for(const [i,code] of ['L','R'].entries()){
      const boot=position('foot.'+code),toe=position('toe2-1.'+code);
      const v=toe.clone().sub(boot);
      floor[i].position.copy(boot).lerp(toe,.42);
      floor[i].position.y=.0002;
      floor[i].material.opacity=clamp((.144-boot.y)/.072,0,1);
      floor[i].rotation.y=Math.atan2(v.x,v.z);
    }
  }
  return {scene,renderer,model,nodes,parts,shapes,rig,mixer,action,position,contacts};
}
