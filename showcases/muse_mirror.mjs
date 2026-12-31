// SPDX-License-Identifier: MIT
// The two skeletons are independently animated in one glTF scene.
// The shot camera stays in metres, including the reversed depth of the answer.
import * as T from 'three';
import { overlay, readModel, stageRenderer, footShadows, placeShadows } from './muse_stage.mjs';

const vec=(...a)=>new T.Vector3(...a);

function lighting(scene){
  const lamp=(x,y,z,r,g,b)=>{
    const light=new T.DirectionalLight(new T.Color(r,g,b),1);
    light.position.set(x,y,z);
    light.target.position.set(0,1.5,0);
    scene.add(light,light.target);
    return light;
  };
  // Projected through the film lens, the near shoulder and far iris
  // receive very different returns from the window.
  const sky=new T.HemisphereLight(new T.Color(.045,.146,.245),new T.Color(.27,.29,.36),1);
  scene.add(sky);
  const key=lamp(-2.86,2.93,-4.52,.54,.49,.51);
  lamp(3.6,4.3,-1.83,.96,.72,.57);
  const rim=lamp(-2.7,4.03,3.5,1.68,.96,.397);
  lamp(1.5,2.9,2.44,.63,.42,.29);
  lamp(-.218,1.786,-.926,.15,.14,.18);
  key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-1.5,right:1.5,bottom:-1.95,top:1.2,near:1,far:10});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(2048,2048);
  key.shadow.normalBias=.00105;
  key.shadow.bias=-.00011;
  key.shadow.radius=1.15;
  const ground=new T.Mesh(new T.PlaneGeometry(12,12),new T.ShadowMaterial({color:0x21170c,opacity:.085}));
  ground.rotation.x=-Math.PI/2;
  ground.position.y=-.001;
  ground.receiveShadow=true;
  scene.add(ground);
  // The window is behind the visitor in the film. Bounce cool fill onto
  // her unlit side when examining the pair from outside the glass.
  const filmSky=sky.color.clone(),filmRim=rim.color.clone();
  return free=>{
    if(free){
      sky.color.setRGB(.37,.43,.5);
      rim.color.setRGB(1.04,.87,.73);
    }else{
      sky.color.copy(filmSky);
      rim.color.copy(filmRim);
    }
    ground.material.opacity=free ? .048 : .085;
  };
}

// A material can occur on both sides and on the face as well as the hand.
// Keep the shared texture but give each return its own material instance.
function paint(object,cache){
  const base=object.material;
  const visitor=object.name.startsWith('Visitor_');
  const hand=object.name.endsWith('Hand');
  const key=base.uuid+Number(visitor)+Number(hand);
  if(cache.has(key))return cache.get(key);
  const m=base.clone(),name=m.name;
  if(name.startsWith('Chestnut')){
    m.roughness=.68;
    m.color.setRGB(...(visitor?[.92,1.02,1.30]:[1.48,1.47,1.48]));
  }else if(name==='Skin_Mask'){
    // The face texture has its own painted highlights. Keep the window
    // reflection broad across the cheek and the bridge of the nose.
    m.roughness=.72;
    if(!visitor)m.color.setRGB(1.13,1.115,1);
  }else if(name==='Skin'){
    m.roughness=.75;
    if(hand)m.color.setRGB(...(visitor?[1.25,1.34,1.39]:[1.65,1.63,1.50]));
    else m.color.setRGB(.87,.87,.92);
  }else if(name.startsWith('Cornea')){
    m.roughness=.19;m.color.setRGB(1.08,1.05,1.09);
  }else if(name==='Enamel'){
    m.roughness=.62;m.color.setRGB(.91,.92,.98);
  }else if(name.startsWith('Linen')){
    m.color.setRGB(...(visitor?[.49,.526,.532]:[.86,.78,.647]));
  }else if(/^(Felt|Ribbon)/.test(name)){
    m.roughness=.88;m.color.setRGB(.72,.79,1.);
  }else if(name==='LeafGold'){
    m.metalness=.38;m.color.setRGB(1.27,1.23,1.12);
  }else if(name==='Silver'){
    m.metalness=.29;m.emissive.setRGB(.044,.042,.035);
  }else if(['Bindings','Card','Joinery'].includes(name)){
    m.color.setRGB(1.10,1.26,1.33);
  }
  cache.set(key,m);
  return m;
}

export async function openMirror(view,probes,offset){
  const renderer=stageRenderer(view),scene=new T.Scene();
  const lights=lighting(scene);
  const file=await readModel();
  const model=file.scene;
  scene.add(model);
  const nodes=new Map(),cache=new Map();
  model.traverse(o=>{
    if(o.isBone)nodes.set(o.userData.sourceJoint,o);
    if(!o.isMesh)return;
    const m=o.material=paint(o,cache);
    o.frustumCulled=!o.isSkinnedMesh;
    o.castShadow=!!o.isSkinnedMesh;
    o.receiveShadow=true;
    if(m.map)m.map.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());
  });
  const mixer=new T.AnimationMixer(model),action=mixer.clipAction(file.animations[0]);
  action.setLoop(T.LoopOnce,1);
  action.clampWhenFinished=true;
  action.play();
  const frame=model.getObjectByName('Frame'),books=model.getObjectByName('Books');
  if(!frame||!books||nodes.size!==208)throw Error('Incomplete mirror set');
  const actors=['Visitor_','Answer_'].map(prefix=>({
    floor:footShadows(scene),position:name=>nodes.get(prefix+name).getWorldPosition(vec())
  }));
  const guide=new T.Line(new T.BufferGeometry().setFromPoints([vec(-.222,.74,0),vec(-.222,1.79,0)]),
    new T.LineDashedMaterial({color:0x654f37,dashSize:.015,gapSize:.009,transparent:true,opacity:.68}));
  guide.computeLineDistances();
  scene.add(guide);
  const marks=probes.map(()=>new T.Object3D());
  const rig=overlay(scene,marks.length);
  const assets=probes.map(p=>{
    const node=p.mesh?model.getObjectByName(p.mesh):nodes.get(p.joint);
    if(!node||p.mesh&&!node.isSkinnedMesh)throw Error('Missing mirror mark');
    return node;
  });
  function pose(row,n){
    mixer.setTime((n-1+offset)/24);
    model.updateMatrixWorld(true);
    for(const {floor,position} of actors)placeShadows(floor,position);
    const attr=rig.geometry.getAttribute('position');
    for(const [i,mark] of marks.entries()){
      const node=assets[i];
      if(probes[i].mesh)node.getVertexPosition(probes[i].index,mark.position).applyMatrix4(node.matrixWorld);
      else mark.position.setFromMatrixPosition(node.matrixWorld);
      mark.updateMatrixWorld(true);
      mark.userData.draw=true;
      attr.setXYZ(i,mark.position.x,mark.position.y,mark.position.z);
    }
    attr.needsUpdate=true;
    return probes.length/2+(n>=35&&n<=87?0:1);
  }
  function viewFrom(shot,mode){
    const free=mode==='outside'||mode==='orbit';
    lights(free);
    books.visible=frame.visible=!free;
    guide.visible=free;
    return mode==='outside'
      ?{target:vec(0,.9,0),distance:4.96}
      :{target:vec(-.12,1.485,0),distance:1.91};
  }
  return {scene,renderer,rig,marks,pose,viewFrom};
}
