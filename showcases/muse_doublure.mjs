// SPDX-License-Identifier: MIT
// The two figures share every expensive map and surface, but have separate
// skeletons, actions and shader weights. The set stays in Houdini metres.
import * as T from 'three';
import {clone} from 'three/addons/utils/SkeletonUtils.js';
import {openStage,overlay,readModel,footShadows,placeShadows} from './muse_stage.mjs';

const vec=(...v)=>new T.Vector3(...v);
// Turn the isolated head against a continuous studio sweep. The
// one-sided stage, shutters and ends of the floor belong to the film.
function portraitBackdrop(){
  const paper=document.createElement('canvas');
  paper.width=768;paper.height=432;
  const ctx=paper.getContext('2d');
  const falloff=ctx.createRadialGradient(327,228,31,337,241,448);
  falloff.addColorStop(0,'#978373');
  falloff.addColorStop(.62,'#76675c');
  falloff.addColorStop(1,'#514640');
  ctx.fillStyle=falloff;ctx.fillRect(0,0,paper.width,paper.height);
  const texture=new T.CanvasTexture(paper);
  texture.colorSpace=T.SRGBColorSpace;
  return texture;
}

function lights(scene){
  scene.background=new T.Color(0x463637);
  scene.add(new T.HemisphereLight(0xf4efee,0xbd8e71,1.06));
  function light(pos,colour,strength){
    const src=new T.DirectionalLight(colour,strength);
    src.position.fromArray(pos);src.target.position.y=1.15;
    scene.add(src,src.target);return src;
  }
  light([-1.67,3.12,2.74],0xffede0,1.31);
  light([2.45,2.22,2.47],0xbcd9ff,.39);
  light([-2.55,2.48,-1.61],0xffc380,1.14);
  const sun=light([-7.63,5.16,1.86],0xffd596,2.12);
  sun.castShadow=true;
  sun.shadow.mapSize.set(2048,2048);
  Object.assign(sun.shadow.camera,{left:-3.7,right:3.7,bottom:-3.2,top:3.2,near:.1,far:15});
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.normalBias=.001;sun.shadow.bias=-.00008;sun.shadow.radius=3;
}

function player(model,clips,look){
  const joints=new Map(),parts=new Map();
  const mixer=new T.AnimationMixer(model);
  model.matrixAutoUpdate=false;
  model.traverse(o=>{
    if(o.isBone)joints.set(o.userData.sourceJoint,o);
    if(!o.isMesh)return;
    const {sourcePath,alternative}=o.userData;
    if(look!=='Insert')o.visible=alternative?look==='Loose'
      :look==='Fedora'||!/^\/Muse\/(Fedora|Hair|Necktie)\//.test(sourcePath);
    if(o.visible&&sourcePath)parts.set(sourcePath.split('/').at(-1),o);
    o.frustumCulled=false;
    o.castShadow=o.receiveShadow=true;
  });
  let playing=null;
  return {model,joints,parts,cue(name,role,n){
    if(playing!==name){
      mixer.stopAllAction();
      const clip=T.AnimationClip.findByName(clips,name);
      if(!clip)throw Error('Missing performance '+name);
      const action=mixer.clipAction(clip);
      action.setLoop(T.LoopOnce,1);action.clampWhenFinished=true;
      action.play();playing=name;
    }
    model.matrix.fromArray(role.matrix);
    model.visible=true;
    mixer.setTime((n-role.start+role.opening)/24);
    model.updateMatrixWorld(true);
  }};
}

// Rehearse the practical cues on their filmed frames. The nine disks
// become spots in glTF. One high source casts the contact shadows.
function eveningSet(world){
  const {model,scene}=world;
  scene.background=new T.Color(0x283853);
  scene.add(new T.HemisphereLight(0xb6d9ff,0xa77863,.47));
  const room=model.getObjectByName('Arcade'),rain=model.getObjectByName('Drizzle');
  const bulbs=[],lamps=[],floor=footShadows(room);
  room.traverse(o=>{
    if(!o.isMesh)return;
    o.castShadow=false;
    const m=o.material;
    if(m.userData.emissionColor){
      m.emissive.setRGB(...m.userData.emissionColor);
      m.emissiveIntensity=m.userData.luminance;
      if(m.userData.lamp)bulbs.push(m);
    }
  });
  rain.traverse(o=>{o.castShadow=o.receiveShadow=false;});
  model.traverse(o=>{
    if(!o.isSpotLight)return;
    if(o.userData.lamp)lamps.push(o);
    if(o.name==='Read'){
      o.castShadow=true;
      o.shadow.mapSize.set(2048,2048);
      o.shadow.focus=.61;
      o.shadow.camera.near=.24;o.shadow.camera.far=10;
      o.shadow.bias=-.00008;o.shadow.normalBias=.0018;
    }
  });
  if(lamps.length!==2||bulbs.length!==2)throw Error('Lost an arcade lamp');
  return {room,rain,light(n,company){
    placeShadows(floor,name=>company.Loose.joints.get(name).getWorldPosition(vec()));
    for(const o of lamps)o.intensity=o.userData.lamp[n-1];
    for(const m of bulbs)m.emissiveIntensity=m.userData.lamp[n-1];
  }};
}

function sitters(world,roles,evening=false){
  // Both performances run on one clock. Group each armature with only
  // its own skinned nodes so a reverse orbit can isolate either face.
  const {model,clips}=world;
  const groups={};
  for(const [name,role] of Object.entries(roles)){
    const group=new T.Group(),joints=new Map(),parts=new Map();
    model.add(group);
    const prefix=name+'_';
    for(const object of [...model.children]){
      if(object.name===name||object.userData.sourcePath?.startsWith('/World/'+name+'/Player/'))group.add(object);
    }
    group.traverse(object=>{
      if(object.isBone)joints.set(object.userData.sourceJoint.slice(prefix.length),object);
      if(object.isMesh)parts.set(object.userData.sourcePath.split('/').at(-1),object);
    });
    if(joints.size!==104||!parts.has('Mask'))throw Error('Missing face or armature for '+name);
    groups[role.part]={model:group,joints,parts,cue(_,role,n){
      group.visible=true;
      if(n!==previous){
        // The walk begins at the first open shutter. The looping
        // double portrait begins on the centre of frame one.
        mixer.setTime((n-1+(evening?role.opening:0))/24);
        model.updateMatrixWorld(true);
        previous=n;
      }
    }};
  }
  const mixer=new T.AnimationMixer(model);
  mixer.clipAction(clips[0]).play();
  let previous=0;
  return groups;
}

async function studioCast(world){
  const {scene,model}=world;
  const [hand,room]=await Promise.all([readModel('hand'),readModel('room')]);
  const other=clone(model);
  scene.add(other,hand.scene,room.scene);
  const desk=room.scene.getObjectByName('Desk');
  if(!desk)throw Error('Studio table missing');
  room.scene.traverse(o=>{
    if(!o.isMesh)return;
    o.receiveShadow=true;
    if(/Coulisse|Laiton|Morocco|Bristol/.test(o.name))o.castShadow=true;
  });
  const company={
    Fedora:player(model,world.clips,'Fedora'),
    Loose:player(other,world.clips,'Loose'),
    Insert:player(hand.scene,hand.animations,'Insert')
  };
  return {company,room:room.scene,desk};
}

export async function openStudio(stage,names,roles,sitting=false,evening=false){
  const status=document.getElementById('status');
  const world=await openStage(stage,{studio:true,progress:p=>{
    if(status)status.textContent='Loading the cast · '+p+'%';
  }});
  const {scene,renderer}=world;
  if(!evening)lights(scene);
  const {company,room,desk,rain,light}=evening?{company:sitters(world,roles,true),...eveningSet(world)}
    :sitting?{company:sitters(world,roles)}:await studioCast(world);
  const background=scene.background,sweep=portraitBackdrop();
  if(sitting)scene.background=sweep;
  const marks=names.map(()=>new T.Object3D());
  const pads={};
  for(const [name,role] of Object.entries(roles)){
    role.probes=[...role.joints,...role.surfaces];
    role.probes.forEach((probe,i)=>{
      const point=marks[role.first+i].userData;
      point.role=name;
      point.head=sitting||probe==='head'||probe==='eye.L'||probe==='eye.R'||['Mask','LeftEye','RightEye','LTooth0','Curl00'].includes(probe.mesh);
      point.mesh=probe.mesh;
      if(probe.mesh==='RightHand')pads[name]=marks[role.first+i].position;
    });
  }
  const rig=overlay(scene,marks.length);
  const dots=rig.geometry.getAttribute('position');
  const target=vec(),root=vec();
  let insert=false,pair=false,meeting=false,active=[],total=0;
  function pose(row,n){
    for(const item of Object.values(company))item.model.visible=false;
    for(const mark of marks)mark.visible=mark.userData.draw=false;
    active=row.active;
    total=0;
    root.set(0,0,0);
    for(const name of row.active){
      const role=roles[name],item=company[role.part];
      item.cue(name,role,n);
      const first=total;
      role.probes.forEach((key,i)=>{
        const mark=marks[role.first+i],p=mark.position;
        if(key.mesh){
          const mesh=item.parts.get(key.mesh);
          mesh.getVertexPosition(key.index,p).applyMatrix4(mesh.matrixWorld);
        }else p.setFromMatrixPosition(item.joints.get(key).matrixWorld);
        mark.visible=mark.userData.draw=true;
        mark.userData.index=first;
        mark.updateMatrixWorld();
        dots.setXYZ(total++,p.x,p.y,p.z);
      });
      root.add(marks[role.first].position);
    }
    if(row.separation!=null){
      stage.dataset.separation=String(pads.Visitor.distanceTo(pads.Answer)*1000);
    }else delete stage.dataset.separation;
    dots.needsUpdate=true;
    root.divideScalar(row.active.length);
    pair=row.active.length===2;
    meeting=row.active.includes('Answer');
    insert=row.active.includes('Bookmark');
    if(desk)desk.visible=insert;
    light?.(n,company);
    return roles[row.active[0]].first+(insert?1:0);
  }
  function viewFrom(shot,mode,point){
    // A close orbit through the reverse angle would put the lens inside
    // the other performer. Isolate only the head study. Keep both hands
    // present for contact and measure both rigs on the unaltered camera.
    const solo=point?.userData.head?point.userData.role:null;
    for(const name of active){
      const player=company[roles[name].part].model;
      const show=!solo||solo===name;
      if(player.visible!==show)renderer.shadowMap.needsUpdate=true;
      player.visible=show;
    }
    const isolate=Boolean(solo)||evening&&mode==='orbit';
    if(room&&room.visible===isolate){
      room.visible=!isolate;
      if(rain)rain.visible=!isolate;
      scene.background=isolate?sweep:background;
      renderer.shadowMap.needsUpdate=true;
    }
    if(solo)rig.geometry.setDrawRange(point.userData.index,roles[solo].probes.length);
    else rig.geometry.setDrawRange(0,total);
    stage.dataset.solo=solo||'';
    const wide=mode==='outside';
    target.copy(root);
    if(insert){
      target.set(0,.825,-.04);
      return {target,distance:wide?1.94:.91};
    }
    if(sitting&&!wide){
      target.y=1.624;
      return {target,distance:1.28};
    }
    if(evening){
      target.y=.93;
      return {target,distance:wide?6.72:4.61};
    }
    if(meeting)target.multiplyScalar(.47);
    target.y=wide?.91:pair?1.445:1.03;
    return {target,distance:wide?6.02:pair?(meeting?2.61:1.66):4.37};
  }
  const layers=evening?{actor:company.Loose.model,room,rain}:null;
  return {renderer,scene,rig,marks,pose,viewFrom,layers,atBench:()=>insert};
}
