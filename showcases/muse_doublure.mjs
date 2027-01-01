// SPDX-License-Identifier: MIT
// The two figures share every expensive map and surface, but have separate
// skeletons, actions and shader weights. The set stays in Houdini metres.
import * as T from 'three';
import {clone} from 'three/addons/utils/SkeletonUtils.js';
import {openStage,overlay,readModel} from './muse_stage.mjs';

const vec=(...v)=>new T.Vector3(...v);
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
  const joints=new Map();
  const mixer=new T.AnimationMixer(model);
  model.matrixAutoUpdate=false;
  model.traverse(o=>{
    if(o.isBone)joints.set(o.userData.sourceJoint,o);
    if(!o.isMesh)return;
    const {sourcePath,alternative}=o.userData;
    if(look!=='Insert')o.visible=alternative?look==='Loose'
      :look==='Fedora'||!/^\/Muse\/(Fedora|Hair|Necktie)\//.test(sourcePath);
    o.frustumCulled=false;
    o.castShadow=o.receiveShadow=true;
  });
  let playing=null;
  return {model,joints,cue(name,role,n){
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

export async function openStudio(stage,names,roles){
  const status=document.getElementById('status');
  const world=await openStage(stage,{studio:true,progress:p=>{
    if(status)status.textContent='Loading the cast · '+p+'%';
  }});
  const {scene,renderer,model}=world;
  lights(scene);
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
  const marks=names.map(()=>new T.Object3D());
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
      role.joints.forEach((key,i)=>{
        const mark=marks[role.first+i];
        const p=mark.position.setFromMatrixPosition(item.joints.get(key).matrixWorld);
        mark.visible=mark.userData.draw=true;
        mark.userData.role=name;
        mark.userData.head=key==='head';
        mark.userData.index=total;
        mark.updateMatrixWorld();
        dots.setXYZ(total++,p.x,p.y,p.z);
      });
      root.add(marks[role.first].position);
    }
    dots.needsUpdate=true;
    root.divideScalar(row.active.length);
    pair=row.active.length===2;
    meeting=row.active.includes('Answer');
    desk.visible=insert=row.active.includes('Bookmark');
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
    if(solo)rig.geometry.setDrawRange(point.userData.index,roles[solo].joints.length);
    else rig.geometry.setDrawRange(0,total);
    stage.dataset.solo=solo||'';
    const wide=mode==='outside';
    target.copy(root);
    if(insert){
      target.set(0,.825,-.04);
      return {target,distance:wide?1.94:.91};
    }
    if(meeting)target.multiplyScalar(.47);
    target.y=wide?.91:pair?1.445:1.03;
    return {target,distance:wide?6.02:pair?(meeting?2.61:1.66):4.37};
  }
  return {renderer,scene,rig,marks,pose,viewFrom,atBench:()=>insert};
}
