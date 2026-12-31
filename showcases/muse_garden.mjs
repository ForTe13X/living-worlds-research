// SPDX-License-Identifier: MIT
// True world-space garden. The first lens is over the bench, the second at eye level.
import * as T from 'three';
import { overlay, readModel, stageRenderer } from './muse_stage.mjs';

const vec=(...a)=>new T.Vector3(...a);
const rgb=(...a)=>new T.Color(...a);

function lighting(scene,seat){
  const lamp=(xyz,c)=>{
    const key=new T.DirectionalLight(rgb(...c),1);
    key.position.set(...xyz);
    scene.add(key,key.target);
    return key;
  };
  // Match the sky, return, key, fill and rim to the filmed garden.
  // A wide source behind the hair gives the left edge its amber colour.
  scene.add(new T.HemisphereLight(rgb(.53,.51,.52),rgb(1.02,.72,.58),1));
  lamp([-.438,.52,.672],[1.04,.94,.98]);
  lamp([.415,.27,.485],[.73,.65,.60]);
  const sun=lamp([-5.04,2.304,-2.754],[3.65,2.36,1.16]);
  sun.castShadow=true;
  sun.shadow.mapSize.set(2048,2048);
  sun.shadow.bias=-.00011;
  sun.shadow.normalBias=.00029;
  sun.shadow.radius=.8;
  let last=null;
  return (bench,wide)=>{
    const state=wide?'exterior':bench?'bench':'close';
    if(last===state)return;
    last=state;
    const r=wide ? 2.2 : bench ? .65 : .51;
    if(wide)sun.target.position.set(-.19,-.48,.76);
    else if(bench)sun.target.position.fromArray(seat);
    else sun.target.position.set(0,-.05,0);
    sun.position.set(-5.04,2.304,-2.754).add(sun.target.position);
    Object.assign(sun.shadow.camera,{left:-r,right:r,bottom:-r,top:r,near:3,far:8.5});
    sun.shadow.camera.updateProjectionMatrix();
  };
}

// A miniature camera marks the actual film plane. Only this guide, the
// trajectory and the view cone are overlays. The mechanism is the USD take.
function dolly(scene,frames,fullFigure){
  const outside=new T.Group(),camera=new T.Group();
  outside.add(camera);
  scene.add(outside);
  const brass=new T.MeshStandardMaterial({color:0xc3955d,metalness:.68,roughness:.25});
  const enamel=new T.MeshStandardMaterial({color:0x251e18,metalness:.23,roughness:.56});
  const part=(geo,mat,x,y,z)=>{
    const mesh=new T.Mesh(geo,mat);
    mesh.position.set(x,y,z);
    camera.add(mesh);
    return mesh;
  };
  part(new T.BoxGeometry(.074,.069,.114),enamel,0,0,.113);
  for(const z of [.08,.15]){
    part(new T.CylinderGeometry(.034,.034,.05,36),enamel,0,.058,z).rotation.z=Math.PI/2;
    part(new T.CylinderGeometry(.026,.026,.052,36),brass,0,.058,z).rotation.z=Math.PI/2;
  }
  part(new T.CylinderGeometry(.024,.031,.06,32),brass,0,0,.028).rotation.x=Math.PI/2;
  part(new T.CylinderGeometry(.02,.02,.016,32),enamel,0,0,.005).rotation.x=Math.PI/2;
  const plinth=new T.Group();
  outside.add(plinth);
  const wood=new T.MeshStandardMaterial({color:0x613425,roughness:.59});
  function base(r1,r2,height,y,material,sides=32){
    const shape=new T.Mesh(new T.CylinderGeometry(r1,r2,height,sides),material);
    shape.position.set(-.012,y,-.028);
    shape.castShadow=shape.receiveShadow=true;
    plinth.add(shape);
    return shape;
  }
  base(.214,.225,.052,-.367,wood).scale.z=.7;
  base(.221,.222,.006,-.388,brass).scale.z=.7;
  base(.135,.08,.066,-.424,wood);
  base(.08,.06,.024,-.469,brass);
  base(.054,.073,.544,-.75,wood);
  base(.091,.076,.026,-1.024,brass);
  base(.074,.156,.066,-1.07,wood);
  base(.161,.174,.057,-1.131,wood);
  const rod=(mat,r)=>{
    const segment=new T.Mesh(new T.CylinderGeometry(r,r,1,12),mat);
    outside.add(segment);
    segment.castShadow=true;
    const up=vec(0,1,0),d=vec();
    return (a,b)=>{
      d.subVectors(b,a);
      segment.position.lerpVectors(a,b,.5);
      segment.scale.y=d.length();
      segment.quaternion.setFromUnitVectors(up,d.normalize());
    };
  };
  const mount=rod(brass,.012),stem=rod(enamel,.016),foot=rod(enamel,.10);
  for(const part of camera.children)part.castShadow=true;
  const lensBridge=new T.Mesh(new T.BoxGeometry(.021,.022,.021),brass);
  outside.add(lensBridge);
  const pylon=vec(),body=vec();
  const line=new T.LineSegments(new T.BufferGeometry(),
    new T.LineBasicMaterial({color:0x6d3724,transparent:true,opacity:.59,depthWrite:false}));
  camera.add(line);
  const coords=new T.BufferAttribute(new Float32Array(48),3);
  line.geometry.setAttribute('position',coords);
  line.frustumCulled=false;
  const route=frames.filter(f=>f.active.includes('Billet')).map(f=>vec(...f.centre));
  const paint=new T.MeshBasicMaterial({color:0x9e2e17});
  const bead=new T.MeshBasicMaterial({color:0xffe6a6});
  const dash=new T.CylinderGeometry(.0036,.0036,1,6);
  const perle=new T.SphereGeometry(.009,10,6);
  const up=vec(0,1,0),a=vec(),b=vec(),v=vec();
  let distance=0;
  for(let i=1;i<route.length;i++){
    const q=route[i-1],r=route[i],h=q.distanceTo(r);
    if(!h)continue;
    for(let t=distance;t<h;t+=.031){
      a.lerpVectors(q,r,t/h);
      b.lerpVectors(q,r,Math.min(1,(t+.019)/h));
      const mark=new T.Mesh(dash,paint);
      mark.position.lerpVectors(a,b,.5);
      mark.quaternion.setFromUnitVectors(up,v.subVectors(b,a).normalize());
      mark.scale.y=a.distanceTo(b);
      outside.add(mark);
    }
    distance=(distance-h%.031+.031)%.031;
    if(i>=96&&i%4===0){
      const dot=new T.Mesh(perle,bead);
      dot.position.copy(r);
      outside.add(dot);
    }
  }
  const position=vec();
  camera.matrixAutoUpdate=false;
  return (shot,on,bench)=>{
    outside.visible=on;
    if(!on)return;
    camera.matrix.copy(shot.matrixWorld);
    camera.matrixWorldNeedsUpdate=true;
    plinth.visible=!bench&&!fullFigure;
    body.set(0,0,.13).applyMatrix4(camera.matrix);
    pylon.set(.903,body.y,body.z);
    lensBridge.position.copy(pylon);
    mount(body,pylon);
    body.set(pylon.x,-1.147,pylon.z);
    stem(body,pylon);
    foot(body,pylon.setY(-1.16));
    const p=shot.projectionMatrixInverse;
    const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y])=>{
      const v=vec(x,y,-1).applyMatrix4(p);
      return v.multiplyScalar(-(bench ? .427 : 1.47)/v.z);
    });
    for(const [i,q] of corners.entries()){
      coords.setXYZ(i*4,0,0,0);
      coords.setXYZ(i*4+1,q.x,q.y,q.z);
      coords.setXYZ(i*4+2,q.x,q.y,q.z);
      position.copy(corners[(i+1)%4]);
      coords.setXYZ(i*4+3,position.x,position.y,position.z);
    }
    coords.needsUpdate=true;
  };
}

export async function openGarden(view,names,frames,roles){
  const scene=new T.Scene(),renderer=stageRenderer(view);
  const lights=lighting(scene,frames[0].centre),place=dolly(scene,frames,roles.Reader?.skinned);
  const marks=names.map(()=>new T.Object3D());
  const rig=overlay(scene,marks.length);
  const clips=[];
  let billet;
  for(const [name,data] of Object.entries(roles)){
    const file=await readModel(name);
    const object=file.scene;
    scene.add(object);
    object.traverse(o=>{
      if(!o.isMesh)return;
      // Static scenery can use its source bounds. Sheared props and
      // expression bases may leave their rest bounds.
      if(o.isSkinnedMesh||o.morphTargetInfluences)o.frustumCulled=false;
      o.castShadow=o.receiveShadow=true;
      const m=o.material;
      if(m.map)m.map.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());
      if(m.name.startsWith('Chestnut')){m.roughness=.66;m.color.setRGB(1.62,1.66,1.61);}
      if(m.name.startsWith('Cornea'))m.roughness=.19;
      if(m.name==='Skin'){m.roughness=.76;m.color.setRGB(1.08,1.08,1.16);}
      if(m.name==='Enamel'){m.roughness=.59;m.color.setRGB(.99,.953,.931);}
      if(/^(Felt|Ribbon)/.test(m.name))m.color.setRGB(1.34,1.29,1.32);
      if(m.name==='GardenEnamel')m.color.setRGB(1.44,1.12,1.15);
      else if(m.name.startsWith('Garden'))m.color.setRGB(.78,.77,.75);
      if(m.name.startsWith('Billet'))m.color.setRGB(1.13,1.12,1.06);
    });
    const mixer=new T.AnimationMixer(object), action=mixer.clipAction(file.animations[0]);
    action.setLoop(T.LoopOnce,1);
    action.clampWhenFinished=true;
    action.play();
    const points=Object.entries(data.points).map(([label,[part,vertex]])=>{
      let mesh=object.getObjectByName(part);
      if(!mesh?.isMesh)mesh=mesh?.children[0];
      if(!mesh?.isMesh)throw Error('Missing '+part);
      return {mark:marks[names.indexOf(label)],mesh,vertex};
    });
    const node=name==='Billet'?object.children.find(x=>x.userData.sourcePath==='/World/Billet'):object;
    if(!node)throw Error('Missing '+name);
    if(name==='Billet')billet=node;
    clips.push({node,mixer,points,name,first:data.first});
  }
  const bench=scene.getObjectByName('Bench');
  const house=scene.getObjectByName('House'),borders=scene.getObjectByName('Borders');
  const middle=names.indexOf('Centre'),nose=names.indexOf('Nose');
  const pivot=vec();
  let atBench,lastOutside;
  function pose(row,n){
    for(const mark of marks)mark.visible=false;
    for(const {node,mixer,points,name,first} of clips){
      node.visible=row.active.includes(name);
      if(!node.visible)continue;
      mixer.setTime((n-first)/24);
      node.updateWorldMatrix(true,true);
      for(const {mark,mesh,vertex} of points){
        mesh.getVertexPosition(vertex,mark.position).applyMatrix4(mesh.matrixWorld);
        mark.updateMatrixWorld(true);
        mark.visible=true;
        mark.userData.card=name==='Billet';
      }
    }
    atBench=!marks[nose].visible;
    pivot.set(...(atBench?row.centre:[0,-.044,-.024]));
    return atBench?middle:nose;
  }
  function viewFrom(shot,mode,follow){
    const outside=mode==='outside',orbit=mode==='orbit';
    const showCard=marks[middle].visible&&(!orbit||atBench||!!follow?.userData.card);
    // These changes hide or reveal shadow casters without a change of pose.
    if(borders.visible===orbit||billet.visible!==showCard||lastOutside!==outside)
      renderer.shadowMap.needsUpdate=true;
    lastOutside=outside;
    place(shot,outside,atBench);
    lights(atBench,outside);
    bench.visible=!orbit||atBench;
    borders.visible=house.visible=!orbit;
    // Make a clean turntable for looking at the head. The exterior
    // view and the through-lens modes keep the actual occluding card.
    billet.visible=showCard;
    let count=0;
    const attrs=rig.geometry.getAttribute('position');
    for(const m of marks){
      m.userData.draw=m.visible&&(!m.userData.card||billet.visible);
      if(m.userData.draw)attrs.setXYZ(count++,m.position.x,m.position.y,m.position.z);
    }
    attrs.needsUpdate=true;
    rig.geometry.setDrawRange(0,count);
    if(outside)return {target:vec(-.17,-.51,.81),distance:4.38};
    return {target:pivot,distance:atBench ? .456 : .856};
  }
  return {scene,renderer,rig,marks,pose,viewFrom,atBench:()=>atBench};
}
