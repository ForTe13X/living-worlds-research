// SPDX-License-Identifier: MIT
// A printed turn orbits a held pose. Its clock runs independently of the walk.
import * as T from 'three';

export function studioTurns(){
  const data=document.getElementById('turns');
  if(!data)return null;
  const lenses=JSON.parse(data.textContent);
  const camera=new T.PerspectiveCamera(20,1,.02,32), matrix=new T.Matrix4();
  const lens=style=>style==='Fedora'?lenses.figure:lenses.hair;
  function align(state,aspect){
    const source=lens(state.style);
    matrix.fromArray(source.camera[state.angle-1]);
    matrix.decompose(camera.position,camera.quaternion,camera.scale);
    camera.aspect=aspect;
    camera.fov=source.field;
    // Extend the aperture on the long side, keeping the full 4:5 image visible.
    camera.zoom=state.zoom*Math.min(1,aspect/.8);
    camera.updateProjectionMatrix();
    return camera;
  }
  function start(){
    const target=location.hash.match(/^#(figure|hair)=(\d{1,3})$/);
    return {hat:target?.[1]==='figure',angle:T.MathUtils.clamp(Number(target?.[2])||1,1,144)};
  }
  return {align,start,lens};
}

// A directional lamp cannot soften its shadow inside the oral cavity.
// Use the actual opening of the lips to attenuate fill on the recessed
// row and towards the molars. Keep this separate from the exported enamel.
export function studioMaterials(parts){
  const groups=new Map();
  for(const mesh of parts){
    if(mesh.material.name==='Chestnut'){
      // At this scale the lock casts the shadow. A separate shadow map
      // sample from every subpixel wisp would flicker against that lock.
      mesh.castShadow=false;
    }
    if(mesh.material.name!=='Enamel')continue;
    const tooth=mesh.name.match(/(Lower)?Tooth(\d+)$/);
    if(!tooth)continue;
    const key=tooth[0];
    if(!groups.has(key)){
      const material=mesh.material.clone();
      material.roughness=.50;
      const recess=1-.69*T.MathUtils.smoothstep(Number(tooth[2]),1,6);
      groups.set(key,{material,lower:!!tooth[1],recess});
    }
    mesh.material=groups.get(key).material;
  }
  return smile=>{
    const open=T.MathUtils.smoothstep(smile,.06,.91);
    for(const {material,lower,recess} of groups.values()){
      const light=(.08+.97*open)*recess*(lower ? .42 : 1);
      material.color.setRGB(light,.969*light,.935*light);
      material.specularIntensity=.40*light;
    }
  };
}
