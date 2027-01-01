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
    if(mesh.geometry.morphAttributes.color){
      // This fit already measures the light reaching each crown through
      // the lip ring. Keep its moving pigments through both closed smiles.
      mesh.material.color.setRGB(1.06,1.034,1.012);
      mesh.material.roughness=.48;
      mesh.material.specularIntensity=.17;
      continue;
    }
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

// The shadowing light sees the lip and lid geometry. The unshadowed
// hair lights do not. Flag them out of the sockets and the mouth, and
// give skin a broader red terminator in close-up. Keep the original
// material response on Three builds without this physical shader hook.
function castingMaterials(parts){
  const chunk=T.ShaderChunk.lights_physical_pars_fragment;
  const line='vec3 irradiance = dotNL * directLight.color;';
  const inner=new Set(['Enamel','Mucosa','Gum','Vestibule','TearFilm','DryBrush','Velvet']);
  const cues=[];
  for(const m of new Set(parts.map(p=>p.material))){
    const skin=m.name.startsWith('Skin');
    if(m.name==='TearFilm'){
      m.color.setRGB(.679,.672,.683);
      m.roughness=.48;
    }
    if(m.name.startsWith('Chestnut')){
      cues.push(evening=>{m.roughness=evening?.567:.644;});
    }
    if(skin){
      const face=m.name==='Skin_Mask';
      const day={tint:m.color.clone(),emission:m.emissive.clone(),roughness:m.roughness};
      cues.push(evening=>{
        if(evening){
          m.color.setRGB(.88,.859,.856);
          if(face)m.emissive.setRGB(.105,.078,.068);
          m.roughness=face?.505:.64;
        }else{
          m.color.copy(day.tint);
          m.emissive.copy(day.emission);
          m.roughness=day.roughness;
        }
      });
    }
    if(!skin&&!inner.has(m.name)&&!m.name.startsWith('Cornea'))continue;
    if(!chunk?.includes(line))continue;
    const light=skin?`
      float mu=dot(geometryNormal,directLight.direction);
      vec3 wrap=vec3(0.23,0.126,0.09);
      vec3 scatter=max((vec3(mu)+wrap)/(1.0+wrap),vec3(0.0));
      float front=smoothstep(-.65,.12,dot(directLight.direction,geometryViewDir));
      // Wrap only the diffuse response. The microfacet visibility term
      // relies on the cosine going to zero at grazing angles. Without it,
      // one bright sample can fill a whole aperture disk at the silhouette.
      vec3 incident=directLight.color*mix(.23,1.0,front);
      vec3 irradiance=dotNL*incident;
      vec3 bounce=(scatter-vec3(dotNL))*(.59*front)*incident;
      reflectedLight.directDiffuse+=bounce*BRDF_Lambert(material.diffuseColor);
    `:`
      float front=smoothstep(.01,.37,dot(directLight.direction,geometryViewDir));
      vec3 irradiance=dotNL * directLight.color * front;
    `;
    m.customProgramCacheKey=()=>skin?'scatter':'shelter';
    m.onBeforeCompile=shader=>{
      shader.fragmentShader=shader.fragmentShader.replace('#include <lights_physical_pars_fragment>',chunk.replace(line,light));
    };
  }
  return evening=>{for(const cue of cues)cue(evening);};
}

// Switch the same five lights on the mark. Retain the live shadow map,
// camera and studio settings even if the other player loads mid-cue.
function stageCue(lights,bounce,parts){
  const wardrobe=castingMaterials(parts);
  const daylight=lights.map(([lamp,home])=>[lamp.color.clone(),home.clone()]);
  const sky=bounce.color.clone(),floor=bounce.groundColor.clone(),ambient=bounce.intensity;
  const stage=[
    [0xffe4c9,-4.18,4.05,4.15], [0xdaebff,1.31,2.05,4.42],
    [0xc4dbff,4.1,1.83,-3.6], [0xffcf80,-2.1,2.7,-4.53], [0xffe2ba,.22,3.9,-4.1]
  ];
  let current=false;
  return evening=>{
    if(current===evening)return;
    current=evening;
    wardrobe(evening);
    if(evening){
      bounce.color.setRGB(.71,.83,1.05);
      bounce.groundColor.setRGB(.838,.456,.232);
      bounce.intensity=.426;
    }else{
      bounce.color.copy(sky);
      bounce.groundColor.copy(floor);
      bounce.intensity=ambient;
    }
    lights.forEach(([lamp,home],i)=>{
      if(evening){
        const [colour,x,y,z]=stage[i];
        lamp.color.setHex(colour);
        home.set(x,y,z);
      }else{
        lamp.color.copy(daylight[i][0]);
        home.copy(daylight[i][1]);
      }
    });
  };
}

export function studioLighting({renderer,scene,nodes,position,parts},turns=true,casting=false){
  const vec=(...a)=>new T.Vector3(...a);
  const bounce=scene.children.find(o=>o.isHemisphereLight);
  if(turns){
    renderer.shadowMap.type=renderer.extensions.has('EXT_color_buffer_float') ? T.VSMShadowMap : T.PCFShadowMap;
    if(bounce)bounce.intensity=casting ? .771 : 1.02;
    if(casting){
      // Open the eye sockets with the cool return, leaving the far cheek in
      // half light. Reserve the warm edge for the hair contour and felt.
      bounce.color.setRGB(.93,.951,1.06);
      bounce.groundColor.setRGB(.899,.651,.476);
      // Preserve a warm return inside the lips and nose even when the
      // directional key is fully blocked by the upper row or the tip.
      for(const {material:m} of parts){
        if(m.name==='Mucosa'){
          m.color.setRGB(.524,.408,.355);
          m.emissive.setRGB(.024,.0046,.0021);
          m.roughness=.75;
        }
        if(m.name==='Enamel')m.emissive.setRGB(.019,.009,.005);
        if(m.name==='Gum')m.emissive.setRGB(.025,.0058,.003);
        if(m.name==='Vestibule')m.emissive.setRGB(.012,.0032,.0018);
        if(m.name==='Skin_Mask'){
          m.emissive.setRGB(.141,.114,.097);
          m.color.setRGB(.836,.881,.90);
          m.roughness=.627;
        }
        if(m.name.startsWith('Chestnut')){
          if(m.sheenColor)m.sheenColor.setRGB(.137,.072,.044);
          m.roughness=.644;
          m.specularIntensity=.199;
        }
      }
    }
  }
  // Keep the bounced studio lights in camera space for a portrait.
  // Film registration and the other camera positions use world space.
  const lights=scene.children.filter(o=>o.isDirectionalLight).map(l=>[l,l.position.clone()]);
  if(casting){
    lights[0][1].set(-3.95,3.91,4.24);
    lights[1][1].set(3.82,2.55,3.33);
    lights[3][0].color.setHex(0xffc99a);
    lights[3][1].set(-1.95,3.48,-3.67);
  }
  const upAxis=vec(0,1,0);
  const centre=vec(0,.94,0);
  const key=lights.find(([lamp])=>lamp.castShadow)?.[0];
  const cue=turns&&casting?stageCue(lights,bounce,parts):null;
  function illuminate(yaw,face,tracking='head',evening=false){
    if(!turns){
      for(const [lamp,home] of lights)lamp.position.copy(home).applyAxisAngle(upAxis,yaw);
      return;
    }
    // The 2K shadow map normally covers a whole figure. In close-up give
    // those samples to the lashes, the enamel and the edge of the hat.
    const close=Number(face),mix=(a,b)=>T.MathUtils.lerp(a,b,close);
    const pivot=close?position(tracking).lerp(centre,1-close):centre;
    cue?.(evening);
    const [wide,tight]=evening
      ? [[3.54,.55,1.44,7.8,1.49],[3.95,.45,1.34,9.3,1.84]]
      : casting
      ? [[2.24,.76,.48,2.68,1.1],[2.53,.732,.24,2.07,.94]]
      : [[1.94,.82,.47,3.28,1.16],[2.06,.76,.43,3.14,1.08]];
    lights.forEach(([lamp],i)=>{if(i<wide.length)lamp.intensity=mix(wide[i],tight[i]);});
    for(const [lamp,home] of lights){
      lamp.target.position.copy(pivot);
      lamp.position.copy(home).sub(centre).applyAxisAngle(upAxis,yaw).add(pivot);
    }
    if(key){
      const soft=renderer.shadowMap.type===T.VSMShadowMap;
      key.shadow.intensity=evening?mix(.702,.63):mix(.65,.665);
      key.shadow.radius=soft ? mix(11,16) : 3.5;
      key.shadow.blurSamples=11;
      const span=mix(1.64,.34);
      const lens=key.shadow.camera;
      Object.assign(lens,{left:-span,right:span,top:span,bottom:-span});
      key.shadow.bias=mix(-.00023,-.000073);
      if(casting&&soft){
        // The variance map stores both depth and spread. A full stage's
        // depth range quantises the little shadow under a turning nose.
        // Track the subject with the key and keep bias in metres.
        const distance=key.position.distanceTo(pivot);
        const reach=mix(1.76,tracking==='head'?.5:.93);
        lens.near=distance-reach;
        lens.far=distance+reach;
        key.shadow.bias=-mix(.00188,.00062)/(2*reach);
      }
      lens.updateProjectionMatrix();
      key.shadow.normalBias=mix(.00142,.00054);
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
  return {illuminate,heading,head};
}
