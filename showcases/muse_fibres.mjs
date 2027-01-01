// SPDX-License-Identifier: MIT
// The exchange groom is triangulated. This shader is only for its fine
// strands. The solid locks, colour maps and cast shadows remain intact.
import * as T from 'three';

// Smooth only unresolved colour differences, using the player's actual
// locks as a local palette. The grid lives in the neutral groom, so it
// moves with the performer and never slides across the screen.
function localDye(geometry){
  const {position,color}=geometry.attributes;
  if(!color||!position.count)return;
  if(!geometry.boundingBox)geometry.computeBoundingBox();
  const {min,max}=geometry.boundingBox;
  const step=Math.max(.004,(max.x-min.x)/86,(max.y-min.y)/86,(max.z-min.z)/86);
  const row=Math.ceil((max.x-min.x)/step)+3;
  const layer=row*(Math.ceil((max.y-min.y)/step)+3);
  const grid=new Float32Array(4*layer*(Math.ceil((max.z-min.z)/step)+3));
  const data=new Uint8Array(3*position.count);
  const delta=new T.Vector3();
  // Trilinear scatter, followed by reconstruction on the very same rings.
  for(let pass=0;pass<2;pass++){
    for(let i=0;i<position.count;i+=3){
      delta.fromBufferAttribute(position,i).sub(min).multiplyScalar(1/step);
      const x=Math.floor(delta.x),y=Math.floor(delta.y),z=Math.floor(delta.z);
      const u=delta.x-x,v=delta.y-y,w=delta.z-z;
      const start=x+row*y+layer*z;
      let r=0,g=0,b=0,a=0;
      if(!pass){
        r=color.getX(i);g=color.getY(i);b=color.getZ(i);
      }
      for(let k=0;k<8;k++){
        const j=4*(start+(k&1)+(k&2?row:0)+(k&4?layer:0));
        const wt=(k&1?u:1-u)*(k&2?v:1-v)*(k&4?w:1-w);
        if(!pass){
          grid[j]+=wt*r;grid[j+1]+=wt*g;grid[j+2]+=wt*b;grid[j+3]+=wt;
        }else{
          r+=wt*grid[j];g+=wt*grid[j+1];b+=wt*grid[j+2];a+=wt*grid[j+3];
        }
      }
      if(pass){
        const red=Math.round(Math.sqrt(r/a)*255);
        const green=Math.round(Math.sqrt(g/a)*255);
        const blue=Math.round(Math.sqrt(b/a)*255);
        for(let j=i*3;j<(i+3)*3;j+=3){
          data[j]=red;data[j+1]=green;data[j+2]=blue;
        }
      }
    }
  }
  return new T.BufferAttribute(data,3,true);
}

// The exchange groom uses round fibres with three vertices per ring.
// Recover the axis before projection so even a subpixel wisp has a
// consistent light response as it crosses a pixel or turns with the head.
function strandRings(geometry){
  const {position:p,normal:n}=geometry.attributes;
  if(!n||n.itemSize!==3||n.count%3||!p||n.count!==p.count)return;
  const x=new T.Vector3(),y=new T.Vector3(),z=new T.Vector3();
  const data=new Int8Array(n.count*4);
  for(let i=0;i<n.count;i+=3){
    x.fromBufferAttribute(n,i);
    y.fromBufferAttribute(n,i+1);
    z.fromBufferAttribute(n,i+2);
    if(z.add(x).add(y).lengthSq()>.001)return;
    z.crossVectors(x,y).normalize().multiplyScalar(127);
    x.fromBufferAttribute(p,i);
    y.fromBufferAttribute(p,i+1);
    // A ring edge measures sqrt(3)/2 times the diameter. Store up to 0.5 mm.
    const w=Math.min(127,Math.round(x.distanceTo(y)*254000*2/Math.sqrt(3)));
    for(let j=i*4;j<(i+3)*4;j+=4){
      data[j]=Math.round(z.x);
      data[j+1]=Math.round(z.y);
      data[j+2]=Math.round(z.z);
      data[j+3]=w;
    }
  }
  return new T.BufferAttribute(data,4,true);
}

export function lightFibres(parts,renderer){
  const physical=T.ShaderChunk.lights_physical_pars_fragment;
  const line='vec3 irradiance = dotNL * directLight.color;';
  if(!physical?.includes(line)||!T.ShaderLib.physical?.vertexShader.includes('#include <project_vertex>'))return;
  const materials=new Map();
  const viewport={value:renderer.domElement.height};
  for(const mesh of parts){
    const fabric=mesh.material;
    if(fabric.name!=='Chestnut')continue;
    const rings=strandRings(mesh.geometry);
    if(!rings)continue;
    const dye=localDye(mesh.geometry);
    if(!dye)continue;
    mesh.geometry.setAttribute('nearby',dye);
    mesh.geometry.setAttribute('strand',rings);
    if(!materials.has(fabric)){
      // A lining can share this material without having strand topology.
      const m=fabric.clone();
      m.customProgramCacheKey=()=>'casting-strand';
      materials.set(fabric,m);
      m.onBeforeCompile=shader=>{
        const varying='varying vec4 vStrand;\n';
        shader.uniforms.filmHeight=viewport;
        shader.vertexShader=varying+'attribute vec4 strand; attribute vec3 nearby; uniform float filmHeight;\n'+shader.vertexShader
          .replace('#include <project_vertex>',`
            #include <project_vertex>
            vec3 axis=strand.xyz;
            #ifdef USE_SKINNING
              axis=mat3(skinMatrix)*axis;
            #endif
            float pixels=filmHeight*.00025*strand.w*length(modelViewMatrix[0].xyz)*projectionMatrix[1][1]/gl_Position.w;
            vStrand=vec4(normalize(normalMatrix*axis),1.-smoothstep(.2,2.,pixels));
            vColor.rgb=mix(vColor.rgb,nearby*nearby,.62*vStrand.w);
          `);
        // Integrate the cosine over the jointly lit and visible arc of a
        // cylinder, weighted by projected width. Resolve the normal again
        // when zoomed in far enough for the individual strand to be seen.
        const diffuse=`
          vec3 axis=normalize(vStrand.xyz);
          vec3 across=cross(axis,geometryViewDir);
          float broad=length(across);
          across/=max(.0001,broad);
          vec3 n=cross(across,axis);
          vec3 ray=directLight.direction;
          float x=dot(n,ray),y=abs(dot(across,ray));
          float cylinder=.25*(y+x*(PI-atan(y+.000001,x)));
          float filterWeight=.96*vStrand.w*smoothstep(.01,.20,broad);
          vec3 irradiance=mix(dotNL,cylinder,filterWeight)*directLight.color;
          // The highlight follows the hair axis. Using a surface specular
          // lobe with a cylinder's diffuse integral causes fireflies.
          float longitudinal=dot(axis,ray+geometryViewDir);
          float lobe=.012*exp(-7.*longitudinal*longitudinal);
          reflectedLight.directDiffuse+=irradiance*BRDF_Lambert(material.diffuseColor);
          reflectedLight.directSpecular+=irradiance*lobe*mix(vec3(1.),material.diffuseColor,.56);
          return;
        `;
        shader.fragmentShader=varying+shader.fragmentShader
          .replace('#include <lights_physical_pars_fragment>',physical.replace(line,diffuse));
      };
    }
    mesh.material=materials.get(fabric);
  }
  // Each comparison camera may occupy just half the drawing buffer.
  return gateHeight=>{viewport.value=gateHeight;};
}
