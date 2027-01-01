// SPDX-License-Identifier: MIT
// The four moving legs and the little zinc roofs belong to the original set.
// All of them are behind the player's lane. Focus this plate in isolation so
// a light in the distance can never bleed across the silhouette of a curl.
import * as T from 'three';
import {splitLens} from './muse_lens.mjs';
import {flight} from './casting_flight.mjs';

const {clamp,degToRad:rad,radToDeg:deg,lerp,smootherstep}=T.MathUtils;
const surface={
  Air:'colour*=vec3(1.78,1.68,1.62);',
  City:'colour*=vec3(1.16,1.06,.99);',
  Iron:'colour*=.64+.38*abs(N.y)+.30*pow(1.-abs(N.z),3.);',
  Brass:'colour*=.56+.55*abs(N.y)+.84*pow(1.-abs(N.z),2.);',
  Opal:'colour*=vec3(1.94,1.66,1.29);',
  Stone:'colour*=sunPatch(place);',
  Inlay:'colour*=sunPatch(place);',
  Clay:'colour*=.72+.32*max(.0,dot(N,key))+.47*max(.0,N.y);',
  Bark:'colour*=.64+.48*dot(N,key);',
  Leaf:'colour*=vec3(.84,.86,.72)*(.68+.48*abs(N.y)+.37*abs(dot(N,key)))+.34*pow(1.-abs(N.z),3.);',
  Citrus:'colour*=.67+.59*max(.0,dot(N,key))+.47*max(.0,N.y);',
  Petal:'colour*=vec3(1.18,1.13,.98)*(.84+.33*abs(N.y)+.27*abs(dot(N,key)));',
  Wood:'colour*=floorLight(place,cameraPosition);',
  Gilt:'colour*=.52+.24*N.z+.38*pow(max(.0,dot(N,key)),8.);',
  Black:'colour*=.41;',
  Pearl:'colour*=vec3(5.6,5.1,4.3);',
  Gouache:'colour*=vec3(.76,.84,.96);',
  Flat:'colour*=vec3(.55,.61,.74)*(.86+.22*abs(N.z));',
  Window:'colour*=1.6;',
  Moon:'colour*=1.31;',
  Star:'colour*=.98+.21*dot(N,key);',
  Velours:'colour*=vec3(.46,.31,.46)*(.34+.62*max(.0,dot(N,key))+.19*pow(1.-abs(N.z),2.));',
  Stitch:'colour*=.7;'
};

// Intersect the reflection ray with the circular bank of footlights. The
// highlights stretch with the grazing angle and widen in the varnish.
const footprints=`
uniform vec3 support[4];
float contact(vec2 p,vec3 heel,vec3 toe){
  vec2 axis=toe.xz-heel.xz;
  float length2=max(.0001,dot(axis,axis));
  float f=clamp(dot(p-heel.xz,axis)/length2,0.,1.);
  vec3 sole=mix(heel,toe,f);
  vec2 v=p-sole.xz;
  float d2=dot(v,v);
  float shade=(.067+.8*sole.y);
  float scatter=.18+.9*sole.y;
  float a=exp(-d2/(shade*shade)-sole.y*26.);
  float b=exp(-d2/(scatter*scatter)-sole.y*11.);
  return (1.-.684*a)*(1.-.46*b);
}
`;
const footlights=footprints+`
vec3 floorLight(vec3 p,vec3 eye){
  vec2 d=normalize(p.xz-eye.xz);
  float b=dot(p.xz,d);
  float t=sqrt(max(.0,b*b+4.19*4.19-dot(p.xz,p.xz)))-b;
  vec2 rim=p.xz+t*d;
  float height=t*eye.y/max(.01,length(p.xz-eye.xz));
  float lamp=(degrees(atan(rim.y,rim.x))+101.)/3.8;
  float dx=(fract(lamp+.5)-.5)*.278;
  float width=.05+.03*max(.0,t);
  float dy=(height-.16)*3.8;
  float glare=exp(-dy*dy-dx*dx/(width*width))/(1.+2.*max(.0,t));
  glare*=step(.0,t)*step(-.5,lamp)*step(lamp,41.5);
  float pool=exp(-.37*dot(p.xz-vec2(-.5,1.9),p.xz-vec2(-.5,1.9)));
  float shadow=contact(p.xz,support[0],support[1])*contact(p.xz,support[2],support[3]);
  return (vec3(.98,1.,1.22)+pool*vec3(.63,1.05,.97)+vec3(4.2,9.3,6.8)*glare)*shadow;
}`;

// Follow the sun through the seven cast-iron bays. Project the uprights
// onto the real octagons and shade the floor under each pot and boot.
const limestone=footprints+`
float pot(vec2 d){return exp(-8.*dot(d,d));}
vec3 sunPatch(vec3 p){
  float reach=max(1.95-p.x,0.);
  float pier=abs(fract((p.z-.473*reach-3.82)/2.24)-.5)*2.24;
  float penumbra=.015+.039*reach;
  float gap=smoothstep(.0,.059+penumbra,pier)*smoothstep(.32,.88,reach);
  float rim=1.-smoothstep(.0,.033+.02*reach,abs(.607*reach-.77));
  vec3 light=vec3(.73,.74,.81)+vec3(.62,.493,.32)*gap*(1.-.4*rim);
  float shade=pot(p.xz-vec2(1.36,1.124))+pot(p.xz-vec2(1.29,5.377))
            +pot(p.xz-vec2(1.38,1.86))+pot(p.xz-vec2(1.383,4.835))
            +pot(p.xz-vec2(-.45,-2.37))+pot(p.xz-vec2(-1.89,1.))+pot(p.xz-vec2(-1.722,5.865));
  float boots=contact(p.xz,support[0],support[1])*contact(p.xz,support[2],support[3]);
  return light*(1.-.41*min(1.,shade))*boots;
}`;
// The arcade has its own cool daylight, warm opal practicals and a
// darker checkered floor. Grounding follows the same four shoe contacts.
const arcade={
  Day:'colour*=vec3(.88,.96,1.07);',
  Velvet:'colour*=vec3(.87,.70,.56)*(.57+.35*dot(N,key)+.22*abs(N.y));',
  Enamel:'colour*=.64+.33*dot(N,key)+.77*pow(1.-abs(N.z),3.);',
  Opal:'colour*=vec3(2.63,2.14,1.66);',
  Metal:'colour*=.58+.53*abs(N.y)+1.63*pow(max(.0,dot(N,key)),12.);',
  Stone:`
    float boots=contact(place.xz,support[0],support[1])*contact(place.xz,support[2],support[3]);
    float window=sin(place.x*1.25+place.z*2.7);
    colour*=boots*vec3(.95,.85,.74)*(.86+.26*window+.13*N.y);
  `
};
function paint(name,focalDistance,support,paper,linearPlate){
  const paintwork=paper?arcade:surface;
  if(!Object.hasOwn(paintwork,name))throw Error('Unknown set material '+name);
  return new T.ShaderMaterial({
    name,side:T.DoubleSide,vertexColors:true,uniforms:{focalDistance,support,linearPlate},
    vertexShader:`
      varying vec3 ink,place,axis;
      void main(){
        ink=color.rgb;
        place=(modelMatrix*vec4(position,1.)).xyz;
        axis=normalMatrix*normal;
        gl_Position=projectionMatrix*viewMatrix*vec4(place,1.);
      }`,
    fragmentShader:`
      varying vec3 ink,place,axis;
      uniform float focalDistance;
      uniform bool linearPlate;
      ${name==='Wood'?footlights:(name==='Stone'||name==='Inlay')?limestone:''}
      void main(){
        vec3 N=normalize(axis)*(gl_FrontFacing?1.:-1.);
        vec3 key=normalize(vec3(-.66,.37,.61));
        vec3 colour=ink;
        ${paintwork[name]}
        // Keep some highlight latitude even on an 8 bit target. Alpha is
        // the fraction of maximum defocus from the thin lens equation.
        gl_FragColor=linearPlate?vec4(colour,1.):
          vec4(sqrt(max(colour,vec3(0.))*.16667),clamp(1.-focalDistance*gl_FragCoord.w,0.,1.));
      }`
  });
}

const stock=`
  vec3 stock(vec3 ink,vec2 coord){
    vec2 r=coord*2.-1.;
    ink*=1.-.11*dot(r,r);
    ink=min(ink,vec3(.76))+.24*(1.-exp(-max(vec3(0.),ink-.76)/.24));
    return ink;
  }`;
function print(target,blur){
  const image=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
    depthTest:false,depthWrite:false,
    uniforms:{plate:{value:target.texture},blur},
    vertexShader:`varying vec2 coord;
      void main(){coord=uv;gl_Position=vec4(position.xy,0.,1.);}`,
    fragmentShader:`
      ${stock}
      uniform sampler2D plate;
      uniform float blur;
      varying vec2 coord;
      void main(){
        vec2 size=vec2(textureSize(plate,0));
        vec4 base=textureLod(plate,coord,0.);
        float radius=blur*base.a;
        float level=log2(max(1.,radius*.455));
        vec3 ink=base.rgb*base.rgb;
        if(radius>.46){
          vec3 c0=textureLod(plate,coord,level).rgb;
          ink=c0*c0;
          vec2 ray=vec2(radius,0.);
          for(int i=0;i<20;i++){
            ray=mat2(-.737369,.67549,-.67549,-.737369)*ray;
            vec2 p=coord+ray*sqrt((float(i)+1.)/20.)/size;
            vec3 c=textureLod(plate,p,level).rgb;
            ink+=c*c;
          }
          ink/=21.;
        }
        ink*=6.;
        ink=stock(ink,coord);
        gl_FragColor=vec4(ink,1.);
        #include <colorspace_fragment>
      }`
  }));
  image.frustumCulled=false;image.renderOrder=-10000;
  return image;
}

export function theatreSet({scene,animations},mode){
  const paper=mode==='passage'?flight(scene,animations):null;
  const garden=mode==='garden',solo=garden||!!paper;
  const focus={value:1},blur={value:1},linearPlate={value:false};
  const mark=new T.Vector3(),axis=new T.Vector3(),gate=new T.Vector4();
  let glass;
  const support={value:Array.from({length:4},()=>new T.Vector3())};
  const paints=new Map();
  scene.traverse(o=>{
    if(!o.isMesh)return;
    const original=o.material;
    if(!paints.has(original)){
      paints.set(original,paint(original.name,focus,support,paper,linearPlate));
      original.dispose();
    }
    o.material=paints.get(original);
  });
  const mixer=solo?null:new T.AnimationMixer(scene);
  const track=mixer?.clipAction(animations[0]).setLoop(T.LoopOnce,1);
  if(track)track.clampWhenFinished=true;
  const target=new T.WebGLRenderTarget(1,1,{samples:2,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter});
  const backdrop=print(target,blur);
  const lens=new T.PerspectiveCamera(30,1,.045,35);
  const aim=new T.Vector3(),orbit=new T.Spherical();
  function rehearse(player,path,state,w,h,print,stamp,scope){
    const {stage,studio,contact}=player,{renderer,model}=stage;
    const tick=Math.min(143,state.frame-1);
    const i=Math.floor(tick),a=path[i],b=path[Math.min(i+1,143)];
    const point=k=>lerp(a[k],b[k],tick-i);
    const mm=point(6);
    aim.set(point(3),point(4),point(5));
    lens.position.set(point(0),point(1),point(2));
    orbit.setFromVector3(lens.position.sub(aim));
    orbit.theta+=rad(clamp(state.yaw,-27,27));
    orbit.phi-=rad(clamp(state.pitch,-7,12));
    lens.position.setFromSpherical(orbit).add(aim);
    lens.lookAt(aim);
    // A 36 x 18 mm gate at 2:1. Protect the lead room and both shoes
    // on narrower pairs by cropping around the line of travel instead of the lens.
    lens.aspect=w/h;
    const spread=Math.max(1,.84/lens.aspect)/state.zoom;
    lens.fov=deg(2*Math.atan(9*spread/mm));
    lens.updateProjectionMatrix();
    const {smoothstep}=T.MathUtils;
    const lead=solo?point(7):.441-.242*smoothstep(tick+1,56,89)-.239*smoothstep(tick+1,72,143);
    const shift=lead*(1-smoothstep(lens.aspect,.58,2));
    lens.projectionMatrix.elements[8]-=shift*lens.projectionMatrix.elements[0]/orbit.radius;
    lens.projectionMatrixInverse.copy(lens.projectionMatrix).invert();
    if(track){
      track.reset().play();
      mixer.setTime(tick/24);
    }
    player.boots(null,support.value);
    focus.value=orbit.radius;
    let stop=garden?2.24:2.13;
    if(paper){
      // A world-space mark keeps the pull on the nail as the camera turns.
      // Its projection along this lens gives the distance to the focus plane.
      mark.set(point(8),point(9),point(10));
      focus.value=mark.sub(lens.position).dot(lens.getWorldDirection(axis));
      stop=point(11);
    }
    const film=paper&&scope&&!state.clay&&!state.rig;
    if(film&&glass===undefined){
      glass=splitLens(renderer,{samples:2,finish:`
        #include <tonemapping_fragment>
        gl_FragColor.rgb=stock(gl_FragColor.rgb,st);`,shader:stock});
    }
    linearPlate.value=Boolean(film&&glass);
    if(linearPlate.value){
      renderer.getViewport(gate);
      const ratio=print?1:renderer.getPixelRatio();
      glass.prepare(lens,{mm,stop,focus:focus.value},Math.round(gate.z*ratio),Math.round(gate.w*ratio));
    }else{
      glass?.park();
      const scale=Math.min(1.33,1800/w,1112/h);
      if(print)target.setSize(print.x,print.y);
      else target.setSize(Math.max(1,Math.round(w*scale)),Math.max(1,Math.round(h*scale)));
      blur.value=target.height*mm*mm/(36*stop*(1000*focus.value-mm)*spread);
    }
    try{
      renderer.setRenderTarget(linearPlate.value?glass.street:target);
      renderer.render(scene,lens);
    }finally{renderer.setRenderTarget(null);}
    // The studio recentres the actor each time. Translate the camera by
    // precisely that same vector after photographing the unshifted stage.
    lens.position.add(model.position);
    const close=paper?smootherstep(tick,33,83):garden?1.-smootherstep(tick,65,110):smootherstep(tick,81,124);
    studio.illuminate(orbit.theta,close,'head',state.lighting);
    for(const patch of contact){
      patch.rotation.x=-Math.PI/2;patch.scale.set(1,1,1);
    }
    const prop=paper?.attach(stage,stamp,tick);
    try{
      if(linearPlate.value)renderer.setRenderTarget(glass.figure);
      else stage.scene.add(backdrop);
      renderer.render(stage.scene,lens);
    }finally{
      if(linearPlate.value)renderer.setRenderTarget(null);
      backdrop.removeFromParent();
      prop?.removeFromParent();
    }
    if(linearPlate.value)glass.project();
  }
  return {rehearse,paper,park(){target.setSize(1,1);glass?.park();}};
}
